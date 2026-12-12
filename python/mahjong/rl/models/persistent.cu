// Hold 1–3 hands in a CTA for the entire backbone. Activation planes alternate
// in shared memory; an even layer reads its two-layer-old residual in place.
// Each warp owns eight channels. Two halo rows separate adjacent hands.
__device__ __forceinline__ unsigned pack2(float a, float b) {
    unsigned out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ float half_value(unsigned x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"((unsigned short)x));
    return out;
}

template <int HANDS>
__device__ __forceinline__ void run(const float *__restrict__ obs, const uint2 *__restrict__ weights,
                                    const float *__restrict__ bias, float *__restrict__ output, int layers,
                                    int n) {
    constexpr int M = ((HANDS * 36 + 15) / 16) * 2;
    __shared__ unsigned h[2][8 * M + 2][36];
    const int id = threadIdx.x, lane = id % 32;
    const int r = lane / 4;
    const int c = (id / 32) * 4 + lane % 4;
    const int base = blockIdx.x * HANDS;
#pragma unroll
    for (int j = 0; j < M; ++j) {
        const int i = r + 8 * j, b = base + (HANDS == 1 ? 0 : i / 36), t = HANDS == 1 ? i : i % 36;
        const bool active = t < 34 && (HANDS == 1 || (i < 36 * HANDS && b < n));
        const int idx = b * 34 * 64 + t + 2 * c * 34;
        h[0][i + 1][c] = active ? pack2(obs[idx], obs[idx + 34]) : 0;
        h[1][i + 1][c] = 0;
    }
    if (id < 32) {
        h[0][0][id] = h[1][0][id] = h[0][8 * M + 1][id] = h[1][8 * M + 1][id] = 0;
    }
    uint2 next[12];
    if constexpr (HANDS > 1) {
#pragma unroll
        for (int j = 0; j < 12; ++j)
            next[j] = weights[j * 256 + id];
    }
    __syncthreads();
    for (int l = 0; l < layers; ++l) {
        const int prev = l & 1;
        const int dest = 1 - prev;
        float a[M][2];
#pragma unroll
        for (int m = 0; m < M; m++) {
            a[m][0] = l ? 0.f : bias[2 * c];
            a[m][1] = l ? 0.f : bias[2 * c + 1];
        }
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            uint2 b;
            if constexpr (HANDS > 1) {
                b = next[j];
                if (l + 1 < layers)
                    next[j] = weights[((l + 1) * 12 + j) * 256 + id];
                if (l == 0 && j / 4 != 1)
                    continue;
            } else {
                if (l == 0 && j / 4 != 1)
                    continue;
                b = weights[(l * 12 + j) * 256 + id];
            }
            const int k = (j % 4) * 8 + lane % 4;
#pragma unroll
            for (int m = 0; m < M; m += 2) {
                const int pos = r + j / 4 + 8 * m;
                const unsigned x0 = h[prev][pos][k], x1 = h[prev][pos + 8][k];
                const unsigned x2 = h[prev][pos][k + 4], x3 = h[prev][pos + 8][k + 4];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(a[m][0]), "+f"(a[m][1]), "+f"(a[m + 1][0]), "+f"(a[m + 1][1])
                    : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(b.x), "r"(b.y));
            }
        }

#pragma unroll
        for (int m = 0; m < (HANDS == 1 ? 5 : M); ++m) {
            const int i = r + m * 8;
            float v0 = a[m][0], v1 = a[m][1];
            if (l) {
                v0 += bias[l * 64 + 2 * c];
                v1 += bias[l * 64 + 2 * c + 1];
            }
            if (l && !(l & 1)) {
                unsigned s = h[dest][i + 1][c];
                v0 += half_value(s);
                v1 += half_value(s >> 16);
            }
            if ((HANDS == 1 ? i : i % 36) < 34)
                h[dest][i + 1][c] = pack2(fmaxf(0.f, v0), fmaxf(0.f, v1));
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < (HANDS == 1 ? 5 : M); ++j) {
        const int i = r + j * 8, b = base + (HANDS == 1 ? 0 : i / 36), t = HANDS == 1 ? i : i % 36;
        if (t < 34 && (HANDS == 1 || (i < 36 * HANDS && b < n))) {
            unsigned v = h[layers & 1][i + 1][c];
            int offset = (b * 34 + t) * 64 + 2 * c;
            output[offset] = half_value(v);
            output[offset + 1] = half_value(v >> 16);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void persistent1(const float *__restrict__ obs,
                                                                 const uint2 *__restrict__ weights,
                                                                 const float *__restrict__ bias,
                                                                 float *__restrict__ output, int layers,
                                                                 int n) {
    run<1>(obs, weights, bias, output, layers, n);
}

extern "C" __global__ __launch_bounds__(256, 1) void persistent2(const float *__restrict__ obs,
                                                                 const uint2 *__restrict__ weights,
                                                                 const float *__restrict__ bias,
                                                                 float *__restrict__ output, int layers,
                                                                 int n) {
    run<2>(obs, weights, bias, output, layers, n);
}

extern "C" __global__ __launch_bounds__(256, 1) void persistent3(const float *__restrict__ obs,
                                                                 const uint2 *__restrict__ weights,
                                                                 const float *__restrict__ bias,
                                                                 float *__restrict__ output, int layers,
                                                                 int n) {
    run<3>(obs, weights, bias, output, layers, n);
}
