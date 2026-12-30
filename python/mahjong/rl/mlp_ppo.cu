// Single-warp masked PPO loss and derivative. Each valid row is one decision.
// 124 features, seat, action, old log-probability, old value. Network = 87 logits + V.
__device__ inline float sum32(float v) {
#pragma unroll
    for (int k = 16; k; k >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, k);
    return v;
}
template<bool Anchor>
__device__ __forceinline__ void gradient_impl(const float *rows, const float *pred,
                                     const long long *ids, const float *adv,
                                     const float *target, float *loss, float *grad, int n,
                                     const float *reference, float beta) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    int lane = threadIdx.x & 31;
    auto x = rows + 128*i;
    auto y = pred + 88*i;
    int a = int(x[125]);
    float mx = -__int_as_float(0x7f800000);
    float z[3], p[3];
    bool legal[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int j = lane + k * 32;
        legal[k] = j < 87 && x[37+j] != 0;
        z[k] = legal[k] ? y[j] : -__int_as_float(0x7f800000);
        mx = fmaxf(mx,z[k]);
    }
#pragma unroll
    for (int k = 16; k; k >>= 1)
        mx = fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k));
    float total = 0;
#pragma unroll
    for (int k=0; k<3; ++k) {
        z[k] -= mx;
        p[k] = expf(z[k]);
        total += p[k];
    }
    float logsum = logf(sum32(total));
    float plogp = 0;
#pragma unroll
    for (int k=0; k<3; ++k) {
        z[k] = legal[k] ? z[k]-logsum : 0.f;
        p[k] = legal[k] ? expf(z[k]) : 0.f;
        plogp += p[k]*z[k];
    }
    plogp = sum32(plogp);
    float gap[3], kl = 0.f;
    if constexpr (Anchor) {
#pragma unroll
        for (int k=0; k<3; ++k) {
            int j=lane+32*k;
            gap[k] = legal[k] ? z[k] - reference[87*i+j] : 0.f;
            kl += p[k]*gap[k];
        }
        kl = sum32(kl);
    }
    float r = expf((y[a]-mx-logsum)-x[126]);
    float clipped = fminf(1.2f,fmaxf(0.8f,r));
    float A = adv[ids[i]];
    float policy = (A > 0 && r > 1.2f) || (A < 0 && r < 0.8f) ? 0.f : r*A;
#pragma unroll
    for (int k=0; k<3; ++k) {
        int j = lane + 32*k;
        if (j<87) {
            float g = policy*(p[k]-float(j==a)) + .01f*p[k]*(z[k]-plogp);
            if constexpr (Anchor) g += beta*p[k]*(gap[k]-kl);
            grad[88*i+j] = g/n;
        }
    }
    if (!lane) {
        float v = y[87], delta = v-x[127], t = target[ids[i]];
        float e = v-t, c = (x[127]+fmaxf(-.2f,fminf(.2f,delta)))-t;
        float dv = fabsf(delta)<=.2f ? c : 0.f;
        float e2 = e*e, c2 = c*c;
        // Match maximum's split gradient at equality and clamp's inclusive edge.
        grad[88*i+87] = .5f*(e2>c2 ? e : c2>e2 ? dv : .5f*(e+dv))/n;
        loss[i] = -fminf(r*A,clipped*A) + .25f*fmaxf(e2,c2) + .01f*plogp;
        if constexpr (Anchor) loss[i] += beta*kl;
    }
}

extern "C" __global__ void ppo_grad(const float *x, const float *y, const long long *ids,
                  const float *adv, const float *target, float *loss, float *grad, int n) {
    gradient_impl<false>(x,y,ids,adv,target,loss,grad,n,nullptr,0.f);
}
extern "C" __global__ void ppo_grad_anchor(const float *x, const float *y, const long long *ids,
                  const float *adv, const float *target, float *loss, float *grad, int n,
                  const float *reference, double beta) {
    gradient_impl<true>(x,y,ids,adv,target,loss,grad,n,reference,float(beta));
}

// Split the narrow last-layer bias reduction over groups of 256 samples.
extern "C" __global__ void bias88(const float *g, float *partial, int n) {
    __shared__ float sm[32][8];
    const int x = threadIdx.x%8, y = threadIdx.x/8;
    const int col = (blockIdx.x%11)*8+x, start = blockIdx.x/11*256;
    float accum = 0;
#pragma unroll
    for (int row = y; row<256; row+=32) {
        if(start+row<n) accum += g[(start+row)*88+col];
    }
    sm[y][x] = accum;
    __syncthreads();
    const int warp = threadIdx.x/32, lane=threadIdx.x%32;
    float v=sum32(sm[lane][warp]);
    if (!lane) partial[blockIdx.x*8+warp]=v;
}

__device__ inline float blocksum(float v) {
    __shared__ float sums[8];
    v=sum32(v);
    if (threadIdx.x%32==0) sums[threadIdx.x/32]=v;
    __syncthreads();
    return sum32(threadIdx.x<8?sums[threadIdx.x]:0.f);
}

extern "C" __global__ void squared_norm(const float *g, float *parts, int n) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=0;
    for(; i<n; i+=256*256) v+=g[i]*g[i];
    v=blocksum(v);
    if(!threadIdx.x) parts[blockIdx.x]=v;
}

// One step counter, global clipping coefficient and Adam bias corrections
// shared by every layer. Failed updates are sticky until explicitly reset.
extern "C" __global__ void coefficients(const float *parts, const float *loss, float *c, double lr) {
    float norm=sqrtf(blocksum(parts[threadIdx.x]));
    if (threadIdx.x) return;
    if (!isfinite(norm) || !isfinite(*loss) || c[4]) {
        c[4]=1;
        return;
    }
    double t=++c[0];
    c[1]=fminf(1.f,.5f/(norm+1.e-6f));
    c[2]=float(lr/float(1.-pow(.9,t)));
    c[3]=float(sqrt(1.-pow(.999,t)));
}

extern "C" __global__ void clipped_adam(float *weights, const float *grad,
                                        float *mean, float *square,
                                        const float *c, int length) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= length || c[4]) return;
    float g = grad[i]*c[1];
    float m = .9*mean[i]+(1.-.9)*g;
    float v = .999*square[i]+(1.-.999)*g*g;
    mean[i] = m;
    square[i] = v;
    weights[i] -= c[2]*m/(float(sqrtf(v)/c[3]+1.e-8));
}

// Time-major compact indices preserve the order of decisions in each seat.
// One thread owns the four chains of one table. Skip terminal padding without
// sorting every transition or allocating a temporary 90-word frame per row.
extern "C" __global__ void table_gae(const int *prefix, const float *b,
        const float *rewards, float *adv, float *targets, int ticks, int tables) {
    int lane = blockIdx.x*blockDim.x + threadIdx.x;
    if (lane >= tables) return;
    double tail[4] = {}, next[4] = {};
    unsigned seen = 0;
    for (int t = ticks-1; t >= 0; --t) {
        int p = t*tables + lane;
        int end = prefix[p];
        if (end == (p ? prefix[p-1] : 0)) continue;
        int j = end-1;
        const float *row = b + (long long)j*128;
        int seat = int(row[124]);
        double value = row[127];
        double reward = (seen & (1u << seat)) ? 0.0 : double(rewards[lane*4+seat]);
        double delta = __dsub_rn(__dadd_rn(reward, next[seat]), value);
        double a = __dadd_rn(delta, __dmul_rn(0.95, tail[seat]));
        adv[j] = float(a);
        targets[j] = float(__dadd_rn(a, value));
        next[seat] = value;
        tail[seat] = a;
        seen |= 1u << seat;
    }
}
