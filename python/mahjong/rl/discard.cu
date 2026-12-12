// NVRTC, standard four-player 34-tile inventory. One CTA per table,
// one warp per possible discard. Nondiscard rows are passed through.
using U64 = unsigned long long;
constexpr unsigned FULL = 0xffffffffu;
constexpr int HONORS = 1953125;
constexpr int JOIN = HONORS + 78125;
constexpr int BETTER = JOIN + 50;
__device__ __constant__ int POW5[9] = {1,5,25,125,625,3125,15625,78125,390625};

__device__ __forceinline__ U64 combine(U64 a, U64 b, const U64* lut) {
    if (a > b) { U64 tmp = a; a = b; b = tmp; }
    U64 result = 0;
    while (a) {
        const int i = __ffsll(a) - 1;
        result |= (b & lut[JOIN + i]) << i;
        a &= a - 1;
    }
    return result;
}

__device__ __forceinline__ bool terminal(int t) {
    return t >= 27 || t % 9 == 0 || t % 9 == 8;
}

// For learner replay save only the two one-hot plane indices for each tile.
// Instantiating both paths keeps the inference kernel free of cache branches.
template<bool Cache>
__device__ __forceinline__ void discard_impl(float* observations, const U64* lut, int* detail,
                                            const unsigned* frames, unsigned char* cache) {
    const int row = blockIdx.x;
    float* obs = Cache ? nullptr : observations + (long long)row*64*34;
    const unsigned* f = Cache ? frames + (long long)row*96 : nullptr;
    const int id = threadIdx.x;
    const int lane = id % 32;
    __shared__ int hand[34], live[34], active[14], code[4];
    __shared__ int count, pairs, unique, orphans, orphan_pairs, fixed;
    if (id < 34) {
        const unsigned meta = Cache && !(f[87]&32) ? f[id] : 0;
        const int h = Cache ? int(meta&7) : (int)obs[48*34+id];
        const int seen = Cache ? int((meta>>3)&7) : (int)obs[49*34+id];
        // Bounds are checked before indexing the base-five lookup table.
        hand[id] = (h >= 0 && h <= seen && seen <= 4) ? h : -1;
        live[id] = 4-seen;
        if (Cache) cache[(long long)row*34+id] = 0;
        else {
            obs[48*34+id] = 0;
            obs[49*34+id] = 0;
        }
        if (detail) reinterpret_cast<int4*>(detail)[row*34+id] = make_int4(99,0,0,0);
    }
    __syncthreads();
    if (id == 0) {
        int n=0, total=0, pu=0, pa=0, ot=0, op=0;
        bool valid=true;
        for (int t=0; t<34; ++t) {
            const int x = hand[t];
            valid &= x >= 0;
            if (x > 0 && n < 14) active[n++] = t;
            total += x;
            pu += x > 0;
            pa += x >= 2;
            ot += terminal(t) && x > 0;
            op += terminal(t) && x >= 2;
        }
        count = valid && total <= 14 && total >= 2 && total%3 == 2 ? n : 0;
        fixed = (14-total)/3;
        unique = pu; pairs = pa; orphans = ot; orphan_pairs = op;
    }
    if (id < 4) {
        int c=0;
        for (int j=0; j<(id == 3 ? 7 : 9); ++j) c += hand[id*9+j]*POW5[j];
        code[id] = c + (id == 3 ? HONORS : 0);
    }
    __syncthreads();
    for (int k=id/32; k<count; k+=blockDim.x/32) {
        const int d = active[k];
        const int ds = d/9, decrement = POW5[d%9];
        const int c0 = code[0] - (ds==0)*decrement;
        const int c1 = code[1] - (ds==1)*decrement;
        const int c2 = code[2] - (ds==2)*decrement;
        const int c3 = code[3] - (ds==3)*decrement;
        const U64 s0=lut[c0], s1=lut[c1], s2=lut[c2], s3=lut[c3];
        const U64 left = combine(s0,s1,lut);
        const U64 right = combine(s2,s3,lut);
        const U64 fixed_mask = 1ull << (5*fixed);
        const U64 all = combine(combine(left,right,lut),fixed_mask,lut);
        int base=0;
        #pragma unroll
        for (int i=1; i<=8; ++i) base += (all & lut[BETTER+i]) == 0;
        const int n_unique = unique - (hand[d]==1);
        const int seven = 6-pairs+(hand[d]==2)+max(0,7-n_unique);
        const bool has_pair = orphan_pairs > (terminal(d) && hand[d]==2);
        const int kokushi = 13-orphans+(terminal(d) && hand[d]==1)-has_pair;
        if (!fixed) base=min(base,min(seven,kokushi));

        // Four independent masks test all possible draws without rebuilding
        // a full hand DP per draw. Broadcast through the warp shuffle network.
        U64 improve=0;
        if (lane<4) {
            U64 others = lane<2 ? left : right;
            const U64 sibling = lane==0 ? s1 : lane==1 ? s0 : lane==2 ? s3 : s2;
            others = combine(lane<2 ? right : left,sibling,lut);
            others = combine(others,fixed_mask,lut);
            while (others) {
                const int i = __ffsll(others)-1;
                improve |= (lut[BETTER+base] >> i) & lut[JOIN+i];
                others &= others-1;
            }
        }
        unsigned outs = 0, mask_lo=0, mask_hi=0;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            const int t=lane+32*j;
            const int suit=min(t/9,3);
            const U64 mask=__shfl_sync(FULL,improve,suit);
            bool ok=false;
            if (t<34 && live[t]>0) {
                const int x=hand[t]-(t==d);
                const int idx=code[suit]-(ds==suit)*decrement+POW5[t%9];
                ok = (lut[idx] & mask) != 0 || (!fixed && (
                    (seven==base && (x==1 || (x==0 && n_unique<7))) ||
                    (kokushi==base && terminal(t) && (x==0 || !has_pair))));
                if (ok) outs+=live[t];
            }
            const unsigned bits=__ballot_sync(FULL,ok);
            if (!j) mask_lo=bits; else mask_hi=bits;
        }
        const unsigned u=__reduce_add_sync(FULL,outs);
        if (lane==0) {
            const int bucket=(u>0)+(u>4)+(u>8)+(u>16)+(u>32)+(u>64)+(u>96);
            if (Cache) cache[(long long)row*34+d]=1+min(base,4)*8+bucket;
            else {
                if (base<=3) obs[(48+base)*34+d]=1;
                obs[(56+bucket)*34+d]=1;
            }
            if (detail) reinterpret_cast<int4*>(detail)[row*34+d]=make_int4(base,u,mask_lo,mask_hi);
        }
    }
}

extern "C" __global__ void discard(float* __restrict__ observations, const U64* __restrict__ lut,
                                    int* __restrict__ detail) {
    discard_impl<false>(observations,lut,detail,nullptr,nullptr);
}

extern "C" __global__ void cache_lookahead(const unsigned* __restrict__ frames,
                                            const U64* __restrict__ lut,
                                            unsigned char* __restrict__ cache) {
    discard_impl<true>(nullptr,lut,nullptr,frames,cache);
}

// One warp ranks all the legal actions of a *single* opponent. Lower packed
// keys reproduce ShantenUkeirePolicy, including the red and stable index ties.
// Forced wins and sole actions have already been handled in the environment.
extern "C" __global__ void fixed_opponent(const float* __restrict__ candidates,
                                          const int* __restrict__ detail,
                                          int* __restrict__ actions, int rows, int width) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row>=rows) return;
    const int lane=threadIdx.x%32;
    unsigned key=0xffffffffu;
    for (int i=lane; i<width; i+=32) {
        const float* f=candidates+((long long)row*width+i)*47;
        if (f[7]!=0) {
            key=min(key,(unsigned)i);
        } else if (f[0]!=0 || f[1]!=0) {
            int t=0;
            while (t<34 && f[12+t]==0) ++t;
            if (t==34) continue;
            const int* d=detail+(row*34+t)*4;
            if (d[0]==99) continue;
            // shanten ascending, copies descending, reach first, red last.
            unsigned rank=d[0]*137+136-d[1];
            rank=(rank*2+(f[1]==0))*2+(f[46]!=0);
            key=min(key,(rank*34+t)*64u+i);
        }
    }
    const unsigned best=__reduce_min_sync(FULL,key);
    if (!lane) actions[row]=best==0xffffffffu ? -1 : (int)(best%64);
}

// A warp scores one public decision's action features. No model parameters
// or gradients live here; the FP32 dot product with trainable coefficients
// stays in PyTorch. Width includes legal-mask padding, at most 48 candidates.
extern "C" __global__ void tile_features(const float* __restrict__ obs,
                                         const float* __restrict__ candidates,
                                         float* __restrict__ output, int rows, int width,
                                         const int* __restrict__ counts,
                                         const bool* __restrict__ mask) {
    const int b=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (b>=rows) return;
    const int lane=threadIdx.x%32;
    const float* x=obs+b*64*34;
    const int valid=counts ? min(width,max(0,counts[b])) : width;
    int best=0;
    int tile[2], progress[2], outs[2];
    #pragma unroll
    for (int j=0; j<2; ++j) {
        const int a=lane+32*j;
        int t=0, rank=0, u=0;
        if (a<valid && (!mask || mask[b*width+a])) {
            const float* f=candidates+(b*width+a)*47;
            while (t<33 && f[12+t]==0) ++t;
            if (f[0] || f[1]) {
                #pragma unroll
                for (int k=0;k<4;++k) rank+=(4-k)*(int)x[(48+k)*34+t];
                #pragma unroll
                for (int k=0;k<8;++k) u+=k*(int)x[(56+k)*34+t];
                best=max(best,rank*8+u);
            }
        }
        tile[j]=t; progress[j]=rank; outs[j]=u;
    }
    best=__reduce_max_sync(FULL,best);
    #pragma unroll
    for (int j=0;j<2;++j) {
        const int a=lane+32*j;
        if (a>=width) continue;
        const float* f=candidates+(b*width+a)*47;
        float* out=output+(b*width+a)*24;
        if (a>=valid || (mask && !mask[b*width+a])) {
            #pragma unroll
            for (int i=0;i<24;++i) out[i]=0.f;
            continue;
        }
        const int t=tile[j], rank=progress[j], u=outs[j];
        const bool cut=f[0]||f[1];
        const bool bonus=t>=31 || x[36*34+t] || x[37*34+t];
        const int threat=(int)x[53*34]+(int)x[54*34]+(int)x[55*34];
        int danger=0;
        for (int p=1;p<=3;++p) {
            if (!x[(52+p)*34]) continue;
            int seen=0;
            #pragma unroll
            for (int i=0;i<6;++i) seen|=(int)x[(12+p*6+i)*34+t];
            danger+=!seen;
        }
        out[0]=cut ? rank-best/8 : 0;
        out[1]=cut && rank==best/8;
        out[2]=cut && rank==best/8 ? u-best%8 : 0;
        out[3]=cut && rank==4;
        out[4]=cut && u==0;
        out[5]=cut ? 5*x[9*34+t] : 0;
        out[6]=cut ? f[46] : 0;
        out[7]=cut && t>=27;
        out[8]=cut && t<27 && terminal(t);
        out[9]=cut && bonus;
        out[10]=cut ? x[34+t] : 0;
        out[11]=cut ? x[68+t] : 0;
        out[12]=f[1];
        out[13]=f[1]*x[46*34];
        out[14]=cut ? danger : 0;
        out[15]=cut && best/8<3 ? danger : 0;
        out[16]=f[3]+f[4];
        out[17]=f[6];
        out[18]=f[9];
        out[19]=f[10];
        out[20]=f[11];
        out[21]=f[10]*bonus;
        out[22]=(f[9]+f[10]+f[11])*threat;
        out[23]=(f[9]+f[10]+f[11])*x[46*34];
    }
}

// One independent, complete seat trajectory per lane. Offsets index the
// seat-order permutation, not physical storage. Preserve scalar FP64 rounding
// through the recurrence; only round at the two FP32 output writes.
extern "C" __global__ void seat_gae(const float* reward, const float* value,
                                    const int* order, const int* offsets,
                                    float* output, int n, int segments,
                                    double gamma, double discount) {
    const int s=blockIdx.x*blockDim.x+threadIdx.x;
    if (s>=segments) return;
    double tail=0, next=0;
    for (int j=offsets[s+1]-1;j>=offsets[s];--j) {
        const int i=order[j];
        const double v=value[i];
        const double delta=__dsub_rn(__dadd_rn((double)reward[i],__dmul_rn(gamma,next)),v);
        tail=__dadd_rn(delta,__dmul_rn(discount,tail));
        output[i]=(float)tail;
        output[n+i]=(float)__dadd_rn(tail,v);
        next=v;
    }
}

// Reverse cuda_tables::Table::pack, 96 words per row. Public counts are
// temporarily placed in 48 and 49 for discard(), exactly as in dense staging.
extern "C" __global__ void unpack_frames(const unsigned* frames, float* obs, float* candidates,
                                        float* ctx, bool* mask, float* u, int* counts, int width,
                                        const unsigned char* cache) {
    const int row=blockIdx.x;
    const unsigned* f=frames+row*96;
    const int lane=threadIdx.x;
    int n=min(width,max(1,(int)f[61]));
    if(lane<16) ctx[row*16+lane]=__uint_as_float(f[45+lane]);
    if(lane==0) {u[row]=__uint_as_float(f[86]);counts[row]=n;}
    if(lane<width) mask[row*width+lane]=lane<n;
    for(int i=lane;i<width*47;i+=blockDim.x) {
        int a=i/47;
        int c=i%47;
        int code=(f[62+a/2]>>((a&1)*16))&65535;
        int t=(code>>4)&255;
        // Candidate channel 5 (kita in sanma) is free in red_4p.
        bool flag=(c==5 && (code&8192)) || c==(code&15) || (t<34 && c==12+t) || (c==46 && (code&4096));
        candidates[row*width*47+i]=float(a<n && flag);
    }
    const bool reaction=f[87]&32;
    for(int i=lane;i<64*34;i+=blockDim.x) {
        int c=i/34,t=i%34;
        unsigned meta=f[t];
        float x=0;
        if(c<4) x=float((meta&7)>c);
        else if(c<8) x=float((meta>>(6+3*(c-4)))&7)*.25f;
        else if(c<10) x=float((meta>>(18+3*(c-8)))&7)*.2f;
        else if(c<12) x=float((meta>>(24+3*(c-10)))&7)*.25f;
        else if(c<38) x=float(t==((f[34+(c-12)/4]>>(((c-12)&3)*8))&255));
        else if(c==38) x=float((f[87]>>4)&1);
        else if(c==39) x=float(reaction);
        else if(c<44) x=__uint_as_float(f[41+c-40]);
        else if(c<47) x=__uint_as_float(f[45+8+c-44]);
        else if(c==47) x=1.f;
        else if(c>=52 && c<56) x=float((f[87]>>(c-52))&1);
        else if(cache) {
            const int code=int(cache[row*34+t])-1;
            if(code>=0) x=float(c<52 ? c==48+code/8 : c==56+code%8);
        }
        else if(c<50 && !reaction) x=float((meta>>(3*(c-48)))&7);
        obs[row*64*34+i]=x;
    }
}
