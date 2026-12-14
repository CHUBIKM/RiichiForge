// Eight tokens, four heads, sixteen FP32 channels per head. One head per warp.
// Four lanes share a row. Keep softmax and its backward reduction in registers.
__device__ inline float4 row(float4 x, int i, int c) {
    int src = i*4+c;
    return make_float4(__shfl_sync(0xffffffff,x.x,src),__shfl_sync(0xffffffff,x.y,src),
                       __shfl_sync(0xffffffff,x.z,src),__shfl_sync(0xffffffff,x.w,src));
}
__device__ inline float dot(float4 a, float4 b) {
    float z=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
    z+=__shfl_xor_sync(0xffffffff,z,1);
    return z+__shfl_xor_sync(0xffffffff,z,2);
}
__device__ inline void add(float4& acc,float4 x,float w) {
    acc.x+=x.x*w; acc.y+=x.y*w; acc.z+=x.z*w; acc.w+=x.w*w;
}

extern "C" __global__ void attend8_bwd(const float4 *in, const float4 *out,
        const float4 *dy,float4 *din,int n) {
    int h=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (h>=n*4) return;
    __shared__ float values[8][64];
    float *s=values[threadIdx.x/32];
    int r=(threadIdx.x%32)/4,c=threadIdx.x%4;
    int tok=h/4*8+r, ch=h%4*4+c;
    float4 q=in[48*tok+ch],k=in[48*tok+16+ch],v=in[48*tok+32+ch];
    float4 g=dy[tok*16+ch],dq={},dk={},dv={};
    float z[8],mx=-__int_as_float(0x7f800000);
#pragma unroll
    for (int i=0; i<8; ++i) {
        z[i]=dot(q,row(k,i,c))*.25f;
        mx=fmaxf(z[i],mx);
    }
    float total=0;
#pragma unroll
    for (int i=0; i<8; ++i) {
        z[i]=expf(z[i]-mx);
        total+=z[i];
    }
    __shared__ float probs[8][64];
    float *prob=probs[threadIdx.x/32];
    float delta=dot(g,out[tok*16+ch]);
#pragma unroll
    for (int i=0;i<8;++i) {
        float p=z[i]/total;
        if (!c) prob[r*8+i]=p;
        float ds=.25f*p*(dot(g,row(v,i,c))-delta);
        if (!c) s[r*8+i]=ds;
        add(dq,row(k,i,c),ds);
    }
    __syncwarp();
#pragma unroll
    for (int i=0;i<8;++i) {
        add(dk,row(q,i,c),s[i*8+r]);
        add(dv,row(g,i,c),prob[i*8+r]);
    }
    din[48*tok+ch]=dq;
    din[48*tok+16+ch]=dk;
    din[48*tok+32+ch]=dv;
}

// The three neighboring 64-channel tokens are contiguous except at a boundary.
// One vectorized input read supplies three rows of the packed convolution.
__device__ __forceinline__ void scatter_window8(int i,float4 v,float4 *z) {
    int r=i/16, t=r%8, col=i%16;
    int center=r*48+16+col;
    float4 zero={};
    z[center]=v;
    if (t>0) z[center-32]=v;
    else z[center-16]=zero;
    if (t<7) z[center+32]=v;
    else z[center+16]=zero;
}
extern "C" __global__ void window8(const float4 *x,float4 *z,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n*128) scatter_window8(i,x[i],z);
}

// Every lane owns a distinct four-channel group, including the two pad regions.
// Keep the center feature for the next skip and emit the next 3-token window
// without re-reading it. The last block needs only the center for the head.
extern "C" __global__ void residual_window8(float4 *skip,const float4 *delta,
                                          float4 *window,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n*128) return;
    float4 x=skip[i], r=delta[i];
    x.x=fmaxf(0.f, x.x+.5f*r.x);
    x.y=fmaxf(0.f, x.y+.5f*r.y);
    x.z=fmaxf(0.f, x.z+.5f*r.z);
    x.w=fmaxf(0.f, x.w+.5f*r.w);
    skip[i]=x;
    if (window) scatter_window8(i,x,window);
}
extern "C" __global__ void fold8(const float4 *z,float4 *x,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n*128) return;
    int r=i/16, t=r%8;
    int center=r*48+16+i%16;
    float4 v=z[center];
    if (t>0) add(v,z[center-32],1.f);
    if (t<7) add(v,z[center+32],1.f);
    x[i]=v;
}

// Split the tall LayerNorm parameter reductions across CTAs. The forward
// mean and reciprocal standard deviation are PyTorch's original FP32 values.
extern "C" __global__ void norm64_params(const float *x, const float *dy,
        const float *mean, const float *rstd, float *partial, int n) {
    int c=threadIdx.x%64, group=threadIdx.x/64;
    float gamma=0, beta=0;
#pragma unroll 4
    for (int t=0; t<128; t+=4) {
        int i=blockIdx.x*128+group+t;
        if (i<n) {
            float g=dy[i*64+c];
            gamma+=g*((x[i*64+c]-mean[i])*rstd[i]);
            beta+=g;
        }
    }
    __shared__ float s[4][128];
    s[group][c]=gamma;
    s[group][64+c]=beta;
    __syncthreads();
    int t=threadIdx.x;
    if(t<128) partial[blockIdx.x*128+t]=(s[0][t]+s[1][t])+(s[2][t]+s[3][t]);
}

// QK and PV use a three-product FP32 expansion, following the SDPA
// arithmetic on sm_120. One warp processes the entire eight-token head.
__device__ inline unsigned hi(float x) {return __float_as_uint(x)&0xffffe000u;}
__device__ inline unsigned lo(float x) {return (__float_as_uint(x-__uint_as_float(hi(x)))+0x1000u)&0xffffe000u;}
__device__ inline void mma8(float &x,float &y,unsigned a,unsigned b,unsigned c,unsigned d) {
    float unused1=0.f,unused2=0.f;
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
        : "+f"(x),"+f"(y),"+f"(unused1),"+f"(unused2)
        : "r"(a),"r"(b),"r"(c),"r"(d));
}
__device__ inline void mm3(float& x,float& y,float a,float b,float c,float d) {
    mma8(x,y,lo(a),lo(b),hi(c),hi(d));
    mma8(x,y,hi(a),hi(b),lo(c),lo(d));
    mma8(x,y,hi(a),hi(b),hi(c),hi(d));
}
extern "C" __global__ void attend8_fwd(const float *in,float *out,int n) {
    int h=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (h>=n*4) return;
    int r=(threadIdx.x%32)/4,c=threadIdx.x%4;
    int tok=h/4*8+r, ch=h%4*16;
    auto a=in+tok*192+ch+c;
    float x=0,y=0, x1=0,y1=0;
    mm3(x,y,a[0],a[4],a[64],a[68]);
    mm3(x1,y1,a[8],a[12],a[72],a[76]);
    x+=x1; y+=y1;
    const float log2e=1.4426950408889634f;
    x=__fmul_rn(x,.25f*log2e); y=__fmul_rn(y,.25f*log2e);
    float mx=fmaxf(x,y);
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
    mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
    x=exp2f(x-mx); y=exp2f(y-mx);
    float sum=x+y;
    sum+=__shfl_xor_sync(0xffffffff,sum,1);
    sum+=__shfl_xor_sync(0xffffffff,sum,2);
    float px=__shfl_sync(0xffffffff,x,c/2,4),py=__shfl_sync(0xffffffff,y,c/2,4);
    float p=(c&1)?py:px;
    float qx=__shfl_sync(0xffffffff,x,c/2+2,4),qy=__shfl_sync(0xffffffff,y,c/2+2,4);
    float q=(c&1)?qy:qx;
    float scale=1.f/sum;
    const float *v=in+(h/4*8+c)*192+128+ch+r;
#pragma unroll
    for(int t=0;t<16;t+=8) {
        float u=0,w=0;
        mm3(u,w,p,q,v[t],v[192*4+t]);
        out[tok*64+ch+t+2*c]=u*scale;
        out[tok*64+ch+t+2*c+1]=w*scale;
    }
}

// Each block reduces 128 rows of 64 consecutive channels. Optionally
// gate the FFN gradient at the same time, before the two backward GEMMs.
extern "C" __global__ void bias_tile(const float2 *grad,const float2 *act,
                                    float2 *gated,float2 *partial,int width,int n) {
    int c=threadIdx.x%32, warp=threadIdx.x/32, tiles=width/64;
    int col=(blockIdx.x%tiles)*32+c;
    int base=(blockIdx.x/tiles)*128+warp;
    float2 sum={};
#pragma unroll 4
    for(int t=0;t<128;t+=8) {
        if(base+t<n) {
            int j=(base+t)*(width/2)+col;
            float2 g=grad[j];
            if(act) {
                float2 a=act[j];
                if(a.x<=0.f) g.x=0;
                if(a.y<=0.f) g.y=0;
                gated[j]=g;
            }
            sum.x+=g.x;
            sum.y+=g.y;
        }
    }
    __shared__ float2 buf[8][32];
    buf[warp][c]=sum;
    __syncthreads();
    if(warp==0) {
#pragma unroll
        for(int i=1;i<8;++i) { sum.x+=buf[i][c].x; sum.y+=buf[i][c].y; }
        partial[blockIdx.x*32+c]=sum;
    }
}

// Sixteen lanes reduce one 64-channel row, four consecutive samples per
// lane. The power-of-two tree follows the standard FP32 Welford order.
extern "C" __global__ void residual_norm(const float4 *x,const float4 *skip,
        const float4 *w,const float4 *b,float4 *s,float4 *y,float *mean,float *rstd,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n*16) return;
    int lane=threadIdx.x%16;
    float4 a=x[i];
    if(skip) {
        float4 v=skip[i];
        a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w;
    }
    s[i]=a;
    float vals[4]={a.x,a.y,a.z,a.w};
    float m=a.x, var=0;
#pragma unroll
    for(int k=1;k<4;++k) {
        float d=vals[k]-m;
        m=fmaf(d,1.f/(k+1),m);
        var=fmaf(d,vals[k]-m,var);
    }
#pragma unroll
    for(int k=8;k;k>>=1) {
        float mu=__shfl_down_sync(0xffffffff,m,k,16);
        float v=__shfl_down_sync(0xffffffff,var,k,16);
        float d=m-mu;
        var=(var+v)+(d*d)*(16.f/k);
        m=m*.5f+mu*.5f;
    }
    m=__shfl_sync(0xffffffff,m,0,16);
    var=__shfl_sync(0xffffffff,var,0,16);
    float r=rsqrtf(var*(1.f/64.f)+1.e-5f);
    if(!lane) {mean[i/16]=m; rstd[i/16]=r;}
    float4 g=w[lane], z=b[lane];
    y[i]=make_float4(g.x*(r*(a.x-m))+z.x,g.y*(r*(a.y-m))+z.y,
                     g.z*(r*(a.z-m))+z.z,g.w*(r*(a.w-m))+z.w);
}
