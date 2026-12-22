#if os(macOS) && arch(arm64)
enum NemoMetalSource {
    static let library = [algebra, experts, attention, indexer, radix, draft].joined(separator: "\n")
    static let common = """
    #include <metal_stdlib>
    using namespace metal;
    // d = (rows, absolute first position, input width, output width).
    #define ARGS constant uint4 &d [[buffer(29)]], uint gid [[thread_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    #define F device float *
    #define B device const bfloat *
    constant uint hiddenRows = \(NemoMetalDecoder.hiddenRows);
    inline float bf(float x) { return float(bfloat(x)); }
    inline float sig(float x) { return 1.f / (1.f + exp(-x)); }
    inline float activation(float x) {
        float a = max(16.f * tanh(bf(x) / 16.f), 0.f);
        return bf(a*a);
    }
    // Short rows use full words. For striped selection lay out the high
    // halves first so the first two radix passes read half as many bytes.
    inline void storeRank(device uint *rank, uint4 d, uint r, uint p, float score) {
        uint bits=as_type<uint>(score==0.f?0.f:score);
        uint key=bits^((bits>>31)?0xffffffffu:0x80000000u);
        uint i=r*d.z+p;
        if(!d.w) {
            rank[i]=key;
        } else {
            ((device ushort*)rank)[i]=ushort(key>>16);
            ((device ushort*)rank)[d.x*d.z+i]=ushort(key);
        }
    }
    inline float e2(uint q) {
        // Twice the eight E2M1 magnitudes in low-to-high nibble order.
        float v=float((0xc8643210u>>(4*(q&7u)))&15u)*.5f;
        return (q&8u)?-v:v;
    }
    """
    static let algebra = common + "\n" + """
    inline float sum256(float x, uint t, threadgroup float *tmp) {
        float s = simd_sum(x);
        if ((t&31)==0) tmp[t/32] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return simd_sum((t&31)<8 ? tmp[t&31] : 0.f);
    }
    kernel void embed(device const uint *ids, B w, F streams, ARGS) {
        uint i = gid%3072, r = gid/3072;
        float x = float(w[ids[d.y+r]*3072+i]);
        for (uint s=0; s<3; s++) streams[(3*r+s)*3072+i] = x;
    }
    kernel void readWide(F streams, B logits, B norm, F out, ARGS) {
        uint r=gid/256;
        float3 w = 1.f / (1.f + exp(-float3(logits[0],logits[1],logits[2])));
        float x[12], total=0;
        for(uint j=0;j<12;j++) {
            uint i=r*9216+tid+j*256;
            x[j]=bf(dot(w,float3(streams[i],streams[i+3072],streams[i+6144])));
            total+=x[j]*x[j];
        }
        threadgroup float sums[8];
        float inv=rsqrt(sum256(total,tid,sums)/3072.f + 1e-5f);
        for(uint j=0;j<12;j++) {
            uint i=tid+j*256;
            // Keep the verifier's rows contiguous across a ring wrap.
            uint row=r+d.z;
            float value=bf(x[j]*inv*float(norm[i]));
            out[row*3072+i]=value;
            if(row>=hiddenRows) out[(row-hiddenRows)*3072+i]=value;
        }
    }
    kernel void writeWide(F streams, B retention, B weight, F a, F b, ARGS) {
        float update=a[gid]+(d.z ? b[gid] : 0.f);
        for(uint s=0;s<3;s++) {
            uint i=(gid/3072*3+s)*3072+gid%3072;
            streams[i]=streams[i]*(1.f-0.1f*sig(-float(retention[s])))+update*(2.f*sig(float(weight[s])));
        }
    }

    // One SIMD group owns a complete output. Reuse the weights across
    // verification rows with the same reduction order as single-token decode.
    template<uint R, uint Mode>
    inline void project(F x, B w, F y, uint4 d, uint gid, uint lane) {
        uint o=gid/32;
        float acc[R]={};
        for(uint i=lane*4; i<d.z; i+=128) {
            float4 a=float4(*((device const bfloat4*)(w+o*d.z+i)));
            for(uint r=0;r<R;r++) acc[r]+=dot(a,*((device float4*)(x+r*d.z+i)));
        }
        for(uint r=0;r<R;r++) {
            float v=simd_sum(acc[r]);
            if(!lane) y[r*d.w+o]=Mode==1?activation(v):(Mode==2?v:bf(v));
        }
    }
    #define LINEAR(N,R,M) kernel void N(F x,B w,F y,ARGS) { project<R,M>(x,w,y,d,gid,lane); }
    LINEAR(linear1,1,0)
    LINEAR(linear2,2,0)
    LINEAR(linear3,3,0)
    LINEAR(linear4,4,0)
    LINEAR(square1,1,1)
    LINEAR(square2,2,1)
    LINEAR(square3,3,1)
    LINEAR(square4,4,1)
    LINEAR(router1,1,2)
    LINEAR(router2,2,2)
    LINEAR(router3,3,2)
    LINEAR(router4,4,2)

    // Interleave row tiles within a stripe of 128 output features. Neighbouring
    // SIMD groups reuse the same weight stripe while it is still in cache.
    // Preserve the decode kernels' dot products and reduction order.
    template<uint Mode>
    inline void projectTile(F x, B w, F y, uint4 d, uint gid, uint lane) {
        uint tile=gid/32, rows=d.x/4, stripe=min(d.w/4,32u);
        uint col=(tile/(stripe*rows)*stripe+tile%stripe)*4;
        uint row=(tile/stripe)%rows*4;
        float sums[4][4]={};
        for(uint i=lane*4;i<d.z;i+=128) {
            float4 weights[4];
            for(uint j=0;j<4;j++) weights[j]=float4(*((device const bfloat4*)(w+(col+j)*d.z+i)));
            for(uint r=0;r<4;r++) {
                float4 v=*((device float4*)(x+(row+r)*d.z+i));
                for(uint j=0;j<4;j++) sums[r][j]+=dot(weights[j],v);
            }
        }
        for(uint r=0;r<4;r++) for(uint j=0;j<4;j++) {
            float v=simd_sum(sums[r][j]);
            if(!lane) y[(row+r)*d.w+col+j]=Mode==1?activation(v):(Mode==2?v:bf(v));
        }
    }
    #define TILE(N,M) kernel void N(F x,B w,F y,ARGS) { projectTile<M>(x,w,y,d,gid,lane); }
    TILE(linearTile,0)
    TILE(squareTile,1)
    TILE(routerTile,2)

    // Each lane considers 16 experts. The correction bias affects selection
    // only. Break exact score ties with the lower global expert index.
    kernel void route(F logits, device const float *bias, device uint *ids, F scales, ARGS) {
        uint r=gid/32;
        float scores[16], ranks[16], total=0;
        for(uint i=0;i<16;i++) {
            uint k=i*32+lane;
            scores[i]=sig(logits[r*512+k]);
            ranks[i]=scores[i]+bias[k];
        }
        for(uint j=0;j<10;j++) {
            uint best=0;
            for(uint i=1;i<16;i++) if(ranks[i]>ranks[best]) best=i;
            float top=simd_max(ranks[best]);
            uint id=simd_min(top==ranks[best]?best*32+lane:512u);
            float selected=simd_shuffle(scores[best],ushort(id%32));
            total+=selected;
            if(lane==id%32) ranks[best]=-INFINITY;
            if(!lane) { ids[r*10+j]=id; scales[r*10+j]=selected; }
        }
        if(!lane) for(uint j=0;j<10;j++) scales[r*10+j]*=3.16f/total;
    }

    // One packed UInt32 holds eight low-nibble-first E2M1 values.
    kernel void expert(F x, device const uint *packed, device const uchar *scale,
                       device const uint *ids, F out, ARGS) {
        uint o=gid/32, slot=o/d.w;
        uint row=ids[slot]*d.w+o%d.w;
        uint start=(d.z==768 ? slot/10 : slot)*d.z;
        float acc=0;
        for(uint i=lane*8;i<d.z;i+=256) {
            uint bits=packed[(row*d.z+i)/8];
            float s=as_type<float>(uint(scale[(row*d.z+i)/32])<<23);
            float sum=0;
            // Contiguous vector loads avoid eight strided activation reads.
            float4 lo=*((device float4*)(x+start+i));
            float4 hi=*((device float4*)(x+start+i+4));
            for(uint j=0;j<4;j++) { sum+=e2(bits)*lo[j]; bits>>=4; }
            for(uint j=0;j<4;j++) { sum+=e2(bits)*hi[j]; bits>>=4; }
            acc+=s*sum;
        }
        acc=simd_sum(acc);
        if(!lane) out[o]=d.z==768?activation(acc):bf(acc);
    }
    kernel void combine(F x, F scales, B norm, F out, ARGS) {
        uint r=gid/256;
        float v[3], sum=0;
        for(uint j=0;j<3;j++) {
            uint i=tid+j*256;
            float a=0;
            for(uint k=r*10;k<r*10+10;k++) a+=x[k*768+i]*scales[k];
            v[j]=bf(a);
            sum+=v[j]*v[j];
        }
        threadgroup float sums[8];
        float inv=rsqrt(sum256(sum,tid,sums)/768.f+1e-5f);
        for(uint j=0;j<3;j++) {
            uint i=tid+j*256;
            out[r*768+i]=bf(v[j]*inv*float(norm[i]));
        }
    }
    """
}
#endif
