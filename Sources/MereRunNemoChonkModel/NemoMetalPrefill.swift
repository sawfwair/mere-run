#if os(macOS) && arch(arm64)
import Metal

/// Metal 4 matrix kernels for wide prompt batches on Apple10 GPUs.
enum NemoMetalPrefill {
    static let rows = 4096
    static let keysPerTile = 8
    static let scoreThreads = 4*32

    static func library(device: MTLDevice) throws -> MTLLibrary? {
        guard #available(macOS 26.2, *), device.supportsFamily(.apple10) else { return nil }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        return try device.makeLibrary(source: source, options: options)
    }

    static let source = [
        headers, NemoMetalSource.common, NemoMetalSource.grouping("groupPrompt", rows: rows, span: 32), matrices, index, attention
    ].joined(separator: "\n")
    static let headers = """
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    """
    static let matrices = """
    using namespace mpp::tensor_ops;

    // Projection inputs already hold BF16 values in FP32 slots.
    kernel void packRows(device const float4 *x, device bfloat4 *packed, uint gid [[thread_position_in_grid]]) {
        packed[gid]=bfloat4(x[gid]);
    }

    kernel void densePrompt(device bfloat *x, device bfloat *w, device float *y,
                            constant uint4 &d [[buffer(29)]], uint2 tile [[threadgroup_position_in_grid]]) {
        constexpr int M=64, N=128, K=64;
        uint col=tile.x*N, row=tile.y*M;
        int k=int(d.z);
        auto a=tensor(x+row*k,dextents<int,2>{k,M},array<int,2>{1,k});
        auto b=tensor(w+col*k,dextents<int,2>{k,N},array<int,2>{1,k});
        constexpr auto desc=matmul2d_descriptor(M,N,K,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc,execution_simdgroups<4>> op;
        auto av=a.slice<K,M>(0,0);
        auto bv=b.slice<K,N>(0,0);
        auto acc=op.get_destination_cooperative_tensor<decltype(av),decltype(bv),float>();
        for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0;
        for(int i=0;i<k;i+=K) {
            auto u=a.slice<K,M>(i,0);
            auto v=b.slice<K,N>(i,0);
            op.run(u,v,acc);
        }
        for(ushort i=0;i<acc.get_capacity();i++) {
            auto pos=acc.get_multidimensional_index(i);
            float value=d.y?activation(acc[i]):bf(acc[i]);
            y[(row+pos[1])*d.w+col+pos[0]]=value;
        }
    }

    // Reuse the 768-column down-projection grid. Gather the already
    // BF16-rounded latent rows once, in the order both projections consume.
    kernel void gatherPrompt(F x, device const ExpertJob *jobs, device bfloat *sorted,
                             uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
        device const ExpertJob &job=jobs[tile.y];
        uint col=tile.x*64+(tid%16)*4;
        for(uint r=tid/16;r<job.count;r+=8) {
            uint row=job.slots[r]/10;
            bfloat4 v=bfloat4(*((device float4*)(x+row*768+col)));
            *((device bfloat4*)(sorted+(tile.y*32+r)*768+col))=v;
        }
    }

    // Expand only one K tile of original E2M1 weights into threadgroup
    // storage. Both projections accumulate in FP32. Keep the BF16 squared
    // activation in job order until the down projection scatters its output.
    kernel void expertPrompt(device bfloat *x, device const uint *packed,
                             device const uchar *scale, device const ExpertJob *jobs, device float *y,
                             constant uint4 &d [[buffer(29)]], uint2 tile [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
        constexpr int M=32, N=64, K=64, stride=K+8;
        threadgroup bfloat right[N*stride];
        uint col=tile.x*N;
        device const ExpertJob &job=jobs[tile.y];
        auto a=tensor(x+tile.y*M*d.z,dextents<int,2>{int(d.z),M},array<int,2>{1,int(d.z)});
        tensor<threadgroup bfloat,dextents<int,2>,tensor_inline> b(right,dextents<int,2>{K,N},array<int,2>{1,stride});
        constexpr auto desc=matmul2d_descriptor(M,N,K,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc,execution_simdgroups<4>> op;
        auto av=a.slice<K,M>(0,0);
        auto bv=b.slice<K,N>(0,0);
        auto acc=op.get_destination_cooperative_tensor<decltype(av),decltype(bv),float>();
        for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0;
        for(uint i=0;i<d.z;i+=K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint u=tid*8;u<N*K;u+=128*8) {
                uint r=u/K, c=u%K;
                uint ix=((job.expert*d.w+col+r)*d.z+i+c);
                uint bits=packed[ix/8];
                float s=as_type<float>(uint(scale[ix/32])<<23);
                for(uint j=0;j<8;j++) {
                    right[r*stride+c+j]=bfloat(e2(bits)*s);
                    bits>>=4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto u=a.slice<K,M>(i,0);
            op.run(u,bv,acc);
        }
        for(ushort i=0;i<acc.get_capacity();i++) {
            auto pos=acc.get_multidimensional_index(i);
            if(uint(pos[1])>=job.count) continue;
            if(d.z==768) {
                uint ix=(tile.y*M+pos[1])*d.w+col+pos[0];
                ((device bfloat*)y)[ix]=bfloat(activation(acc[i]));
            } else y[job.slots[pos[1]]*d.w+col+pos[0]]=bf(acc[i]);
        }
    }
    """

    // Four BF16 heads per query. Round each FP32 dot product to BF16
    // before ReLU and retain the signed FP32 weighted sum for ranking.
    static let index = """
    kernel void indexPrompt(device bfloat *q, device bfloat *keys, F weights, device uint *rank,
                            constant uint4 &d [[buffer(29)]], uint2 tile [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
        constexpr int M=64, N=64, K=64;
        uint col=tile.x*N, head=tile.y*M;
        // KV allocations are aligned to 8192 positions. Mask the last
        // partial tile and each query's future positions on output.
        auto a=tensor(q+head*128,dextents<int,2>{128,M},array<int,2>{1,128});
        auto b=tensor(keys+col*128,dextents<int,2>{128,N},array<int,2>{1,128});
        constexpr auto desc=matmul2d_descriptor(M,N,K,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc,execution_simdgroups<4>> op;
        auto av=a.slice<K,M>(0,0);
        auto bv=b.slice<K,N>(0,0);
        auto acc=op.get_destination_cooperative_tensor<decltype(av),decltype(bv),float>();
        for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0;
        op.run(av,bv,acc);
        auto u=a.slice<K,M>(K,0);
        auto v=b.slice<K,N>(K,0);
        op.run(u,v,acc);
        threadgroup bfloat hits[M*N];
        for(ushort i=0;i<acc.get_capacity();i++) {
            auto pos=acc.get_multidimensional_index(i);
            hits[pos[1]*N+pos[0]]=bfloat(acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<M*N/4;i+=128) {
            uint r=head/4+i/N, p=col+i%N;
            if(p>d.y+r) continue;
            float score=0.f;
            for(uint h=0;h<4;h++) score+=weights[4*r+h]*max(float(hits[(4*(i/N)+h)*N+i%N]),0.f);
            storeRank(rank,d,r,p,score);
        }
    }
    """

    // Each SIMD group reuses four queries across eight keys. Every lane
    // accumulates the same eight features in the same order as decode.
    static let attention = """
    kernel void scorePrompt(F q,B keys,F scores,device const uint *selected,ARGS) {
        constexpr uint K=\(keysPerTile);
        uint group=gid/32, blocks=(d.z+K-1)/K;
        uint h=(group/blocks)*4, p=(group%blocks)*K;
        uint row=h/16, last=d.y+row;
        if(p>last) return;
        uint ids[K];
        for(uint i=0;i<K;i++) ids[i]=last<2048 ? min(p+i,last) : selected[row*2048+p+i];
        float sum[4][K]={};
        for(uint j=lane;j<256;j+=32) {
            float k[K];
            for(uint i=0;i<K;i++) k[i]=float(keys[ids[i]*256+j]);
            for(uint t=0;t<4;t++) {
                float a=q[(h+t)*256+j];
                for(uint i=0;i<K;i++) sum[t][i]+=a*k[i];
            }
        }
        for(uint t=0;t<4;t++) for(uint i=0;i<K;i++) {
            float v=simd_sum(sum[t][i]);
            if(!lane) scores[(h+t)*2048+p+i]=p+i<=last?v/16.f:-INFINITY;
        }
    }
    kernel void attendPrompt(F scores,B values,F out,device const uint *selected,ARGS) {
        uint h=(gid/256)*4, row=h/16, span=d.y+row+1;
        uint end=min(2048u,span);
        threadgroup bfloat4 buf[2048];
        threadgroup float4 high[8], sums[8];
        float4 m(-INFINITY), a[8];
        for(uint i=tid;i<end;i+=256) {
            for(uint t=0;t<4;t++) a[i/256][t]=scores[(h+t)*2048+i];
            m=max(m,a[i/256]);
        }
        m=simd_max(m);
        if(!lane) high[tid/32]=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m=simd_max(lane<8?high[lane]:float4(-INFINITY));
        float4 den(0.f);
        for(uint i=tid;i<end;i+=256) {
            a[i/256]=exp(a[i/256]-m);
            den+=a[i/256];
        }
        den=simd_sum(den);
        if(!lane) sums[tid/32]=den;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 inv=1.f/simd_sum(lane<8?sums[lane]:float4(0.f));
        for(uint i=tid;i<end;i+=256) buf[i]=bfloat4(a[i/256]*inv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Share each address and probability across adjacent value columns.
        // Keep all 256 threads for the original softmax reduction above.
        if(tid>=128) return;
        float4 y[2]={};
        #pragma clang loop unroll_count(16)
        for(uint i=0;i<end;i++) {
            uint key=span<=2048?i:selected[row*2048+i];
            float4 weights=float4(buf[i]);
            for(uint j=0;j<2;j++) y[j]+=weights*float(values[key*256+tid*2+j]);
        }
        for(uint t=0;t<4;t++) for(uint j=0;j<2;j++) out[(h+t)*256+tid*2+j]=bf(y[j][t]);
    }
    """
}
#endif
