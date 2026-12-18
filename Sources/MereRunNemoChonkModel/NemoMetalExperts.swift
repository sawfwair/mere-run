#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    static let experts = """
    // A threadgroup buckets all routes by expert. Each job holds up to four
    // original slot numbers so both projections can scatter to the original
    // row order before the weighted reduction.
    struct ExpertJob {
        uint expert, count, slots[4];
    };
    kernel void groupRoutes(device const uint *ids, device ExpertJob *jobs,
                            device uint *dispatch, ARGS) {
        threadgroup atomic_uint counts[512], total;
        threadgroup uint starts[512];
        uint ranks[\((NemoMetalDecoder.prefillRows * 10 + 255) / 256)];
        if(!tid) atomic_store_explicit(&total,0u,memory_order_relaxed);
        for(uint i=tid;i<512;i+=256) atomic_store_explicit(&counts[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<d.x*10;i+=256)
            ranks[i/256]=atomic_fetch_add_explicit(&counts[ids[i]],1u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<512;i+=256) {
            uint n=atomic_load_explicit(&counts[i],memory_order_relaxed);
            if(n) starts[i]=atomic_fetch_add_explicit(&total,(n+3)/4,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<d.x*10;i+=256) {
            uint expert=ids[i], rank=ranks[i/256];
            uint j=starts[expert]+rank/4;
            jobs[j].slots[rank%4]=i;
            if(rank%4==0) {
                jobs[j].expert=expert;
                jobs[j].count=min(4u,atomic_load_explicit(&counts[expert],memory_order_relaxed)-rank);
            }
        }
        if(!tid) {
            uint n=atomic_load_explicit(&total,memory_order_relaxed);
            // Eight SIMD groups per threadgroup, two features per SIMD group.
            dispatch[0]=n*(4096/16);
            dispatch[3]=n*(768/16);
            dispatch[1]=dispatch[2]=dispatch[4]=dispatch[5]=1;
        }
    }

    template<uint R>
    inline void projectExpert(F x, device const uint *packed, device const uchar *scale,
                              device const ExpertJob &job, F out, uint4 d, uint col, uint lane) {
        uint start[R];
        float acc[R][2]={};
        for(uint r=0;r<R;r++) {
            uint slot=job.slots[min(r,job.count-1)];
            start[r]=(d.z==768 ? slot/10 : slot)*d.z;
        }
        // Load each lane's eight activations contiguously. Accumulate in
        // nibble order, applying the original scale to each partial sum.
        for(uint i=lane*8;i<d.z;i+=256) {
            float4 lo[R], hi[R];
            for(uint r=0;r<R;r++) {
                lo[r]=*((device float4*)(x+start[r]+i));
                hi[r]=*((device float4*)(x+start[r]+i+4));
            }
            for(uint c=0;c<2;c++) {
                uint row=job.expert*d.w+col+c;
                uint bits=packed[(row*d.z+i)/8];
                float s=as_type<float>(uint(scale[(row*d.z+i)/32])<<23);
                float sums[R]={};
                for(uint j=0;j<4;j++) {
                    float a=e2(bits);
                    bits>>=4;
                    for(uint r=0;r<R;r++) sums[r]+=a*lo[r][j];
                }
                for(uint j=0;j<4;j++) {
                    float a=e2(bits);
                    bits>>=4;
                    for(uint r=0;r<R;r++) sums[r]+=a*hi[r][j];
                }
                for(uint r=0;r<R;r++) acc[r][c]+=s*sums[r];
            }
        }
        for(uint r=0;r<R;r++) for(uint c=0;c<2;c++) {
            float v=simd_sum(acc[r][c]);
            if(!lane && r<job.count) out[job.slots[r]*d.w+col+c]=d.z==768?activation(v):bf(v);
        }
    }
    kernel void groupedExpert(F x, device const uint *packed, device const uchar *scale,
                              device const ExpertJob *jobs, F out, ARGS) {
        uint o=gid/32*2, j=o/d.w, col=o%d.w;
        switch(jobs[j].count) {
            case 1: projectExpert<1>(x,packed,scale,jobs[j],out,d,col,lane); break;
            case 2: projectExpert<2>(x,packed,scale,jobs[j],out,d,col,lane); break;
            default: projectExpert<4>(x,packed,scale,jobs[j],out,d,col,lane); break;
        }
    }
    """
}
#endif
