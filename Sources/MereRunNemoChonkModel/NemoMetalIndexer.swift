#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    static let indexer = """
    // Index keys are needed even in the dense prefix. Queries are only
    // projected once at least one row has more than 2048 causal keys.
    kernel void indexKey(F x, B w, B bias, device bfloat *keys, ARGS) {
        uint r=gid/32, i=lane*4;
        float4 v=*((device float4*)(x+r*128+i));
        float mean=simd_sum(dot(v,float4(1.f)))/128.f;
        v-=mean;
        float inv=rsqrt(simd_sum(dot(v,v))/128.f+1e-6f);
        for(uint j=0;j<4;j++)
            keys[(d.y+r)*128+i+j]=bfloat(v[j]*inv*float(w[i+j])+float(bias[i+j]));
    }
    kernel void indexNorm(F x, B w, B bias, F out, ARGS) {
        uint r=gid/256;
        threadgroup float sums[8], squares[8];
        float v[12], total=0.f, sq=0.f;
        for(uint j=0;j<12;j++) {
            v[j]=x[r*3072+tid+j*256];
            total+=v[j];
        }
        float mean=sum256(total,tid,sums)/3072.f;
        for(uint j=0;j<12;j++) { v[j]-=mean; sq+=v[j]*v[j]; }
        float inv=rsqrt(sum256(sq,tid,squares)/3072.f+1e-6f);
        for(uint j=0;j<12;j++) {
            uint i=tid+j*256;
            out[r*3072+i]=bf(v[j]*inv*float(w[i])+float(bias[i]));
        }
    }
    // One SIMD group scores a historical key against all four index heads.
    // Map IEEE floats to unsigned keys in ascending numerical order.
    kernel void indexScores(F q, B keys, F weights, device uint *rank, ARGS) {
        uint i=gid/32, r=i/d.z, p=i%d.z;
        if(p>d.y+r) return;
        float4 key=float4(*((device const bfloat4*)(keys+p*128+lane*4)));
        float score=0.f;
        for(uint h=0;h<4;h++) {
            uint head=r*4+h;
            float4 query=*((device float4*)(q+head*128+lane*4));
            float hit=bf(simd_sum(dot(query,key)));
            score+=weights[head]*max(hit,0.f);
        }
        uint bits=as_type<uint>(score==0.f?0.f:score);
        if(!lane) rank[i]=bits^((bits>>31)?0xffffffffu:0x80000000u);
    }

    // A single group per row finds the exact kth key by descending radix
    // selection. The final scan emits positions in chronological order,
    // including the earliest equal scores needed to fill the last slots.
    kernel void selectKeys(device const uint *rank, device uint *selected, ARGS) {
        uint r=gid/256, end=d.y+r+1;
        if(end<=2048) return;
        rank+=r*d.z;
        threadgroup atomic_uint bins[256];
        threadgroup uint cutoff, needed;
        if(!tid) { cutoff=0; needed=2048; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mask=0;
        for(int shift=24;shift>=0;shift-=8) {
            atomic_store_explicit(&bins[tid],0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint prefix=cutoff;
            for(uint i=tid;i<end;i+=256) {
                uint key=rank[i];
                if((key&mask)==prefix)
                    atomic_fetch_add_explicit(&bins[(key>>shift)&255],1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(!tid) {
                uint k=needed;
                for(int b=255;b>=0;b--) {
                    uint count=atomic_load_explicit(&bins[b],memory_order_relaxed);
                    if(k<=count) { cutoff=prefix|(uint(b)<<shift); needed=k; break; }
                    k-=count;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mask|=255u<<shift;
        }
        uint lo=end*tid/256, hi=end*(tid+1)/256;
        uint above=0, equal=0;
        for(uint i=lo;i<hi;i++) {
            above+=uint(rank[i]>cutoff);
            equal+=uint(rank[i]==cutoff);
        }
        threadgroup uint2 totals[8];
        uint2 local=uint2(simd_prefix_exclusive_sum(above),simd_prefix_exclusive_sum(equal));
        if(lane==31) totals[tid/32]=local+uint2(above,equal);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=0;i<tid/32;i++) local+=totals[i];
        uint slot=r*2048+local.x+min(local.y,needed);
        for(uint i=lo;i<hi;i++) {
            if(rank[i]>cutoff || (rank[i]==cutoff && local.y++<needed)) selected[slot++]=i;
        }
    }
    """
}
#endif
