#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    // Long rows share the work over independent stripes. Each radix pass
    // computes a single threshold for the whole row, including tie counts.
    static let radix = """
    constant uint stripeSize = \(NemoMetalIndex.stripe);
    #define RADIX device const uint *rank, device uint *selected, device uint *hist, device uint2 *limits, ARGS
    inline uint stripes(uint span) { return (span+stripeSize-1)/stripeSize; }

    kernel void keyHistogram(RADIX) {
        uint group=gid/256, r=group/stripes(d.z), start=group%stripes(d.z)*stripeSize;
        uint end=min(start+stripeSize,d.y+r+1);
        uint mask=0xffffff00u<<d.w;
        uint prefix=d.w==24?0:limits[r].x;
        threadgroup atomic_uint bins[8][256];
        for(uint j=0;j<8;j++) atomic_store_explicit(&bins[j][tid],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=start+tid;i<end;i+=256) {
            uint key=rank[r*d.z+i];
            if((key&mask)==prefix)
                atomic_fetch_add_explicit(&bins[tid/32][(key>>d.w)&255],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count=0;
        for(uint j=0;j<8;j++) count+=atomic_load_explicit(&bins[j][tid],memory_order_relaxed);
        hist[group*256+tid]=count;
    }

    inline uint2 preceding(uint2 n, uint tid, threadgroup uint2 *totals) {
        uint2 base=uint2(simd_prefix_exclusive_sum(n.x),simd_prefix_exclusive_sum(n.y));
        if(tid%32==31) totals[tid/32]=base+n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=0;i<tid/32;i++) base+=totals[i];
        return base;
    }

    kernel void keyThreshold(RADIX) {
        uint r=gid/256, width=stripes(d.z), bin=255-tid;
        uint count=0;
        for(uint i=0;i<width;i++) count+=hist[(r*width+i)*256+bin];
        threadgroup uint2 totals[8], previous;
        if(!tid) previous=d.w==24?uint2(0,2048):limits[r];
        uint above=preceding(uint2(count,0),tid,totals).x;
        if(above<previous.y && above+count>=previous.y)
            limits[r]=uint2(previous.x|(bin<<d.w),previous.y-above);
    }

    // Count greater and equal keys separately so ties are assigned to the
    // earliest positions even when the cutoff spans multiple stripes.
    kernel void keyCounts(RADIX) {
        uint group=gid/256, r=group/stripes(d.z), start=group%stripes(d.z)*stripeSize;
        uint end=min(start+stripeSize,d.y+r+1), cutoff=limits[r].x;
        uint2 n=0;
        for(uint i=start+tid;i<end;i+=256) {
            uint key=rank[r*d.z+i];
            n+=uint2(key>cutoff,key==cutoff);
        }
        threadgroup uint2 totals[8];
        uint2 sum=preceding(n,tid,totals)+n;
        if(tid==255) ((device uint2*)hist)[group]=sum;
    }

    kernel void keyOffsets(RADIX) {
        uint width=stripes(d.z);
        device uint2 *counts=(device uint2*)hist+(gid/256)*width;
        uint2 n=tid<width?counts[tid]:uint2(0);
        threadgroup uint2 totals[8];
        uint2 base=preceding(n,tid,totals);
        if(tid<width) counts[tid]=base;
    }

    kernel void keyScatter(RADIX) {
        uint group=gid/256, r=group/stripes(d.z);
        uint lo=group%stripes(d.z)*stripeSize+tid*(stripeSize/256);
        uint hi=min(lo+stripeSize/256,d.y+r+1);
        uint2 limit=limits[r], n=0;
        rank+=r*d.z;
        for(uint i=lo;i<hi;i++) n+=uint2(rank[i]>limit.x,rank[i]==limit.x);
        threadgroup uint2 totals[8];
        uint2 base=((device uint2*)hist)[group]+preceding(n,tid,totals);
        uint slot=r*2048+base.x+min(base.y,limit.y);
        for(uint i=lo;i<hi;i++) {
            if(rank[i]>limit.x || (rank[i]==limit.x && base.y++<limit.y)) selected[slot++]=i;
        }
    }
    """
}
#endif
