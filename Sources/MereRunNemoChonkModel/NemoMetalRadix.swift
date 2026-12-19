#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    // Each radix pass computes one cutoff for the entire causal row.
    // The first half of hist holds per-stripe bins, then prefix counts.
    // The second half holds two 16-bit masks per thread in position order.
    static let radix = """
    constant uint stripeSize = \(NemoMetalIndex.stripe);
    #define RADIX device const ushort *rank, device uint *selected, device uint *hist, device uint2 *limits, ARGS
    inline uint stripes(uint span) { return (span+stripeSize-1)/stripeSize; }
    inline uint maskStart(uint4 d) { return d.x*stripes(d.z)*256; }

    // The high byte is often shared by many neighboring scores. Count
    // matches locally to avoid serializing their updates to the same bin.
    // Pass two also saves each lane's maximum in the future mask slot.
    kernel void keyHistogram(RADIX) {
        uint group=gid/256, r=group/stripes(d.z), base=group%stripes(d.z)*stripeSize;
        uint end=min(base+stripeSize,d.y+r+1), start=base+tid*16;
        device const ushort *row=rank+r*d.z;
        threadgroup atomic_uint bins[4][256];
        for(uint j=0;j<4;j++) atomic_store_explicit(&bins[j][tid],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup atomic_uint *shard=bins[tid/64];
        if(d.w==16) {
            uint prefix=limits[r].x>>24, best=0;
            for(uint i=start;i<min(start+16,end);i++) {
                uint key=row[i];
                best=max(best,key);
                if((key>>8)==prefix)
                    atomic_fetch_add_explicit(&shard[key&255],1u,memory_order_relaxed);
            }
            hist[maskStart(d)+gid]=best;
        } else if(base+stripeSize<=end && (ulong(row)&7)==0) {
            uint common=row[start]>>8, count=0;
            for(uint j=0;j<16;j+=4) {
                ushort4 high=*((device const ushort4*)(row+start+j))>>8;
                for(uint k=0;k<4;k++) {
                    if(high[k]==common) count++;
                    else atomic_fetch_add_explicit(&shard[high[k]],1u,memory_order_relaxed);
                }
            }
            atomic_fetch_add_explicit(&shard[common],count,memory_order_relaxed);
        } else {
            // All lanes must agree on the strided walk in a partial stripe.
            for(uint i=base+tid;i<end;i+=256)
                atomic_fetch_add_explicit(&shard[row[i]>>8],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count=0;
        for(uint j=0;j<4;j++) count+=atomic_load_explicit(&bins[j][tid],memory_order_relaxed);
        hist[gid]=count;
    }

    // x marks definite hits, y marks ties on the digits examined so far.
    // Handle an unaligned row or a partial final stripe without reading
    // a future score. A bit always denotes the same chronological position.
    inline uint2 candidates(device const ushort *row, uint start, uint end, uint prefix) {
        uint2 mask=0;
        if(start+16<=end && (ulong(row)&7)==0) {
            for(uint j=0;j<16;j+=4) {
                ushort4 key=*((device const ushort4*)(row+start+j));
                for(uint k=0;k<4;k++) {
                    mask.x|=uint(key[k]>prefix)<<(j+k);
                    mask.y|=uint(key[k]==prefix)<<(j+k);
                }
            }
        } else {
            for(uint j=start;j<end;j++) {
                mask.x|=uint(row[j]>prefix)<<(j-start);
                mask.y|=uint(row[j]==prefix)<<(j-start);
            }
        }
        return mask;
    }

    // Read low halves only for unresolved keys. Keep the upper half of
    // each mask word for ties, including ties on the final byte.
    inline uint2 refine(uint saved, device const ushort *low, uint start, uint cutoff, uint digits) {
        uint2 mask=uint2(saved&65535,0);
        for(uint bits=saved>>16;bits;bits&=bits-1) {
            uint i=ctz(bits), value=low[start+i]&digits;
            mask.x|=uint(value>cutoff)<<i;
            mask.y|=uint(value==cutoff)<<i;
        }
        return mask;
    }
    kernel void keyRefine(RADIX) {
        uint group=gid/256, r=group/stripes(d.z);
        uint start=group%stripes(d.z)*stripeSize+tid*16;
        uint prefix=limits[r].x, offset=maskStart(d)+gid;
        device const ushort *high=rank+r*d.z, *low=high+d.x*d.z;
        threadgroup atomic_uint bins[256];
        atomic_store_explicit(&bins[tid],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 mask=0;
        if(d.w==8) {
            // Equality still needs the original low score bits.
            if(hist[offset]>=(prefix>>16))
                mask=candidates(high,start,min(start+16,d.y+r+1),prefix>>16);
        } else mask=refine(hist[offset],low,start,prefix&65535,0xff00);
        for(uint bits=mask.y;bits;bits&=bits-1) {
            uint byte=(low[start+ctz(bits)]>>d.w)&255;
            atomic_fetch_add_explicit(&bins[byte],1u,memory_order_relaxed);
        }
        hist[offset]=mask.x|(mask.y<<16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hist[gid]=atomic_load_explicit(&bins[tid],memory_order_relaxed);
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

    kernel void keyCounts(RADIX) {
        uint group=gid/256, r=group/stripes(d.z), offset=maskStart(d)+gid;
        uint start=group%stripes(d.z)*stripeSize+tid*16;
        device const ushort *low=rank+(d.x+r)*d.z;
        uint2 mask=refine(hist[offset],low,start,limits[r].x&65535,0xffff);
        hist[offset]=mask.x|(mask.y<<16);
        uint2 n=popcount(mask);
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
        uint start=group%stripes(d.z)*stripeSize+tid*16;
        uint word=hist[maskStart(d)+gid], needed=limits[r].y;
        uint2 mask=uint2(word&65535,word>>16);
        threadgroup uint2 totals[8];
        uint2 base=((device uint2*)hist)[group]+preceding(popcount(mask),tid,totals);
        uint slot=r*2048+base.x+min(base.y,needed);
        // Only the earliest equal scores fill the remaining slots.
        if(base.y>=needed) mask.y=0;
        for(uint bits=mask.x|mask.y;bits;bits&=bits-1) {
            uint i=ctz(bits);
            if(mask.y&(1u<<i)) {
                if(base.y>=needed) continue;
                base.y++;
            }
            selected[slot++]=start+i;
        }
    }
    """
}
#endif
