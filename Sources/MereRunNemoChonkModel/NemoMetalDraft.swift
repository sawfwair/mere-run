#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    static let draft = """
    // MTP position p consumes target hidden[p] and embedding[token[p+1]].
    kernel void pairInputs(device const uint *ids,B embedding,F hidden,B ne,B nh,F pair,ARGS) {
        uint r=gid/256, p=d.y+r;
        float e[12], h[12], es=0, hs=0;
        for(uint j=0;j<12;j++) {
            uint i=tid+256*j;
            e[j]=float(embedding[ids[p+1]*3072+i]);
            h[j]=hidden[p*3072+i];
            es+=e[j]*e[j]; hs+=h[j]*h[j];
        }
        threadgroup float a[8], b[8];
        float ei=rsqrt(sum256(es,tid,a)/3072.f+1e-5f);
        float hi=rsqrt(sum256(hs,tid,b)/3072.f+1e-5f);
        for(uint j=0;j<12;j++) {
            uint i=tid+256*j;
            pair[r*6144+i]=bf(e[j]*ei*float(ne[i]));
            pair[r*6144+3072+i]=bf(h[j]*hi*float(nh[i]));
        }
    }
    kernel void residualNorm(F x,F a,F b,B norm,F out,ARGS) {
        float v[12], sum=0;
        for(uint j=0;j<12;j++) {
            uint i=gid/256*3072+tid+j*256;
            v[j]=bf(x[i]+(d.z?bf(a[i]+(d.z==2?b[i]:0.f)):0.f));
            if(d.z) x[i]=v[j];
            sum+=v[j]*v[j];
        }
        threadgroup float tmp[8];
        float inv=rsqrt(sum256(sum,tid,tmp)/3072.f+1e-5f);
        for(uint j=0;j<12;j++) {
            uint i=tid+j*256;
            out[gid/256*3072+i]=bf(v[j]*inv*float(norm[i]));
        }
    }
    kernel void proposal(F logits,device uint *ids,ARGS) {
        float peak=-INFINITY;
        uint winner=0;
        for(uint i=tid;i<262144;i+=256) {
            if(logits[i]>peak) { peak=logits[i]; winner=i; }
        }
        threadgroup float best[8];
        threadgroup uint winners[8];
        float high=simd_max(peak);
        uint id=simd_min(high==peak?winner:262144u);
        if(!lane) { best[tid/32]=high; winners[tid/32]=id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<32) {
            float score=lane<8?best[lane]:-INFINITY;
            float top=simd_max(score);
            uint token=simd_min(lane<8 && score==top?winners[lane]:262144u);
            if(tid==0) ids[d.y+2]=token;
        }
    }
    """
}
#endif
