#if os(macOS) && arch(arm64)
/// Row zero is consumed immediately. Later rows are valid only while the
/// sampled IDs match a contiguous prefix of the proposals in the ID buffer.
struct NemoVerification {
    let rows: Int
    private(set) var row = 0

    init(rows: Int = 1) { self.rows = rows }

    mutating func accept(_ token: Int, expected: @autoclosure () -> Int) -> Bool {
        guard row + 1 < rows, token == expected() else { return false }
        row += 1
        return true
    }

    static func proposalCount(remaining: Int) -> Int {
        // Leave space for sampling the final target row.
        min(2, max(0, remaining - 2))
    }
}

struct NemoMetalDraft {
    static let buckets = 8_192
    static let common = 8_192
    static let recent = 1_024
    static let candidates = buckets + common + recent

    let shortlist: NemoMetalOperation
    let prefix: [NemoMetalOperation]
    let continuation: [NemoMetalOperation]
    let predict: [NemoMetalOperation]
}

extension NemoMetalSource {
    static let draft = """
    // MTP position p consumes target hidden[p] and embedding[token[p+1]].
    kernel void pairInputs(device const uint *ids,B embedding,F hidden,B ne,B nh,F pair,ARGS) {
        uint r=gid/256, p=d.y+r;
        float e[12], h[12], es=0, hs=0;
        for(uint j=0;j<12;j++) {
            uint i=tid+256*j;
            e[j]=float(embedding[ids[p+1]*3072+i]);
            h[j]=hidden[(d.z?0:p%hiddenRows)*3072+i];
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
    // Only the draft uses a shortlist. Keep one winner per strided
    // vocabulary bucket across the last target rows, plus frequent IDs and
    // recent context. Duplicate entries cannot affect the greedy maximum.
    kernel void shortlist(F logits,device const uint *ids,device uint *choices,ARGS) {
        constexpr uint buckets=\(NemoMetalDraft.buckets), common=\(NemoMetalDraft.common);
        if(gid<buckets) {
            float best=-INFINITY;
            uint winner=gid;
            for(uint i=gid;i<262144;i+=buckets) {
                float score=logits[i];
                for(uint r=1;r<d.x;r++) score=max(score,logits[r*262144+i]);
                if(score>best) { best=score; winner=i; }
            }
            choices[gid]=winner;
        } else if(gid<buckets+common) {
            choices[gid]=gid-buckets;
        } else {
            uint back=gid-buckets-common;
            choices[gid]=back<=d.y?ids[d.y-back]:0;
        }
    }
    kernel void draftScores(F x,B w,device const uint *choices,F scores,ARGS) {
        uint i=gid/32;
        project<1,0>(x,w+choices[i]*3072,scores+i,d,lane,lane);
    }
    kernel void proposal(F logits,device uint *ids,device const uint *choices,ARGS) {
        float peak=-INFINITY;
        uint winner=0;
        for(uint i=tid;i<d.z;i+=256) {
            if(logits[i]>peak || (logits[i]==peak && choices[i]<winner)) { peak=logits[i]; winner=choices[i]; }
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
