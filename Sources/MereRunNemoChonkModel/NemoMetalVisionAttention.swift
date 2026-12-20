#if os(macOS) && arch(arm64)
extension NemoMetalSource {
    // Bidirectional attention. Each SIMD group owns eight queries of one
    // head. Stream 32-key tiles through an online softmax, keeping FP32
    // scores, probabilities and value accumulators in registers.
    static let visionAttention = """
    kernel void visionAttention(B q, B k, B v, OUT out, ARGS) {
        uint group=gid/32, row=group/16*8, head=(group%16)*128;
        uint start=row*2048+head;
        simdgroup_bfloat8x8 queries[16];
        simdgroup_float8x8 result[16];
        for(uint j=0;j<16;j++) {
            simdgroup_load(queries[j],q+start+j*8,2048);
            result[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        }
        // The four lanes of a fragment row differ in bits 0 and 3.
        uint column=(lane&1)*2+(lane&8)/2;
        float peak=-1e30f, total=0;
        for(uint base=0;base<d.x;base+=32) {
            simdgroup_float8x8 scores[4];
            float high=peak;
            for(uint b=0;b<4;b++) {
                scores[b]=make_filled_simdgroup_matrix<float,8,8>(0.f);
                for(uint j=0;j<16;j++) {
                    simdgroup_bfloat8x8 keys;
                    simdgroup_load(keys,k+(base+b*8)*2048+head+j*8,2048,ulong2(0),true);
                    simdgroup_multiply_accumulate(scores[b],queries[j],keys,scores[b]);
                }
                for(uint i=0;i<2;i++) {
                    float score=base+b*8+column+i<d.x?scores[b].thread_elements()[i]*rsqrt(128.f):-1e30f;
                    scores[b].thread_elements()[i]=score;
                    high=max(high,score);
                }
            }
            high=max(high,simd_shuffle_xor(high,1));
            high=max(high,simd_shuffle_xor(high,8));
            float scale=exp(peak-high), sum=0;
            for(uint b=0;b<4;b++) for(uint i=0;i<2;i++) {
                float prob=exp(scores[b].thread_elements()[i]-high);
                scores[b].thread_elements()[i]=prob;
                sum+=prob;
            }
            sum+=simd_shuffle_xor(sum,1);
            sum+=simd_shuffle_xor(sum,8);
            total=total*scale+sum;
            peak=high;
            for(uint j=0;j<16;j++) {
                for(uint i=0;i<2;i++) result[j].thread_elements()[i]*=scale;
                for(uint b=0;b<4;b++) {
                    simdgroup_bfloat8x8 values;
                    simdgroup_load(values,v+(base+b*8)*2048+head+j*8,2048);
                    simdgroup_float8x8 fv;
                    for(uint i=0;i<2;i++) fv.thread_elements()[i]=float(values.thread_elements()[i]);
                    simdgroup_multiply_accumulate(result[j],scores[b],fv,result[j]);
                }
            }
        }
        for(uint j=0;j<16;j++) {
            simdgroup_bfloat8x8 y;
            for(uint i=0;i<2;i++) y.thread_elements()[i]=bfloat(result[j].thread_elements()[i]/total);
            simdgroup_store(y,out+start+j*8,2048);
        }
    }
    """
}
#endif
