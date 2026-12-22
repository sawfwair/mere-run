#if os(macOS) && arch(arm64)
extension QwenMetalSource {
    static let proposal = """
    kernel void draftEmbed(device const uint *packed [[buffer(0)]],
                           device const ushort *scales [[buffer(1)]], device const ushort *biases [[buffer(2)]],
                           device float *hidden [[buffer(3)]], constant uint *tokens [[buffer(10)]],
                           uint3 g [[thread_position_in_grid]]) {
        uint j=tokens[g.y]*2048+g.x;
        uint v=(packed[j/8]>>((j%8)*4))&15;
        hidden[g.y*2048+g.x]=roundBF(float(v)*bf(scales[j/64])+bf(biases[j/64]));
    }
    // Compact the proposal vocabulary before scoring predecessor edges. A
    // collision can lose a proposal, never a target logit.
    kernel void shortlist(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]],
                          uint3 g [[thread_position_in_grid]]) {
        uint bucket=g.x/32, lane=g.x%32;
        uint first=bucket+lane*4096;
        logits+=g.y*98304;
        float a=first<98304 ? logits[first] : -INFINITY;
        if (!isfinite(a)) a=-INFINITY;
        float m=simd_max(a);
        uint winner=simd_min(m==a?first:UINT_MAX);
        if(lane==0)ids[4096*g.y+bucket]=winner<98304?winner:bucket;
    }
    kernel void rankDraft(device const float *logits [[buffer(0)]], device const uint *ids [[buffer(1)]],
                          device uint *candidates [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
        threadgroup float maxima[8];
        threadgroup uint indices[8], winner;
        ids+=4096*g.y;
        logits+=98304*g.y;
        float scores[16];
        for(uint j=0;j<16;j++) scores[j]=isfinite(logits[ids[j*256+t]])?logits[ids[j*256+t]]:-INFINITY;
        for(uint n=0;n<16;n++){
            uint k=0;
            for(uint j=1;j<16;j++) if(scores[j]>scores[k])k=j;
            float m=simd_max(scores[k]);
            uint best=simd_min(scores[k]==m?256*k+t:UINT_MAX);
            if(t%32==0){maxima[t/32]=m;indices[t/32]=best;}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(t<32){
                float value=t<8?maxima[t]:-INFINITY;
                float peak=simd_max(value);
                uint slot=simd_min(t<8 && value==peak?indices[t]:UINT_MAX);
                if(t==0){winner=slot;candidates[g.y*16+n]=ids[slot];}
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(winner==256*k+t)scores[k]=-INFINITY;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    kernel void pathDraft(device const float *logits [[buffer(0)]], device const uint *items [[buffer(1)]],
                          device const float *x [[buffer(2)]], device const ushort *before [[buffer(3)]],
                          device const ushort *after [[buffer(4)]], device uint *path [[buffer(5)]],
                          device float *margin [[buffer(6)]], constant uint *tokens [[buffer(10)]],
                          constant uint2 &step [[buffer(12)]], uint t [[thread_index_in_threadgroup]]) {
        threadgroup float scores[16];
        threadgroup uint previous;
        if(t==0) previous=tokens[0];
        uint lane=t%32;
        for(uint r=1;r<step.y;r++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float prefix[8];
            for(uint j=0;j<8;j++) {
                uint i=32*j+lane;
                prefix[j]=x[r*256+i]*bf(before[previous*256+i]);
            }
            for(uint k=t/32;k<16;k+=8) {
                uint id=items[r*16+k];
                float dotP=0;
                for(uint j=0;j<8;j++)dotP+=prefix[j]*bf(after[id*256+32*j+lane]);
                float score=simd_sum(dotP)+logits[98304*r+id];
                if(lane==0)scores[k]=isfinite(score)?score:-INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(t<32){
                float val=t<16?scores[t]:-INFINITY;
                float best=simd_max(val);
                uint idx=simd_min(val==best?t:UINT_MAX);
                float total=simd_sum(exp(val-best));
                if(t==0) {
                    previous=items[16*r+idx];
                    path[r]=previous;
                    margin[r]=1.f/total;
                }
            }
        }
    }
    // The draft network sees one 2048-element observation at each of five depths.
    kernel void observeTarget(device const bfloat *x [[buffer(0)]], device float *dst [[buffer(1)]],
                              constant uint4 &dims [[buffer(11)]], uint3 g [[thread_position_in_grid]]) {
        uint i=g.x;
        dst[10240*g.y+2048*dims.x+i]=float(x[2048*g.y+i]);
    }
    // Read the drafter directly in BF16. The target checkpoint is never repacked.
    kernel void draftMatrix(device const bfloat *w [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant uint4 &dims [[buffer(11)]],
                            constant uint2 &step [[buffer(12)]], uint id [[thread_position_in_grid]]) {
        uint lane=id%32, tile=id/32;
        uint r=((lane/4)&4)+((lane/2)%4), c=((lane/4)&2)*2+2*(lane%2);
        uint outRow=(tile/8)*8, split=tile%8;
        threadgroup float parts[8*64];
        for (uint rowBase = 0; rowBase < step.y; rowBase += 8u) {
            simdgroup_matrix<float,8,8> acc;
            acc.thread_elements()[0]=0;
            acc.thread_elements()[1]=0;
            for(uint base=split*8; base<dims.x; base+=64) {
                simdgroup_matrix<bfloat,8,8> u, v;
                u.thread_elements()[0]=w[(outRow+r)*dims.x+base+c];
                u.thread_elements()[1]=w[(outRow+r)*dims.x+base+c+1];
                v.thread_elements()[0]=(rowBase+c<step.y) ? bfloat(x[(rowBase+c)*dims.x+base+r]) : bfloat(0.0f);
                v.thread_elements()[1]=(rowBase+c+1<step.y) ? bfloat(x[(rowBase+c+1)*dims.x+base+r]) : bfloat(0.0f);
                simdgroup_matrix<float,8,8> sum;
                simdgroup_multiply_accumulate(sum,u,v,acc);
                acc=sum;
            }
            uint offset=(split%8)*64+r*8+c;
            parts[offset]=acc.thread_elements()[0];
            parts[offset+1]=acc.thread_elements()[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(split%8==0){
                for(uint j=0;j<2;j++) {
                    float z=0;
                    for(uint l=0;l<8;l++)z+=parts[l*64+r*8+c+j];
                    if(rowBase+c+j<step.y)y[(rowBase+c+j)*dims.y+outRow+r]=roundBF(z);
                }
            }
            if (rowBase + 8u < step.y) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    kernel void draftNorm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                          device float *y [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
        threadgroup float sums[8];
        x+=2048*g.y; y+=2048*g.y;
        float sq=0;
        for(uint i=t;i<2048;i+=256)sq+=x[i]*x[i];
        float inv=rsqrt(reduce256(sq,t,sums)/2048.f+1e-6f);
        for(uint i=t;i<2048;i+=256)y[i]=roundBF(x[i]*bf(w[i])*inv);
    }
    kernel void dynamicFilter(device const float *x [[buffer(0)]], device const float *dynamic [[buffer(1)]],
                              device const ushort *fixed [[buffer(2)]], device float *y [[buffer(3)]],
                              constant uint4 &dims [[buffer(11)]], uint3 g [[thread_position_in_grid]]) {
        uint i=g.x, j=2048*g.y+i;
        fixed+=dims.x*4096+i;
        dynamic+=g.y*512+dims.x*256+i/16;
        float sum=(bf(fixed[0])+dynamic[0])*x[j];
        if(g.y>0)sum+=(bf(fixed[2048])+dynamic[128])*x[j-2048];
        y[j]=roundBF(sum+(dims.x==1?y[j]:0.f));
    }
    // Save committed context and temporary proposal keys at absolute positions.
    // Overwriting rejected slots is safe because the next query ends at its own block.
    kernel void draftRotary(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                            device const ushort *kn [[buffer(2)]], device float *cache [[buffer(3)]],
                            device float *q [[buffer(4)]], device const ushort *qn [[buffer(5)]],
                            constant uint2 &step [[buffer(12)]], uint3 g [[thread_position_in_grid]]) {
        uint h=g.x/32, lane=g.x%32, pos=step.x+g.y;
        bool query=h>=2;
        uint base=query?2048*g.y+(h-2)*128:512*pos+h*128;
        device const float *src=query?q+base:k+256*g.y+h*128;
        device const ushort *norm=query?qn:kn;
        float a[4],sq=0;
        for(uint i=0;i<4;i++){a[i]=src[lane+i*32];sq+=a[i]*a[i];}
        float inv=rsqrt(simd_sum(sq)/128.f+1e-6f);
        device float *dst=query?q+base:cache+base;
        for(uint i=0;i<2;i++){
            uint j=lane+i*32;
            float x=a[i]*inv*bf(norm[j]),y=a[i+2]*inv*bf(norm[j+64]);
            float angle=float(pos)*pow(1.e7f,-float(j)/64.f);
            dst[j]=roundBF(x*cos(angle)-y*sin(angle));
            dst[j+64]=roundBF(x*sin(angle)+y*cos(angle));
            if(!query){
                dst[256+j]=v[256*g.y+128*h+j];
                dst[320+j]=v[256*g.y+128*h+j+64];
            }
        }
    }
    kernel void draftAttention(device const float *q [[buffer(0)]], device const float *cache [[buffer(1)]],
                               device float *y [[buffer(2)]], constant uint2 &step [[buffer(12)]],
                               uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        threadgroup float scores[2056],sums[8];
        uint h=g.x,lane=t%32,base=g.y*2048+h*128;
        uint end=step.x+step.y, start=(step.x+g.y>=2048)?step.x+g.y-2047:0;
        cache+=(h/8)*128;
        float peak=-INFINITY;
        for(uint j=start+t/32;j<end;j+=8){
            float s=0;
            for(uint i=lane;i<128;i+=32)s+=q[base+i]*cache[j*512+i];
            s=simd_sum(s)*rsqrt(128.f);
            if(lane==0)scores[j]=s;
            peak=max(peak,s);
        }
        if(lane==0)sums[t/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=simd_max(lane<8?sums[lane]:-INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float den=0;
        for(uint j=start+t;j<end;j+=256){scores[j]=exp(scores[j]-peak);den+=scores[j];}
        den=reduce256(den,t,sums);
        if(t<128){
            float s=0;
            for(uint j=start;j<end;j++)s+=scores[j]*cache[512*j+256+t];
            y[base+t]=roundBF(s/den);
        }
    }
    // Fast BF16-activation + quantized-weight kernels for the proposal-only DFlash2 drafter.
    kernel void draftEmbedBF(device const uint *packed [[buffer(0)]],
                             device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                             device bfloat *hidden [[buffer(3)]], constant uint *tokens [[buffer(10)]],
                             uint3 g [[thread_position_in_grid]]) {
        uint j = tokens[g.y] * 2048u + g.x;
        uint v = (packed[j >> 3] >> ((j & 7u) * 4u)) & 15u;
        hidden[g.y * 2048u + g.x] = bfloat(roundBF(float(v) * float(scales[j >> 6]) + float(biases[j >> 6])));
    }
    kernel void draftNormBF(device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                            device bfloat *y [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
        threadgroup float sums[8];
        x += 2048u * g.y; y += 2048u * g.y;
        float vals[8], sq = 0.f;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {
            float v = float(x[k * 256u + t]);
            vals[k] = v;
            sq += v * v;
        }
        float inv = rsqrt(reduce256(sq, t, sums) / 2048.f + 1e-6f);
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {
            uint i = k * 256u + t;
            y[i] = bfloat(roundBF(vals[k] * float(w[i]) * inv));
        }
    }
    kernel void dynamicFilterBF(device const bfloat *x [[buffer(0)]], device const float *dynamic [[buffer(1)]],
                                device const bfloat *fixed [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                constant uint4 &dims [[buffer(11)]], uint3 g [[thread_position_in_grid]]) {
        uint i = g.x, j = 2048u * g.y + i;
        fixed += dims.x * 4096u + i;
        dynamic += g.y * 512u + dims.x * 256u + (i >> 4);
        float sum = (float(fixed[0]) + dynamic[0]) * float(x[j]);
        if (g.y > 0u) sum += (float(fixed[2048]) + dynamic[128]) * float(x[j - 2048u]);
        y[j] = bfloat(roundBF(sum + (dims.x == 1u ? float(y[j]) : 0.f)));
    }
    kernel void draftRotaryBF(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                              device const bfloat *kn [[buffer(2)]], device bfloat *cache [[buffer(3)]],
                              device float *q [[buffer(4)]], device const bfloat *qn [[buffer(5)]],
                              constant uint2 &step [[buffer(12)]], uint3 g [[thread_position_in_grid]]) {
        uint h = g.x >> 5, lane = g.x & 31u, pos = step.x + g.y;
        bool query = h >= 2u;
        uint slot = pos % 2056u;
        uint base = query ? 2048u * g.y + (h - 2u) * 128u : 512u * slot + h * 128u;
        device const float *src = query ? q + base : k + 256u * g.y + h * 128u;
        device const bfloat *norm = query ? qn : kn;
        float a[4], sq = 0.f;
        #pragma unroll
        for (uint i = 0; i < 4u; i++) { a[i] = src[lane + i * 32u]; sq += a[i] * a[i]; }
        float inv = rsqrt(simd_sum(sq) / 128.f + 1e-6f);
        if (query) {
            device float *dst = q + base;
            #pragma unroll
            for (uint i = 0; i < 2u; i++) {
                uint j = lane + i * 32u;
                float xv = a[i] * inv * float(norm[j]), yv = a[i + 2u] * inv * float(norm[j + 64u]);
                float angle = float(pos) * pow(1.e7f, -float(j) / 64.f);
                dst[j] = roundBF(xv * cos(angle) - yv * sin(angle));
                dst[j + 64u] = roundBF(xv * sin(angle) + yv * cos(angle));
            }
        } else {
            device bfloat *dst = cache + base;
            #pragma unroll
            for (uint i = 0; i < 2u; i++) {
                uint j = lane + i * 32u;
                float xv = a[i] * inv * float(norm[j]), yv = a[i + 2u] * inv * float(norm[j + 64u]);
                float angle = float(pos) * pow(1.e7f, -float(j) / 64.f);
                dst[j] = bfloat(roundBF(xv * cos(angle) - yv * sin(angle)));
                dst[j + 64u] = bfloat(roundBF(xv * sin(angle) + yv * cos(angle)));
                dst[256u + j] = bfloat(v[256u * g.y + 128u * h + j]);
                dst[320u + j] = bfloat(v[256u * g.y + 128u * h + j + 64u]);
            }
        }
    }
    kernel void draftAttentionBF(device const float4 *q [[buffer(0)]], device const bfloat *cache [[buffer(1)]],
                                 device bfloat *y [[buffer(2)]], constant uint2 &step [[buffer(12)]],
                                 uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        threadgroup float scores[2056], sums[8], vPart[128];
        uint h = g.x, lane = t & 31u, kv = h >> 3;
        uint end = step.x + step.y, start = (step.x + g.y >= 2048u) ? (step.x + g.y - 2047u) : 0u;
        uint span = end - start;
        float4 qv = q[g.y * 512u + h * 32u + lane];
        device const bfloat4 *cache4 = reinterpret_cast<device const bfloat4 *>(cache);
        float peak = -INFINITY;
        for (uint idx = t >> 5; idx < span; idx += 8u) {
            uint slot = (start + idx) % 2056u;
            float s = simd_sum(dot(qv, float4(cache4[slot * 128u + kv * 32u + lane]))) * rsqrt(128.f);
            if (lane == 0u) scores[idx] = s;
            peak = max(peak, s);
        }
        if (lane == 0u) sums[t >> 5] = peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak = simd_max(lane < 8u ? sums[lane] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float den = 0.f;
        for (uint idx = t; idx < span; idx += 256u) {
            scores[idx] = exp(scores[idx] - peak);
            den += scores[idx];
        }
        den = reduce256(den, t, sums);
        uint col = t & 127u, halfIdx = t >> 7;
        float s = 0.f;
        uint vCol = 256u + kv * 128u + col;
        for (uint idx = halfIdx; idx < span; idx += 2u) {
            uint slot = (start + idx) % 2056u;
            s += scores[idx] * float(cache[512u * slot + vCol]);
        }
        if (halfIdx == 1u) vPart[col] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (halfIdx == 0u) y[g.y * 2048u + h * 128u + col] = bfloat(roundBF((s + vPart[col]) / den));
    }
    // Proposal-only draft Q4 linear (M=2 rows/SG sharing half4 x loads, float acc, zero TG memory).
    template<bool outBF>
    kernel void draftLinearQ4(device const uint *packed [[buffer(0)]],
                              device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                              device const bfloat4 *x [[buffer(3)]], device void *yRaw [[buffer(4)]],
                              constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                              uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31u;
        uint cols = dims.x, rows = dims.y;
        uint words = cols >> 3, gStride = cols >> 6, xPitch = cols >> 2;
        float acc0[8] = {}, acc1[8] = {};
        for (uint j = lane; j < words; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * words + j];
            uint w1 = packed[(baseRow + 1u) * words + j];
            half s0 = half(scales[baseRow * gStride + gOff]), b0 = half(biases[baseRow * gStride + gOff]);
            half s1 = half(scales[(baseRow + 1u) * gStride + gOff]), b1 = half(biases[(baseRow + 1u) * gStride + gOff]);
            half4 lo0 = fma(half4(ushort4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u)), s0, b0);
            half4 hi0 = fma(half4(ushort4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u)), s0, b0);
            half4 lo1 = fma(half4(ushort4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u)), s1, b1);
            half4 hi1 = fma(half4(ushort4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u)), s1, b1);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                uint col = r * xPitch + 2u * j;
                half4 x0 = half4(x[col]), x1 = half4(x[col + 1]);
                acc0[r] += float(dot(x0, lo0) + dot(x1, hi0));
                acc1[r] += float(dot(x0, lo1) + dot(x1, hi1));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0u && r < step.y) {
                if (outBF) {
                    static_cast<device bfloat *>(yRaw)[r * rows + baseRow] = bfloat(roundBF(v0));
                    static_cast<device bfloat *>(yRaw)[r * rows + baseRow + 1u] = bfloat(roundBF(v1));
                } else {
                    static_cast<device float *>(yRaw)[r * rows + baseRow] = roundBF(v0);
                    static_cast<device float *>(yRaw)[r * rows + baseRow + 1u] = roundBF(v1);
                }
            }
        }
    }
    template [[host_name("draftLinearQ4BF")]] kernel void draftLinearQ4<true>(
        device const uint *, device const bfloat *, device const bfloat *, device const bfloat4 *,
        device void *, constant uint4 &, constant uint2 &, uint);
    template [[host_name("draftLinearQ4F")]] kernel void draftLinearQ4<false>(
        device const uint *, device const bfloat *, device const bfloat *, device const bfloat4 *,
        device void *, constant uint4 &, constant uint2 &, uint);
    template<bool outBF>
    kernel void draftLinearQ8(device const uint *packed [[buffer(0)]],
                              device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                              device const bfloat4 *x [[buffer(3)]], device void *yRaw [[buffer(4)]],
                              constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                              uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31u;
        uint cols = dims.x, rows = dims.y;
        uint words = cols >> 2, gStride = cols >> 6, xPitch = cols >> 2;
        float acc0[8] = {}, acc1[8] = {};
        for (uint j = lane; j < words; j += 32u) {
            uint gOff = j >> 4;
            uint w0 = packed[baseRow * words + j];
            uint w1 = packed[(baseRow + 1u) * words + j];
            half s0 = half(scales[baseRow * gStride + gOff]), b0 = half(biases[baseRow * gStride + gOff]);
            half s1 = half(scales[(baseRow + 1u) * gStride + gOff]), b1 = half(biases[(baseRow + 1u) * gStride + gOff]);
            half4 v0 = fma(half4(ushort4(as_type<uchar4>(w0))), s0, b0);
            half4 v1 = fma(half4(ushort4(as_type<uchar4>(w1))), s1, b1);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                half4 xv = half4(x[r * xPitch + j]);
                acc0[r] += float(dot(xv, v0));
                acc1[r] += float(dot(xv, v1));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0u && r < step.y) {
                if (outBF) {
                    static_cast<device bfloat *>(yRaw)[r * rows + baseRow] = bfloat(roundBF(v0));
                    static_cast<device bfloat *>(yRaw)[r * rows + baseRow + 1u] = bfloat(roundBF(v1));
                } else {
                    static_cast<device float *>(yRaw)[r * rows + baseRow] = roundBF(v0);
                    static_cast<device float *>(yRaw)[r * rows + baseRow + 1u] = roundBF(v1);
                }
            }
        }
    }
    template [[host_name("draftLinearQ8BF")]] kernel void draftLinearQ8<true>(
        device const uint *, device const bfloat *, device const bfloat *, device const bfloat4 *,
        device void *, constant uint4 &, constant uint2 &, uint);
    template [[host_name("draftLinearQ8F")]] kernel void draftLinearQ8<false>(
        device const uint *, device const bfloat *, device const bfloat *, device const bfloat4 *,
        device void *, constant uint4 &, constant uint2 &, uint);
    // Merged Q/K/V projection [2560, 2048] for DFlash2 draft layers (M=2 rows/SG, half4 dot).
    kernel void draftQKVQ4(device const uint *packed [[buffer(0)]],
                           device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                           device const bfloat4 *x [[buffer(3)]], device float *q [[buffer(4)]],
                           device float *k [[buffer(5)]], device float *vOut [[buffer(6)]],
                           constant uint2 &step [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31u;
        float acc0[8] = {}, acc1[8] = {};
        for (uint j = lane; j < 256u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[baseRow * 256u + j];
            uint w1 = packed[(baseRow + 1u) * 256u + j];
            half s0 = half(scales[baseRow * 32u + gOff]), b0 = half(biases[baseRow * 32u + gOff]);
            half s1 = half(scales[(baseRow + 1u) * 32u + gOff]), b1 = half(biases[(baseRow + 1u) * 32u + gOff]);
            half4 lo0 = fma(half4(ushort4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u)), s0, b0);
            half4 hi0 = fma(half4(ushort4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u)), s0, b0);
            half4 lo1 = fma(half4(ushort4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u)), s1, b1);
            half4 hi1 = fma(half4(ushort4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u)), s1, b1);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                uint col = r * 512u + 2u * j;
                half4 x0 = half4(x[col]), x1 = half4(x[col + 1]);
                acc0[r] += float(dot(x0, lo0) + dot(x1, hi0));
                acc1[r] += float(dot(x0, lo1) + dot(x1, hi1));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0u && r < step.y) {
                float rv0 = roundBF(v0), rv1 = roundBF(v1);
                if (baseRow < 2048u) {
                    q[r * 2048u + baseRow] = rv0;
                    q[r * 2048u + baseRow + 1u] = rv1;
                } else if (baseRow < 2304u) {
                    k[r * 256u + (baseRow - 2048u)] = rv0;
                    k[r * 256u + (baseRow - 2047u)] = rv1;
                } else {
                    vOut[r * 256u + (baseRow - 2304u)] = rv0;
                    vOut[r * 256u + (baseRow - 2303u)] = rv1;
                }
            }
        }
    }
    kernel void draftQKVQ8(device const uint *packed [[buffer(0)]],
                           device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                           device const bfloat4 *x [[buffer(3)]], device float *q [[buffer(4)]],
                           device float *k [[buffer(5)]], device float *vOut [[buffer(6)]],
                           constant uint2 &step [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31u;
        float acc0[8] = {}, acc1[8] = {};
        for (uint j = lane; j < 512u; j += 32u) {
            uint gOff = j >> 4;
            uint w0 = packed[baseRow * 512u + j];
            uint w1 = packed[(baseRow + 1u) * 512u + j];
            half s0 = half(scales[baseRow * 32u + gOff]), b0 = half(biases[baseRow * 32u + gOff]);
            half s1 = half(scales[(baseRow + 1u) * 32u + gOff]), b1 = half(biases[(baseRow + 1u) * 32u + gOff]);
            half4 v0 = fma(half4(ushort4(as_type<uchar4>(w0))), s0, b0);
            half4 v1 = fma(half4(ushort4(as_type<uchar4>(w1))), s1, b1);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                half4 xv = half4(x[r * 512u + j]);
                acc0[r] += float(dot(xv, v0));
                acc1[r] += float(dot(xv, v1));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
            if (lane == 0u && r < step.y) {
                float rv0 = roundBF(v0), rv1 = roundBF(v1);
                if (baseRow < 2048u) {
                    q[r * 2048u + baseRow] = rv0;
                    q[r * 2048u + baseRow + 1u] = rv1;
                } else if (baseRow < 2304u) {
                    k[r * 256u + (baseRow - 2048u)] = rv0;
                    k[r * 256u + (baseRow - 2047u)] = rv1;
                } else {
                    vOut[r * 256u + (baseRow - 2304u)] = rv0;
                    vOut[r * 256u + (baseRow - 2303u)] = rv1;
                }
            }
        }
    }
    // Fused draft MLP gate_proj + up_proj + SiLU*up [6144, 2048] writing bfloat gate (half4 dot, zero TG memory).
    kernel void draftGateUpQ4(device const uint *gPacked [[buffer(0)]],
                              device const bfloat *gScales [[buffer(1)]], device const bfloat *gBiases [[buffer(2)]],
                              device const uint *uPacked [[buffer(3)]],
                              device const bfloat *uScales [[buffer(4)]], device const bfloat *uBiases [[buffer(5)]],
                              device const bfloat4 *x [[buffer(6)]], device bfloat *out [[buffer(7)]],
                              constant uint2 &step [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
        uint row = tid >> 5, lane = tid & 31u;
        float ga[8] = {}, ua[8] = {};
        for (uint j = lane; j < 256u; j += 32u) {
            uint g = row * 32u + (j >> 3);
            uint gw = gPacked[row * 256u + j];
            uint uw = uPacked[row * 256u + j];
            half gs = half(gScales[g]), gb = half(gBiases[g]);
            half us = half(uScales[g]), ub = half(uBiases[g]);
            half4 glo = fma(half4(ushort4((uint4(gw) >> uint4(0, 4, 8, 12)) & 15u)), gs, gb);
            half4 ghi = fma(half4(ushort4((uint4(gw) >> uint4(16, 20, 24, 28)) & 15u)), gs, gb);
            half4 ulo = fma(half4(ushort4((uint4(uw) >> uint4(0, 4, 8, 12)) & 15u)), us, ub);
            half4 uhi = fma(half4(ushort4((uint4(uw) >> uint4(16, 20, 24, 28)) & 15u)), us, ub);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                uint col = r * 512u + 2u * j;
                half4 x0 = half4(x[col]), x1 = half4(x[col + 1]);
                ga[r] += float(dot(x0, glo) + dot(x1, ghi));
                ua[r] += float(dot(x0, ulo) + dot(x1, uhi));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float gv = simd_sum(ga[r]), uv = simd_sum(ua[r]);
            if (lane == 0u && r < step.y) {
                out[r * 6144u + row] = bfloat(roundBF(roundBF(silu(roundBF(gv))) * roundBF(uv)));
            }
        }
    }
    kernel void draftGateUpQ8(device const uint *gPacked [[buffer(0)]],
                              device const bfloat *gScales [[buffer(1)]], device const bfloat *gBiases [[buffer(2)]],
                              device const uint *uPacked [[buffer(3)]],
                              device const bfloat *uScales [[buffer(4)]], device const bfloat *uBiases [[buffer(5)]],
                              device const bfloat4 *x [[buffer(6)]], device bfloat *out [[buffer(7)]],
                              constant uint2 &step [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
        uint row = tid >> 5, lane = tid & 31u;
        float ga[8] = {}, ua[8] = {};
        for (uint j = lane; j < 512u; j += 32u) {
            uint g = row * 32u + (j >> 4);
            uint gw = gPacked[row * 512u + j];
            uint uw = uPacked[row * 512u + j];
            half gs = half(gScales[g]), gb = half(gBiases[g]);
            half us = half(uScales[g]), ub = half(uBiases[g]);
            half4 gv = fma(half4(ushort4(as_type<uchar4>(gw))), gs, gb);
            half4 uv = fma(half4(ushort4(as_type<uchar4>(uw))), us, ub);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                half4 xv = half4(x[r * 512u + j]);
                ga[r] += float(dot(xv, gv));
                ua[r] += float(dot(xv, uv));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float gv = simd_sum(ga[r]), uv = simd_sum(ua[r]);
            if (lane == 0u && r < step.y) {
                out[r * 6144u + row] = bfloat(roundBF(roundBF(silu(roundBF(gv))) * roundBF(uv)));
            }
        }
    }
    // BF16 candidate_selector.hidden_projection [256, 2048] reading bfloat4 normal, writing float q.
    kernel void draftSelectorBF(device const bfloat4 *w [[buffer(0)]], device const bfloat4 *x [[buffer(1)]],
                                device float *y [[buffer(2)]], constant uint2 &step [[buffer(12)]],
                                uint tgId [[threadgroup_position_in_grid]],
                                uint tidInTG [[thread_index_in_threadgroup]]) {
        uint localRow = tidInTG >> 7;
        uint sub = tidInTG & 127u;
        uint sg = sub >> 5, lane = sub & 31u;
        uint row = tgId * 2u + localRow;
        float4 acc[8] = {};
        #pragma unroll
        for (uint iter = 0; iter < 4u; iter++) {
            uint j = sub + iter * 128u;
            float4 wv = float4(w[row * 512u + j]);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) acc[r] = fma(float4(x[r * 512u + j]), wv, acc[r]);
        }
        threadgroup float parts[2][8][4];
        #pragma unroll
        for (uint r = 0; r < 8u; r++) {
            float v = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
            if (lane == 0u) parts[localRow][r][sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub == 0u) {
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {
                if (r < step.y) {
                    float sum = (parts[localRow][r][0] + parts[localRow][r][1])
                              + (parts[localRow][r][2] + parts[localRow][r][3]);
                    y[r * 256u + row] = roundBF(sum);
                }
            }
        }
    }
    // Fused draft lm_head (98,304 x 2,048 Q4) + per-TG top-1 shortlist over proposal slots r = 1..7 (skipping unused r=0).
    // M=2 rows/SG with half4 dot -> float acc, zero TG pre-barrier, 6,144 shortlist buckets.
    kernel void draftLmHeadShortlist(device const uint *packed [[buffer(0)]],
                                     device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                                     device const bfloat4 *x [[buffer(3)]], device float *bucketVals [[buffer(4)]],
                                     device uint *bucketIds [[buffer(5)]], constant uint2 &step [[buffer(12)]],
                                     uint tgId [[threadgroup_position_in_grid]],
                                     uint tidInTG [[thread_index_in_threadgroup]]) {
        uint sg = tidInTG >> 5, lane = tidInTG & 31u;
        uint row0 = tgId + (sg * 2u) * 6144u;
        uint row1 = row0 + 6144u;
        float acc0[7] = {}, acc1[7] = {};
        for (uint j = lane; j < 256u; j += 32u) {
            uint gOff = j >> 3;
            uint w0 = packed[row0 * 256u + j];
            uint w1 = packed[row1 * 256u + j];
            half s0 = half(scales[row0 * 32u + gOff]), b0 = half(biases[row0 * 32u + gOff]);
            half s1 = half(scales[row1 * 32u + gOff]), b1 = half(biases[row1 * 32u + gOff]);
            half4 lo0 = fma(half4(ushort4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u)), s0, b0);
            half4 hi0 = fma(half4(ushort4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u)), s0, b0);
            half4 lo1 = fma(half4(ushort4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u)), s1, b1);
            half4 hi1 = fma(half4(ushort4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u)), s1, b1);
            #pragma unroll
            for (uint k = 0; k < 7u; k++) {
                uint col = (k + 1u) * 512u + 2u * j;
                half4 x0 = half4(x[col]), x1 = half4(x[col + 1]);
                acc0[k] += float(dot(x0, lo0) + dot(x1, hi0));
                acc1[k] += float(dot(x0, lo1) + dot(x1, hi1));
            }
        }
        threadgroup float sgVals[7][8];
        threadgroup uint sgIdxs[7][8];
        #pragma unroll
        for (uint k = 0; k < 7u; k++) {
            float v0 = roundBF(simd_sum(acc0[k]));
            float v1 = roundBF(simd_sum(acc1[k]));
            if (!isfinite(v0)) v0 = -INFINITY;
            if (!isfinite(v1)) v1 = -INFINITY;
            if (lane == 0u) {
                if (v1 > v0) { sgVals[k][sg] = v1; sgIdxs[k][sg] = row1; }
                else { sgVals[k][sg] = v0; sgIdxs[k][sg] = row0; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tidInTG < 32u) {
            #pragma unroll
            for (uint k = 0; k < 7u; k++) {
                if (k + 1u < step.y) {
                    float v = tidInTG < 8u ? sgVals[k][tidInTG] : -INFINITY;
                    float hi = simd_max(v);
                    uint win = simd_min(tidInTG < 8u && v == hi ? sgIdxs[k][tidInTG] : UINT_MAX);
                    if (tidInTG == 0u) {
                        bucketVals[k * 6144u + tgId] = hi;
                        bucketIds[k * 6144u + tgId] = win < 98304u ? win : tgId;
                    }
                }
            }
        }
    }
    // Ranks (256 * PerThread) shortlist buckets per proposal slot (r = 1..7) into top-16 (id, logit) pairs.
    template<uint PerThread>
    kernel void rankDraftBucketsImpl(device const float *bucketVals [[buffer(0)]], device const uint *bucketIds [[buffer(1)]],
                                     device uint *topIds [[buffer(2)]], device float *topVals [[buffer(3)]],
                                     constant uint2 &step [[buffer(12)]], uint tgId [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_threadgroup]]) {
        uint r = tgId + 1u;
        if (r >= step.y) return;
        threadgroup float maxima[8];
        threadgroup uint indices[8], winner;
        uint stride = PerThread * 256u;
        bucketVals += tgId * stride;
        bucketIds += tgId * stride;
        float scores[PerThread];
        #pragma unroll
        for (uint j = 0; j < PerThread; j++) {
            float v = bucketVals[j * 256u + t];
            scores[j] = isfinite(v) ? v : -INFINITY;
        }
        for (uint n = 0; n < 16u; n++) {
            uint k = 0;
            #pragma unroll
            for (uint j = 1; j < PerThread; j++) if (scores[j] > scores[k]) k = j;
            float m = simd_max(scores[k]);
            uint best = simd_min(scores[k] == m ? (256u * k + t) : UINT_MAX);
            if ((t & 31u) == 0u) { maxima[t >> 5] = m; indices[t >> 5] = best; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < 32u) {
                float value = t < 8u ? maxima[t] : -INFINITY;
                float peak = simd_max(value);
                uint slot = simd_min(t < 8u && value == peak ? indices[t] : UINT_MAX);
                if (t == 0u) {
                    winner = slot;
                    topIds[r * 16u + n] = bucketIds[slot];
                    topVals[r * 16u + n] = peak;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (winner == 256u * k + t) scores[k] = -INFINITY;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    template [[host_name("rankDraftBuckets")]] kernel void rankDraftBucketsImpl<24u>(
        device const float *, device const uint *, device uint *, device float *, constant uint2 &, uint, uint);
    template [[host_name("rankDraftBuckets12K")]] kernel void rankDraftBucketsImpl<48u>(
        device const float *, device const uint *, device uint *, device float *, constant uint2 &, uint, uint);
    kernel void pathDraftBuckets(device const float *topVals [[buffer(0)]], device const uint *items [[buffer(1)]],
                                 device const float *x [[buffer(2)]], device const bfloat *before [[buffer(3)]],
                                 device const bfloat *after [[buffer(4)]], device uint *path [[buffer(5)]],
                                 device float *margin [[buffer(6)]], constant uint *tokens [[buffer(10)]],
                                 constant uint2 &step [[buffer(12)]], uint t [[thread_index_in_threadgroup]]) {
        threadgroup float scores[16];
        threadgroup uint previous;
        if (t == 0u) previous = tokens[0];
        uint lane = t & 31u;
        for (uint r = 1u; r < step.y; r++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float prefix[8];
            #pragma unroll
            for (uint j = 0; j < 8u; j++) {
                uint i = 32u * j + lane;
                prefix[j] = x[r * 256u + i] * float(before[previous * 256u + i]);
            }
            for (uint k = t >> 5; k < 16u; k += 8u) {
                uint id = items[r * 16u + k];
                float dotP = 0.f;
                #pragma unroll
                for (uint j = 0; j < 8u; j++) dotP += prefix[j] * float(after[id * 256u + 32u * j + lane]);
                float score = simd_sum(dotP) + topVals[r * 16u + k];
                if (lane == 0u) scores[k] = isfinite(score) ? score : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < 32u) {
                float val = t < 16u ? scores[t] : -INFINITY;
                float best = simd_max(val);
                uint idx = simd_min(val == best ? t : UINT_MAX);
                float total = simd_sum(exp(val - best));
                if (t == 0u) {
                    previous = items[16u * r + idx];
                    path[r] = previous;
                    margin[r] = 1.f / total;
                }
            }
        }
    }
    // Computes accepted prefix and prepares the next DFlash2 proposal inputs entirely on GPU
    // so target verification and the next draft run in a single command buffer with zero CPU sync.
    // dims.x == 0: speculative verify (compare tokens[1..step.y-1] vs predictions[0..step.y-2]).
    // dims.x == 1: final prefill chunk (anchor = predictions[step.y-1], newPos = step.x + step.y).
    kernel void acceptAndPrepareDraft(device const uint *predictions [[buffer(0)]],
                                      device uint *draftTokens [[buffer(1)]],
                                      device uint2 *draftStep [[buffer(2)]],
                                      constant uint *tokens [[buffer(10)]],
                                      constant uint4 &dims [[buffer(11)]],
                                      constant uint2 &step [[buffer(12)]],
                                      uint tid [[thread_position_in_grid]]) {
        if (tid != 0u) return;
        uint accepted = 0u;
        uint newPos = 0u;
        uint anchor = 0u;
        if (dims.x == 1u) {
            anchor = predictions[step.y - 1u];
            newPos = step.x + step.y;
        } else {
            uint candCount = step.y - 1u;
            while (accepted < candCount && tokens[accepted + 1u] == predictions[accepted]) {
                accepted++;
            }
            anchor = predictions[accepted];
            newPos = step.x + 1u + accepted;
        }
        uint maxPos = dims.y > 0u ? (dims.y - 1u) : 2047u;
        uint clampedPos = min(newPos, maxPos);
        draftStep[0] = uint2(clampedPos, 8u);
        draftTokens[0] = anchor < 248320u ? anchor : 0u;
        for (uint i = 1u; i < 8u; i++) draftTokens[i] = 248077u;
    }
    """
}
#endif
