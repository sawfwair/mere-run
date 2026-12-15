#if os(macOS) && arch(arm64)
extension QwenMetalSource {
    static let attention = """
    // Both depthwise filters need the previous three samples at the specified dilation.
    // Each lane advances its channel in causal order, including within a tile.
    kernel void filterHistory(device const float *input [[buffer(0)]], device const ushort *weights [[buffer(1)]],
                              device float *history [[buffer(2)]], device float *result [[buffer(3)]],
                              constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                              uint i [[thread_position_in_grid]]) {
        uint dilation = dims.x;
        // 32 slots retain the nine delayed inputs across a speculative block.
        for (uint r = 0; r < step.y; ++r) {
            uint pos = step.x + r;
            float v = input[8192*r+i];
            float sum = v*bf(weights[4*i+3]);
            for (uint k=1; k<=3; ++k) {
                if (pos>=k*dilation)
                    sum += history[((pos-k*dilation)%32)*8192+i]*bf(weights[4*i+3-k]);
            }
            history[(pos%32)*8192+i] = v;
            result[8192*r+i] = roundBF(silu(roundBF(sum)));
        }
    }
    kernel void deltaKeys(device float *qkv [[buffer(0)]], device const float *a [[buffer(1)]],
                          device const float *b [[buffer(2)]], device const ushort *logA [[buffer(3)]],
                          device const ushort *dt [[buffer(4)]], device float2 *rates [[buffer(5)]],
                          uint3 grid [[thread_position_in_grid]]) {
        uint id = grid.x;
        qkv += grid.y * 8192; a += grid.y * 32; b += grid.y * 32; rates += grid.y * 32;
        uint h=id/32, offset=128*h+4*(id%32);
        device float4 *v=reinterpret_cast<device float4 *>(qkv+offset);
        float4 x=*v;
        float inv=rsqrt(simd_sum(dot(x,x))/128.f + 1e-6f/128.f);
        float scale=h<16 ? 1.f/128.f : roundBF(rsqrt(128.f));
        for(uint i=0;i<4;i++) x[i]=roundBF(roundBF(x[i]*inv)*scale);
        *v=x;
        if (id<32) {
            float d=roundBF(a[id]+bf(dt[id]));
            float soft=roundBF(max(d,0.f)+log(1.f+exp(-abs(d))));
            rates[id]=float2(exp(-exp(bf(logA[id]))*soft),roundBF(logistic(b[id])));
        }
    }
    // One SIMD group per output component owns a complete row of the FP32 delta state.
    kernel void deltaStep(device const float4 *qkv [[buffer(0)]], device const float2 *rates [[buffer(1)]],
                          device float4 *state [[buffer(2)]], device float *result [[buffer(3)]],
                          constant uint2 &step [[buffer(12)]], uint id [[thread_position_in_grid]]) {
        uint row=id/32, lane=id%32, head=row/128;
        uint offset=(head/2)*32+lane;
        // A rejected suffix only moves the read cursor. No rejected row can
        // overwrite state from before the block or any shorter accepted prefix.
        float4 current=step.x==0 ? float4(0) : state[((step.x-1)%9)*131072+id];
        for (uint r = 0; r < step.y; ++r) {
            float4 k=qkv[512+offset], q=qkv[offset];
            float4 prior=current*rates[head].x;
            float predicted=simd_sum(dot(k,prior));
            float residual=(qkv[1024+row/4][row%4]-predicted)*rates[head].y;
            current=prior+k*residual;
            if (step.y <= 8u || r + 1u == step.y) state[((step.x + r) % 9) * 131072 + id] = current;
            float value=simd_sum(dot(q,current));
            if (lane==0) result[4096*r+row]=roundBF(value);
            rates+=32;
            qkv+=2048;
        }
    }
    kernel void deltaGate(device float4 *value [[buffer(0)]], device const float4 *z [[buffer(1)]],
                          device const ushort *weight [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint id = grid.x;
        value += grid.y * 1024; z += grid.y * 1024;
        float4 v=value[id], gate=z[id];
        float factor=rsqrt(simd_sum(dot(v,v))/128.f+1e-6f);
        for(uint j=0;j<4;j++)
            v[j]=roundBF(roundBF(v[j]*factor*bf(weight[(id%32)*4+j]))*logistic(gate[j]));
        value[id]=v;
    }
    kernel void deltaGateBF(device const float4 *value [[buffer(0)]], device const float4 *z [[buffer(1)]],
                            device const bfloat *weight [[buffer(2)]], device bfloat4 *out [[buffer(3)]],
                            uint3 grid [[thread_position_in_grid]]) {
        uint id = grid.x;
        value += grid.y * 1024; z += grid.y * 1024; out += grid.y * 1024;
        float4 v = value[id], gate = z[id];
        float factor = rsqrt(simd_sum(dot(v, v)) / 128.f + 1e-6f);
        for (uint j = 0; j < 4; j++)
            v[j] = roundBF(roundBF(v[j] * factor * float(weight[(id % 32) * 4 + j])) * logistic(gate[j]));
        out[id] = bfloat4(v);
    }
    inline uint mropeAxis(uint p) {
        uint r = p % 3u;
        if (r == 1u) return 1u;
        if (r == 2u && p < 30u) return 2u;
        return 0u;
    }
    inline uint rotaryPosition(uint position, uint p, uint4 dims, device const uint4 *mropePos, uint row) {
        if (dims.x != 0u) return mropePos[row][mropeAxis(p)];
        return uint(int(position) + as_type<int>(dims.y));
    }
    kernel void rotary(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                       device const float *v [[buffer(2)]], device const ushort *qNorm [[buffer(3)]],
                       device const ushort *kNorm [[buffer(4)]], device float *rotated [[buffer(5)]],
                       device ushort *cache [[buffer(6)]], device const uint4 *mropePos [[buffer(7)]],
                       constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                       uint3 grid [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
        uint head = grid.x;
        q += grid.y * 8192; k += grid.y * 512; v += grid.y * 512; rotated += grid.y * 4096;
        uint position = step.x + grid.y;
        threadgroup float sums[8], src[256];
        bool query=head<16;
        uint j=(query?head:head-16)*256+i;
        float x=query?q[head*512+i]:k[j];
        float inv=rsqrt(reduce256(x*x,i,sums)/256.f+1e-6f);
        src[i]=roundBF(x*inv*bf(query?qNorm[i]:kNorm[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y=src[i];
        if (i<64) {
            uint p = i & 31u;
            uint rPos = rotaryPosition(position, p, dims, mropePos, grid.y);
            float theta=float(rPos)*pow(1.e7f,-float(p)/32.f);
            y=roundBF(y*cos(theta)+(i<32?-1.f:1.f)*src[i^32]*sin(theta));
        }
        if (query) rotated[j]=y;
        else {
            cache[position*1024+j]=ushort(as_type<uint>(y)>>16);
            cache[position*1024+512+j]=ushort(as_type<uint>(v[j])>>16);
        }
    }
    // Eight partitions per query head, with a stable softmax over all visible keys.
    kernel void attend(device const float *rotated [[buffer(0)]], device const ushort *cache [[buffer(1)]],
                       device const float *q [[buffer(2)]], device float *out [[buffer(3)]],
                       constant uint2 &step [[buffer(12)]], uint3 grid [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        rotated += grid.y * 4096; q += grid.y * 8192; out += grid.y * 4096;
        uint position = step.x + grid.y;
        threadgroup float weights[2048], sums[8];
        uint lane=t%32;
        float peak=-INFINITY;
        for(uint s=t/32;s<=position;s+=8) {
            float dotQK=0;
            for(uint j=lane;j<256;j+=32)
                dotQK+=rotated[h*256+j]*bf(cache[1024*s+(h/8)*256+j]);
            float score=simd_sum(dotQK)/16.f;
            if(lane==0) weights[s]=score;
            peak=max(peak,score);
        }
        if(lane==0) sums[t/32]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=simd_max(lane<8?sums[lane]:-INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float denom=0;
        for(uint s=t;s<=position;s+=256) {
            weights[s]=exp(weights[s]-peak);
            denom+=weights[s];
        }
        float total=reduce256(denom,t,sums);
        float value=0;
        for(uint s=0;s<=position;s++) value+=weights[s]*bf(cache[1024*s+512+(h/8)*256+t]);
        out[h*256+t]=roundBF(roundBF(value/total)*roundBF(logistic(q[h*512+256+t])));
    }
    // Vectorized causal grouped attention writing exact bfloat output for attend -> o_proj.
    // Uses exact dense history below 2,048 tokens and QSA top-512 compressed-block sparse history at >= 2,048 tokens.
    kernel void attendBF(device const float4 *rotated [[buffer(0)]], device const bfloat *cache [[buffer(1)]],
                         device const float *q [[buffer(2)]], device bfloat *out [[buffer(3)]],
                         device const uint *selectedBlocks [[buffer(4)]],
                         constant uint2 &step [[buffer(12)]], uint3 grid [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        rotated += grid.y * 1024u; q += grid.y * 8192u; out += grid.y * 4096u;
        uint position = step.x + grid.y;
        threadgroup float weights[2056], sums[8];
        uint lane = t & 31u;
        uint kv = h >> 3;
        float4 q0 = rotated[h * 64u + lane];
        float4 q1 = rotated[h * 64u + 32u + lane];
        device const bfloat4 *cache4 = reinterpret_cast<device const bfloat4 *>(cache);
        uint vCol = 512u + kv * 256u + t;
        if (position < 2048u) {
            float peak = -INFINITY;
            for (uint s = t >> 5; s <= position; s += 8u) {
                uint kBase = 256u * s + kv * 64u;
                float dotQK = dot(q0, float4(cache4[kBase + lane])) + dot(q1, float4(cache4[kBase + 32u + lane]));
                float score = simd_sum(dotQK) * 0.0625f;
                if (lane == 0) weights[s] = score;
                peak = max(peak, score);
            }
            if (lane == 0) sums[t >> 5] = peak;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            peak = simd_max(lane < 8 ? sums[lane] : -INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float denom = 0;
            for (uint s = t; s <= position; s += 256u) {
                weights[s] = exp(weights[s] - peak);
                denom += weights[s];
            }
            float total = reduce256(denom, t, sums);
            float value = 0;
            for (uint s = 0; s <= position; s++) value += weights[s] * float(cache[1024u * s + vCol]);
            out[h * 256u + t] = bfloat(roundBF(roundBF(value / total) * roundBF(logistic(q[h * 512u + 256u + t]))));
        } else {
            device const uint *sel = selectedBlocks + grid.y * 512u;
            uint visible = position + 1u;
            uint tailStart = (visible >> 2) << 2;
            uint totalCount = 2048u + (visible - tailStart);
            float peak = -INFINITY;
            for (uint idx = t >> 5; idx < totalCount; idx += 8u) {
                uint s = idx < 2048u ? (sel[idx >> 2] * 4u + (idx & 3u)) : (tailStart + (idx - 2048u));
                uint kBase = 256u * s + kv * 64u;
                float dotQK = dot(q0, float4(cache4[kBase + lane])) + dot(q1, float4(cache4[kBase + 32u + lane]));
                float score = simd_sum(dotQK) * 0.0625f;
                if (lane == 0) weights[idx] = score;
                peak = max(peak, score);
            }
            if (lane == 0) sums[t >> 5] = peak;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            peak = simd_max(lane < 8 ? sums[lane] : -INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float denom = 0;
            for (uint idx = t; idx < totalCount; idx += 256u) {
                weights[idx] = exp(weights[idx] - peak);
                denom += weights[idx];
            }
            float total = reduce256(denom, t, sums);
            float value = 0;
            for (uint idx = 0; idx < totalCount; idx++) {
                uint s = idx < 2048u ? (sel[idx >> 2] * 4u + (idx & 3u)) : (tailStart + (idx - 2048u));
                value += weights[idx] * float(cache[1024u * s + vCol]);
            }
            out[h * 256u + t] = bfloat(roundBF(roundBF(value / total) * roundBF(logistic(q[h * 512u + 256u + t]))));
        }
    }
    // Qwen4 QSA sparse-attention indexer: [640, 2048] Q4 projection (4 Q heads x 128 + 1 K head x 128).
    kernel void qsaIndexProj(device const uint *packed [[buffer(0)]],
                             device const bfloat *scales [[buffer(1)]], device const bfloat *biases [[buffer(2)]],
                             device const bfloat4 *x [[buffer(3)]], device float *out [[buffer(4)]],
                             constant uint2 &step [[buffer(12)]], uint tid [[thread_position_in_grid]]) {
        uint baseRow = (tid >> 5) * 2u, lane = tid & 31u;
        for (uint rBase = 0; rBase < step.y; rBase += 8u) {
            uint chunk = min(8u, step.y - rBase);
            float acc0[8] = {}, acc1[8] = {};
            for (uint j = lane; j < 256u; j += 32u) {
                uint gOff = j >> 3;
                uint w0 = packed[baseRow * 256u + j];
                uint w1 = packed[(baseRow + 1u) * 256u + j];
                float s0 = float(scales[baseRow * 32u + gOff]), b0 = float(biases[baseRow * 32u + gOff]);
                float s1 = float(scales[(baseRow + 1u) * 32u + gOff]), b1 = float(biases[(baseRow + 1u) * 32u + gOff]);
                float4 lo0 = fma(float4((uint4(w0) >> uint4(0, 4, 8, 12)) & 15u), s0, b0);
                float4 hi0 = fma(float4((uint4(w0) >> uint4(16, 20, 24, 28)) & 15u), s0, b0);
                float4 lo1 = fma(float4((uint4(w1) >> uint4(0, 4, 8, 12)) & 15u), s1, b1);
                float4 hi1 = fma(float4((uint4(w1) >> uint4(16, 20, 24, 28)) & 15u), s1, b1);
                for (uint r = 0; r < chunk; r++) {
                    uint col = (rBase + r) * 512u + 2u * j;
                    float4 x0 = float4(x[col]), x1 = float4(x[col + 1u]);
                    acc0[r] += dot(x0, lo0) + dot(x1, hi0);
                    acc1[r] += dot(x0, lo1) + dot(x1, hi1);
                }
            }
            for (uint r = 0; r < chunk; r++) {
                float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
                if (lane == 0u) {
                    out[(rBase + r) * 640u + baseRow] = roundBF(v0);
                    out[(rBase + r) * 640u + baseRow + 1u] = roundBF(v1);
                }
            }
        }
    }
    inline float reduce128(float v, uint t, threadgroup float *sums) {
        float partial = simd_sum(v);
        if ((t & 31u) == 0u) sums[t >> 5] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum((t & 31u) < 4u ? sums[t & 31u] : 0.f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return total;
    }
    // Normalizes + rotates the 4 indexer Q heads and stores raw indexer K for each token in the block.
    kernel void qsaRotateQAndStoreK(device const float *indexQK [[buffer(0)]],
                                    device const bfloat *qNorm [[buffer(1)]],
                                    device float *indexQ [[buffer(2)]],
                                    device bfloat *indexRawK [[buffer(3)]],
                                    device const uint4 *mropePos [[buffer(4)]],
                                    constant uint4 &dims [[buffer(11)]],
                                    constant uint2 &step [[buffer(12)]],
                                    uint3 grid [[threadgroup_position_in_grid]],
                                    uint i [[thread_index_in_threadgroup]]) {
        uint head = grid.x;
        uint row = grid.y;
        uint pos = step.x + row;
        if (head == 4u) {
            indexRawK[pos * 128u + i] = bfloat(indexQK[row * 640u + 512u + i]);
            return;
        }
        threadgroup float sums[4], src[128];
        float x = indexQK[row * 640u + head * 128u + i];
        float inv = rsqrt(reduce128(x * x, i, sums) / 128.f + 1e-6f);
        src[i] = roundBF(x * inv * float(qNorm[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y = src[i];
        if (i < 64u) {
            uint p = i & 31u;
            uint rPos = rotaryPosition(pos, p, dims, mropePos, row);
            float theta = float(rPos) * pow(1.e7f, -float(p) / 32.f);
            y = roundBF(y * cos(theta) + (i < 32u ? -1.f : 1.f) * src[i ^ 32u] * sin(theta));
        }
        indexQ[row * 512u + head * 128u + i] = y;
    }
    // Mean-pools each completed 4-token raw indexer K block, applies k_layernorm, and rotates at block-start position.
    kernel void qsaCompressBlocks(device const bfloat *indexRawK [[buffer(0)]],
                                  device const bfloat *kNorm [[buffer(1)]],
                                  device bfloat *indexCompressedK [[buffer(2)]],
                                  device const uint4 *allPositions [[buffer(3)]],
                                  constant uint4 &dims [[buffer(11)]],
                                  constant uint2 &step [[buffer(12)]],
                                  uint i [[thread_index_in_threadgroup]]) {
        uint firstBlock = step.x >> 2;
        uint endBlock = (step.x + step.y) >> 2;
        threadgroup float sums[4], src[128];
        for (uint b = firstBlock; b < endBlock; ++b) {
            uint base = b * 4u;
            float m = float(indexRawK[(base + 0u) * 128u + i]) + float(indexRawK[(base + 1u) * 128u + i])
                    + float(indexRawK[(base + 2u) * 128u + i]) + float(indexRawK[(base + 3u) * 128u + i]);
            float x = roundBF(m * 0.25f);
            float inv = rsqrt(reduce128(x * x, i, sums) / 128.f + 1e-6f);
            src[i] = roundBF(x * inv * float(kNorm[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = src[i];
            if (i < 64u) {
                uint p = i & 31u;
                uint rPos = dims.x != 0u ? allPositions[base][mropeAxis(p)] : base;
                float theta = float(rPos) * pow(1.e7f, -float(p) / 32.f);
                y = roundBF(y * cos(theta) + (i < 32u ? -1.f : 1.f) * src[i ^ 32u] * sin(theta));
            }
            indexCompressedK[b * 128u + i] = bfloat(y);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    inline uint floatToSortableKey(float v) {
        uint u = as_type<uint>(v);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    inline uint reduce256Uint(uint v, uint t, threadgroup uint *sums) {
        uint partial = simd_sum(v);
        if ((t & 31u) == 0u) sums[t >> 5] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = simd_sum((t & 31u) < 8u ? sums[t & 31u] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return total;
    }
    // Scores all visible 4-token compressed blocks and selects the exact top-512 blocks when position >= 2048.
    kernel void qsaSelectBlocks(device const float *indexQ [[buffer(0)]],
                                device const bfloat4 *indexCompressedK [[buffer(1)]],
                                device uint *blockKeys [[buffer(2)]],
                                device uint *selectedBlocks [[buffer(3)]],
                                constant uint4 &dims [[buffer(11)]],
                                constant uint2 &step [[buffer(12)]],
                                uint3 grid [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]]) {
        uint position = step.x + grid.y;
        if (position < 2048u) return;
        uint visibleBlocks = (position + 1u) >> 2;
        uint maxBlocks = dims.x;
        device uint *keys = blockKeys + grid.y * maxBlocks;
        device uint *sel = selectedBlocks + grid.y * 512u;
        threadgroup float tq[512];
        tq[t] = indexQ[grid.y * 512u + t];
        tq[t + 256u] = indexQ[grid.y * 512u + t + 256u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg = t >> 5, lane = t & 31u;
        float invScale = rsqrt(128.f);
        for (uint b = sg; b < visibleBlocks; b += 8u) {
            float4 kv = float4(indexCompressedK[b * 32u + lane]);
            float d0 = simd_sum(dot(float4(tq[lane*4u], tq[lane*4u+1u], tq[lane*4u+2u], tq[lane*4u+3u]), kv));
            float d1 = simd_sum(dot(float4(tq[128u+lane*4u], tq[128u+lane*4u+1u], tq[128u+lane*4u+2u], tq[128u+lane*4u+3u]), kv));
            float d2 = simd_sum(dot(float4(tq[256u+lane*4u], tq[256u+lane*4u+1u], tq[256u+lane*4u+2u], tq[256u+lane*4u+3u]), kv));
            float d3 = simd_sum(dot(float4(tq[384u+lane*4u], tq[384u+lane*4u+1u], tq[384u+lane*4u+2u], tq[384u+lane*4u+3u]), kv));
            if (lane == 0u) {
                float sc = (max(d0, 0.f) + max(d1, 0.f) + max(d2, 0.f) + max(d3, 0.f)) * invScale;
                keys[b] = floatToSortableKey(sc);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup uint sgSums[8];
        uint lo = 0u, hi = 0xFFFFFFFFu;
        for (uint iter = 0; iter < 32u; ++iter) {
            uint mid = lo + ((hi - lo) >> 1) + ((hi - lo) & 1u);
            uint localGe = 0u;
            for (uint b = t; b < visibleBlocks; b += 256u) {
                if (keys[b] >= mid) localGe++;
            }
            uint totalGe = reduce256Uint(localGe, t, sgSums);
            if (totalGe >= 512u) lo = mid;
            else hi = mid - 1u;
        }
        uint thresh = lo;
        threadgroup uint emitted;
        if (t == 0u) emitted = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0; pass < 2u; ++pass) {
            for (uint base = 0; base < visibleBlocks; base += 256u) {
                uint b = base + t;
                uint match = (b < visibleBlocks && (pass == 0u ? (keys[b] > thresh) : (keys[b] == thresh))) ? 1u : 0u;
                uint localRank = simd_prefix_exclusive_sum(match);
                uint sgCount = simd_sum(match);
                if (lane == 0u) sgSums[sg] = sgCount;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint sgBase = 0u;
                for (uint s = 0; s < sg; ++s) sgBase += sgSums[s];
                uint outIdx = emitted + sgBase + localRank;
                if (match && outIdx < 512u) sel[outIdx] = b;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0u) {
                    uint chunkTotal = 0u;
                    for (uint s = 0; s < 8u; ++s) chunkTotal += sgSums[s];
                    emitted = min(512u, emitted + chunkTotal);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (emitted >= 512u) break;
            }
            if (emitted >= 512u) break;
        }
    }
    kernel void pleGate(device const float *key [[buffer(0)]], device const float *query [[buffer(1)]],
                        device const float *value [[buffer(2)]], device float *gated [[buffer(3)]],
                        uint3 grid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        key += grid.y * 8192; query += grid.y * 8192; value += grid.y * 2048; gated += grid.y * 8192;
        threadgroup float sums[8];
        float partial=0;
        for (uint j=h*2048+t;j<(h+1)*2048;j+=256) partial+=roundBF(key[j]*query[j]);
        float score=roundBF(roundBF(reduce256(partial,t,sums))/roundBF(sqrt(2048.f)));
        float gate=roundBF(logistic(sign(score)*sqrt(max(abs(score),1e-6f))));
        for(uint j=t;j<2048;j+=256) gated[2048*h+j]=roundBF(value[j]*gate);
    }
    kernel void pleAdd(device float *hidden [[buffer(0)]], device const float *gated [[buffer(1)]],
                       device const float *filtered [[buffer(2)]], uint3 grid [[thread_position_in_grid]]) {
        uint i = grid.x;
        hidden += grid.y * 8192; gated += grid.y * 8192; filtered += grid.y * 8192;
        hidden[i]=roundBF(hidden[i]+roundBF(gated[i]+filtered[i]));
    }
    """
}
#endif
