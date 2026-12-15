#if os(macOS) && arch(arm64)
import Foundation

package enum NativeKVCachePrecision: UInt32, Sendable, Equatable, Hashable {
    case bf16 = 0
    case affine8 = 1
    case affine4 = 2

    package var bytesPerToken: Int {
        switch self {
        case .bf16: 2048
        case .affine8: 1088
        case .affine4: 576
        }
    }

    var rotaryKernelName: String {
        switch self {
        case .bf16: "rotary"
        case .affine8: "rotaryQ8"
        case .affine4: "rotaryQ4"
        }
    }

    var attendKernelName: String {
        switch self {
        case .bf16: "attendBF"
        case .affine8: "attendQ8"
        case .affine4: "attendQ4"
        }
    }
}

extension QwenMetalSource {
    static let quantizedKV = """
    // Inline group-64 affine quantization helper for 256-dim KV head (4 groups x 64 elements = 8 simdgroups).
    inline void quantizeHeadQ8(float val, device uchar *block, uint i,
                               threadgroup float *gMin, threadgroup float *gMax) {
        uint sg = i >> 5, lane = i & 31u, g = i >> 6;
        float sMin = simd_min(val), sMax = simd_max(val);
        if (lane == 0u) { gMin[sg] = sMin; gMax[sg] = sMax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lo = min(gMin[g * 2u], gMin[g * 2u + 1u]);
        float hi = max(gMax[g * 2u], gMax[g * 2u + 1u]);
        float range = hi - lo;
        float scale = range > 0.f ? (range / 255.f) : 0.f;
        float invScale = range > 0.f ? (255.f / range) : 0.f;
        uint code = uint(clamp(rint((val - lo) * invScale), 0.f, 255.f));
        block[i] = uchar(code);
        if ((i & 63u) == 0u) {
            device bfloat2 *meta = reinterpret_cast<device bfloat2 *>(block + 256u);
            meta[g] = bfloat2(bfloat(scale), bfloat(lo));
        }
    }
    inline void quantizeHeadQ4(float val, device uchar *block, uint i,
                               threadgroup float *gMin, threadgroup float *gMax) {
        uint sg = i >> 5, lane = i & 31u, g = i >> 6;
        float sMin = simd_min(val), sMax = simd_max(val);
        if (lane == 0u) { gMin[sg] = sMin; gMax[sg] = sMax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lo = min(gMin[g * 2u], gMin[g * 2u + 1u]);
        float hi = max(gMax[g * 2u], gMax[g * 2u + 1u]);
        float range = hi - lo;
        float scale = range > 0.f ? (range / 15.f) : 0.f;
        float invScale = range > 0.f ? (15.f / range) : 0.f;
        uint code = uint(clamp(rint((val - lo) * invScale), 0.f, 15.f));
        uint partner = simd_shuffle_xor(code, 1);
        if ((i & 1u) == 0u) block[i >> 1] = uchar(code | (partner << 4));
        if ((i & 63u) == 0u) {
            device bfloat2 *meta = reinterpret_cast<device bfloat2 *>(block + 128u);
            meta[g] = bfloat2(bfloat(scale), bfloat(lo));
        }
    }
    kernel void rotaryQ8(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device const ushort *qNorm [[buffer(3)]],
                         device const ushort *kNorm [[buffer(4)]], device float *rotated [[buffer(5)]],
                         device uchar *cache [[buffer(6)]], device const uint4 *mropePos [[buffer(7)]],
                         constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                         uint3 grid [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
        uint head = grid.x;
        q += grid.y * 8192u; k += grid.y * 512u; v += grid.y * 512u; rotated += grid.y * 4096u;
        uint position = step.x + grid.y;
        threadgroup float sums[8], src[256], gMin[8], gMax[8];
        bool query = head < 16u;
        uint kvHead = query ? 0u : (head - 16u);
        uint j = (query ? head : kvHead) * 256u + i;
        float x = query ? q[head * 512u + i] : k[j];
        float inv = rsqrt(reduce256(x * x, i, sums) / 256.f + 1e-6f);
        src[i] = roundBF(x * inv * bf(query ? qNorm[i] : kNorm[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y = src[i];
        if (i < 64u) {
            uint p = i & 31u;
            uint rPos = rotaryPosition(position, p, dims, mropePos, grid.y);
            float theta = float(rPos) * pow(1.e7f, -float(p) / 32.f);
            y = roundBF(y * cos(theta) + (i < 32u ? -1.f : 1.f) * src[i ^ 32u] * sin(theta));
        }
        if (query) {
            rotated[j] = y;
        } else {
            device uchar *tokBase = cache + ulong(position) * 1088ul;
            quantizeHeadQ8(y, tokBase + kvHead * 272u, i, gMin, gMax);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            quantizeHeadQ8(v[j], tokBase + (2u + kvHead) * 272u, i, gMin, gMax);
        }
    }
    kernel void rotaryQ4(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device const ushort *qNorm [[buffer(3)]],
                         device const ushort *kNorm [[buffer(4)]], device float *rotated [[buffer(5)]],
                         device uchar *cache [[buffer(6)]], device const uint4 *mropePos [[buffer(7)]],
                         constant uint4 &dims [[buffer(11)]], constant uint2 &step [[buffer(12)]],
                         uint3 grid [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
        uint head = grid.x;
        q += grid.y * 8192u; k += grid.y * 512u; v += grid.y * 512u; rotated += grid.y * 4096u;
        uint position = step.x + grid.y;
        threadgroup float sums[8], src[256], gMin[8], gMax[8];
        bool query = head < 16u;
        uint kvHead = query ? 0u : (head - 16u);
        uint j = (query ? head : kvHead) * 256u + i;
        float x = query ? q[head * 512u + i] : k[j];
        float inv = rsqrt(reduce256(x * x, i, sums) / 256.f + 1e-6f);
        src[i] = roundBF(x * inv * bf(query ? qNorm[i] : kNorm[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y = src[i];
        if (i < 64u) {
            uint p = i & 31u;
            uint rPos = rotaryPosition(position, p, dims, mropePos, grid.y);
            float theta = float(rPos) * pow(1.e7f, -float(p) / 32.f);
            y = roundBF(y * cos(theta) + (i < 32u ? -1.f : 1.f) * src[i ^ 32u] * sin(theta));
        }
        if (query) {
            rotated[j] = y;
        } else {
            device uchar *tokBase = cache + ulong(position) * 576ul;
            quantizeHeadQ4(y, tokBase + kvHead * 144u, i, gMin, gMax);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            quantizeHeadQ4(v[j], tokBase + (2u + kvHead) * 144u, i, gMin, gMax);
        }
    }
    kernel void attendQ8(device const float4 *rotated [[buffer(0)]], device const uchar *cache [[buffer(1)]],
                         device const float *q [[buffer(2)]], device bfloat *out [[buffer(3)]],
                         device const uint *selectedBlocks [[buffer(4)]],
                         constant uint2 &step [[buffer(12)]], uint3 grid [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        rotated += grid.y * 1024u; q += grid.y * 8192u; out += grid.y * 4096u;
        uint position = step.x + grid.y;
        threadgroup float weights[2056], sums[8];
        uint lane = t & 31u, kv = h >> 3;
        float4 q0 = rotated[h * 64u + lane], q1 = rotated[h * 64u + 32u + lane];
        bool sparse = position >= 2048u;
        device const uint *sel = selectedBlocks + grid.y * 512u;
        uint visible = position + 1u;
        uint tailStart = (visible >> 2) << 2;
        uint totalCount = sparse ? (2048u + (visible - tailStart)) : visible;
        float peak = -INFINITY;
        for (uint idx = t >> 5; idx < totalCount; idx += 8u) {
            uint s = sparse ? (idx < 2048u ? (sel[idx >> 2] * 4u + (idx & 3u)) : (tailStart + (idx - 2048u))) : idx;
            device const uchar *kb = cache + ulong(s) * 1088ul + ulong(kv) * 272ul;
            device const bfloat2 *km = reinterpret_cast<device const bfloat2 *>(kb + 256u);
            float2 m0 = float2(km[lane >> 4]), m1 = float2(km[2u + (lane >> 4)]);
            uchar4 c0 = reinterpret_cast<device const uchar4 *>(kb)[lane];
            uchar4 c1 = reinterpret_cast<device const uchar4 *>(kb + 128u)[lane];
            float dotQK = dot(q0, fma(float4(c0), m0.x, m0.y)) + dot(q1, fma(float4(c1), m1.x, m1.y));
            float score = simd_sum(dotQK) * 0.0625f;
            if (lane == 0u) weights[idx] = score;
            peak = max(peak, score);
        }
        if (lane == 0u) sums[t >> 5] = peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak = simd_max(lane < 8u ? sums[lane] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float denom = 0.f;
        for (uint idx = t; idx < totalCount; idx += 256u) {
            weights[idx] = exp(weights[idx] - peak);
            denom += weights[idx];
        }
        float total = reduce256(denom, t, sums);
        float value = 0.f;
        uint g = t >> 6;
        for (uint idx = 0u; idx < totalCount; ++idx) {
            uint s = sparse ? (idx < 2048u ? (sel[idx >> 2] * 4u + (idx & 3u)) : (tailStart + (idx - 2048u))) : idx;
            device const uchar *vb = cache + ulong(s) * 1088ul + ulong(2u + kv) * 272ul;
            float2 vm = float2(reinterpret_cast<device const bfloat2 *>(vb + 256u)[g]);
            value += weights[idx] * fma(float(vb[t]), vm.x, vm.y);
        }
        out[h * 256u + t] = bfloat(roundBF(roundBF(value / total) * roundBF(logistic(q[h * 512u + 256u + t]))));
    }
    kernel void attendQ4(device const float4 *rotated [[buffer(0)]], device const uchar *cache [[buffer(1)]],
                         device const float *q [[buffer(2)]], device bfloat *out [[buffer(3)]],
                         device const uint *selectedBlocks [[buffer(4)]],
                         constant uint2 &step [[buffer(12)]], uint3 grid [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
        uint h = grid.x;
        rotated += grid.y * 1024u; q += grid.y * 8192u; out += grid.y * 4096u;
        uint position = step.x + grid.y;
        threadgroup float weights[2056], sums[8];
        uint lane = t & 31u, kv = h >> 3;
        float4 q0 = rotated[h * 64u + lane], q1 = rotated[h * 64u + 32u + lane];
        bool sparse = position >= 2048u;
        device const uint *sel = selectedBlocks + grid.y * 512u;
        uint visible = position + 1u;
        uint tailStart = (visible >> 2) << 2;
        uint totalCount = sparse ? (2048u + (visible - tailStart)) : visible;
        float peak = -INFINITY;
        for (uint idx = t >> 5; idx < totalCount; idx += 8u) {
            uint s = sparse ? (idx < 2048u ? (sel[idx >> 2] * 4u + (idx & 3u)) : (tailStart + (idx - 2048u))) : idx;
            device const uchar *kb = cache + ulong(s) * 576ul + ulong(kv) * 144ul;
            device const bfloat2 *km = reinterpret_cast<device const bfloat2 *>(kb + 128u);
            float2 m0 = float2(km[lane >> 4]), m1 = float2(km[2u + (lane >> 4)]);
            ushort w0 = reinterpret_cast<device const ushort *>(kb)[lane];
            ushort w1 = reinterpret_cast<device const ushort *>(kb + 64u)[lane];
            float4 k0 = fma(float4(w0 & 15u, (w0 >> 4) & 15u, (w0 >> 8) & 15u, (w0 >> 12) & 15u), m0.x, m0.y);
            float4 k1 = fma(float4(w1 & 15u, (w1 >> 4) & 15u, (w1 >> 8) & 15u, (w1 >> 12) & 15u), m1.x, m1.y);
            float dotQK = dot(q0, k0) + dot(q1, k1);
            float score = simd_sum(dotQK) * 0.0625f;
            if (lane == 0u) weights[idx] = score;
            peak = max(peak, score);
        }
        if (lane == 0u) sums[t >> 5] = peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak = simd_max(lane < 8u ? sums[lane] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float denom = 0.f;
        for (uint idx = t; idx < totalCount; idx += 256u) {
            weights[idx] = exp(weights[idx] - peak);
            denom += weights[idx];
        }
        float total = reduce256(denom, t, sums);
        float value = 0.f;
        uint g = t >> 6, halfByte = t >> 1, odd = t & 1u;
        for (uint idx = 0u; idx < totalCount; ++idx) {
            uint s = sparse ? (idx < 2048u ? (sel[idx >> 2] * 4u + (idx & 3u)) : (tailStart + (idx - 2048u))) : idx;
            device const uchar *vb = cache + ulong(s) * 576ul + ulong(2u + kv) * 144ul;
            float2 vm = float2(reinterpret_cast<device const bfloat2 *>(vb + 128u)[g]);
            uint nib = odd ? (vb[halfByte] >> 4) : (vb[halfByte] & 15u);
            value += weights[idx] * fma(float(nib), vm.x, vm.y);
        }
        out[h * 256u + t] = bfloat(roundBF(roundBF(value / total) * roundBF(logistic(q[h * 512u + 256u + t]))));
    }
    // Multimodal embedding lookup: uses precomputed BF16 vision embeddings when mask[row] != 0.
    kernel void embedMultimodal(device const uint *packed [[buffer(0)]], device const ushort *scales [[buffer(1)]],
                                device const ushort *biases [[buffer(2)]], device float *hidden [[buffer(3)]],
                                device const bfloat *visionEmbeds [[buffer(4)]],
                                device const uchar *visionMask [[buffer(5)]],
                                constant uint *tokens [[buffer(10)]], uint3 grid [[thread_position_in_grid]]) {
        uint col = grid.x, row = grid.y;
        float v;
        if (visionMask[row] != 0u) {
            v = float(visionEmbeds[row * 2048u + col]);
        } else {
            uint id = tokens[row];
            uint word = packed[ulong(id) * 256ul + (col >> 3)];
            uint code = (word >> (4u * (col & 7u))) & 15u;
            uint g = id * 32u + (col >> 6);
            v = roundBF(float(code) * bf(scales[g]) + bf(biases[g]));
        }
        uint dst = row * 8192u + col;
        hidden[dst] = v;
        hidden[dst + 2048u] = v;
        hidden[dst + 4096u] = v;
        hidden[dst + 6144u] = v;
    }
    // Two-stage PEFT LoRA delta kernels: tmp[row, r] = x[row, :] @ A[r, :]^T; y += scale * tmp @ B^T.
    kernel void loraDownBF(device const bfloat *x [[buffer(0)]], device const float *a [[buffer(1)]],
                           device float *tmp [[buffer(2)]], constant uint4 &dims [[buffer(11)]],
                           uint3 grid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        uint r = grid.x, row = grid.y, inDim = dims.x, rank = dims.y;
        threadgroup float sums[8];
        float acc = 0.f;
        device const bfloat *xr = x + ulong(row) * inDim;
        device const float *ar = a + ulong(r) * inDim;
        for (uint k = t; k < inDim; k += 256u) acc += float(xr[k]) * ar[k];
        float total = reduce256(acc, t, sums);
        if (t == 0u) tmp[row * rank + r] = total;
    }
    kernel void loraDownF32(device const float *x [[buffer(0)]], device const float *a [[buffer(1)]],
                            device float *tmp [[buffer(2)]], constant uint4 &dims [[buffer(11)]],
                            uint3 grid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        uint r = grid.x, row = grid.y, inDim = dims.x, rank = dims.y;
        threadgroup float sums[8];
        float acc = 0.f;
        device const float *xr = x + ulong(row) * inDim;
        device const float *ar = a + ulong(r) * inDim;
        for (uint k = t; k < inDim; k += 256u) acc += xr[k] * ar[k];
        float total = reduce256(acc, t, sums);
        if (t == 0u) tmp[row * rank + r] = total;
    }
    kernel void loraUpAddF32(device const float *tmp [[buffer(0)]], device const float *b [[buffer(1)]],
                             device float *y [[buffer(2)]], constant uint4 &dims [[buffer(11)]],
                             uint3 grid [[thread_position_in_grid]]) {
        uint col = grid.x, row = grid.y;
        uint rank = dims.x, outDim = dims.y, outStride = dims.z;
        float scale = as_type<float>(dims.w);
        float acc = 0.f;
        device const float *tr = tmp + ulong(row) * rank;
        device const float *br = b + ulong(col) * rank;
        for (uint r = 0u; r < rank; ++r) acc += tr[r] * br[r];
        uint idx = row * outStride + col;
        y[idx] = roundBF(y[idx] + scale * acc);
    }
    """
}
#endif
