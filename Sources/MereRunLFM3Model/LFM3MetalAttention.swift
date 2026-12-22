#if os(macOS)
extension LFM3Metal {
    static let attention = """
    // Q/K weights are in split-half order. A lane normalizes four
    // components and rotates two pairs. Only the committed prefix plus
    // the current block are visible in time-major [T, K/V, 4, 128] storage.
    kernel void prepare_qkv(const device half2 *input, const device half2 *qNorm, const device half2 *kNorm,
                            const device float2 *freq, const device Node *nodes,
                            device half2 *queries, device half2 *kv, constant uint *args,
                            uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        uint prefix = args[0], offset = args[1], stride = args[2], block = args[3];
        bool context = stride == 5120;
        uint row = g.y;
        uint head = g.x;
        bool isKey = context || head >= 16;
        uint src = (row * stride + block) / 2 + head * 64 + lane;
        float2 a = float2(input[src]), b = float2(input[src + 32]);
        float scale = precise::rsqrt(simd_sum(dot(a, a) + dot(b, b)) / 128.0f + 1e-5f);
        const device half2 *weight = isKey ? kNorm : qNorm;
        a = float2(half2(a * scale * float2(weight[lane])));
        b = float2(half2(b * scale * float2(weight[lane + 32])));
        float position = float(offset + (context ? row : nodes[row].depth));
        float2 angle = position / freq[lane], c = cos(angle), s = sin(angle);
        half2 first = half2(a * c - b * s), second = half2(a * s + b * c);
        if (isKey) {
            uint dest = (prefix + row) * 512 + (head % 4) * 64 + lane;
            kv[dest] = first;
            kv[dest + 32] = second;
            kv[dest + 256] = input[src + 256];
            kv[dest + 288] = input[src + 288];
        } else {
            uint dest = (row * 16 + head) * 64 + lane;
            queries[dest] = first;
            queries[dest + 32] = second;
        }
    }

    // For long prefixes, process all queries against 128 committed keys
    // together. Each block stores its maximum, sum of masses and weighted
    // value sum. The tail and speculative rows stay in chronological order.
    kernel void attention_blocks(device half *query, device half *kv,
                                 device float *partials, constant uint *args,
                                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        uint prefix = args[0], rows = args[1], blocks = args[4];
        uint first = g.y * 128, head = g.x, column = (head / 4) * 128;
        using QK = matmul2d<matmul2d_descriptor(16, 128, 128, false, true, false,
            matmul2d_descriptor::mode::multiply), execution_simdgroups<1>>;
        using PV = matmul2d<matmul2d_descriptor(16, 128, 128, false, false, false,
            matmul2d_descriptor::mode::multiply), execution_simdgroups<1>>;
        tensor<device half, dextents<int, 2>, tensor_inline> q(query, dextents<int, 2>(2048, rows));
        tensor<device half, dextents<int, 2>, tensor_inline> cache(kv, dextents<int, 2>(1024, prefix + rows));
        auto a = q.slice(head * 128, 0), b = cache.slice(column, first);
        QK qk;
        auto dot = qk.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
        qk.run(a, b, dot);
        threadgroup float4 scores[16 * 32];
        threadgroup half4 weights[16 * 32];
        for (ushort i = 0; i < dot.get_capacity(); ++i) {
            auto pos = dot.get_multidimensional_index(i);
            reinterpret_cast<threadgroup float *>(scores)[pos[1] * 128 + pos[0]] = dot[i] * 0.08838834764831845f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0; row < rows; ++row) {
            float4 x = scores[row * 32 + lane];
            float peak = simd_max(max(max(x.x, x.y), max(x.z, x.w)));
            float4 e = fast::exp(x - peak);
            float total = simd_sum((e.x + e.y) + (e.z + e.w));
            weights[row * 32 + lane] = half4(e);
            if (lane == 0) {
                uint base = ((row * 16 + head) * blocks + g.y) * 132;
                partials[base] = peak;
                partials[base + 1] = total;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> p(
            reinterpret_cast<threadgroup half *>(weights), dextents<int, 2>(128, rows));
        auto left = p.slice(0, 0);
        auto right = cache.slice(512 + column, first);
        PV pv;
        auto value = pv.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        pv.run(left, right, value);
        for (ushort i = 0; i < value.get_capacity(); ++i) {
            auto pos = value.get_multidimensional_index(i);
            uint row = pos[1];
            uint base = ((row * 16 + head) * blocks + g.y) * 132;
            if (row < rows) partials[base + 4 + pos[0]] = value[i];
        }
    }

    kernel void attend(const device half4 *query, const device half4 *kv, const device half *streams,
                       const device Node *nodes, device half4 *out, const device float4 *blocks, constant uint *args,
                       uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint warp [[simdgroup_index_in_threadgroup]]) {
        uint prefix = args[0], stride = args[2], window = args[3];
        uint row = g.y, head = g.x, at = (row * 16 + head) * 32 + lane;
        uint mask = nodes[row].visible, depth = nodes[row].depth;
        uint start = window && prefix + depth + 1 > window ? prefix + depth + 1 - window : args[4] * 128;
        float4 q = float4(query[at]) * 0.08838834764831845f;
        float peak = -INFINITY, total = 0.0f;
        float4 sum = 0.0f;
        if (args[4]) {
            blocks += (row * 16 + head) * args[4] * 33;
            for (uint j = warp; j < args[4]; j += 8) {
                float2 s = blocks[j * 33].xy;
                float top = max(peak, s.x);
                float carry = fast::exp(peak - top), mass = fast::exp(s.x - top);
                total = total * carry + s.y * mass;
                sum = sum * carry + blocks[j * 33 + 1 + lane] * mass;
                peak = top;
            }
        }
        // Partition by logical position. Masking physical siblings without
        // closing their gaps changes the order of the FP32 reduction.
        uint end = prefix + popcount(mask);
        for (uint j = start + warp; j < end; j += 8) {
            uint token = j;
            if (j >= prefix && (mask & (mask + 1))) {
                uint bits = mask;
                for (uint i = prefix; i < j; ++i) bits &= bits - 1;
                token = prefix + ctz(bits);
            }
            uint base = token * 256 + (head / 4) * 32 + lane;
            float score = simd_sum(dot(q, float4(kv[base])));
            float top = max(peak, score);
            float carry = fast::exp(peak - top), mass = fast::exp(score - top);
            total = total * carry + mass;
            sum = sum * carry + float4(kv[base + 128]) * mass;
            peak = top;
        }
        threadgroup float4 partial[256];
        threadgroup float2 stats[8];
        partial[warp * 32 + lane] = sum;
        if (lane == 0) stats[warp] = float2(peak, total);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp != 0) return;
        float2 local = lane < 8 ? stats[lane] : float2(-INFINITY, 0.0f);
        float factor = fast::exp(local.x - simd_max(local.x));
        float denominator = simd_sum(factor * local.y);
        float4 value = 0.0f;
        #pragma unroll
        for (ushort i = 0; i < 8; ++i) value += partial[i * 32 + lane] * simd_broadcast(factor, i);
        half4 result = half4(value / denominator);
        if (stride != 3072) {
            float gate = float(streams[row * stride + 3072 + head]);
            result *= half(1.0f / (1.0f + fast::exp(-gate)));
        }
        out[at] = result;
    }
    """
}
#endif
