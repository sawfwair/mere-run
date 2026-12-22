#if os(macOS)
extension LFM3Metal {
    static let draft = """
    kernel void dynamic_conv(const device half4 *x, const device half4 *base, const device half *dynamic,
                             device half4 *out, constant uint& side, uint2 xy [[thread_position_in_grid]]) {
        uint d = xy.x, row = xy.y, pos = row * 512 + d;
        base += side * 1024 + d;
        dynamic += row * 512 + side * 256 + d / 4;
        half4 value = (base[0] + dynamic[0]) * x[pos];
        if (row > 0) value += (base[512] + dynamic[128]) * x[pos - 512];
        out[pos] = value;
    }

    // A threadgroup scores all 16 successors of one actual predecessor.
    // Both codebooks use target token IDs even when the draft is shortlisted.
    kernel void conditional(const device uint *indices, const device float *unary,
                            const device uint *vocab, const device Node *nodes, const device float4 *projected,
                            const device half4 *predecessors, const device half4 *successors,
                            device uint *ids, device float *scores,
                            uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint choice [[simdgroup_index_in_threadgroup]]) {
        uint level = g.y, prev = g.x;
        uint before = level ? vocab[indices[(level - 1) * 16 + prev]] : nodes[0].id;
        uint after = vocab[indices[level * 16 + choice]];
        float sum = 0;
        for (uint i = lane; i < 64; i += 32) {
            half4 p = half4(projected[(level + 1) * 64 + i]);
            half4 edge = (predecessors[before * 64 + i] * p) * successors[after * 64 + i];
            sum += dot(float4(edge), float4(1.0f));
        }
        threadgroup float next[16];
        float value = simd_sum(sum);
        if (lane == 0) {
            if (prev == 0) ids[level * 16 + choice] = after;
            next[choice] = float(half(value) + half(unary[level * 16 + choice]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (choice != 0) return;
        float result = lane < 16 ? next[lane] : -INFINITY;
        float maximum = simd_max(result);
        float total = simd_sum(fast::exp(result - maximum));
        if (lane < 16) scores[(level * 16 + prev) * 16 + lane] = result - maximum - log(total);
    }
    """
}
#endif
