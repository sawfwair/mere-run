#if os(macOS)
extension LFM3Metal {
    static let operators = """
    struct Node { uint id, depth, visible; };

    inline float rms(half4 a, half4 b, threadgroup float *sums, uint warp, uint lane) {
        float4 x = float4(a), y = float4(b);
        float partial = simd_sum(dot(x, x) + dot(y, y));
        if (lane == 0) sums[warp] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum(lane < 8 ? sums[lane] : 0.0f);
        return precise::rsqrt(total * (1.0f / 2048) + 1e-5f);
    }

    // Each sublayer leaves both the unnormalized residual and the normalized
    // input to its successor. A tap copies the residual before normalization.
    kernel void residual_norm(const device half4 *input, device half4 *hidden,
                              const device half4 *post, const device half4 *norm,
                              device half4 *output, device half4 *features,
                              const device Node *nodes, constant uint2& args,
                              uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                              uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sums[16];
        uint index = row * 512 + t;
        uint src = args.x == 3 ? nodes[row].id * 512 + t : index;
        half4 a = input[src], b = input[src + 256];
        if (args.x == 1) {
            float scale = rms(a, b, sums, warp, lane);
            a = half4(float4(a) * scale * float4(post[t]));
            b = half4(float4(b) * scale * float4(post[t + 256]));
        }
        if (args.x == 1 || args.x == 2) {
            a += hidden[index];
            b += hidden[index + 256];
        }
        if (args.x != 0) {
            hidden[index] = a;
            hidden[index + 256] = b;
        }
        if (args.y < 5) {
            uint at = (row * 5 + args.y) * 512 + t;
            features[at] = a;
            features[at + 256] = b;
        }
        float scale = rms(a, b, sums + 8, warp, lane);
        output[index] = half4(float4(a) * scale * float4(norm[t]));
        output[index + 256] = half4(float4(b) * scale * float4(norm[t + 256]));
    }

    kernel void silu_gate(const device half4 *streams, device half4 *result, constant uint& width,
                          uint2 xy [[thread_position_in_grid]]) {
        uint at = xy.y * width + xy.x;
        half4 gate = streams[at + xy.y * width];
        half4 up = streams[at + (xy.y + 1) * width];
        half4 s = half4(1.0f / (1.0f + fast::exp(-float4(gate))));
        result[at] = (gate * s) * up;
    }

    // The convolution history has six committed rows followed by one
    // tentative B*x per node. Never read another thread's speculative write.
    kernel void short_conv(const device half *streams, const device half *weights,
                           device half *history, const device uint *windows, device half *result,
                           uint2 xy [[thread_position_in_grid]]) {
        uint d = xy.x, row = xy.y, pos = row * 6144 + d;
        half bx = streams[pos] * streams[pos + 4096];
        history[(6 + row) * 2048 + d] = bx;
        float value = 0.0f;
        for (uint i = 0; i < 6; ++i) {
            uint idx = windows[row * 7 + i];
            uint at = (idx - 6) * 6144 + d;
            half x = idx < 6 ? history[idx * 2048 + d] : streams[at] * streams[at + 4096];
            value += float(x) * float(weights[d * 7 + i]);
        }
        value += float(bx) * float(weights[d * 7 + 6]);
        result[row * 2048 + d] = half(value) * streams[pos + 2048];
    }

    // Parents precede children, so selected source rows never precede their
    // destination. A lane owns its column throughout the in-place compaction.
    kernel void commit_rows(device half4 *history, const device uint *path, constant uint2& args,
                            uint d [[thread_position_in_grid]]) {
        uint n = args.x, prefix = args.y;
        if (prefix == UINT_MAX) {
            for (uint i = 0; i < 6; ++i) {
                uint src = n + i < 6 ? n + i : 6 + path[n + i - 6];
                history[i * 512 + d] = history[src * 512 + d];
            }
        } else {
            for (uint i = 0; i < n; ++i)
                history[(prefix + i) * 256 + d] = history[(prefix + path[i]) * 256 + d];
        }
    }

    kernel void gather_taps(const device half4 *features, const device uint *path, device half4 *selected,
                            uint2 xy [[thread_position_in_grid]]) {
        selected[xy.y * 2560 + xy.x] = features[path[xy.y] * 2560 + xy.x];
    }

    kernel void tied_head(device half *x, device half *embedding, device float *scores,
                          constant uint& width, uint group [[threadgroup_position_in_grid]]) {
        using Product = matmul2d<matmul2d_descriptor(16, 32, 2048, false, true, false,
            matmul2d_descriptor::mode::multiply), execution_simdgroups<1>>;
        Product op;
        tensor<device half, dextents<int, 2>, tensor_inline> rows(x, dextents<int, 2>(2048, 16));
        tensor<device half, dextents<int, 2>, tensor_inline> weights(
            embedding + group * 32 * 2048, dextents<int, 2>(2048, 32));
        auto a = rows.slice(0, 0), b = weights.slice(0, 0);
        auto result = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
        op.run(a, b, result);
        for (ushort i = 0; i < result.get_capacity(); ++i) {
            auto pos = result.get_multidimensional_index(i);
            scores[pos[1] * width + group * 32 + pos[0]] = float(half(result[i]));
        }
    }
    """
}
#endif
