#if os(macOS)
import Foundation
import MLX
import MLXFast

/// Short, causal verification for the 32:2 grouped-query target. A query and
/// its 16 heads sharing one K/V head always reduce the same keys in the same
/// order. Neither later proposals nor the verification width change that order.
package enum M5GlimmerAttention {
    package static var isSupported: Bool { M5FractionalQ4.isSupported }

    package static func verify(
        queries: MLXArray, keys: MLXArray, values: MLXArray, window: Int?
    ) -> MLXArray? {
        let length = queries.dim(2)
        let count = keys.dim(2)
        guard (1...16).contains(length), isSupported, count >= length,
              queries.shape == [1, 32, length, 128], keys.shape == [1, 2, count, 128], values.shape == keys.shape,
              queries.dtype == .bfloat16, keys.dtype == .bfloat16, values.dtype == .bfloat16,
              window.map({ $0 >= 32 }) ?? true else { return nil }

        // MPP loads complete 32-key tiles. A very short raw prompt can cross
        // that boundary within a block. Handle the leading queries separately.
        let short = min(length, max(0, 31 - (count - length)))
        if short > 0 {
            var rows = (0..<short).map { index in
                let end = count - length + index + 1
                return MLXFast.scaledDotProductAttention(
                    queries: queries[0..., 0..., index..<(index + 1), 0...],
                    keys: keys[0..., 0..., ..<end, 0...],
                    values: values[0..., 0..., ..<end, 0...],
                    scale: 1 / sqrt(Float(128)), mask: .none
                )
            }
            if short < length {
                rows.append(tiledAttention(queries[0..., 0..., short..., 0...], keys, values, window: window ?? 0))
            }
            return concatenated(rows, axis: 2)
        }
        return tiledAttention(queries, keys, values, window: window ?? 0)
    }

    private static func tiledAttention(
        _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, window: Int
    ) -> MLXArray {
        let length = queries.dim(2)
        let splits = 16
        let parts = tiled(
            [queries.transposed(0, 2, 1, 3), keys, values],
            template: [("Window", window), ("Splits", splits)],
            grid: (32 * splits, 2, length), threadGroup: (32, 1, 1),
            outputShapes: [[length, 32, splits, 128], [length, 32, splits, 2]],
            outputDTypes: [.float32, .float32]
        )
        return reduce(
            parts, template: [("Splits", splits)],
            grid: (length * 32 * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, length, 32, 128]], outputDTypes: [.bfloat16]
        )[0].transposed(0, 2, 1, 3)
    }

    private static let tiled = MLXFast.metalKernel(
        name: "mere_m5_glimmer_gqa_partials_v1",
        inputNames: ["q", "k", "v"], outputNames: ["partial", "stats"],
        source: """
            constexpr float scale = 1.44269504089f * 0.08838834764831845f; // log2(e) / sqrt(128)
            const int split = threadgroup_position_in_grid.x;
            const int head = threadgroup_position_in_grid.y;
            const int t = threadgroup_position_in_grid.z;
            const int n = k_shape[2], end = n - q_shape[1] + t + 1;
            const int count = Window ? min(end, Window) : end;
            const int first = end - count;
            const int row = t * 32 + head * 16;

            using matrix = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
            matrix queries(const_cast<device bfloat*>(q) + row * 128, dextents<int, 2>(128, 16));
            matrix keys(const_cast<device bfloat*>(k) + head * n * 128, dextents<int, 2>(128, n));
            matrix values(const_cast<device bfloat*>(v) + head * n * 128, dextents<int, 2>(128, n));
            constexpr auto qkSpec = matmul2d_descriptor(
                16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto pvSpec = matmul2d_descriptor(
                16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<qkSpec, execution_simdgroup> qk;
            matmul2d<pvSpec, execution_simdgroup> pv;
            auto query = queries.slice<128, 16>(0, 0);
            auto key = keys.slice<128, 32>(0, 0);
            auto value = values.slice<128, 32>(0, 0);
            auto score = qk.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
            auto prob = pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto result = pv.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(prob)>, decltype(value), float>();
            for (int i = 0; i < 64; ++i) result[i] = 0;
            float2 runningMax(-INFINITY), runningSum(0.0f);
            for (int b = split * 32; b < count; b += Splits * 32) {
                // Anchor the tail tile to this query's last key. Mask its overlap
                // with an earlier tile, so we never read beyond the causal prefix.
                const int start = min(b, count - 32);
                auto kk = keys.slice<128, 32>(0, first + start);
                qk.run(query, kk, score);
                // On Apple10 these two fragments share the 16x32 layout.
                // Four lanes per head, with heads r and r + 8 in each lane.
                float2 maximum = runningMax;
                for (int i = 0; i < 16; ++i) {
                    const auto p = score.get_multidimensional_index(i);
                    const int r = p[1] >> 3;
                    score[i] = start + int(p[0]) < b ? -INFINITY : float(score[i]) * scale;
                    maximum[r] = max(maximum[r], float(score[i]));
                }
                maximum = max(maximum, simd_shuffle_xor(maximum, ushort(1)));
                maximum = max(maximum, simd_shuffle_xor(maximum, ushort(8)));
                const float2 adjust = fast::exp2(runningMax - maximum);
                float2 total(0.0f);
                for (int i = 0; i < 16; ++i) {
                    const auto p = score.get_multidimensional_index(i);
                    const int r = p[1] >> 3;
                    const float z = fast::exp2(float(score[i]) - maximum[r]);
                    total[r] += z;
                    prob[i] = bfloat(z);
                }
                total += simd_shuffle_xor(total, ushort(1));
                total += simd_shuffle_xor(total, ushort(8));
                runningSum = runningSum * adjust + total;
                runningMax = maximum;
                for (int i = 0; i < 64; ++i) {
                    const auto p = result.get_multidimensional_index(i);
                    result[i] = float(result[i]) * adjust[p[1] >> 3];
                }
                auto vv = values.slice<128, 32>(0, first + start);
                pv.run(prob, vv, result);
            }
            for (int i = 0; i < 64; ++i) {
                const auto p = result.get_multidimensional_index(i);
                const int index = (row + p[1]) * Splits + split;
                partial[128 * index + p[0]] = result[i];
                if (p[0] == 0) {
                    stats[2 * index] = runningMax[p[1] >> 3];
                    stats[2 * index + 1] = runningSum[p[1] >> 3];
                }
            }
            """,
        header: M5FractionalQ4.metalHeader, ensureRowContiguous: true
    )

    private static let reduce = MLXFast.metalKernel(
        name: "mere_m5_glimmer_gqa_reduce_v1",
        inputNames: ["partial", "stats"], outputNames: ["y"],
        source: """
            const int row = threadgroup_position_in_grid.x;
            const ushort lane = thread_index_in_simdgroup;
            const int start = row * Splits;
            const auto pairs = reinterpret_cast<const device float2*>(stats);
            const float2 entry = lane < Splits ? pairs[start + lane] : float2(-INFINITY, 0.0f);
            const float a = fast::exp2(entry.x - simd_max(entry.x));
            const float total = simd_sum(a * entry.y);
            float4 sum(0.0f);
            const auto chunks = reinterpret_cast<const device float4*>(partial);
            for (ushort j = 0; j < Splits; ++j)
                sum += chunks[32 * (start + j) + lane] * simd_shuffle(a, j);
            reinterpret_cast<device bfloat4*>(y)[32 * row + lane] = bfloat4(sum / total);
            """,
        ensureRowContiguous: true
    )
}
#endif
