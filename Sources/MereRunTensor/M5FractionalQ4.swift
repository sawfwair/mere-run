#if os(macOS)
import MLX
import MLXFast

/// Preserve each original group and FP16 grid. Toggle the sign bit of both
/// nibbles so a target projection can multiply INT8 by signed INT4 directly.
/// For either input type the new code is q - 8, so add 8 to the offset in FP32.
/// A tile covers a whole DFlash block. Only the input is padded on partial tiles.
enum M5FractionalQ4 {
    static var isSupported: Bool {
        if #available(macOS 27.0, *) { return M5AffineQ4Verification.isSupported }
        return false
    }

    /// Store a 256-input slice of adjacent outputs together. A SIMD group
    /// then reads contiguous weights for each step along K. This permutes
    /// bytes once at load time, preserving the two nibbles in each byte.
    static func weightPanels(_ packed: MLXArray) -> MLXArray {
        let outputs = packed.dim(0), groups = packed.dim(1) / 128
        let panel = outputs.isMultiple(of: 64) ? 64 : 32
        return (packed ^ UInt8(0x88))
            .reshaped(outputs / panel, panel, groups, 128)
            .transposed(0, 2, 1, 3).contiguous().reshaped(packed.shape)
    }

    static let metalHeader = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        """

    private static let prepare = MLXFast.metalKernel(
        name: "mere_m5_fractional4_prepare_v2", inputNames: ["x"],
        outputNames: ["values", "sums", "steps"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint group = simdgroup_index_in_threadgroup;
            const bool valid = row < x_shape[0];
            constexpr uint G = K / 256;
            using Element = conditional_t<Quantize, int8_t, bfloat>;
            threadgroup float partial[8];
            float step = 1;
            if (Quantize && valid) {
                float peak = 0;
                for (uint i = t; i < K; i += 256)
                    peak = max(peak, abs(float(x[row * K + i])));
                peak = simd_max(peak);
                if (lane == 0) partial[group] = peak;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                peak = simd_max(lane < 8 ? partial[lane] : 0.0f);
                step = float(half(max(peak / 127.0f, 0x1p-24f)));
            }
            if (valid && t == 0) steps[row] = step;
            for (uint g = group; g < G; g += 8) {
                float sum = 0;
                for (uint j = 0; j < 256; j += 32) {
                    const uint i = row * K + g * 256 + j + lane;
                    float v = valid ? float(x[i]) : 0;
                    if (Quantize) v = clamp(rint(v / step), -127.0f, 127.0f);
                    values[i] = Element(v);
                    sum += v;
                }
                sum = simd_sum(sum);
                if (lane == 0) sums[row * G + g] = sum;
            }
            """,
        ensureRowContiguous: true
    )

    private static let multiply = MLXFast.metalKernel(
        name: "mere_m5_fractional4_matmul_v2",
        inputNames: ["weights", "values", "scales", "offsets", "sums", "steps"],
        outputNames: ["y"],
        source: """
            constexpr int G = K / 256, E = Rows * Columns / (32 * Teams);
            using Element = conditional_t<Quantize, int8_t, bfloat>;
            using Product = conditional_t<Quantize, int32_t, float>;
            const int col = threadgroup_position_in_grid.x * Columns;
            const int row = threadgroup_position_in_grid.y * Rows;
            const int split = simdgroup_index_in_threadgroup / Teams;
            const int lane = thread_index_in_simdgroup;
            constexpr auto descriptor = matmul2d_descriptor(
                Rows, Columns, 256, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<descriptor, execution_simdgroups<Teams>> op;
            // Tensor extents count elements. The base of B advances in bytes.
            tensor<device Element, dextents<int, 2>, tensor_inline> a(
                const_cast<device Element*>(values) + row * K, dextents<int, 2>(K, Rows));
            constexpr int Panel = N % 64 == 0 ? 64 : 32;
            const int base = (col / Panel) * Panel * (K / 2);
            tensor<device int4b_format, dextents<int, 2>, tensor_inline> b(
                const_cast<device uchar*>(weights) + base, dextents<int, 2>(256, G * Panel));
            auto ax = a.template slice<256, Rows>(0, 0);
            auto bw = b.slice<256, Columns>(0, 0);
            auto product = op.template get_destination_cooperative_tensor<decltype(ax), decltype(bw), Product>();
            float total[E] = {};
            for (int g = split * G / Splits; g < (split + 1) * G / Splits; ++g) {
                auto lhs = a.template slice<256, Rows>(g * 256, 0);
                auto rhs = b.slice<256, Columns>(0, g * Panel + col % Panel);
                op.run(lhs, rhs, product);
                for (int i = 0; i < E; ++i) {
                    const auto p = product.get_multidimensional_index(i);
                    const int meta = g * N + col + p[0];
                    // Sum x * (q + offset) before scaling. Integer products and
                    // 256-element INT8 sums are represented exactly in FP32.
                    total[i] += float(scales[meta]) * (product[i]
                        + (float(offsets[meta]) + 8.0f) * sums[(row + p[1]) * G + g]);
                }
            }
            // More than one K split only occurs for single-SIMD tiles.
            threadgroup float tmp[(Splits == 1 ? 1 : Splits - 1) * E * 32];
            if (Splits > 1) {
                if (split > 0)
                    for (int i = 0; i < E; ++i) tmp[((split - 1) * E + i) * 32 + lane] = total[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (split == 0)
                    for (int j = 0; j < Splits - 1; ++j)
                        for (int i = 0; i < E; ++i) total[i] += tmp[(j * E + i) * 32 + lane];
            }
            if (split == 0) {
                for (int i = 0; i < E; ++i) {
                    const auto p = product.get_multidimensional_index(i);
                    const int outRow = row + p[1];
                    if (outRow < steps_shape[0])
                        y[outRow * N + col + p[0]] = bfloat(total[i] * steps[outRow]);
                }
            }
            """,
        header: metalHeader,
        ensureRowContiguous: true
    )

    struct Input {
        let values: MLXArray
        let sums: MLXArray
        let steps: MLXArray

        init(_ x: MLXArray, quantize: Bool) {
            let k = x.dim(-1), rows = x.size / k
            let padded = rows <= 16 ? 16 : (rows + 31) / 32 * 32
            let parts = prepare(
                [x.reshaped(rows, k)], template: [("K", k), ("Quantize", quantize)],
                grid: (padded * 256, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[padded, k], [padded, k / 256], [rows]],
                outputDTypes: [quantize ? .int8 : .bfloat16, .float32, .float32]
            )
            values = parts[0]
            sums = parts[1]
            steps = parts[2]
        }

        func projected(weight: MLXArray, scales: MLXArray, offsets: MLXArray) -> MLXArray {
            let n = weight.dim(0), k = values.dim(1)
            // Use two SIMD groups for a 32x64 prefill tile. For a verification
            // block split K across groups to keep narrow projections occupied.
            let prefill = steps.dim(0) > 16
            let large = prefill && n.isMultiple(of: 64) && n > 1024
            let rows = large ? 32 : 16
            let teams = large ? 2 : 1
            let tiles = values.dim(0) / rows
            let columns = n.isMultiple(of: 64) && (large || n > 65536 || k <= 4096 || n <= 1024) ? 64 : 32
            let splits = prefill || n > 65536 ? 1 : (k > 8192 || n <= 1024 ? 4 : 2)
            let threads = 32 * teams * splits
            return multiply(
                [weight, values, scales, offsets, sums, steps],
                template: [("K", k), ("N", n), ("Columns", columns), ("Splits", splits),
                           ("Rows", rows), ("Teams", teams), ("Quantize", values.dtype == .int8)],
                grid: (n / columns * threads, tiles, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[steps.dim(0), n]], outputDTypes: [.bfloat16]
            )[0]
        }
    }
}
#endif
