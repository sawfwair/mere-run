import Foundation
import MLX
import MLXFast

/// The pinned MLX build uses regular NAX GEMM for FP8-derived BF16 activations
/// and SIMD-group F32 accumulation for NVFP4 on this GPU. Keep other devices
/// on their native MLX dispatch and limit the extra resident FP8 storage.
enum DecisionKernels {
    static var supported: Bool {
        #if os(macOS)
        if #available(macOS 26.2, *) {
            return Device.defaultDevice().deviceType == .gpu
                && GPU.deviceInfo().architecture == "applegpu_g17s"
                && Memory.memoryLimit >= 16 * 1_073_741_824
        }
        #endif
        return false
    }

    #if os(macOS)
    private static let header = "// MLX_INCLUDE_FP_QUANTIZED_HEADERS\n"

    /// The E4M3 constructor already saturates at ±448. Keep the division
    /// in F32 and round through the same format MLX uses for toFP8.
    private static let roundFP8 = MLXFast.metalKernel(
        name: "mere_decision_round_fp8",
        inputNames: ["x", "scale"], outputNames: ["y"],
        source: """
            const uint i = thread_position_in_grid.x;
            y[i] = bfloat16_t(fp8_e4m3(float(x[i]) / scale));
            """, header: header
    )

    static func fp8(_ x: MLXArray, scale: MLXArray) -> MLXArray {
        roundFP8([x, scale], grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
                 outputShapes: [x.shape], outputDTypes: [.bfloat16])[0]
    }

    static let rescale = compile(shapeless: true) { (x: MLXArray, scale: MLXArray) in
        (x.asType(.float32) * scale).asType(.bfloat16)
    }

    static let gatedProduct = compile(shapeless: true) { (gate: MLXArray, up: MLXArray) in
        gate * sigmoid(gate) * up
    }

    /// Match MLX's quantize-dequantize operation, including its division order.
    /// The low and high halves of a SIMD group have separate E4M3 scales.
    private static let roundNVFP4 = MLXFast.metalKernel(
        name: "mere_decision_round_nvfp4",
        inputNames: ["x", "amax"], outputNames: ["out"],
        source: """
            const uint i = thread_position_in_grid.x;
            const float v = float(x[i]);
            const bool low = thread_index_in_simdgroup < 16;
            const float left = simd_max(low ? abs(v) : 0.0f);
            const float right = simd_max(low ? 0.0f : abs(v));
            const float encode = 2688.0f / amax;
            const float block = float(fp8_e4m3(((low ? left : right) / 6.0f) * encode));
            const float scale = block == 0.0f ? 0.0f : encode / block;
            out[i] = bfloat16_t((block / encode) * float(fp4_e2m1(v * scale)));
            """, header: header
    )

    static func round(_ x: MLXArray, amax: MLXArray) -> MLXArray {
        roundNVFP4([x, amax], grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
                   outputShapes: [x.shape], outputDTypes: [.bfloat16])[0]
    }

    /// Two SIMD groups per 32x32 tile. Each lane loads exactly one packed
    /// 16-value group per K step. MLX's vector decoder folds an exact power
    /// of two into the group scale before the original BF16 staging step.
    /// Keeping the stock steel accumulator preserves its reduction order.
    private static let tileHeader = header + """
        template <int Rows>
        METAL_FUNC void decision_tile(
            const device bfloat16_t* x, const device uint* w,
            const device uchar* scales, float amax, device bfloat16_t* y,
            int m, int k, int n, int row, int col, int t, ushort group, ushort lane,
            threadgroup bfloat16_t* xs, threadgroup bfloat16_t* ws) {
            using namespace mlx::steel;
            constexpr int tile = 32, stride = tile + 8;
            constexpr int reads = Rows == 8 ? 4 : 8;
            BlockLoader<bfloat16_t, Rows, tile, stride, 1, 64, reads> a(x + row * k, k, xs, group, lane);
            BlockMMA<bfloat16_t, bfloat16_t, Rows, tile, tile, 1, 2, false, true, stride, stride> op(group, lane);
            const float factor = amax / 2688.0f;
            const int base = (col + t / 2) * (k / 16) + t % 2;
            threadgroup bfloat16_t* dst = ws + (t / 2) * stride + (t % 2) * 16;
            for (int step = 0; step < k; step += tile) {
                const int index = base + step / 16;
                const uint2 code = reinterpret_cast<const device uint2*>(w)[index];
                const float scale = fp4nv_scale_x16384(scales[index]) * factor;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (row + Rows <= m) a.load_unsafe();
                else a.load_safe(short2(tile, m - row));
                bfloat16_t values[16];
                fp4nv_decode8<bfloat16_t>(code.x, scale, values);
                fp4nv_decode8<bfloat16_t>(code.y, scale, values + 8);
                for (int j = 0; j < 16; ++j) dst[j] = values[j];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.mma(xs, ws);
                a.next();
            }
            if (row + Rows <= m) op.store_result(y + row * n + col, n);
            else op.store_result_safe(y + row * n + col, n, short2(tile, m - row));
        }
        """ + "\n"

    // Visit adjacent column groups together. The last tile can shrink to
    // eight or sixteen rows when just a few tokens remain.
    private static let projectNVFP4 = MLXFast.metalKernel(
        name: "mere_decision_project_nvfp4",
        inputNames: ["x", "w", "scales", "amax"], outputNames: ["y"],
        source: """
            const int m = x_shape[0], k = x_shape[1], n = w_shape[0];
            const int gx = threadgroup_position_in_grid.x, gy = threadgroup_position_in_grid.y;
            const int row = gx / WIDTH * 32, col = (gy * WIDTH + gx % WIDTH) * 32;
            threadgroup bfloat16_t xs[32 * 40], ws[32 * 40];
            const ushort group = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const int t = thread_index_in_threadgroup;
            if (m - row <= 8)
                decision_tile<8>(x, w, scales, amax, y, m, k, n, row, col, t, group, lane, xs, ws);
            else if (m - row <= 16)
                decision_tile<16>(x, w, scales, amax, y, m, k, n, row, col, t, group, lane, xs, ws);
            else
                decision_tile<32>(x, w, scales, amax, y, m, k, n, row, col, t, group, lane, xs, ws);
            """, header: tileHeader
    )

    static func project(_ x: MLXArray, weight: MLXArray, scales: MLXArray, amax: MLXArray) -> MLXArray {
        let rows = x.dim(0), columns = weight.dim(0)
        let width = columns.isMultiple(of: 256) ? 8 : 1
        return projectNVFP4(
            [x, weight, scales, amax], template: [("WIDTH", width)],
            grid: ((rows + 31) / 32 * width * 64, columns / 32 / width, 1),
            threadGroup: (64, 1, 1), outputShapes: [[rows, columns]], outputDTypes: [.bfloat16]
        )[0]
    }
    #endif
}
