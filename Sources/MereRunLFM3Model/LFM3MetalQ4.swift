#if os(macOS)
import Foundation
import Metal
import MLX

/// Q4_0 has one signed scale per 32 weights and a fixed zero point of 8.
/// Each lane reads four words in the order needed by its cooperative
/// operand. Packing once keeps the verification loop free of gathers.
struct LFM3MetalQ4 {
    let packed: MLXArray
    let scales: MLXArray
    let outputs: Int

    static var supported: Bool { hasTensorCores && Device.defaultDevice().deviceType == .gpu }

    private static let hasTensorCores: Bool = {
        guard #available(macOS 26, *) else { return false }
        return MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true
    }()

    /// The shortlist is only a proposal distribution. Symmetric quantization
    /// lets it reuse the same matrix kernel as the two QAD networks.
    init(shortlist: MLXArray) {
        let rows = shortlist.dim(0)
        let values = Self.compress([shortlist], grid: (rows * 2048, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 256], [rows, 64]], outputDTypes: [.uint32, .float16])
        self.init(weight: values[0], scales: values[1])
    }

    private static let compress = MLXFast.metalKernel(
        name: "mere_lfm3_shortlist", inputNames: ["x"], outputNames: ["codes", "scales"],
        source: """
            const uint pos = thread_position_in_grid.x;
            const ushort lane = thread_index_in_simdgroup;
            float a = float(x[pos]);
            float peak = simd_max(abs(a));
            ushort first = simd_min(ushort(abs(a) == peak ? lane : 31));
            half d = half(simd_shuffle(a, first) * -0.125f);
            float q = d == 0.0h ? 0.0f : rint(a / float(d));
            uint word = uint(clamp(q + 8.0f, 0.0f, 15.0f)) << (4 * (lane % 8));
            word |= simd_shuffle_xor(word, 1);
            word |= simd_shuffle_xor(word, 2);
            word |= simd_shuffle_xor(word, 4);
            if (lane % 8 == 0) codes[pos / 8] = word;
            if (lane == 0) scales[pos / 32] = d;
            """, header: header, ensureRowContiguous: true
    )

    init(weight: MLXArray, scales: MLXArray) {
        outputs = weight.dim(0)
        let tiles = (outputs + 31) / 32, steps = weight.dim(1) / 4
        let padding = tiles * 32 - outputs
        let scales = padding == 0 ? scales : padded(scales, widths: [[0, padding], [0, 0]])
        self.packed = Self.pack([weight], grid: (32 * tiles, steps, 1), threadGroup: (32, 1, 1),
            outputShapes: [[tiles, steps, 32, 4]], outputDTypes: [.uint32])[0]
        self.scales = contiguous(scales.reshaped(tiles, 32, steps).transposed(0, 2, 1))
        MLX.eval(packed, self.scales)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let splits = input.dim(0) > 64 || outputs >= 12_288 ? 1 : (outputs >= 3072 ? 4 : 8)
        let result = project(input, splits: splits)
        return result.dim(-1) == outputs ? result : result[0..., 0..<outputs]
    }

    func project(_ input: MLXArray, splits: Int) -> MLXArray {
        let tiles = packed.dim(0)
        let rows = input.dim(0)
        return Self.kernel([input, packed, scales],
            template: [("Splits", splits)],
            grid: (tiles * 32 * splits, (rows + 15) / 16, 1),
            threadGroup: (32 * splits, 1, 1),
            outputShapes: [[rows, tiles * 32]], outputDTypes: [.float16])[0]
    }

    private static let header = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        using Q4Product = matmul2d<matmul2d_descriptor(
            16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<1>>;
        """

    private static let pack = MLXFast.metalKernel(
        name: "mere_lfm3_q4_pack", inputNames: ["w"], outputNames: ["out"],
        source: """
            const uint tile = threadgroup_position_in_grid.x;
            const uint step = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const uint width = w_shape[1];
            Q4Product op;
            auto rhs = op.template get_right_input_cooperative_tensor<half, half, float>();
            uint4 words = 0;
            #pragma unroll
            for (ushort i = 0; i < rhs.get_capacity(); ++i) {
                auto idx = rhs.get_multidimensional_index(i);
                uint row = tile * 32 + idx[1];
                uint word = row < uint(w_shape[0]) ? w[row * width + step * 4 + idx[0] / 8] : 0u;
                uint code = (word >> (4 * (idx[0] % 8))) & 15;
                words[i / 8] |= code << (16 * (i & 1) + 4 * ((i / 2) % 4));
            }
            reinterpret_cast<device uint4*>(out)[(tile * (width / 4) + step) * 32 + lane] = words;
            """, header: header, ensureRowContiguous: true
    )

    private static let kernel = MLXFast.metalKernel(
        name: "mere_lfm3_q4_matmul", inputNames: ["x", "packed", "scales"], outputNames: ["y"],
        source: kernelBody, header: header, ensureRowContiguous: true
    )

    private static let kernelBody = """
            const int k = x_shape[1], steps = k / 32, width = packed_shape[0] * 32;
            const int tile = threadgroup_position_in_grid.x;
            const int row = threadgroup_position_in_grid.y * 16;
            const int active = min(16, int(x_shape[0]) - row);
            const int lane = thread_index_in_simdgroup, split = simdgroup_index_in_threadgroup;
            const device uint4* words = reinterpret_cast<const device uint4*>(packed) + tile * steps * 32 + lane;
            const device half* scale = scales + tile * steps * 32;
            Q4Product op;
            tensor<device half, dextents<int, 2>, tensor_inline> a(
                const_cast<device half*>(x + row * k), dextents<int, 2>(k, active));
            auto part = a.slice(0, 0);
            auto rhs = op.template get_right_input_cooperative_tensor<half, half, float>();
            auto dot = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(part)>, metal::remove_addrspace_t<decltype(rhs)>, float>();
            thread half2* pairs = reinterpret_cast<thread half2*>(&rhs[0]);
            float acc[16] = {};
            for (int step = split * steps / Splits; step < (split + 1) * steps / Splits; ++step) {
                uint4 codes = words[step * 32];
                #pragma unroll
                for (ushort i = 0; i < 16; ++i) {
                    uint bits = (codes[i / 4] >> (4 * (i % 4))) & 0x000f000f;
                    pairs[i] = as_type<half2>(bits | 0x64006400u) - half2(1032.0h);
                }
                auto lhs = a.slice(step * 32, 0);
                op.run(lhs, rhs, dot);
                #pragma unroll
                for (ushort i = 0; i < 16; ++i) {
                    uint col = dot.get_multidimensional_index(i)[0];
                    acc[i] = fma(dot[i], float(scale[step * 32 + col]), acc[i]);
                }
            }
            if constexpr (Splits > 1) {
                threadgroup float partial[Splits > 1 ? (Splits - 1) * 512 : 1];
                if (split != 0) for (int i = 0; i < 16; ++i)
                    partial[(split - 1) * 512 + i * 32 + lane] = acc[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (split != 0) return;
                for (int s = 0; s < Splits - 1; ++s)
                    for (int i = 0; i < 16; ++i) acc[i] += partial[s * 512 + i * 32 + lane];
            }
            for (ushort i = 0; i < 16; ++i) {
                auto idx = dot.get_multidimensional_index(i);
                if (int(idx[1]) < active)
                    y[(row + idx[1]) * width + tile * 32 + idx[0]] = half(acc[i]);
            }
            """

    // Prefill and verification share operand packing, arithmetic and
    // scale boundaries. The decode tiles use more parallel reductions.
    static var nativeSource: String {
        let variants = [("q4_logits", 1, "float"), ("q4_4", 4, "half"), ("q4_8", 8, "half"), ("q4_16", 16, "half")]
        return header + variants.map { name, splits, output in
            """

            kernel void \(name)(const device half *x, const device uint *packed, const device half *scales,
                device \(output) *y, constant int *sizes,
                uint2 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
                constexpr int Splits = \(splits);
                const int x_shape[] = {sizes[0], sizes[1]};
                const int packed_shape[] = {sizes[2]};
                \(kernelBody)
            }
            """
        }.joined(separator: "\n")
    }
}
#endif
