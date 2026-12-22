#if os(macOS)
import MLX

/// Sorted expert routes share one tile schedule between the two projections.
/// Only the current block of packed weights is decoded into threadgroup memory.
struct Inkling2ExpertPrefill {
    private static let schedule = MLXFast.metalKernel(
        name: "mererun_inkling2_expert_tiles",
        inputNames: ["ids"], outputNames: ["tiles"],
        source: """
            const uint expert = thread_position_in_grid.x;
            const uint rows = ids_shape[0];
            uint first = 0, end = rows;
            while (first < end) {
                const uint mid = (first + end) / 2;
                if (uint(ids[mid]) < expert) first = mid + 1;
                else end = mid;
            }
            threadgroup uint starts[129];
            starts[expert] = first;
            if (expert == 127) starts[128] = rows;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            end = starts[expert + 1];
            // Each expert adds at most one partial tile. Reserve one slot
            // per expert so no two writers can overlap, even for empty runs.
            uint tile = first / BM + expert;
            for (uint row = first; row < end; row += BM, ++tile) {
                tiles[3 * tile] = row;
                tiles[3 * tile + 1] = expert;
                tiles[3 * tile + 2] = min(uint(BM), end - row);
            }
            """
    )

    private static let project = MLXFast.metalKernel(
        name: "mererun_inkling2_tiled_expert_projection",
        inputNames: ["x", "w", "s", "tiles"], outputNames: ["y"],
        source: """
            constexpr uint threads = GROUPS * 32;
            constexpr uint stride = BK + 8;
            threadgroup bfloat block[BN * stride];
            const uint tile = threadgroup_position_in_grid.y;
            const uint col = threadgroup_position_in_grid.x * BN;
            const uint rows = x_shape[0];
            const uint base = tiles[tile * 3];
            const uint expert = tiles[tile * 3 + 1];
            const uint count = tiles[tile * 3 + 2];
            if (count == 0) return;
            // Shift the final read back into the input buffer. The store
            // below discards every row outside this expert's assigned tile.
            const uint start = min(base, rows - uint(BM));
            const uint tid = thread_index_in_threadgroup;
            auto a = tensor(const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(x)) + start * K,
                            dextents<int, 2>{K, BM}, array<int, 2>{1, K});
            tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> b(
                block, dextents<int, 2>{BK, BN}, array<int, 2>{1, stride});
            constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<GROUPS>> op;
            auto av = a.template slice<BK, BM>(0, 0);
            auto bv = b.template slice<BK, BN>(0, 0);
            auto acc = op.template get_destination_cooperative_tensor<decltype(av), decltype(bv), float>();
            for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            for (uint step = 0; step < K; step += BK) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint i = 0; i < BN * BK / 8 / threads; ++i) {
                    const uint offset = (i * threads + tid) * 8;
                    const uint r = offset / BK, c = offset % BK;
                    const uint idx = ((expert * N + col + r) * K + step + c);
                    if constexpr (NVFP4) {
                        // Fold the FP4 exponent bias into the E4M3 scale before the
                        // product, following Apple's fp_quantized_nax.h (MIT).
                        const uint word = w[idx / 8];
                        const float scale = float(as_type<half>(inkling_scale_table[s[idx / 16]])) * 16384.0f;
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const uint pair = word >> (4 * j);
                            const half2 value = as_type<half2>(((pair & 0x70007u) << 9) | ((pair & 0x80008u) << 12));
                            const float2 scaled = float2(value) * scale;
                            block[r * stride + c + j] = bfloat(scaled.x);
                            block[r * stride + c + j + 4] = bfloat(scaled.y);
                        }
                    } else {
                        const uint exponent = s[idx / 32];
                        const float scale = as_type<float>(exponent == 0 ? 0x400000u : exponent << 23);
                        const auto codes = reinterpret_cast<const device uchar*>(w);
                        #pragma unroll
                        for (uint j = 0; j < 8; ++j) {
                            block[r * stride + c + j] = bfloat(float(as_type<half>(inkling_scale_table[codes[idx + j]])) * scale);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto ax = a.template slice<BK, BM>(step, 0);
                op.run(ax, bv, acc);
            }
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                const auto coord = acc.get_multidimensional_index(i);
                const uint row = start + coord[1];
                if (row >= base && row < base + count) y[row * N + col + coord[0]] = OUT(float(acc[i]));
            }
            """,
        header: """
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal;
            using namespace mpp::tensor_ops;
            \(Inkling2ExpertEpilogues.scaleTable)
            """
    )

    private static let rows = 32
    private static let columns = 64
    private static let groups = 4
    private let tiles: MLXArray

    init(sorted: MLXArray) {
        let count = (sorted.size - 1) / Self.rows + 128
        tiles = Self.schedule([sorted], template: [("BM", Self.rows)], grid: (128, 1, 1), threadGroup: (128, 1, 1),
                              outputShapes: [[count, 3]], outputDTypes: [.uint32], initValue: 0)[0]
    }

    func apply(_ input: MLXArray, _ projection: Inkling2PackedExperts.Projection) -> MLXArray {
        let k = input.dim(-1), n = projection.packed.dim(-2)
        let nvfp4 = projection.expertScales != nil
        // The activation and reduction kernels apply NVFP4 outer scales
        // before rounding. MXFP8 has no outer scale.
        let output: DType = nvfp4 ? .float32 : .bfloat16
        let threads = 32 * Self.groups
        return Self.project(
            [input, projection.packed, projection.scales, tiles],
            template: [("K", k), ("N", n), ("BM", Self.rows), ("BN", Self.columns), ("BK", 64),
                       ("GROUPS", Self.groups), ("NVFP4", nvfp4), ("OUT", output)],
            grid: (n / Self.columns * threads, tiles.dim(0), 1), threadGroup: (threads, 1, 1),
            outputShapes: [[input.dim(0), 1, n]], outputDTypes: [output]
        )[0]
    }
}
#endif
