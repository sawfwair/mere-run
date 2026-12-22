import MLX
import MLXFast

/// Global K/V use 32 values per group. Store four low-nibble-first code words
/// and one FP16 (scale, offset) pair. Keep batch, head and time axes intact so
/// a cache fork or speculative prefix can be committed without requantization.
package enum FractionalQ4Cache {
    package static func pack(_ x: MLXArray) -> MLXArray {
        let width = x.dim(3)
        let shape = [x.dim(0), x.dim(1), x.dim(2), width / 32 * 5]
        #if os(macOS)
        if Device.defaultDevice().deviceType == .gpu {
            return packKernel(
                [x], grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [shape], outputDTypes: [.uint32]
            )[0]
        }
        #endif
        let grouped = x.asType(.float32).reshaped(-1, 32)
        let lo = grouped.min(axis: -1, keepDims: true)
        let hi = grouped.max(axis: -1, keepDims: true)
        let span = MLX.where(hi .> lo, hi - lo, abs(hi))
        let step = maximum(span / 15, Float(0x1p-24)).asType(.float16)
        let offset = (lo / step.asType(.float32)).asType(.float16)
        let code = (grouped / step.asType(.float32) - offset.asType(.float32)).round()
        let digits = clip(code, min: 0, max: 15).asType(.uint32).reshaped(-1, 4, 8)
        let shifts = MLXArray((0..<8).map { UInt32($0 * 4) })
        let words = (digits << shifts).sum(axis: -1).asType(.uint32)
        let metadata = concatenated([step, offset], axis: -1).view(dtype: .uint32)
        return concatenated([words, metadata], axis: -1).reshaped(shape)
    }

    package static func unpack(_ packed: MLXArray) -> MLXArray {
        let shape = [packed.dim(0), packed.dim(1), packed.dim(2), packed.dim(3) / 5 * 32]
        #if os(macOS)
        if Device.defaultDevice().deviceType == .gpu {
            return unpackKernel(
                [packed], grid: (packed.size / 5 * 4, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [shape], outputDTypes: [.bfloat16]
            )[0]
        }
        #endif
        let groups = packed.reshaped(-1, 5)
        let meta = groups[0..., 4...].contiguous().view(dtype: .float16).asType(.float32)
        let codes = FractionalQ4.unpack(groups[0..., 0..<4].contiguous().view(dtype: .uint8))
        return ((codes + meta[0..., 1...]) * meta[0..., 0..<1]).reshaped(shape).asType(.bfloat16)
    }

    #if os(macOS)
    private static let packKernel = MLXFast.metalKernel(
        name: "mere_fractional4_pack_kv_v1", inputNames: ["x"], outputNames: ["words"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const float v = float(x[i]);
            const float lo = simd_min(v), hi = simd_max(v);
            const float span = hi > lo ? hi - lo : abs(hi);
            const half step = half(max(span / 15.0f, 0x1p-24f));
            const half offset = half(lo / float(step));
            const uint digit = uint(clamp(rint(v / float(step) - float(offset)), 0.0f, 15.0f));
            uint word = digit << ((lane % 8) * 4);
            for (uint delta = 1; delta <= 4; delta *= 2) word |= simd_shuffle_xor(word, delta);
            const uint base = (i / 32) * 5;
            if ((lane % 8) == 0) words[base + lane / 8] = word;
            if (lane == 0) words[base + 4] = as_type<uint>(half2(step, offset));
            """,
        ensureRowContiguous: true
    )

    private static let unpackKernel = MLXFast.metalKernel(
        name: "mere_fractional4_unpack_kv_v1", inputNames: ["kv"], outputNames: ["y"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint groups = kv_shape[3] / 5;
            const uint row = i / (4 * groups);
            const uint t = row % kv_shape[2], h = (row / kv_shape[2]) % kv_shape[1];
            const uint b = row / (kv_shape[1] * kv_shape[2]);
            // Current-state views exclude spare capacity between heads.
            const auto base = b * kv_strides[0] + h * kv_strides[1] + t * kv_strides[2]
                            + (i / 4 % groups) * 5;
            const uint word = kv[base + i % 4];
            const half2 meta = as_type<half2>(kv[base + 4]);
            for (uint j = 0; j < 8; ++j) {
                const uint code = (word >> (4 * j)) & 15;
                y[i * 8 + j] = bfloat((float(code) + float(meta.y)) * float(meta.x));
            }
            """,
        ensureRowContiguous: false
    )
    #endif
}
