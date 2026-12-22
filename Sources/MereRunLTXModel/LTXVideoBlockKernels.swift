import MLX
import MLXFast
import MLXNN

/// Small tensors shared by all 48 eager blocks of one BF16 video forward.
package struct LTXVideoBlockKernels {
    private let unit = MLX.ones([4096], dtype: .bfloat16)
    // Index every possible BF16 bit pattern, including negatives. Each entry is
    // evaluated by the same MLX activation as the ordinary feed-forward path.
    private let gelu = geluApproximate(MLX.arange(65_536).asType(.uint16).view(dtype: .bfloat16))

    func normalize(_ input: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(input, weight: unit, eps: 1e-6)
    }

    func activate(_ input: MLXArray) -> MLXArray {
        input.dtype == .bfloat16 ? MLX.take(gelu, input.view(dtype: .uint16)) : geluApproximate(input)
    }

    func frequencies(_ rope: LTXRope) -> LTXRope {
        (rope.cos.asType(.bfloat16), rope.sin.asType(.bfloat16))
    }

    #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
    /// Operate in the projections' native [batch, tokens, heads, dimension]
    /// layout. Round the four products to BF16 before adding or subtracting.
    func rotate(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let projection = x.transposed(0, 2, 1, 3)
        return Self.splitRotation(
            [projection, cos.transposed(0, 2, 1, 3), sin.transposed(0, 2, 1, 3)],
            template: [("HalfDim", x.dim(3) / 2)],
            grid: (x.size / 2, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [projection.shape],
            outputDTypes: [.bfloat16]
        )[0].transposed(0, 2, 1, 3)
    }

    private static let splitRotation = MLXFast.metalKernel(
        name: "mere_ltx_bf16_split_rotation",
        inputNames: ["x", "cosines", "sines"],
        outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            uint offset = i + i / HalfDim * HalfDim;
            bfloat16_t x1 = x[offset], x2 = x[offset + HalfDim];
            bfloat16_t c = cosines[i], s = sines[i];
            bfloat16_t a = x1 * c, b = x2 * s, d = x1 * s, e = x2 * c;
            y[offset] = a - b;
            y[offset + HalfDim] = d + e;
        """
    )
    #endif
}
