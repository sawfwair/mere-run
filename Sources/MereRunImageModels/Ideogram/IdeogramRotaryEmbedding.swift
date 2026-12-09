import MLX

struct IdeogramRotaryEmbedding {
    private let frequencies: MLXArray
    private let axes: MLXArray

    init(dim: Int, base: Float, mropeSection: [Int]) {
        let exponents = MLXArray(0..<(dim / 2)).asType(.float32) * 2 / Float(dim)
        let frequencies = 1 / MLX.pow(MLXArray(base), exponents)
        self.frequencies = frequencies
        // Assign each frequency to time, height, or width before computing its angle.
        let indices = (0..<(dim / 2)).map { index -> Int32 in
            let axis = index % 3
            return mropeSection.count >= 3 && index / 3 < mropeSection[axis] ? Int32(axis) : 0
        }
        axes = MLXArray(indices)
    }

    func callAsFunction(positionIds: MLXArray, dtype: DType) -> (cos: MLXArray, sin: MLXArray) {
        let positions = positionIds.ndim == 2
            ? positionIds.expandedDimensions(axis: -1)
            : take(positionIds.transposed(1, 2, 0), axes, axis: -1)
        let phase = positions.asType(.float32) * frequencies
        let angles = MLX.concatenated([phase, phase], axis: -1)
        return (MLX.cos(angles).asType(dtype), MLX.sin(angles).asType(dtype))
    }

    static func rotate(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        let rotated = MLX.concatenated([-x[0..., 0..., 0..., half...], x[0..., 0..., 0..., 0..<half]], axis: -1)
        return x * cos.expandedDimensions(axis: 1) + rotated * sin.expandedDimensions(axis: 1)
    }
}
