import Foundation
@preconcurrency import MLX

/// All three FLiTo recipes use the z_up conditioning camera in obj_wdset.py.
/// The camera looks from +X, with +Y to its right and +Z above. Rotate the
/// completed prediction into the export frame (right, up, toward the viewer).
/// Decoder queries, voxel indices and attention windows stay in model space.
enum FLiToExportFrame {
    static func position(_ model: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3(model.y, model.z, model.x)
    }

    static func vectors(_ model: MLXArray) -> MLXArray {
        MLX.take(model, MLXArray([Int32(1), 2, 0]), axis: 1)
    }

    /// Permute both the local and world axes. For permutation P, the ellipsoid
    /// has rotation P R Pᵀ and scales P s. The real quaternion component stays
    /// fixed and the imaginary vector follows P, since det(P) = 1.
    static func quaternion(_ wxyz: MLXArray) -> MLXArray {
        MLX.take(wxyz, MLXArray([Int32(0), 2, 3, 1]), axis: 1)
    }

    /// For each RGB channel, Y(P d) · (M c) = Y(d) · c. Substituting
    /// (z, x, y) for (x, y, z) in the real 3DGS basis gives these four
    /// independent degree blocks. The DC term is unchanged.
    private static let harmonics: [Float] = {
        let a = sqrt(Float(3) / 4)
        let b = sqrt(Float(5) / 8)
        let c = sqrt(Float(3) / 8)
        let d = sqrt(Float(15) / 16)
        var matrix = [Float](repeating: 0, count: 16 * 16)
        func block(_ start: Int, _ rows: [[Float]]) {
            for (i, row) in rows.enumerated() {
                let offset = 16 * (start + i) + start
                matrix.replaceSubrange(offset..<(offset + row.count), with: row)
            }
        }
        block(0, [[1]])
        block(1, [
            [0, -1, 0],
            [0, 0, -1],
            [1, 0, 0]
        ])
        block(4, [
            [0, -1, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, -0.5, 0, a],
            [-1, 0, 0, 0, 0],
            [0, 0, -a, 0, -0.5]
        ])
        block(9, [
            [0, 0, 0, b, 0, c, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, c, 0, -b, 0],
            [0, 0, 0, 0, c, 0, -b],
            [d, 0, -0.25, 0, 0, 0, 0],
            [0, 0, 0, 0, b, 0, c],
            [-0.25, 0, -d, 0, 0, 0, 0]
        ])
        return matrix
    }()

    static func coefficients(_ model: MLXArray) -> MLXArray {
        let channels = model.transposed(0, 2, 1).reshaped(-1, 16)
        let rotated = MLX.matmul(channels, MLXArray(harmonics, [16, 16]).T)
        return rotated.reshaped(-1, 3, 16).transposed(0, 2, 1)
    }
}
