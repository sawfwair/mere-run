import Foundation
@preconcurrency import MLX
import MLXNN

/// The released LiTo mesh head predicts eight signed distances, eight
/// three-dimensional displacements, 21 FlexiCubes weights and 48 attributes
/// per occupied 256³ cell. The native extractor needs the first 32 channels.
struct FLiToMeshDecoder {
    let weights: FLiToWeights

    func field(_ latent: MLXArray, cells: [FLiToCell]) throws -> Trellis2SparseTensor {
        let decoder = FLiToDecoder(weights: weights)
        let features = try decoder.pointFeatures(latent, cells: cells, head: .mesh)
        // The two subdivisions expand each input cell into 64 rows. Discard
        // the attention scratch buffers before allocating the sparse grids.
        Memory.clearCache()
        let coordinates = cells.map { Trellis2VoxelCoordinate(x: Int32($0.x), y: Int32($0.y), z: Int32($0.z)) }
        var grid = try Trellis2SparseTensor(features: features, coordinates: coordinates)
        grid = try subdivide(grid, index: 0, channels: 128)
        grid = try subdivide(grid, index: 1, channels: 64)
        let projection = try weights.tensor("out_layer.weight", [101, 64])[0..<32]
        let bias = try weights.tensor("out_layer.bias", [101])[0..<32]
        let parameters = MLX.addMM(bias, grid.features, projection.T)
        MLX.eval(parameters)
        return try grid.replacing(features: parameters)
    }

    func subdivide(_ grid: Trellis2SparseTensor, index: Int, channels: Int) throws -> Trellis2SparseTensor {
        try Task.checkCancellation()
        let block = "upsample.\(index)"
        var children = [Trellis2VoxelCoordinate]()
        children.reserveCapacity(grid.count * 8)
        for point in grid.coordinates {
            for i in 0..<8 {
                children.append(Trellis2VoxelCoordinate(
                    x: point.x * 2 + Int32(i >> 2),
                    y: point.y * 2 + Int32((i >> 1) & 1),
                    z: point.z * 2 + Int32(i & 1)
                ))
            }
        }
        func expand(_ x: MLXArray) -> MLXArray {
            MLX.broadcast(x.expandedDimensions(axis: 1), to: [grid.count, 8, x.dim(-1)])
                .reshaped(grid.count * 8, x.dim(-1))
        }
        let activated = try silu(groupNorm(grid.features, "\(block).act_layers.0"))
        var hidden = try Trellis2SparseTensor(features: expand(activated), coordinates: children)
        hidden = try convolve(hidden, "\(block).out_layers.0.conv", channels: channels)
        MLX.eval(hidden.features)
        try Task.checkCancellation()
        let h = try silu(groupNorm(hidden.features, "\(block).out_layers.1"))
        hidden = try convolve(hidden.replacing(features: h), "\(block).out_layers.3.conv", channels: channels)

        // spconv's 1³ path views the contiguous KRSC weights as [in, out].
        // Project the parents once, then repeat the result for their children.
        let skip = "\(block).skip_connection.conv"
        let kernel = try weights.tensor("\(skip).weight", [channels, 1, 1, 1, grid.channels])
        let shortcut = try MLX.addMM(
            weights.tensor("\(skip).bias", [channels]), grid.features, kernel.reshaped(grid.channels, channels)
        )
        let output = hidden.features + expand(shortcut)
        MLX.eval(output)
        return try hidden.replacing(features: output)
    }

    private func groupNorm(_ x: MLXArray, _ name: String) throws -> MLXArray {
        let channels = x.dim(-1)
        let norm = GroupNorm(groupCount: 32, dimensions: channels, affine: false, pytorchCompatible: true)
        let normalized = norm(x.expandedDimensions(axis: 0)).squeezed(axis: 0)
        return try normalized * weights.tensor("\(name).weight", [channels]) + weights.tensor("\(name).bias", [channels])
    }

    private func convolve(
        _ grid: Trellis2SparseTensor, _ name: String, channels: Int
    ) throws -> Trellis2SparseTensor {
        try Trellis2SparseOperations.convolution(
            grid, kernel: weights.tensor("\(name).weight", [channels, 3, 3, 3, grid.channels]),
            bias: weights.tensor("\(name).bias", [channels]), streamKernelRows: true
        )
    }
}
