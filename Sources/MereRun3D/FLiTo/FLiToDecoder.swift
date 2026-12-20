import Foundation
@preconcurrency import MLX
import MLXNN

/// LiTo uses a dense set of learned queries for the structure latent and
/// sparse cell centers for the Gaussian decoder. Both attend to the same
/// sampled shape tokens. Only the occupied cells need Gaussian features.
struct FLiToDecoder {
    enum PointHead {
        case gaussians
        case mesh
    }

    let weights: FLiToWeights

    func voxelLatents(_ latent: MLXArray) throws -> MLXArray {
        let context = try weights.linear(latent, "input_linear", 512)
        let learned = try weights.tensor("net.init_query", [16, 16, 16, 512]).reshaped(4_096, 512)
        let bands = try weights.tensor("net.zyx_pos_encoder.freq_bands", [128])
        let features = FLiToWeights.positionFeatures(Self.voxelCenters(), bands: bands)
        let query = try learned + weights.linear(features, "net.init_query_linear", 512)
        let hidden = try perceive(query, context: context)
        let normalized = try weights.norm(hidden, "final_layer.norm_final")
        let output = try weights.linear(normalized, "final_layer.linear", 8).reshaped(1, 4_096, 8)
        MLX.eval(output)
        return output
    }

    static func voxelCenters() -> MLXArray {
        // The learned query grid and the TRELLIS volume both flatten X first.
        let axis = (0..<16).map { (Float($0) + 0.5) / 8 - 1 }
        var zyx = [Float]()
        zyx.reserveCapacity(4_096 * 3)
        for z in axis {
            for y in axis {
                for x in axis { zyx.append(contentsOf: [z, y, x]) }
            }
        }
        return MLXArray(zyx, [4_096, 3])
    }

    static func occupiedCells(logits: MLXArray) throws -> [FLiToCell] {
        guard logits.shape == [64, 64, 64] else {
            throw FLiToError.invalidTensor(name: "occupancy", expected: [64, 64, 64], actual: logits.shape)
        }
        let scores = logits.asArray(Float.self)
        guard scores.allSatisfy(\.isFinite) else {
            throw FLiToError.invalidOutput("The structure decoder produced non-finite occupancy scores.")
        }
        var cells = [FLiToCell]()
        for x in 0..<64 {
            for y in 0..<64 {
                // LiTo selects sigmoid(logit) >= 0.5 in XYZ order.
                for z in 0..<64 where scores[(z * 64 + y) * 64 + x] >= 0 {
                    cells.append(FLiToCell(x: x, y: y, z: z))
                }
            }
        }
        guard !cells.isEmpty else {
            throw FLiToError.invalidOutput("The structure decoder found no occupied cells.")
        }
        return cells
    }

    func pointFeatures(
        _ latent: MLXArray, cells: [FLiToCell], head: PointHead = .gaussians
    ) throws -> MLXArray {
        let xyz = MLXArray(cells.flatMap(\.center), [cells.count, 3])
        let bands = try weights.tensor("xyz_encoding.freq_bands", [32])
        let features = FLiToWeights.positionFeatures(xyz, bands: bands)
        let points = try weights.linear(features, "point_linear", 512)
        let query = try pointMLP(points, "point_mlp", output: 512, bias: head == .mesh)
        let windows = [false, true].map { FLiToWindows(cells: cells, shifted: $0) }
        return try perceive(query, context: latent, head: head, windows: windows)
    }

    func gaussianParameters(_ features: MLXArray) throws -> (shape: MLXArray, color: MLXArray) {
        let shape = try pointMLP(features, "gs_output_shape_mlp", output: 64 * 10)
        let color = try pointMLP(features, "gs_output_color_mlp", output: 64 * 49)
        return (shape.reshaped(-1, 10), color.reshaped(-1, 49))
    }

    private func pointMLP(_ x: MLXArray, _ name: String, output: Int, bias: Bool = false) throws -> MLXArray {
        let normalized = try weights.norm(x, "\(name).0")
        let hidden = try weights.swiglu(normalized, "\(name).1", hidden: 512, bias: bias)
        let result = try weights.norm(hidden, "\(name).2.norm_final")
        return try weights.linear(result, "\(name).2.linear", output)
    }

    private func perceive(
        _ query: MLXArray, context: MLXArray, head: PointHead? = nil, windows: [FLiToWindows]? = nil
    ) throws -> MLXArray {
        let dense = head == nil
        let heads = head == .mesh ? 16 : 8
        let prefix = dense ? "net.encoder" : "perceiver"
        let width = dense ? 1_024 : 512
        let depth = dense ? 4 : 6
        var x = query
        for index in 0..<depth {
            try Task.checkCancellation()
            let block = "\(prefix).blocks.\(index)"
            let kv = try dense ? context : weights.linear(context, "\(block).kv_linear", 32, bias: false)
            x = try x + weights.crossAttention(x, context: kv, "\(block).ca_layer", width: width, heads: heads)
            x = try x + mlp(weights.norm(x, "\(block).ca_ln"), "\(block).ca_mlp", head: head)
            for layer in 0..<2 {
                let normalized = try weights.norm(x, "\(block).ln1_layers.\(layer)")
                x = try x + weights.selfAttention(
                    normalized, "\(block).sa_layers.\(layer)", width: width, heads: heads, windows: windows?[layer]
                )
                let hidden = try weights.norm(x, "\(block).ln2_layers.\(layer)")
                x = try x + mlp(hidden, "\(block).mlp_layers.\(layer)", head: head)
            }
            MLX.eval(x)
        }
        return x
    }

    private func mlp(_ x: MLXArray, _ name: String, head: PointHead?) throws -> MLXArray {
        if head == nil {
            let hidden = try weights.linear(x, "\(name).fc1", 2_048)
            return try weights.linear(geluApproximate(hidden), "\(name).fc2", 512)
        }
        return try weights.swiglu(x, name, hidden: 2_048, bias: head == .mesh)
    }
}
