import Foundation
import MLX

/// A still image has identical temporal slices. Sum the patchifier kernels
/// once at load time, then keep raster order throughout the encoder so the
/// depthwise convolutions operate on the original spatial neighbours.
struct LFM3Vision {
    private let patch, embeddingNorm: MLXArray
    private let layers: [VisionLayer]
    private let norm, bias, first, firstBias, second, secondBias: MLXArray

    init(weights: LFM3GGUF) throws {
        let shape = [1024, 3, 16, 16]
        let a = try weights.array("v.patch_embd.weight", .f16, shape)
        let b = try weights.array("v.patch_embd.weight.1", .f16, shape)
        patch = (a + b).reshaped(1024, -1)
        MLX.eval(patch)
        embeddingNorm = try weights.half("v.embedding_norm.weight", [1024])
        layers = try (0..<14).map { index in
            try Task.checkCancellation()
            return try VisionLayer(weights, index: index)
        }
        norm = try weights.half("mm.input_norm.weight", [1024])
        bias = try weights.half("mm.input_norm.bias", [1024])
        first = try weights.array("mm.0.weight", .f16, [4096, 4096])
        firstBias = try weights.half("mm.0.bias", [4096])
        second = try weights.array("mm.2.weight", .f16, [2048, 4096])
        secondBias = try weights.half("mm.2.bias", [2048])
    }

    func encode(grid: LFM3ImageGrid, rgba: [UInt8]) throws -> MLXArray {
        guard rgba.count == grid.height * grid.width * 4 else { throw LFM3Error("unexpected image buffer size") }
        let rows = grid.height / 16
        let columns = grid.width / 16
        let pixels = MLXArray(rgba, [rows, 16, columns, 16, 4])[.ellipsis, 0..<3]
        let patches = pixels.transposed(0, 2, 4, 1, 3).reshaped(-1, 768)
        let input = (patches.asType(.float32) / 127.5 - 1).asType(.float16)
        var x = MLXFast.rmsNorm(matmul(input, patch.T), weight: embeddingNorm, eps: 1e-5)
        let grid = VisionGrid(rows: rows, columns: columns)
        for layer in layers {
            try Task.checkCancellation()
            x = layer(x, grid: grid)
            MLX.eval(x)
        }
        let normalized = MLXFast.layerNorm(x, weight: norm, bias: bias, eps: 1e-6)
        let merged = normalized.reshaped(rows / 2, 2, columns / 2, 2, 1024)
            .transposed(0, 2, 1, 3, 4).reshaped(-1, 4096)
        let hidden = matmul(merged, first.T) + firstBias
        let activated = hidden * 0.5 * (1 + erf(hidden / sqrt(Float(2))))
        let projected = matmul(activated, second.T) + secondBias
        MLX.eval(projected)
        return projected
    }
}

private struct VisionGrid {
    let rows, columns: Int
    let cosine, sine: MLXArray

    init(rows: Int, columns: Int) {
        self.rows = rows
        self.columns = columns
        let frequencies = MLXArray((0..<16).map { pow(Float(1_000_000), -Float($0) / 16) })
        let positions = MLXArray((0..<(rows * columns)).flatMap { [Float($0 / columns), Float($0 % columns)] })
        let angles = (positions.reshaped(-1, 2, 1) * frequencies).reshaped(-1, 1, 32)
        cosine = cos(angles).asType(.float16)
        sine = sin(angles).asType(.float16)
    }

    func rotate(_ values: MLXArray, norm: MLXArray, heads: Int) -> MLXArray {
        let x = MLXFast.rmsNorm(values.reshaped(-1, heads, 64), weight: norm, eps: 1e-5)
        let a = x[.ellipsis, 0..<32]
        let b = x[.ellipsis, 32...]
        let rotated = concatenated([a * cosine - b * sine, a * sine + b * cosine], axis: -1)
        return rotated.transposed(1, 0, 2).expandedDimensions(axis: 0)
    }
}

private struct VisionLayer {
    enum Mixer {
        case attention(qNorm: MLXArray, kNorm: MLXArray)
        case spatial(MLXArray)
    }
    let mixer: Mixer
    let input, output, gate, up, down, norm, ffnNorm: MLXArray

    init(_ weights: LFM3GGUF, index: Int) throws {
        let p = "v.blk.\(index)."
        func matrix(_ name: String, _ height: Int, _ width: Int = 1024) throws -> MLXArray {
            try weights.array(p + name + ".weight", .f16, [height, width])
        }
        if LFM3Variant.layers[index] == .conv {
            let kernel = try weights.half(p + "conv2d_spatial.weight", [1024, 1, 3, 3])
            mixer = .spatial(kernel.transposed(0, 2, 3, 1))
            input = try matrix("conv2d_in_proj", 3072)
            output = try matrix("conv2d_out_proj", 1024)
        } else {
            mixer = .attention(qNorm: try weights.half(p + "attn_q_norm.weight", [64]),
                               kNorm: try weights.half(p + "attn_k_norm.weight", [64]))
            input = try concatenated([matrix("attn_q", 1024), matrix("attn_k", 512), matrix("attn_v", 512)], axis: 0)
            MLX.eval(input)
            output = try matrix("attn_out", 1024)
        }
        norm = try weights.half(p + "ln1.weight", [1024])
        ffnNorm = try weights.half(p + "ln2.weight", [1024])
        gate = try matrix("ffn_gate", 2560)
        up = try matrix("ffn_up", 2560)
        down = try matrix("ffn_down", 1024, 2560)
    }

    func callAsFunction(_ x: MLXArray, grid: VisionGrid) -> MLXArray {
        let projected = matmul(MLXFast.rmsNorm(x, weight: norm, eps: 1e-5), input.T)
        let mixed: MLXArray
        switch mixer {
        case .spatial(let kernel):
            let gated = projected[0..., 0..<1024] * projected[0..., 2048...]
            let frame = gated.reshaped(1, grid.rows, grid.columns, 1024)
            let filtered = conv2d(frame, kernel, padding: 1, groups: 1024)
            mixed = filtered.reshaped(-1, 1024) * projected[0..., 1024..<2048]
        case .attention(let qNorm, let kNorm):
            let q = grid.rotate(projected[0..., 0..<1024], norm: qNorm, heads: 16)
            let k = grid.rotate(projected[0..., 1024..<1536], norm: kNorm, heads: 8)
            let v = projected[0..., 1536...].reshaped(1, -1, 8, 64).transposed(0, 2, 1, 3)
            mixed = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v,
                scale: 0.125, mask: .none, forceFused: true).transposed(0, 2, 1, 3).reshaped(-1, 1024)
        }
        let residual = x + matmul(mixed, output.T)
        let h = MLXFast.rmsNorm(residual, weight: ffnNorm, eps: 1e-5)
        let g = matmul(h, gate.T)
        return residual + matmul(g * sigmoid(g) * matmul(h, up.T), down.T)
    }
}
