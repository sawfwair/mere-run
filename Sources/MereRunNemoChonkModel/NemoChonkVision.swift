import Foundation
import MLX
import MLXNN

package struct NemoChonkImage {
    package let rows: Int
    package let columns: Int
    let rgba: [UInt8]
    let width: Int
    let height: Int

    // OpenCV INTER_CUBIC uses half-pixel coordinates and a = -0.75.
    static func resample(_ x: MLXArray, axis: Int, size: Int) -> MLXArray {
        let length = x.dim(axis)
        if length == size { return x }
        let position = (MLXArray(0..<size).asType(.float32) + 0.5) * (Float(length) / Float(size)) - 0.5
        let base = floor(position)
        let f = position - base
        func outer(_ t: MLXArray) -> MLXArray { -0.75 * t * square(1 - t) }
        func inner(_ t: MLXArray) -> MLXArray { 1 + square(t) * (1.25 * t - 2.25) }
        let weights = [outer(f), inner(f), inner(1 - f), outer(1 - f)]
        var shape = [1, 1, 1]
        shape[axis] = size
        let samples = weights.enumerated().map { i, weight in
            let ids = clip(base.asType(.int32) + (i - 1), min: 0, max: length - 1)
            return x.take(ids, axis: axis) * weight.reshaped(shape)
        }
        return samples.dropFirst().reduce(samples[0], +)
    }

    package init(rgba: [UInt8], width: Int, height: Int) {
        let scale = max(1, Double(max(width, height)) / 1540)
        func count(_ dimension: Int) -> Int {
            (max(1, Int((Double(dimension) / scale).rounded(.toNearestOrEven))) + 27) / 28
        }
        rows = count(height)
        columns = count(width)
        self.rgba = rgba
        self.width = width
        self.height = height
    }

    var pixels: MLXArray {
        let image = MLXArray(rgba).reshaped(height, width, 4).asType(.float32) / 255
        let rgb = 1 + (image[.ellipsis, ..<3] - 1) * image[.ellipsis, 3...]
        let resized = Self.resample(Self.resample(rgb, axis: 1, size: columns * 28), axis: 0, size: rows * 28)
        let mean = MLXArray([Float(0.48145466), 0.4578275, 0.40821073])
        let std = MLXArray([Float(0.26862954), 0.26130258, 0.27577711])
        return ((resized - mean) / std).asType(.bfloat16)
    }
}

package typealias NemoChonkImagePlacement = (start: Int, image: NemoChonkImage)

extension NemoChonkModel {
    static func angles(height: Int, width: Int) -> MLXArray {
        let bases = MLXArray((0..<64).map { pow(Float(10000), -Float($0) / 64) })
        let ids = MLXArray(0..<(height * width)).reshaped(-1, 1)
        let y = floor(ids.asType(.float32) / Float(width))
        let x = ids.asType(.float32) - y * Float(width)
        return concatenated([y * bases[.stride(by: 2)], x * bases[.stride(from: 1, by: 2)]], axis: 1)
            .reshaped(-1, 1, 64)
    }

    package func imageFeatures(_ image: NemoChonkImage) throws -> MLXArray {
        let h = image.rows * 2, w = image.columns * 2
        let patches = image.pixels.reshaped(h, 14, w, 14, 3).transposed(0, 2, 4, 1, 3).reshaped(h * w, -1)
        let vision = weights.group("vision_encoder")
        let patchWeight = vision["patch_conv.weight"].reshaped(2048, -1)
        var hidden = vision.norm(matmul(patches, patchWeight.T), "ln_pre")
        let angles = Self.angles(height: h, width: w)
        let c = cos(angles), s = sin(angles)
        func rotate(_ x: MLXArray) -> MLXArray {
            let pair = x.asType(.float32).reshaped(-1, 16, 64, 2)
            let a = pair[.ellipsis, 0], b = pair[.ellipsis, 1]
            return stacked([a * c - b * s, b * c + a * s], axis: -1)
                .reshaped(1, -1, 16, 128).swappedAxes(1, 2).asType(x.dtype)
        }
        for i in 0..<30 {
            try Task.checkCancellation()
            let layer = vision.group("transformer.layers.\(i)")
            let x = layer.norm(hidden, "attention_norm")
            let y = MLXFast.scaledDotProductAttention(
                queries: rotate(layer.linear(x, "attention.wq")), keys: rotate(layer.linear(x, "attention.wk")),
                values: layer.linear(x, "attention.wv").reshaped(1, -1, 16, 128).swappedAxes(1, 2),
                scale: 1 / sqrt(Float(128)), mask: nil)
            hidden = hidden + layer.linear(y.swappedAxes(1, 2).reshaped(-1, 2048), "attention.wo")
            let z = layer.norm(hidden, "ffn_norm")
            let ffn = layer.group("feed_forward")
            hidden = hidden + ffn.linear(silu(ffn.linear(z, "w1")) * ffn.linear(z, "w3"), "w2")
            eval(hidden)
        }
        let merged = weights.norm(hidden, "pre_mm_projector_norm")
            .reshaped(image.rows, 2, image.columns, 2, 2048).transposed(0, 2, 4, 1, 3).reshaped(-1, 8192)
        let projected = weights.linear(merged, "patch_merger.merging_layer")
        let adapter = weights.group("vision_language_adapter")
        return adapter.linear(geluApproximate(adapter.linear(projected, "w_in")), "w_out")
    }
}
