import Foundation
import MLX
import MLXFast
import MLXNN

/// The convolution resets at each 100-frame boundary. Attention positions do not.
final class FishAudioEncoder: Module {
    @ModuleInfo var conv2d1: Conv2d
    @ModuleInfo var conv2d2: Conv2d
    @ModuleInfo var conv2d3: Conv2d
    @ModuleInfo(key: "conv_out") var convOut: Linear
    @ModuleInfo private var layers: [FishAudioLayer]
    @ModuleInfo(key: "ln_post") var post: LayerNorm
    @ModuleInfo var proj1: Linear
    @ModuleInfo var proj2: Linear

    init(output: Int, width: Int = 1280, heads: Int = 20, depth: Int = 32, channels: Int = 480) {
        func conv(_ input: Int) -> Conv2d {
            Conv2d(inputChannels: input, outputChannels: channels, kernelSize: 3, stride: 2, padding: 1)
        }
        _conv2d1.wrappedValue = conv(1)
        _conv2d2.wrappedValue = conv(channels)
        _conv2d3.wrappedValue = conv(channels)
        _convOut.wrappedValue = Linear(channels * 16, width, bias: false)
        _layers.wrappedValue = (0..<depth).map { _ in FishAudioLayer(width: width, heads: heads) }
        _post.wrappedValue = LayerNorm(dimensions: width)
        _proj1.wrappedValue = Linear(width, width)
        _proj2.wrappedValue = Linear(width, output)
    }

    static func tokens(frames: Int) -> Int { frames / 100 * 13 + (frames % 100 + 7) / 8 }

    // [1, 128, frames] -> [1, tokens, language width]
    func callAsFunction(_ features: MLXArray) throws -> MLXArray {
        let frames = features.dim(2), block = min(frames, 100)
        let count = (frames + block - 1) / block
        let length = Self.tokens(frames: frames)
        guard length <= 32_000 else { throw FishError("Audio exceeds 32,000 encoder positions.") }
        var mel = features.asType(conv2d1.weight.dtype)
        if count * block > frames {
            mel = concatenated([mel, MLXArray.zeros([1, 128, count * block - frames], dtype: mel.dtype)], axis: 2)
        }
        let blocks = mel.reshaped(128, count, block, 1).transposed(1, 0, 2, 3)
        var outputs = [MLXArray]()
        for i in stride(from: 0, to: count, by: 16) {
            try Task.checkCancellation()
            let x = gelu(conv2d1(blocks[i..<min(count, i + 16)]))
            let y = gelu(conv2d3(gelu(conv2d2(x))))
            let z = convOut(y.transposed(0, 2, 3, 1).reshaped(1, -1, y.dim(3) * y.dim(1)))
            MLX.eval(z)
            outputs.append(z)
        }
        var hidden = concatenated(outputs, axis: 1)[0..., ..<length]
        let rotation = FishRotation(length: length, dimension: layers[0].attention.dimension)
        for layer in layers {
            try Task.checkCancellation()
            hidden = layer(hidden, rotation)
            MLX.eval(hidden)
        }
        return proj2(gelu(proj1(post(hidden))))
    }
}

private struct FishRotation {
    let cosine: MLXArray
    let sine: MLXArray

    init(length: Int, dimension: Int) {
        let freqs = (0..<(dimension / 2)).map { pow(Float(10_000), -2 * Float($0) / Float(dimension)) }
        let angles = MLXArray(0..<length).asType(.float32).reshaped(length, 1) * MLXArray(freqs)
        cosine = cos(angles).asType(.bfloat16).asType(.float32)
        sine = sin(angles).asType(.bfloat16).asType(.float32)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let pairs = x.asType(.float32).reshaped(1, x.dim(1), x.dim(2), -1, 2)
        let a = pairs[.ellipsis, 0], b = pairs[.ellipsis, 1]
        return stacked([a * cosine - b * sine, a * sine + b * cosine], axis: -1)
            .reshaped(x.shape).asType(x.dtype)
    }
}

private final class FishAudioAttention: Module {
    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "out_proj") var out: Linear
    let heads: Int
    let dimension: Int

    init(width: Int, heads: Int) {
        self.heads = heads
        dimension = width / heads
        _query.wrappedValue = Linear(width, width)
        _key.wrappedValue = Linear(width, width)
        _value.wrappedValue = Linear(width, width)
        _out.wrappedValue = Linear(width, width)
    }

    func callAsFunction(_ x: MLXArray, _ rotation: FishRotation) -> MLXArray {
        let n = x.dim(1)
        func split(_ a: MLXArray) -> MLXArray {
            a.reshaped(1, n, heads, dimension).transposed(0, 2, 1, 3)
        }
        let q = rotation(split(query(x))), k = rotation(split(key(x))), v = split(value(x))
        var parts = [MLXArray]()
        for start in stride(from: 0, to: n, by: 256) {
            let lower = max(0, start - 255), end = min(n, start + 256)
            let distance = MLXArray(start..<end).reshaped(-1, 1) - MLXArray(lower..<end)
            let visible = logicalAnd(distance .>= 0, distance .<= 255)
            let mask = MLX.where(visible, MLXArray(0.0), MLXArray(-Float.infinity)).asType(x.dtype)
            let attended = MLXFast.scaledDotProductAttention(
                queries: q[0..., 0..., start..<end], keys: k[0..., 0..., lower..<end],
                values: v[0..., 0..., lower..<end], scale: 1 / sqrt(Float(dimension)), mask: .array(mask)
            )
            parts.append(attended)
        }
        return out(concatenated(parts, axis: 2).transposed(0, 2, 1, 3).reshaped(x.shape))
    }
}

private final class FishAudioLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: FishAudioAttention
    @ModuleInfo(key: "self_attn_layer_norm") var before: LayerNorm
    @ModuleInfo(key: "final_layer_norm") var after: LayerNorm
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(width: Int, heads: Int) {
        _attention.wrappedValue = FishAudioAttention(width: width, heads: heads)
        _before.wrappedValue = LayerNorm(dimensions: width)
        _after.wrappedValue = LayerNorm(dimensions: width)
        _fc1.wrappedValue = Linear(width, 4 * width)
        _fc2.wrappedValue = Linear(4 * width, width)
    }

    func callAsFunction(_ x: MLXArray, _ rotation: FishRotation) -> MLXArray {
        let h = x + attention(before(x), rotation)
        return h + fc2(gelu(fc1(after(h))))
    }
}
