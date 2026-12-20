import Foundation
import MereRunCore
@preconcurrency import MLX
import MLXNN

public enum FLiToError: LocalizedError, Equatable {
    case invalidInput(String)
    case invalidTensor(name: String, expected: [Int], actual: [Int]?)
    case invalidOutput(String)

    public var errorDescription: String? {
        switch self {
        case .invalidInput(let message), .invalidOutput(let message):
            return "FLiTo: \(message)"
        case let .invalidTensor(name, expected, actual):
            let found = actual.map { String(describing: $0) } ?? "missing"
            return "FLiTo tensor '\(name)' expected \(expected), found \(found)."
        }
    }
}

/// FLiTo works on one object at a time. Hidden states are [tokens, channels]
/// until the attention kernel splits them into heads. All checkpoint names
/// stay in the original model's namespace, relative to the current stage.
struct FLiToWeights {
    private let tensors: [String: MLXArray]

    init(_ tensors: [String: MLXArray]) {
        self.tensors = tensors
    }

    init(archive: PyTorchStateDictArchive, prefix: String, dtype: DType = .float32) throws {
        var tensors: [String: MLXArray] = [:]
        for descriptor in archive.tensors where descriptor.name.hasPrefix(prefix) {
            try Task.checkCancellation()
            let tensor = try archive.loadArray(for: descriptor, dtype: dtype)
            // Materialize casts as we go; otherwise lazy FP16 views hold the
            // entire FP32 source alive until the first transformer pass.
            if dtype != .float32 { MLX.eval(tensor) }
            tensors[String(descriptor.name.dropFirst(prefix.count))] = tensor
        }
        self.init(tensors)
    }

    func tensor(_ name: String, _ shape: [Int]) throws -> MLXArray {
        guard let value = tensors[name], value.shape == shape else {
            throw FLiToError.invalidTensor(name: name, expected: shape, actual: tensors[name]?.shape)
        }
        return value
    }

    func linear(_ input: MLXArray, _ name: String, _ output: Int, bias: Bool = true) throws -> MLXArray {
        let weight = try tensor("\(name).weight", [output, input.dim(-1)])
        if bias {
            return try MLX.addMM(tensor("\(name).bias", [output]), input, weight.T)
        }
        return MLX.matmul(input, weight.T)
    }

    func norm(_ x: MLXArray, _ name: String, eps: Float = 1e-6) throws -> MLXArray {
        let width = [x.dim(-1)]
        return try MLXFast.layerNorm(
            x, weight: tensor("\(name).weight", width), bias: tensor("\(name).bias", width), eps: eps
        )
    }

    // Apple's FP16 DiT scales the normalized value in FP32, then rounds
    // once. The fused half-precision RMS kernel rounds before the scale.
    // Fuse the elementwise work on each side of the FP32 reduction.
    private let squared = MLX.compile(shapeless: true) { x in
        let values = x.asType(.float32)
        return values * values
    }
    private let normalized = MLX.compile(shapeless: true) { x, inverse, scale in
        (scale.asType(.float32) * (x.asType(.float32) * inverse)).asType(x.dtype)
    }

    func rms(_ x: MLXArray, _ name: String, eps: Float = 1e-6) throws -> MLXArray {
        let scale = try tensor("\(name).scale", [x.dim(-1)])
        if x.dtype == .float32 { return MLXFast.rmsNorm(x, weight: scale, eps: eps) }
        let inverse = rsqrt(mean(squared(x), axis: -1, keepDims: true) + eps)
        return normalized(x, inverse, scale)
    }

    func selfAttention(
        _ x: MLXArray, _ name: String, width: Int, heads: Int, windows: FLiToWindows? = nil
    ) throws -> MLXArray {
        let qkv = try MLX.split(linear(x, "\(name).linear_qkv", 3 * width), parts: 3, axis: -1)
        return try attention(qkv[0], qkv[1], qkv[2], name, heads: heads, output: x.dim(-1), windows: windows)
    }

    func crossAttention(
        _ query: MLXArray, context: MLXArray, _ name: String, width: Int, heads: Int
    ) throws -> MLXArray {
        let q = try linear(norm(query, "\(name).layernorm_q", eps: 1e-5), "\(name).linear_q", width)
        let kv = try linear(norm(context, "\(name).layernorm_kv", eps: 1e-5), "\(name).linear_kv", width * 2)
        let pair = MLX.split(kv, parts: 2, axis: -1)
        return try attention(q, pair[0], pair[1], name, heads: heads, output: query.dim(-1), windows: nil)
    }

    private func attention(
        _ query: MLXArray, _ key: MLXArray, _ value: MLXArray,
        _ name: String, heads: Int, output: Int, windows: FLiToWindows?
    ) throws -> MLXArray {
        // The scale has one entry per projected channel, not per head.
        let q = try rms(query, "\(name).rmsnorm_q", eps: 1e-8)
        let k = try rms(key, "\(name).rmsnorm_k", eps: 1e-8)
        let result: MLXArray
        if let windows {
            result = windows.attend(q, k, value, heads: heads)
        } else {
            result = Self.sdpa(q, k, value, heads: heads)
        }
        return try linear(result, "\(name).linear_out", output)
    }

    static func sdpa(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
        heads: Int, batch: Int = 1, mask: MLXArray? = nil
    ) -> MLXArray {
        let width = q.dim(-1)
        let dimension = width / heads
        func splitHeads(_ x: MLXArray) -> MLXArray {
            let split = x.reshaped(batch, -1, heads, dimension).transposed(0, 2, 1, 3)
            // LiTo's mesh head uses 32 channels. Zero padding lets Metal's
            // fused 64-channel kernel avoid a full [heads, cells, 8192]
            // score matrix. Scaling still uses the original head dimension.
            if dimension == 32 {
                return MLX.concatenated([split, MLX.zeros(split.shape, dtype: split.dtype)], axis: -1)
            }
            return split
        }
        let attention = MLXFast.scaledDotProductAttention(
            queries: splitHeads(q), keys: splitHeads(k), values: splitHeads(v),
            scale: Float(1 / sqrt(Double(dimension))), mask: mask.map { .array($0) } ?? .none
        )
        let output = dimension == 32 ? attention[0..., 0..., 0..., 0..<dimension] : attention
        return output.transposed(0, 2, 1, 3).reshaped(-1, width)
    }

    /// LiTo's Fourier bands already encode the angular frequencies. The
    /// coordinate dimension precedes the frequency dimension in each half.
    static func positionFeatures(_ coordinates: MLXArray, bands: MLXArray) -> MLXArray {
        let phase = (coordinates.expandedDimensions(axis: -1) * bands).reshaped(coordinates.dim(0), -1)
        return MLX.concatenated([coordinates, sin(phase), cos(phase)], axis: -1)
    }

    func swiglu(_ x: MLXArray, _ name: String, hidden: Int, bias: Bool = false) throws -> MLXArray {
        let fused = try linear(x, "\(name).w12", 2 * hidden, bias: bias)
        let gate = MLX.split(fused, parts: 2, axis: -1)
        return try linear(silu(gate[0]) * gate[1], "\(name).w3", x.dim(-1), bias: bias)
    }
}
