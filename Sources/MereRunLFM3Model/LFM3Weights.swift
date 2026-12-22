import Foundation
import MLX

/// MLX affine Q4/group-32 is an exact repack of Q4_0. Keep the original
/// scales, including their signs, and fuse sibling projections by row.
enum LFM3Linear {
    case affine(weight: MLXArray, scales: MLXArray, biases: MLXArray)
    #if os(macOS)
    case metal(LFM3MetalQ4)
    #endif

    init(blocks: MLXArray, input: Int, useMetal: Bool) {
        let (weight, scales) = Self.unpack(blocks: blocks, input: input)
        #if os(macOS)
        if useMetal, LFM3MetalQ4.supported {
            self = .metal(.init(weight: weight, scales: scales))
            return
        }
        #endif
        let biases = scales * -8
        MLX.eval(weight, scales, biases)
        self = .affine(weight: weight, scales: scales, biases: biases)
    }

    static func unpack(blocks: MLXArray, input: Int) -> (weight: MLXArray, scales: MLXArray) {
        // Each group stores one half and sixteen bytes. Byte j holds
        // elements j and j+16. MLX packs consecutive elements together.
        let pairs = blocks[0..., 2...].reshaped(-1, 8, 2)
        let a = pairs[0..., 0..., 0]
        let b = pairs[0..., 0..., 1]
        let low = (a & UInt8(15)) | (b << UInt8(4))
        let high = (a >> UInt8(4)) | (b & UInt8(240))
        let weight = concatenated([low, high], axis: 1).view(dtype: .uint32).reshaped(-1, input / 8)
        let scales = contiguous(blocks[0..., 0..<2]).view(dtype: .float16).reshaped(-1, input / 32)
        return (weight, scales)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        switch self {
        case .affine(let weight, let scales, let biases):
            return quantizedMM(input, weight, scales: scales, biases: biases, groupSize: 32, bits: 4)
        #if os(macOS)
        case .metal(let projection):
            return projection(input)
        #endif
        }
    }
}

extension LFM3GGUF {
    func half(_ name: String, _ shape: [Int], format: Format = .f32) throws -> MLXArray {
        let value = try array(name, format, shape).asType(.float16)
        MLX.eval(value)
        return value
    }

    func linear(_ name: String, _ input: Int, _ output: Int) throws -> LFM3Linear {
        LFM3Linear(blocks: try array(name + ".weight", .q4, [output, input]), input: input, useMetal: useMetal)
    }

    func fused(_ prefix: String, input: Int, _ names: [(String, Int)]) throws -> LFM3Linear {
        let values = try names.map { try array(prefix + $0.0 + ".weight", .q4, [$0.1, input]) }
        return LFM3Linear(blocks: concatenated(values, axis: 0), input: input, useMetal: useMetal)
    }

    func codebook(_ name: String) throws -> MLXArray {
        let raw = try array(name, .q8, [LFM3Variant.vocabulary, 256])
        let scales = contiguous(raw[0..., 0..<2]).view(dtype: .float16)
        let codes = raw[0..., 2...].view(dtype: .int8).asType(.float16)
        let values = (codes * scales).reshaped(-1, 256)
        MLX.eval(values)
        return values
    }

    /// Q6_K uses two 128-value groups per superblock. Within each group,
    /// four 32-value runs share the same upper-bit plane. The signed scales
    /// cover 16 elements each. Round once, after the full FP32 product.
    static func embeddingBlocks(_ blocks: MLXArray) -> MLXArray {
        let low = blocks[0..., 0..<128].reshaped(-1, 64)
        let high = blocks[0..., 128..<192].reshaped(-1, 32)
        let lower = concatenated([low & UInt8(15), low >> UInt8(4)], axis: 1)
        let upper = concatenated([UInt8(0), 2, 4, 6].map { ((high >> $0) & UInt8(3)) << UInt8(4) }, axis: 1)
        let codes = (lower | upper).reshaped(-1, 16, 16).asType(.float32) - 32
        let scales = blocks[0..., 192..<208].view(dtype: .int8).asType(.float32).reshaped(-1, 16, 1)
        let d = contiguous(blocks[0..., 208...]).view(dtype: .float16).asType(.float32).reshaped(-1, 1, 1)
        return (codes * scales * d).asType(.float16).reshaped(-1, 256)
    }

    func embeddings() throws -> MLXArray {
        let raw = try array("token_embd.weight", .q6K, [LFM3Variant.vocabulary, 2048])
        var chunks = [MLXArray]()
        for start in stride(from: 0, to: raw.dim(0), by: 32768) {
            try Task.checkCancellation()
            let values = Self.embeddingBlocks(raw[start..<min(start + 32768, raw.dim(0)), 0...])
            MLX.eval(values)
            chunks.append(values)
        }
        let embedding = concatenated(chunks, axis: 0).reshaped(LFM3Variant.vocabulary, 2048)
        MLX.eval(embedding)
        return embedding
    }
}
