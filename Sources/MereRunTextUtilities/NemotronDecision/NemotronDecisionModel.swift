import Foundation
import MereRunCore
import MereRunTensor
import MLX
import MLXNN

/// Shared reads restart RoPE after the state. Independent reads have a
/// private copy of the state in each range and restart at position zero.
struct DecisionAttention {
    let stateCount: Int
    let ranges: [Range<Int>]
    let frequencies: MLXArray
    let queryScale: MLXArray?
    let optimized: Bool

    init(stateCount: Int, lengths: [Int], shared: Bool, optimized: Bool = false) {
        self.optimized = optimized
        self.stateCount = shared ? stateCount : 0
        var offset = self.stateCount
        var blocks = [Range<Int>]()
        for suffix in lengths {
            let length = shared ? suffix : stateCount + suffix
            blocks.append(offset..<(offset + length))
            offset += length
        }
        ranges = shared ? [0..<stateCount] + blocks : blocks
        frequencies = MLXArray(Self.yarnFrequencies)
        guard offset > 16_384 else {
            queryScale = nil
            return
        }
        let positions = ranges.flatMap { range in
            let start = shared && range.lowerBound > 0 ? stateCount : 0
            return (start..<(start + range.count)).map { 1 + Float(0.1) * log(1 + Float($0 / 16_384)) }
        }
        queryScale = MLXArray(positions).asType(.bfloat16).reshaped(1, 1, -1, 1)
    }

    // Pinned Ministral 3 YaRN. Equal mscale and mscale_all_dim cancel.
    static let yarnFrequencies: [Float] = {
        let theta: Float = 5_000_000
        func correction(_ rotations: Float) -> Float {
            64 * log(16_384 / (2 * Float.pi * rotations)) / log(theta)
        }
        let low = floor(correction(32)), high = ceil(correction(1))
        return (0..<64).map { index in
            let ramp = min(1, max(0, (Float(index) - low) / (high - low)))
            return pow(theta, Float(index) / 64) / (1 - ramp + ramp / 16)
        }
    }()

    /// Bound a single long GPU dispatch by splitting only the query rows.
    /// Each row keeps the complete K/V range. The last chunk stays above
    /// the eight-query vector kernel threshold and starts on a 64-row tile.
    private func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        func full(_ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray) -> MLXArray {
            MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values,
                                             scale: 1 / sqrt(Float(128)), mask: .none)
        }
        let rows = q.dim(2)
        guard optimized && rows > 16_384 else { return full(q, k, v) }
        let keys = k.contiguous(), values = v.contiguous()
        var parts = [MLXArray]()
        var start = 0
        while start < rows {
            let end = rows - start <= 4_096 + 64 ? rows : start + 4_096
            let part = full(q[0..., 0..., start..<end, 0...], keys, values)
            eval(part)
            parts.append(part)
            start = end
        }
        return concatenated(parts, axis: 2)
    }

    func callAsFunction(_ query: MLXArray, _ key: MLXArray, _ value: MLXArray) -> MLXArray {
        func rotate(_ x: MLXArray, offset: Int) -> MLXArray {
            MLXFast.RoPE(x, dimensions: 128, traditional: false, base: nil, scale: 1, offset: offset, freqs: frequencies)
        }
        let stateKey = rotate(key[0..., 0..., ranges[0], 0...], offset: 0)
        let results = ranges.map { range -> MLXArray in
            let first = range.lowerBound == 0
            let position = first ? 0 : stateCount
            let rotated = rotate(query[0..., 0..., range, 0...], offset: position)
            let q = queryScale.map { rotated * $0[0..., 0..., range, 0...] } ?? rotated
            let k = first ? stateKey : rotate(key[0..., 0..., range, 0...], offset: position)
            let v = value[0..., 0..., range, 0...]
            let includeState = !first && stateCount > 0
            let keys = includeState ? concatenated([stateKey, k], axis: 2) : k
            let values = includeState ? concatenated([value[0..., 0..., 0..<stateCount, 0...], v], axis: 2) : v
            return attend(q, keys, values)
        }
        return concatenated(results, axis: 2).transposed(0, 2, 1, 3).reshaped(-1, 4_096)
    }
}

final class NemotronDecisionModel {
    private struct Block {
        let inputNorm, postNorm: MLXArray
        let query, key, value, output, gate, up, down: DecisionProjection

        init(index: Int, weights: [String: MLXArray], optimized: Bool) throws {
            let prefix = "model.layers.\(index)."
            guard let input = weights[prefix + "input_layernorm.weight"],
                  let post = weights[prefix + "post_attention_layernorm.weight"] else {
                throw NemotronDecisionError("Missing layer norms in block \(index).")
            }
            inputNorm = input
            postNorm = post
            func projection(_ name: String) throws -> DecisionProjection {
                try DecisionProjection(prefix + name, weights: weights, optimized: optimized)
            }
            query = try projection("self_attn.q_proj")
            key = try projection("self_attn.k_proj")
            value = try projection("self_attn.v_proj")
            output = try projection("self_attn.o_proj")
            gate = try projection("mlp.gate_proj")
            up = try projection("mlp.up_proj")
            down = try projection("mlp.down_proj")
        }

        var decodedWeights: [MLXArray] {
            [query, key, value, output, gate, up, down].filter { $0.scales == nil }.map(\.weight)
        }

        func callAsFunction(_ x: MLXArray, attention: DecisionAttention, readouts: MLXArray?) -> MLXArray {
            let h = MLXFast.rmsNorm(x, weight: inputNorm, eps: 1e-5)
            let qkv = query.sharedActivation(h, with: key, value)
            func heads(_ projection: DecisionProjection, _ count: Int) -> MLXArray {
                projection(h, activation: qkv).reshaped(1, -1, count, 128).transposed(0, 2, 1, 3)
            }
            let context = attention(heads(query, 32), heads(key, 8), heads(value, 8))
            let residual: MLXArray
            if let readouts {
                residual = x.take(readouts, axis: 0) + output(context.take(readouts, axis: 0))
            } else {
                residual = x + output(context)
            }
            let rows = residual.dim(0)
            guard attention.optimized && rows > 16_384 else { return feedForward(residual) }
            // The regular FP8 down projection requires M > 14336 / 3. Even
            // the smallest balanced slice here has at least 5,461 rows.
            let count = (rows + 8_191) / 8_192
            let parts = (0..<count).map { i in
                let range = (i * rows / count)..<((i + 1) * rows / count)
                let part = feedForward(residual[range])
                eval(part)
                return part
            }
            return concatenated(parts, axis: 0)
        }

        private func feedForward(_ residual: MLXArray) -> MLXArray {
            let normalized = MLXFast.rmsNorm(residual, weight: postNorm, eps: 1e-5)
            let input = gate.sharedActivation(normalized, with: up)
            let g = gate(normalized, activation: input), u = up(normalized, activation: input)
            #if os(macOS)
            if input != nil { return residual + down(DecisionKernels.gatedProduct(g, u)) }
            #endif
            return residual + down(silu(g) * u)
        }
    }

    private let embedding, norm, head: MLXArray
    private let blocks: [Block]
    let optimized: Bool

    init(root: URL, labelTokens: [Int], optimized: Bool = DecisionKernels.supported) throws {
        let url = root.appending(path: "model.safetensors")
        guard NemotronDecisionCatalog.validHeader(url) else {
            throw NemotronDecisionError("Missing or incompatible model.safetensors. Expected the original NVFP4/FP8 checkpoint.")
        }
        guard Device.defaultDevice().deviceType == .gpu else {
            throw NemotronDecisionError("The packed NVFP4 projection kernel requires an MLX GPU device.")
        }
        var weights = try MLX.loadArrays(url: url)
        weights["lm_head.weight"] = nil
        guard let embedding = weights["model.embed_tokens.weight"], let norm = weights["model.norm.weight"] else {
            throw NemotronDecisionError("Missing embedding or final norm.")
        }
        eval(Array(weights.values))
        self.embedding = embedding
        self.norm = norm
        self.head = try Self.readHead(url: url, tokens: labelTokens)
        self.optimized = optimized
        blocks = try (0..<34).map { try Block(index: $0, weights: weights, optimized: optimized) }
        if optimized { eval(blocks.flatMap(\.decodedWeights)) }
    }

    // The full output head is 1 GiB. Read only the 256 BF16 rows that can
    // ever be scored, in codebook order, after validating the pinned header.
    private static func readHead(url: URL, tokens: [Int]) throws -> MLXArray {
        guard let head = try SafetensorsStreamingLoader.metadata(url: url)["lm_head.weight"] else {
            throw NemotronDecisionError("Missing output head.")
        }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let rowSize = head.shape[1] * MemoryLayout<UInt16>.size
        var data = Data(capacity: tokens.count * rowSize)
        for token in tokens {
            try handle.seek(toOffset: UInt64(head.startOffset + token * rowSize))
            guard let row = try handle.read(upToCount: rowSize), row.count == rowSize else {
                throw NemotronDecisionError("Incomplete output head row \(token).")
            }
            data.append(row)
        }
        return MLXArray(data, [tokens.count, head.shape[1]], dtype: head.dtype)
    }

    func probabilities(state: [Int], suffixes: [[Int]], optionCounts: [Int], shared: Bool) -> [[Double]] {
        let attention = DecisionAttention(
            stateCount: state.count, lengths: suffixes.map(\.count), shared: shared, optimized: optimized)
        let tokens = shared ? state + suffixes.flatMap { $0 } : suffixes.flatMap { state + $0 }
        var hidden = embedding.take(MLXArray(tokens), axis: 0)
        var marks = attention.ranges.suffix(optionCounts.count).map { $0.upperBound - 1 }
        let fast = optimized && tokens.count > 64
        // After the last attention there is no communication between rows.
        // Preserve MLX's reduction order across the 64-row thin GEMM and the
        // final 14,336-wide split-K thresholds. Padding never enters attention
        // or the answer scores.
        let minimumRows = tokens.count > 14_336 / 3 ? 14_336 / 3 + 1 : 65
        let readouts = fast ? MLXArray(marks + Array(repeating: 0, count: max(0, minimumRows - marks.count))) : nil
        for (index, block) in blocks.enumerated() {
            hidden = block(hidden, attention: attention, readouts: index == blocks.count - 1 ? readouts : nil)
            if !fast || tokens.count > 4_096 { eval(hidden) }
        }
        if fast { marks = Array(marks.indices) }
        let selected = MLXFast.rmsNorm(hidden.take(MLXArray(marks), axis: 0), weight: norm, eps: 1e-5)
        let results = optionCounts.enumerated().map { index, count in
            let rows = head[0..<count]
            let logits = matmul(rows, selected[index]).asType(.float32)
            return softmax(logits, axis: -1)
        }
        eval(results)
        return results.map { $0.asArray(Float.self).map(Double.init) }
    }
}
