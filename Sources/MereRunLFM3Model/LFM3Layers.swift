import Foundation
import MLX

/// One request's committed prefix and the current pass's tentative rows.
/// K/V is [2, 4, time, 128], convolution is [time, 2048]. The same gather
/// commits both, including non-contiguous paths through a verification tree.
final class LFM3History {
    let limit: Int?
    private let reservation: Int
    private var storage: MLXArray?
    private var offset = 0
    private var staged: MLXArray?
    private var joined: MLXArray?

    init(limit: Int? = nil, reservation: Int = 0) {
        self.limit = limit
        self.reservation = reservation
        if limit == 6 { storage = MLXArray.zeros([6, 2048], dtype: .float16) }
    }

    var past: MLXArray? {
        guard reservation > 0 else { return storage }
        return storage?[.ellipsis, ..<offset, 0...]
    }

    func stage(_ values: MLXArray) -> MLXArray {
        staged = values
        let result = including(values)
        if reservation == 0 { joined = result }
        return result
    }

    func including(_ values: MLXArray) -> MLXArray {
        guard reservation > 0 else {
            guard let storage else { return values }
            return concatenated([storage, values], axis: -2)
        }
        // Full K/V retains a writable tail for speculative rows. Keep the
        // valid length separate so a rejected branch is never visible. The
        // fixed prompt allocation avoids reallocating each prefill chunk.
        let end = offset + values.dim(2)
        if storage == nil {
            storage = MLXArray.zeros([2, 4, max(end, reservation), 128], dtype: values.dtype)
        } else if let current = storage, end > current.dim(2) {
            let extra = max(min(max(offset, 256), 4096), end - current.dim(2))
            storage = concatenated([current, MLXArray.zeros([2, 4, extra, 128], dtype: values.dtype)], axis: 2)
        }
        storage![.ellipsis, offset..<end, 0...] = values
        return storage![.ellipsis, ..<end, 0...]
    }

    func commit(_ rows: MLXArray? = nil) {
        guard let staged else { return }
        defer { self.staged = nil; joined = nil }
        if reservation > 0 {
            if let rows { _ = including(take(staged, rows, axis: 2)) }
            offset += rows?.size ?? staged.dim(2)
            return
        }
        let combined = rows.map { including(take(staged, $0, axis: -2)) } ?? joined!
        if let limit, combined.dim(-2) > limit {
            storage = contiguous(combined[.ellipsis, (-limit)..., 0...])
        } else {
            storage = combined
        }
    }
}

struct LFM3MLP {
    let gateUp, down: LFM3Linear
    let width: Int

    init(_ weights: LFM3GGUF, _ prefix: String, width: Int) throws {
        self.width = width
        gateUp = try weights.fused(prefix, input: 2048, [("ffn_gate", width), ("ffn_up", width)])
        down = try weights.linear(prefix + "ffn_down", width, 2048)
    }

    func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        let projected = gateUp(hidden)
        let gate = projected[0..., 0..<width]
        return down(gate * sigmoid(gate) * projected[0..., width...])
    }
}

struct LFM3Attention {
    enum Kind { case full, sliding, draft }
    let kind: Kind
    let input, output: LFM3Linear
    let qNorm, kNorm: MLXArray
    let frequencies: MLXArray

    init(_ weights: LFM3GGUF, _ prefix: String, kind: Kind) throws {
        self.kind = kind
        var components = [("attn_q", 2048), ("attn_k", 512), ("attn_v", 512)]
        if kind != .draft { components.append(("attn_gate", 16)) }
        input = try weights.fused(prefix, input: 2048, components)
        output = try weights.linear(prefix + "attn_output", 2048, 2048)
        qNorm = try weights.half(prefix + "attn_q_norm.weight", [128])
        kNorm = try weights.half(prefix + "attn_k_norm.weight", [128])
        // GGUF stores both sets of Q/K rows (and norm weights) in split-half
        // order. LFM3 keeps the full dimension's frequency progression even
        // when only the first 32 pairs rotate.
        frequencies = MLXArray((0..<64).map { i -> Float in
            if kind == .full && i >= 32 { return .infinity }
            return pow(kind == .sliding ? Float(10_000) : 1_000_000, Float(i) / 64)
        })
    }

    func normalized(_ values: MLXArray, weight: MLXArray, heads: Int, layout: LFM3Layout) -> MLXArray {
        let x = MLXFast.rmsNorm(values.reshaped(layout.count, heads, 128), weight: weight, eps: 1e-5)
        if let positions = layout.positions {
            let rotated = MLXFast.RoPE(x.reshaped(layout.count, heads, 1, 128), dimensions: 128,
                traditional: false, base: nil, scale: 1, offset: positions, freqs: frequencies)
            return rotated.transposed(2, 1, 0, 3)
        }
        return MLXFast.RoPE(x.reshaped(1, layout.count, heads, 128).transposed(0, 2, 1, 3),
            dimensions: 128, traditional: false, base: nil, scale: 1, offset: layout.offset, freqs: frequencies)
    }

    func keyValue(_ projected: MLXArray, layout: LFM3Layout) -> MLXArray {
        let k = normalized(projected[0..., 0..<512], weight: kNorm, heads: 4, layout: layout)
        let v = projected[0..., 512..<1024].reshaped(1, layout.count, 4, 128).transposed(0, 2, 1, 3)
        return concatenated([k, v], axis: 0)
    }

    func callAsFunction(_ x: MLXArray, layout: LFM3Layout, history: LFM3History) -> MLXArray {
        let values = input(x)
        let q = normalized(values[0..., 0..<2048], weight: qNorm, heads: 16, layout: layout)
        let block = keyValue(values[0..., 2048..<3072], layout: layout)
        let kv = kind == .draft ? history.including(block) : history.stage(block)
        let mask: LFM3Layout.Mask = switch kind {
        case .draft: .none
        case .full: layout.fullMask
        case .sliding: layout.slidingMask
        }
        var attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: kv[0..<1, .ellipsis], values: kv[1..<2, .ellipsis],
            scale: 1 / sqrt(Float(128)), mask: mask
        ).transposed(0, 2, 1, 3).reshaped(layout.count, 16, 128)
        if kind != .draft {
            attended = attended * sigmoid(values[0..., 3072...]).expandedDimensions(axis: -1)
        }
        return output(attended.reshaped(layout.count, 2048))
    }
}

struct LFM3ShortConv {
    let input, output: LFM3Linear
    let kernel: MLXArray

    init(_ weights: LFM3GGUF, _ prefix: String) throws {
        input = try weights.linear(prefix + "shortconv.in_proj", 2048, 6144)
        output = try weights.linear(prefix + "shortconv.out_proj", 2048, 2048)
        kernel = try weights.half(prefix + "shortconv.conv.weight", [2048, 7])
    }

    func callAsFunction(_ x: MLXArray, layout: LFM3Layout, history: LFM3History) -> MLXArray {
        let streams = input(x)
        let bx = streams[0..., 0..<2048] * streams[0..., 4096...]
        let all = history.stage(bx)
        let convolved: MLXArray
        if let indices = layout.convolution {
            let windows = take(all, indices, axis: 0)
            convolved = (windows.asType(.float32) * kernel.T).sum(axis: 1).asType(x.dtype)
        } else {
            convolved = conv1d(all.expandedDimensions(axis: 0), kernel.expandedDimensions(axis: -1),
                groups: 2048).reshaped(layout.count, 2048)
        }
        return output(streams[0..., 2048..<4096] * convolved)
    }
}
