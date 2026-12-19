#if os(macOS) && arch(arm64)
import Foundation
import Metal
import MLX

extension NemoMetalPlan {
    func target() throws -> [NemoMetalOperation] {
        ops = []
        op("embed", ["ids", "tok_embeddings.weight", "streams"], 3072)
        let pattern = NemoChonkCheckpoint.pattern
        for (i, kind) in pattern.enumerated() where kind != "E" {
            layer = "layers.\(i)."
            if kind == "-" {
                read("ffn")
                matrix("norm", "ffn.ffn.w1", "dense", 3072, 12288, "square")
                matrix("dense", "ffn.ffn.w2", "shared", 12288, 3072)
                write("ffn", "shared")
                continue
            }
            let hasExperts = pattern[i+1] == "E"
            if hasExperts { read("shortcut_moe", "shortcut") }
            read("attention")
            if kind == "M" { try recurrent() } else { try appendKV(); attention() }
            write("attention", "update")
            if hasExperts {
                read("ffn")
                moe()
                write("ffn", "shared", experts: true)
            }
        }
        op("readWide", ["streams", "wide_residual_readout.read_logit", "norm.weight", "hidden"], 256, mode: .hidden)
        return ops
    }

    func draft() throws -> (prefix: [NemoMetalOperation], predict: [NemoMetalOperation]) {
        ops = []
        layer = ""
        op("pairInputs", ["ids", "tok_embeddings.weight", "hidden", "mtp_norm_e.weight", "mtp_norm_h.weight", "pair"], 256)
        matrix("pair", "mtp_linear", "residual", 6144, 3072)
        layer = "mtp_layers.0."
        func norm(_ key: String, _ output: String, _ updates: Int) {
            op("residualNorm", ["residual", updates == 1 ? "update" : "shared", "routed", key + ".weight", output], 256, updates)
        }
        norm(layer + "attention_norm", "norm", 0)
        try appendKV()
        let prefix = ops
        ops = []
        norm(layer + "shortcut_moe_pre_norm", "shortcut", 0)
        attention()
        norm(layer + "ffn_norm", "norm", 1)
        moe()
        norm("mtp_norm", "draft", 2)
        layer = ""
        matrix("draft", "output", "logits", 3072, 262144)
        op("proposal", ["logits", "ids"], 256)
        return (prefix, ops)
    }
}

/// Every token (including an accepted proposal) is selected by the shared
/// target sampler. The head only guesses which next row to evaluate early.
package final class NemoMetalDecoder {
    package static var supported: Bool { MTLCreateSystemDefaultDevice()?.supportsFamily(.apple9) == true }
    package static let capacity = 32_768
    static let prefillRows = 64
    private let batchRows: Int
    private let queue: MTLCommandQueue
    private let ids: MTLBuffer
    private let output: MTLBuffer
    private let target: [NemoMetalOperation]
    private let readout: [NemoMetalOperation]
    private let prefix: [NemoMetalOperation]
    private let predict: [NemoMetalOperation]
    private var position = 0
    private var pending: Int?
    private var limit = 0
    package private(set) var drafted = 0
    package private(set) var accepted = 0
    package var hasDraft: Bool { !predict.isEmpty }

    package init(root: URL, draft: Bool) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple9),
              let queue = device.makeCommandQueue() else { throw NemoChonkError("Metal requires Apple GPU family 9 or newer.") }
        self.queue = queue
        let plan = try NemoMetalPlan(device: device, root: root, draft: draft)
        batchRows = plan.batchRows
        ids = plan.buffers["ids"]!
        output = plan.buffers["logits"]!
        target = try plan.target()
        plan.ops = []
        plan.op("linear", ["hidden", "output.weight", "logits"], 262144*32, 3072, 262144, mode: .head)
        readout = plan.ops
        (prefix, predict) = draft ? try plan.draft() : ([], [])
    }

    private func submit(_ body: (MTLComputeCommandEncoder) -> Void) throws {
        try Task.checkCancellation()
        try autoreleasepool {
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
            else { throw NemoChonkError("Cannot encode Metal submission.") }
            body(encoder)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if command.status != .completed { throw NemoChonkError(command.error?.localizedDescription ?? "Metal dispatch failed.") }
        }
    }

    private func encode(_ ops: [NemoMetalOperation], _ encoder: MTLComputeCommandEncoder, _ p: Int, _ n: Int) {
        for op in ops { op.encode(encoder, position: p, rows: n) }
    }

    private func logits(_ row: Int) -> MLXArray {
        // The sampler can still be reading a previous row when the next
        // submission reuses the output buffer.
        MLXArray(Data(bytes: output.contents().advanced(by: row*1048576), count: 1048576),
                 [1, 1, 262144], dtype: .float32)
    }

    private var tokens: UnsafeMutablePointer<UInt32> { ids.contents().assumingMemoryBound(to: UInt32.self) }

    static func block(_ count: Int, maximum: Int) -> Int {
        if maximum > prefillRows && count >= 128 { return min(maximum, count - count % 64) }
        return count >= 4 ? min(prefillRows, count - count % 4) : min(count, 2)
    }

    package func prefill(_ prompt: [Int], limit: Int, speculate: Bool) throws -> MLXArray {
        guard !prompt.isEmpty, prompt.count < limit, limit <= Self.capacity,
              prompt.allSatisfy({ (0..<262144).contains($0) }), !speculate || hasDraft else {
            throw NemoChonkError("Invalid Metal context or missing MTP weights.")
        }
        position = 0
        pending = nil
        accepted = 0
        drafted = 0
        self.limit = speculate ? limit : 0
        for (i, token) in prompt.enumerated() { tokens[i] = UInt32(token) }
        // Cover the prompt exactly without padding any causal or recurrent state.
        while position < prompt.count {
            let n = Self.block(prompt.count - position, maximum: batchRows)
            try submit {
                encode(target, $0, position, n)
                if position + n == prompt.count { encode(readout, $0, prompt.count - 1, 1) }
            }
            position += n
        }
        if speculate {
            var i = 0
            while i < position - 1 {
                let n = Self.block(position - 1 - i, maximum: batchRows)
                try submit { encode(prefix, $0, i, n) }
                i += n
            }
        }
        return logits(0)
    }

    package func step(_ token: Int) throws -> MLXArray {
        guard position > 0, position < Self.capacity, (0..<262144).contains(token) else {
            throw NemoChonkError("Invalid Metal decode position or token.")
        }
        let hit = pending == token
        pending = nil
        tokens[position] = UInt32(token)
        // On rejection the next target pass starts at the uncommitted row.
        // Its predecessor is still in the state ring. Attention only reads
        // through the current position and overwrites the rejected KV slot.
        let propose = !hit && position + 2 < limit
        try submit {
            if limit > 0 { encode(prefix, $0, position - 1, 1) }
            if propose { encode(predict, $0, position - 1, 1) }
            if !hit {
                let rows = propose ? 2 : 1
                encode(target, $0, position, rows)
                encode(readout, $0, position, rows)
            }
        }
        if propose {
            pending = Int(tokens[position+1])
            drafted += 1
        }
        if hit { accepted += 1 }
        position += 1
        return logits(hit ? 1 : 0)
    }
}
#endif
