#if os(macOS) && arch(arm64)
import Foundation
import Metal
import MLX

extension MTLCommandQueue {
    func nemoSubmit(_ body: (MTLComputeCommandEncoder) -> Void) throws {
        try Task.checkCancellation()
        try autoreleasepool {
            guard let command = makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
            else { throw NemoChonkError("Cannot encode Metal submission.") }
            body(encoder)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if command.status != .completed { throw NemoChonkError(command.error?.localizedDescription ?? "Metal dispatch failed.") }
        }
    }
}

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

    func draft() throws -> NemoMetalDraft {
        ops = []
        layer = ""
        let count = NemoMetalDraft.candidates
        try allocate("choices", count)
        op("shortlist", ["logits", "ids", "choices"], count, mode: .once)
        let shortlist = ops.removeLast()
        // The second proposal pairs its token with the draft's own readout.
        op("pairInputs", ["ids", "tok_embeddings.weight", "draft", "mtp_norm_e.weight", "mtp_norm_h.weight", "pair"], 256, 1)
        let next = ops.removeLast()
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
        op("draftScores", ["draft", "output.weight", "choices", "logits"], count*32, 3072)
        op("proposal", ["logits", "ids", "choices"], 256, count)
        return NemoMetalDraft(shortlist: shortlist, prefix: prefix, continuation: [next] + prefix.dropFirst(), predict: ops)
    }
}

/// Every token (including an accepted proposal) is selected by the shared
/// target sampler. The head only guesses which next row to evaluate early.
package final class NemoMetalDecoder {
    package static var supported: Bool { MTLCreateSystemDefaultDevice()?.supportsFamily(.apple9) == true }
    package static let capacity = 32_768
    static let prefillRows = 64
    private let batchRows: Int
    private let root: URL
    private let queue: MTLCommandQueue
    private let embeddingTable: MTLBuffer
    private var vision: NemoMetalVision?
    private let ids: MTLBuffer
    private let output: MTLBuffer
    private let target: [NemoMetalOperation]
    private let readout: [NemoMetalOperation]
    private let draft: NemoMetalDraft?
    private var position = 0
    private var verification = NemoVerification()
    private var limit = 0
    package private(set) var drafted = 0
    package private(set) var accepted = 0
    package var hasDraft: Bool { draft != nil }

    package init(root: URL, draft: Bool) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple9),
              let queue = device.makeCommandQueue() else { throw NemoChonkError("Metal requires Apple GPU family 9 or newer.") }
        self.root = root
        self.queue = queue
        let plan = try NemoMetalPlan(device: device, root: root, draft: draft)
        batchRows = plan.batchRows
        embeddingTable = plan.buffers["tok_embeddings.weight"]!
        ids = plan.buffers["ids"]!
        output = plan.buffers["logits"]!
        target = try plan.target()
        plan.ops = []
        plan.op("linear", ["hidden", "output.weight", "logits"], 262144*32, 3072, 262144, mode: .head)
        readout = plan.ops
        self.draft = draft ? try plan.draft() : nil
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

    package func prefill(_ prompt: [Int], images: [NemoChonkImagePlacement] = [],
                         limit: Int, speculate: Bool) throws -> MLXArray {
        guard !prompt.isEmpty, prompt.count < limit, limit <= Self.capacity,
              prompt.allSatisfy({ (0..<262144).contains($0) }), !speculate || hasDraft else {
            throw NemoChonkError("Invalid Metal context or missing MTP weights.")
        }
        position = 0
        verification = NemoVerification()
        accepted = 0
        drafted = 0
        self.limit = speculate ? limit : 0
        for (i, token) in prompt.enumerated() { tokens[i] = UInt32(token) }
        let inputs: NemoMetalPrompt?
        if images.isEmpty {
            inputs = nil
        } else {
            let tower = try vision ?? NemoMetalVision(root: root, queue: queue)
            vision = tower
            inputs = try tower.prompt(ids: ids, table: embeddingTable, count: prompt.count, images: images)
        }
        let promptTarget = inputs?.binding(target) ?? target
        // Cover the prompt exactly without padding any causal or recurrent state.
        while position < prompt.count {
            let n = Self.block(prompt.count - position, maximum: batchRows)
            try queue.nemoSubmit {
                encode(promptTarget, $0, position, n)
                if position + n == prompt.count { encode(readout, $0, prompt.count - 1, 1) }
            }
            position += n
        }
        if speculate, let draft {
            let prefix = inputs?.binding(draft.prefix) ?? draft.prefix
            var i = 0
            while i < position - 1 {
                let n = Self.block(position - 1 - i, maximum: batchRows)
                try queue.nemoSubmit { encode(prefix, $0, i, n) }
                i += n
            }
        }
        return logits(0)
    }

    package func step(_ token: Int) throws -> MLXArray {
        guard position > 0, position < Self.capacity, (0..<262144).contains(token) else {
            throw NemoChonkError("Invalid Metal decode position or token.")
        }
        if verification.accept(token, expected: Int(tokens[position])) {
            accepted += 1
            position += 1
            return logits(verification.row)
        }
        tokens[position] = UInt32(token)
        let proposals = NemoVerification.proposalCount(remaining: limit - position)
        let rows = 1 + proposals
        try queue.nemoSubmit { encoder in
            if proposals > 0, let draft {
                // No GPU submission is needed on a hit. Catch up the draft KV
                // here using committed target states, replacing speculative KV.
                let skipped = verification.row
                if skipped > 0 { encode(draft.prefix, encoder, position-1-skipped, skipped) }
                draft.shortlist.encode(encoder, position: position, rows: verification.rows)
                encode(draft.prefix, encoder, position-1, 1)
                encode(draft.predict, encoder, position-1, 1)
                if proposals == 2 {
                    encode(draft.continuation, encoder, position, 1)
                    encode(draft.predict, encoder, position, 1)
                }
            }
            // The target always scores its full vocabulary. On rejection,
            // restart at the first uncommitted row, overwriting rejected KV.
            encode(target, encoder, position, rows)
            encode(readout, encoder, position, rows)
        }
        verification = NemoVerification(rows: rows)
        drafted += proposals
        position += 1
        return logits(0)
    }
}
#endif
