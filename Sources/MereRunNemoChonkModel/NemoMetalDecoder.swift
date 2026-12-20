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
    package static let capacity = 1_048_576
    static let hiddenRows = NemoMetalPrefill.rows

    static func cacheRows(for limit: Int) -> Int {
        let page = 8192
        return (limit + page - 1) / page * page
    }

    static let prefillRows = 64
    private let batchRows: Int
    private let root: URL
    private let queue: MTLCommandQueue
    private let embeddingTable: MTLBuffer
    private var vision: NemoMetalVision?
    private let ids: MTLBuffer
    private let output: MTLBuffer
    private let plan: NemoMetalPlan
    private var target = [NemoMetalOperation]()
    private let readout: [NemoMetalOperation]
    private var draft: NemoMetalDraft?
    private var allocated = 0
    private var position = 0
    private var verification = NemoVerification()
    private var limit = 0
    private var speculating = false
    private var cache = NemoMetalPrefix()
    package var cachedTokens: Int { cache.count }
    package private(set) var reusedTokens = 0
    package private(set) var drafted = 0
    package private(set) var accepted = 0
    package let hasDraft: Bool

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
        self.plan = plan
        hasDraft = draft
        plan.op("linear", ["hidden", "output.weight", "logits"], 262144*32, 3072, 262144, mode: .head)
        readout = plan.ops
        plan.ops = []
    }

    private func reserve(_ limit: Int, preserving prefix: Int) throws {
        let capacity = Self.cacheRows(for: limit)
        guard allocated != capacity else { return }
        // Release all bindings before resizing the individual KV tables.
        allocated = 0
        target = []
        draft = nil
        let shared = plan.buffers
        defer { plan.ops = []; plan.buffers = shared }
        plan.resize(to: capacity, preserving: prefix)
        let next = try plan.target()
        draft = hasDraft ? try plan.draft() : nil
        target = next
        allocated = capacity
    }

    private func encode(_ ops: [NemoMetalOperation], _ encoder: MTLComputeCommandEncoder, _ p: Int, _ n: Int) {
        for op in ops { op.encode(encoder, position: p, rows: n) }
    }

    // Bound the work between cancellation checks even when many prompt
    // rows share a matrix tile. Each operation binds all its own buffers.
    private func submitPrompt(_ ops: [NemoMetalOperation], rows: Int,
                              finish: (MTLComputeCommandEncoder) -> Void) throws {
        let parts = (rows + 511) / 512
        let count = (ops.count + parts - 1) / parts
        for start in stride(from: 0, to: ops.count, by: count) {
            let end = min(start + count, ops.count)
            try queue.nemoSubmit { encoder in
                for op in ops[start..<end] { op.encode(encoder, position: position, rows: rows) }
                if end == ops.count { finish(encoder) }
            }
        }
    }

    private func logits(_ row: Int) -> MLXArray {
        // The sampler can still be reading a previous row when the next
        // submission reuses the output buffer.
        MLXArray(Data(bytes: output.contents().advanced(by: row*1048576), count: 1048576),
                 [1, 1, 262144], dtype: .float32)
    }

    private var tokens: UnsafeMutablePointer<UInt32> { ids.contents().assumingMemoryBound(to: UInt32.self) }

    static func block(_ count: Int, maximum: Int) -> Int {
        if maximum > prefillRows && count >= 128 {
            let wide = min(maximum, count - count % 64)
            // Keep a lone 64-row tail of a 512-token block on the original
            // SIMD reduction path, including the draft's one-short prefix.
            if wide % 512 == 64 { return wide - 64 }
            // The last four writes must not overlap the three live history
            // samples. If the batch would wrap exactly, split at the last
            // 512-row boundary. In particular, 2,176 ends with 128 target
            // rows but only 127 draft pairs, which use the SIMD path.
            return wide.isMultiple(of: NemoMetalPlan.historyRows) ? (wide - 1) / 512 * 512 : wide
        }
        return count >= 4 ? min(prefillRows, count - count % 4) : min(count, 2)
    }

    package func prefill(_ prompt: [Int], images: [NemoChonkImagePlacement] = [],
                         limit: Int, speculate: Bool, reusePrefix: Bool = false,
                         documentEnd: Int? = nil) throws -> MLXArray {
        guard !prompt.isEmpty, prompt.count < limit, limit <= Self.capacity,
              prompt.allSatisfy({ (0..<262144).contains($0) }), !speculate || hasDraft else {
            throw NemoChonkError("Invalid Metal context or missing MTP weights.")
        }
        let points = reusePrefix && images.isEmpty
            ? NemoMetalPrefix.boundaries(for: prompt.count, documentEnd: documentEnd) : []
        var pending = cache
        // A cancelled or failed prefill must never publish a partial cache.
        cache = NemoMetalPrefix()
        reusedTokens = 0
        position = points.isEmpty || speculating != speculate
            ? 0 : pending.match(prompt, previous: tokens, draft: speculate)
        let start = position
        try reserve(limit, preserving: start)
        pending.resume(at: start, history: plan.history, retaining: points)
        verification = NemoVerification()
        accepted = 0
        drafted = 0
        self.limit = limit
        speculating = speculate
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
        let prefix = speculate ? draft.map { inputs?.binding($0.prefix) ?? $0.prefix } : nil
        // Pair each target block with the following token while the hidden
        // rows are live. Only the final prompt token has no successor yet.
        for stop in points + [prompt.count] where stop > start {
            try submitRows(promptTarget, prefix: prefix, until: stop, total: prompt.count)
            if stop < prompt.count { pending.save(at: stop, history: plan.history) }
        }
        cache = pending
        reusedTokens = start
        return logits(0)
    }

    private func submitRows(_ target: [NemoMetalOperation], prefix: [NemoMetalOperation]?,
                            until stop: Int, total: Int) throws {
        while position < stop {
            // Align resumed blocks with a fresh prefill. Neither the hidden
            // ring nor the sparse index kernel switch can bisect a batch.
            let remaining = min(stop - position, batchRows - position % batchRows)
            let n = Self.block(remaining, maximum: batchRows)
            let end = position + n
            try submitPrompt(target, rows: n) { encoder in
                if end == total { encode(readout, encoder, end - 1, 1) }
                if let prefix {
                    var i = position
                    let paired = min(end, total - 1)
                    while i < paired {
                        let count = Self.block(paired - i, maximum: batchRows)
                        encode(prefix, encoder, i, count)
                        i += count
                    }
                }
            }
            position = end
        }
    }

    package func step(_ token: Int) throws -> MLXArray {
        guard position > 0, position < limit, (0..<262144).contains(token) else {
            throw NemoChonkError("Invalid Metal decode position or token.")
        }
        if verification.accept(token, expected: Int(tokens[position])) {
            accepted += 1
            position += 1
            return logits(verification.row)
        }
        tokens[position] = UInt32(token)
        let proposals = speculating ? NemoVerification.proposalCount(remaining: limit - position) : 0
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
