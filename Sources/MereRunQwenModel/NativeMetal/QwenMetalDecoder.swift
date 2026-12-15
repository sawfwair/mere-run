#if os(macOS) && arch(arm64)
import Foundation
import Metal

package struct QwenMetalMultimodalInput {
    /// BF16 (`UInt16`) vision embeddings (`2048` elements each) keyed by prompt token index.
    package let visionEmbeddingsByPosition: [Int: [UInt16]]
    /// Interleaved 3D MRoPE `(t, h, w)` positions for each prompt token (`count == prompt.count`).
    package let mropePositions: [SIMD3<UInt32>]
    /// Scalar offset added to `position` during 1D text decode after multimodal prefill.
    package let ropeDelta: Int

    package init(
        visionEmbeddingsByPosition: [Int: [UInt16]],
        mropePositions: [SIMD3<UInt32>],
        ropeDelta: Int
    ) {
        self.visionEmbeddingsByPosition = visionEmbeddingsByPosition
        self.mropePositions = mropePositions
        self.ropeDelta = ropeDelta
    }
}

package struct QwenMetalExecutionOptions {
    package var kvPrecision: NativeKVCachePrecision = .bf16
    package var multimodal: QwenMetalMultimodalInput?
    package var lora: QwenMetalLoRA?
    package var prefixCache: QwenMetalPrefixCache?
    package var readPrefixCache: Bool = false
    package var writePrefixCache: Bool = false
    package var semanticCheckpoints: Set<Int> = []

    package init(
        kvPrecision: NativeKVCachePrecision = .bf16,
        multimodal: QwenMetalMultimodalInput? = nil,
        lora: QwenMetalLoRA? = nil,
        prefixCache: QwenMetalPrefixCache? = nil,
        readPrefixCache: Bool = false,
        writePrefixCache: Bool = false,
        semanticCheckpoints: Set<Int> = []
    ) {
        self.kvPrecision = kvPrecision
        self.multimodal = multimodal
        self.lora = lora
        self.prefixCache = prefixCache
        self.readPrefixCache = readPrefixCache
        self.writePrefixCache = writePrefixCache
        self.semanticCheckpoints = semanticCheckpoints
    }
}

package struct QwenMetalPrefixStats: Sendable, Equatable {
    package var cacheReadTokens: Int = 0
    package var cacheWrittenTokens: Int = 0
    package var hit: Bool = false

    package init(cacheReadTokens: Int = 0, cacheWrittenTokens: Int = 0, hit: Bool = false) {
        self.cacheReadTokens = cacheReadTokens
        self.cacheWrittenTokens = cacheWrittenTokens
        self.hit = hit
    }
}

/// Single-device Qwen4 HC8 native Metal decoder.
/// Supports BF16/Q8/Q4 KV up to 262,144 tokens (dense <= 2,048, QSA sparse > 2,048),
/// DFlash2 speculative decoding, full FP32 logits readout, multimodal vision + 3D MRoPE,
/// dynamic PEFT LoRA deltas, and GPU-blitted prefix/slot state snapshots.
package final class QwenMetalDecoder {
    package static let capacity = 2048
    package static let maxCapacity = 262_144

    private let queue: MTLCommandQueue
    private let ngrams: QwenMetalNGrams
    private let plan: QwenMetalPlan
    private let input: MTLBuffer
    private let output: MTLBuffer
    private let logitsBuffer: MTLBuffer
    private let logitsHead: QwenMetalDispatch?
    private var program: [QwenMetalDispatch]
    private let bodyCount: Int
    private let headIndex: Int
    private let earlyCommitCount: Int
    private let maxPrefillWidth: Int
    private let draft: QwenMetalDraft?
    package var usesDraft: Bool { draft != nil }
    package var device: MTLDevice { plan.weights.device }
    package var activeKVCapacity: Int { plan.kvCapacity }
    package var activeKVPrecision: NativeKVCachePrecision { plan.kvPrecision }
    package var committedTokenCount: Int { history.count }

    private var history: [Int] = []
    private var useQSA = false
    private var ropeDelta = 0
    private var hasMultimodalPositions = false
    private var activeLoRAKey: String?
    private var activeLoRAOps: [Int: [QwenMetalDispatch]] = [:]

    package static func supports(_ config: Q35Config) -> Bool {
        let t = config.textConfig
        return config.usesReleasedQwen4 && t.numHiddenLayers == 40 && t.hiddenSize == 2048
            && t.vocabSize == 248320 && t.hyperConnectionCount == 4 && t.hyperConnectionLowRank == 256
            && t.numAttentionHeads == 16 && t.numKeyValueHeads == 2 && t.headDim == 256
            && t.layerTypes == (0..<40).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }
            && t.linearNumKeyHeads == 16 && t.linearNumValueHeads == 32 && t.linearConvKernelDim == 4
            && t.linearKeyHeadDim == 128 && t.linearValueHeadDim == 128 && t.outputGateType == "sigmoid"
            && t.attnOutputGate && !t.attentionBias && t.rmsNormEps == 1e-6
            && t.ropeParameters.ropeTheta == 10_000_000 && t.ropeParameters.partialRotaryFactor == 0.25
            && t.numExperts == 256 && t.numExpertsPerTok == 8 && t.moeIntermediateSize == 512
            && t.sharedExpertIntermediateSize == 512 && t.pleLayerIds == [2] && t.pleConvKernelSize == 4
            && t.pleEmbeddingDimensions == 2048 && t.ngramSize == 3 && t.headsPerNgram == 8
            && t.ngramVocabSizeBase == 10_000_000 && t.indexerBudget == capacity
            && t.indexerCompressionRatio == 4 && t.indexerHeadDimension == 128
            && t.indexerHeadCount == 4 && t.indexerKVHeadCount == 1
            && config.quantization?.bits == 4 && config.quantization?.mode == "affine"
            && config.quantization?.groupSize == 64
    }

    package init(root: URL, config: Q35Config, draftRoot: URL? = nil, expectedDraftWeightsSHA256: String? = nil) throws {
        guard Self.supports(config) else { throw NativeMetalFailure("Unsupported geometry or quantization.") }
        guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
            throw NativeMetalFailure("A Metal device is required.")
        }
        if let draftRoot { try QwenMetalDraft.validate(root: draftRoot, expectedWeightsSHA256: expectedDraftWeightsSHA256) }
        self.queue = queue
        let weights = try QwenMetalWeights(root: root, device: gpu)
        ngrams = try QwenMetalNGrams(weights, config: config)
        let plan = try QwenMetalPlan(weights, enableDraft: draftRoot != nil)
        try plan.build()
        self.plan = plan
        if let draftRoot, let features = plan.observations {
            draft = try QwenMetalDraft(plan: plan, root: draftRoot, features: features)
        } else {
            draft = nil
        }
        program = plan.steps
        bodyCount = plan.bodyCount
        headIndex = plan.headIndex
        earlyCommitCount = plan.earlyCommitCount
        maxPrefillWidth = plan.maxPrefillWidth
        input = plan.ple
        output = plan.prediction
        logitsBuffer = plan.logits
        logitsHead = plan.logitsHead
    }

    private func configureLoRA(_ lora: QwenMetalLoRA?) throws {
        let key = lora?.cacheKey
        guard key != activeLoRAKey else { return }
        if let lora {
            activeLoRAOps = try lora.compileDispatches(for: plan)
            activeLoRAKey = key
        } else {
            activeLoRAOps.removeAll(keepingCapacity: false)
            activeLoRAKey = nil
        }
    }

    package func captureSnapshot(
        anchorToken: Int? = nil,
        captureDraftProposals: Bool = false
    ) throws -> QwenMetalStateSnapshot {
        try QwenMetalStateSnapshot(
            tokens: history,
            kvPrecision: plan.kvPrecision,
            useQSA: useQSA,
            ropeDelta: ropeDelta,
            hasMultimodalPositions: hasMultimodalPositions,
            plan: plan,
            draft: draft,
            queue: queue,
            anchorToken: anchorToken,
            captureDraftProposals: captureDraftProposals
        )
    }

    package func restoreSnapshot(
        _ snapshot: QwenMetalStateSnapshot,
        maxTotalTokens: Int,
        lora: QwenMetalLoRA? = nil
    ) throws {
        try configureLoRA(lora)
        let needed = max(snapshot.tokenCount, maxTotalTokens)
        useQSA = snapshot.useQSA || needed > Self.capacity
        ropeDelta = snapshot.ropeDelta
        hasMultimodalPositions = snapshot.hasMultimodalPositions
        try plan.ensureCapacity(needed, precision: snapshot.kvPrecision, program: &program)
        try snapshot.restore(into: plan, draft: draft, queue: queue)
        history = snapshot.tokens
        plan.setRotaryMode(useMRoPE: false, ropeDelta: ropeDelta,
                           useAllPositions: hasMultimodalPositions, program: &program)
    }

    package func warmPrefixCache(
        prompt: [Int],
        options: QwenMetalExecutionOptions
    ) throws -> QwenMetalPrefixStats {
        guard !prompt.isEmpty, prompt.count <= Self.maxCapacity,
              prompt.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        try configureLoRA(options.lora)
        let needed = prompt.count
        let needsQSA = needed > Self.capacity
        if options.readPrefixCache, let cache = options.prefixCache,
           let exact = cache.lookup(
            tokens: prompt, kvPrecision: options.kvPrecision, needsQSA: needsQSA,
            loraKey: options.lora?.cacheKey, allowExact: true
           ), exact.tokenCount == prompt.count {
            return QwenMetalPrefixStats(cacheReadTokens: prompt.count, cacheWrittenTokens: 0, hit: true)
        }
        let (_, stats) = try prefillInternal(
            prompt: prompt, maxTotalTokens: needed, options: options,
            predictAtEnd: false, draftAtEnd: false, logitsAtEnd: false
        )
        var out = stats
        if options.writePrefixCache, let cache = options.prefixCache {
            let snap = try captureSnapshot()
            cache.store(snap, loraKey: options.lora?.cacheKey)
            out.cacheWrittenTokens = max(out.cacheWrittenTokens, prompt.count)
        }
        return out
    }

    package func prefillGreedy(
        prompt: [Int],
        limit: Int,
        options: QwenMetalExecutionOptions = .init()
    ) throws -> (anchor: Int, stats: QwenMetalPrefixStats) {
        guard !prompt.isEmpty, prompt.count <= Self.maxCapacity, limit > 0,
              limit <= Self.maxCapacity - prompt.count,
              prompt.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        let (lastChunkCount, stats) = try prefillInternal(
            prompt: prompt, maxTotalTokens: prompt.count + limit, options: options,
            predictAtEnd: true, draftAtEnd: draft != nil && limit > 1, logitsAtEnd: false
        )
        let predictions = output.contents().assumingMemoryBound(to: UInt32.self)
        let anchor = Int(predictions[lastChunkCount > 8 ? 0 : (lastChunkCount - 1)])
        return (anchor, stats)
    }

    /// Runs one greedy decode iteration (1..8 speculative tokens when DFlash2 is active, else 1 token).
    package func stepGreedy(
        anchor: Int,
        remaining: Int,
        eos: Set<Int>,
        shouldContinue: ((Int) -> Bool)? = nil,
        emit: (Int) -> Void
    ) throws -> (nextAnchor: Int, emitted: Int, finished: Bool) {
        guard remaining > 0 else { return (anchor, 0, true) }
        try Task.checkCancellation()
        guard anchor < 248320 else { throw NativeMetalFailure("No finite prediction.") }
        if eos.contains(anchor) { return (anchor, 0, true) }
        emit(anchor)
        var left = remaining - 1
        var emittedCount = 1
        if left == 0 { return (anchor, emittedCount, true) }
        if let shouldContinue, !shouldContinue(anchor) { return (anchor, emittedCount, true) }

        let candidates: [Int]
        if let draft {
            let conf = draft.confidence.contents().assumingMemoryBound(to: Float.self)
            let scores = UnsafeBufferPointer(start: conf.advanced(by: 1), count: min(left, 7))
            let width = Self.verificationDepth(scores)
            let ids = draft.output.contents().assumingMemoryBound(to: UInt32.self)
            candidates = (1...7).prefix(width).map { Int(ids[$0]) }
        } else {
            candidates = []
        }
        let block = [anchor] + candidates
        if hasMultimodalPositions && useQSA {
            let allPosPtr = plan.allPositions.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            for idx in 0..<block.count {
                let p = UInt32(bitPattern: Int32(history.count + idx + ropeDelta))
                allPosPtr[history.count + idx] = SIMD4(p, p, p, 0)
            }
        }
        try execute(block, predict: true, draftMode: (draft != nil && left > 1) ? .verify : .none, useMultimodalChunk: false)
        let predictions = output.contents().assumingMemoryBound(to: UInt32.self)
        let accepted = Self.acceptedPrefix(candidates, predictions: UnsafeBufferPointer(
            start: predictions, count: candidates.count + 1
        ))
        history.removeLast(candidates.count - accepted)
        for token in candidates.prefix(accepted) {
            try Task.checkCancellation()
            if eos.contains(token) { return (token, emittedCount, true) }
            emit(token)
            emittedCount += 1
            left -= 1
            if left == 0 { return (token, emittedCount, true) }
            if let shouldContinue, !shouldContinue(token) { return (token, emittedCount, true) }
        }
        return (Int(predictions[accepted]), emittedCount, false)
    }

    @discardableResult
    package func generate(
        prompt: [Int], limit: Int, eos: Set<Int>,
        options: QwenMetalExecutionOptions = .init(),
        shouldContinue: ((Int) -> Bool)? = nil, emit: (Int) -> Void
    ) throws -> QwenMetalPrefixStats {
        guard !prompt.isEmpty, prompt.count <= Self.maxCapacity, limit >= 0,
              limit <= Self.maxCapacity - prompt.count,
              prompt.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        guard limit > 0 else { return QwenMetalPrefixStats() }
        var (anchor, stats) = try prefillGreedy(prompt: prompt, limit: limit, options: options)
        var remaining = limit
        while remaining > 0 {
            let step = try stepGreedy(
                anchor: anchor, remaining: remaining, eos: eos,
                shouldContinue: shouldContinue, emit: emit
            )
            remaining -= step.emitted
            anchor = step.nextAnchor
            if step.finished { break }
        }
        return stats
    }

    /// Prefills a prompt and returns the 248,320 FP32 logits for the last prompt token plus prefix cache stats.
    package func prefillLogits(
        prompt: [Int],
        maxTotalTokens: Int,
        options: QwenMetalExecutionOptions = .init()
    ) throws -> (logits: UnsafeBufferPointer<Float>, stats: QwenMetalPrefixStats) {
        guard !prompt.isEmpty, prompt.count <= Self.maxCapacity, maxTotalTokens <= Self.maxCapacity,
              prompt.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        let (_, stats) = try prefillInternal(
            prompt: prompt, maxTotalTokens: max(prompt.count, maxTotalTokens), options: options,
            predictAtEnd: false, draftAtEnd: false, logitsAtEnd: true
        )
        return (
            UnsafeBufferPointer(start: logitsBuffer.contents().assumingMemoryBound(to: Float.self), count: 248320),
            stats
        )
    }

    /// Advances the native Metal session by one committed token and returns its 248,320 FP32 logits.
    package func decodeNextLogits(token: Int) throws -> UnsafeBufferPointer<Float> {
        guard (0..<248320).contains(token), history.count + 1 <= plan.kvCapacity else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        if hasMultimodalPositions && useQSA {
            let p = UInt32(bitPattern: Int32(history.count + ropeDelta))
            plan.allPositions.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)[history.count] = SIMD4(p, p, p, 0)
        }
        try executeForLogits([token], readLogits: true, useMultimodalChunk: false)
        return UnsafeBufferPointer(start: logitsBuffer.contents().assumingMemoryBound(to: Float.self), count: 248320)
    }

    private func prefillInternal(
        prompt: [Int],
        maxTotalTokens: Int,
        options: QwenMetalExecutionOptions,
        predictAtEnd: Bool,
        draftAtEnd: Bool,
        logitsAtEnd: Bool
    ) throws -> (lastChunkCount: Int, stats: QwenMetalPrefixStats) {
        try configureLoRA(options.lora)
        let needed = max(prompt.count, maxTotalTokens)
        let multimodal = options.multimodal
        if let multimodal {
            guard multimodal.mropePositions.count == prompt.count else {
                throw NativeMetalFailure("MRoPE positions count did not match prompt token count.")
            }
        }
        history.removeAll(keepingCapacity: true)
        useQSA = needed > Self.capacity
        ropeDelta = multimodal?.ropeDelta ?? 0
        hasMultimodalPositions = multimodal != nil
        try plan.ensureCapacity(needed, precision: options.kvPrecision, program: &program)

        var startOffset = 0
        var stats = QwenMetalPrefixStats()
        if multimodal == nil, options.readPrefixCache, let cache = options.prefixCache,
           let hit = cache.lookup(
            tokens: prompt, kvPrecision: options.kvPrecision, needsQSA: useQSA,
            loraKey: options.lora?.cacheKey, allowExact: false
           ) {
            try hit.restore(into: plan, draft: draft, queue: queue)
            history = hit.tokens
            startOffset = hit.tokenCount
            stats.cacheReadTokens = hit.tokenCount
            stats.hit = true
        }

        if let multimodal {
            let allPosPtr = plan.allPositions.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            for (idx, pos3) in multimodal.mropePositions.enumerated() {
                allPosPtr[idx] = SIMD4(pos3.x, pos3.y, pos3.z, 0)
            }
            plan.setRotaryMode(useMRoPE: true, ropeDelta: 0, useAllPositions: true, program: &program)
        } else {
            plan.setRotaryMode(useMRoPE: false, ropeDelta: 0, useAllPositions: false, program: &program)
        }

        let sortedCheckpoints = options.writePrefixCache && multimodal == nil
            ? options.semanticCheckpoints.filter { $0 > startOffset && $0 < prompt.count }.sorted()
            : []
        var nextCPIdx = 0
        var cursor = startOffset
        var lastChunkCount = 1

        while cursor < prompt.count {
            var end = min(cursor + maxPrefillWidth, prompt.count)
            if nextCPIdx < sortedCheckpoints.count, sortedCheckpoints[nextCPIdx] < end {
                end = sortedCheckpoints[nextCPIdx]
            }
            let isLast = end == prompt.count
            let chunk = Array(prompt[cursor..<end])
            lastChunkCount = chunk.count

            var useMultimodalChunk = false
            if let multimodal {
                let mropePtr = plan.mropePos.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
                let maskPtr = plan.visionMask.contents().assumingMemoryBound(to: UInt8.self)
                let embedPtr = plan.visionEmbeds.contents().assumingMemoryBound(to: UInt16.self)
                for row in 0..<chunk.count {
                    let pos3 = multimodal.mropePositions[cursor + row]
                    mropePtr[row] = SIMD4(pos3.x, pos3.y, pos3.z, 0)
                    if let vec = multimodal.visionEmbeddingsByPosition[cursor + row], vec.count == 2048 {
                        maskPtr[row] = 1
                        vec.withUnsafeBufferPointer { src in
                            if let base = src.baseAddress {
                                embedPtr.advanced(by: row * 2048).update(from: base, count: 2048)
                            }
                        }
                        useMultimodalChunk = true
                    } else {
                        maskPtr[row] = 0
                    }
                }
            }

            if logitsAtEnd {
                try executeForLogits(chunk, readLogits: isLast, useMultimodalChunk: useMultimodalChunk)
            } else {
                try execute(
                    chunk,
                    predict: isLast && predictAtEnd,
                    draftMode: (isLast && draftAtEnd) ? .prefill : .none,
                    useMultimodalChunk: useMultimodalChunk
                )
            }

            if nextCPIdx < sortedCheckpoints.count, end == sortedCheckpoints[nextCPIdx] {
                if let cache = options.prefixCache {
                    let snap = try captureSnapshot()
                    cache.store(snap, loraKey: options.lora?.cacheKey)
                    stats.cacheWrittenTokens = max(stats.cacheWrittenTokens, end)
                }
                nextCPIdx += 1
            }
            cursor = end
        }

        if multimodal != nil {
            plan.setRotaryMode(useMRoPE: false, ropeDelta: ropeDelta, useAllPositions: true, program: &program)
        }
        return (lastChunkCount, stats)
    }

    private func encodeStep(
        _ ops: [QwenMetalDispatch],
        index: Int,
        encoder: MTLComputeCommandEncoder,
        rows: Int,
        position: Int,
        isTarget: Bool,
        useMultimodalChunk: Bool,
        currentPipeline: inout MTLComputePipelineState?
    ) {
        if isTarget && index == 0 && useMultimodalChunk, let mmEmbed = plan.embedMultimodalOp {
            mmEmbed.encode(encoder, rows: rows, currentPipeline: &currentPipeline)
        } else {
            if isTarget && ops[index].shouldSkip(useQSA: useQSA, position: position, count: rows) { return }
            ops[index].encode(encoder, rows: rows, currentPipeline: &currentPipeline)
        }
        if isTarget && !activeLoRAOps.isEmpty, let loraDispatches = activeLoRAOps[index] {
            for lop in loraDispatches {
                lop.encode(encoder, rows: rows, currentPipeline: &currentPipeline)
            }
        }
    }

    private func executeForLogits(_ tokens: [Int], readLogits: Bool, useMultimodalChunk: Bool) throws {
        let position = history.count
        ngrams.populateBatch(input, tokens: tokens, history: &history)
        try Task.checkCancellation()
        try autoreleasepool {
            guard let headOp = logitsHead else { throw NativeMetalFailure("Missing logits head dispatch.") }
            var step = SIMD2(UInt32(position), UInt32(tokens.count))
            let tokenIDs = tokens.map(UInt32.init)
            let limit = readLogits ? headIndex : bodyCount
            func configure(_ encoder: MTLComputeCommandEncoder) {
                tokenIDs.withUnsafeBytes { raw in
                    encoder.setBytes(raw.baseAddress!, length: raw.count, index: 10)
                }
                encoder.setBytes(&step, length: 8, index: 12)
            }
            guard var command = queue.makeCommandBufferWithUnretainedReferences(),
                  var encoder = command.makeComputeCommandEncoder() else {
                throw NativeMetalFailure("Cannot encode logits step.")
            }
            configure(encoder)
            var currentPipeline: MTLComputePipelineState?
            let splitAt = (earlyCommitCount > 0 && earlyCommitCount < limit) ? earlyCommitCount : 0
            if splitAt > 0 {
                for idx in 0..<splitAt {
                    encodeStep(program, index: idx, encoder: encoder, rows: tokens.count,
                               position: position, isTarget: true, useMultimodalChunk: useMultimodalChunk,
                               currentPipeline: &currentPipeline)
                }
                encoder.endEncoding()
                command.commit()
                guard let nextCmd = queue.makeCommandBufferWithUnretainedReferences(),
                      let nextEnc = nextCmd.makeComputeCommandEncoder() else {
                    throw NativeMetalFailure("Cannot encode logits continuation.")
                }
                command = nextCmd; encoder = nextEnc
                configure(encoder)
                currentPipeline = nil
            }
            for idx in splitAt..<limit {
                encodeStep(program, index: idx, encoder: encoder, rows: tokens.count,
                           position: position, isTarget: true, useMultimodalChunk: useMultimodalChunk,
                           currentPipeline: &currentPipeline)
            }
            if readLogits {
                var headStep = SIMD2(UInt32(position + tokens.count - 1), UInt32(1))
                let mixedOffset = (tokens.count - 1) * 2048 * 2
                encoder.setBytes(&headStep, length: 8, index: 12)
                headOp.encode(encoder, rows: 1, currentPipeline: &currentPipeline, arg3Offset: mixedOffset)
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw NativeMetalFailure(command.error?.localizedDescription ?? "GPU logits execution failed.")
            }
        }
    }

    static func acceptedPrefix(_ candidates: [Int], predictions: UnsafeBufferPointer<UInt32>) -> Int {
        zip(candidates, predictions).prefix { $0 == Int($1) }.count
    }

    /// Approximate M5 Max costs in milliseconds for the dense-window HC8 pack.
    /// Confidence affects only the amount of work, never the acceptance decision.
    static func verificationDepth(_ scores: UnsafeBufferPointer<Float>) -> Int {
        let base: Float = 8.5
        let perRow: Float = 1.1
        var best: Float = 1 / base
        var probability: Float = 1
        var expected: Float = 1
        var depth = 0
        for (i, score) in scores.enumerated() {
            probability *= score
            expected += probability
            let rate = expected / (base + perRow * Float(i + 1))
            if rate > best {
                depth = i + 1
                best = rate
            }
        }
        return depth
    }

    private enum DraftMode { case none, prefill, verify }

    private func execute(
        _ tokens: [Int], predict: Bool, draftMode: DraftMode = .none, useMultimodalChunk: Bool = false
    ) throws {
        guard (1...maxPrefillWidth).contains(tokens.count), history.count + tokens.count <= plan.kvCapacity,
              tokens.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid verification block.")
        }
        let position = history.count
        ngrams.populateBatch(input, tokens: tokens, history: &history)
        try submit(program, position: position, tokens: tokens, end: predict ? program.count : bodyCount,
                   contextWaves: draft?.contextWaves, isTarget: true, draftMode: draftMode,
                   useMultimodalChunk: useMultimodalChunk)
    }

    private func submit(_ ops: [QwenMetalDispatch], position: Int, tokens: [Int],
                        end: Int? = nil, contextWaves: [[QwenMetalDispatch]]? = nil,
                        isTarget: Bool = false, draftMode: DraftMode = .none,
                        useMultimodalChunk: Bool = false) throws {
        try Task.checkCancellation()
        try autoreleasepool {
            var step = SIMD2(UInt32(position), UInt32(tokens.count))
            let tokenIDs = tokens.map(UInt32.init)
            let limit = end ?? ops.count
            let singleTailHead = isTarget && limit == ops.count && tokens.count > 8
            var headStep = SIMD2(UInt32(position + tokens.count - 1), UInt32(1))
            let headMixedOffset = singleTailHead ? (tokens.count - 1) * 2048 * 2 : 0
            func configure(_ encoder: MTLComputeCommandEncoder) {
                tokenIDs.withUnsafeBytes { raw in
                    encoder.setBytes(raw.baseAddress!, length: raw.count, index: 10)
                }
                encoder.setBytes(&step, length: 8, index: 12)
            }
            func makeCommandAndEncoder(concurrent: Bool = false) throws -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
                guard let command = queue.makeCommandBufferWithUnretainedReferences(),
                      let encoder = concurrent
                        ? command.makeComputeCommandEncoder(dispatchType: .concurrent)
                        : command.makeComputeCommandEncoder() else {
                    throw NativeMetalFailure("Cannot encode the next position.")
                }
                configure(encoder)
                return (command, encoder)
            }
            var (command, encoder) = try makeCommandAndEncoder(concurrent: false)
            var currentPipeline: MTLComputePipelineState?
            let splitAt = (isTarget && earlyCommitCount > 0 && earlyCommitCount < limit) ? earlyCommitCount : 0
            if splitAt > 0 {
                for idx in 0..<splitAt {
                    encodeStep(ops, index: idx, encoder: encoder, rows: tokens.count,
                               position: position, isTarget: isTarget, useMultimodalChunk: useMultimodalChunk,
                               currentPipeline: &currentPipeline)
                }
                encoder.endEncoding()
                command.commit()
                (command, encoder) = try makeCommandAndEncoder(concurrent: false)
                currentPipeline = nil
            }
            if isTarget, let waves = contextWaves, limit == ops.count, headIndex > splitAt, headIndex + 1 < ops.count {
                let headIdx = headIndex
                for idx in splitAt..<headIdx {
                    encodeStep(ops, index: idx, encoder: encoder, rows: tokens.count,
                               position: position, isTarget: true, useMultimodalChunk: useMultimodalChunk,
                               currentPipeline: &currentPipeline)
                }
                encoder.endEncoding()
                guard let tailEncoder = command.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                    throw NativeMetalFailure("Cannot encode the target tail.")
                }
                configure(tailEncoder)
                currentPipeline = nil
                if singleTailHead {
                    tailEncoder.setBytes(&headStep, length: 8, index: 12)
                    ops[headIdx].encode(tailEncoder, rows: 1, currentPipeline: &currentPipeline, arg3Offset: headMixedOffset)
                    tailEncoder.setBytes(&step, length: 8, index: 12)
                } else {
                    ops[headIdx].encode(tailEncoder, rows: tokens.count, currentPipeline: &currentPipeline)
                }
                for cop in waves[0] { cop.encode(tailEncoder, rows: tokens.count, currentPipeline: &currentPipeline) }
                tailEncoder.memoryBarrier(scope: .buffers)
                ops[headIdx + 1].encode(tailEncoder, rows: singleTailHead ? 1 : tokens.count, currentPipeline: &currentPipeline)
                for cop in waves[1] { cop.encode(tailEncoder, rows: tokens.count, currentPipeline: &currentPipeline) }
                tailEncoder.memoryBarrier(scope: .buffers)
                if draftMode != .none, let draft {
                    let acceptOp = draftMode == .prefill ? draft.acceptPrefill : draft.acceptVerify
                    if singleTailHead { tailEncoder.setBytes(&headStep, length: 8, index: 12) }
                    acceptOp.encode(tailEncoder, rows: singleTailHead ? 1 : tokens.count, currentPipeline: &currentPipeline)
                    if singleTailHead { tailEncoder.setBytes(&step, length: 8, index: 12) }
                }
                for w in 2..<waves.count {
                    for cop in waves[w] { cop.encode(tailEncoder, rows: tokens.count, currentPipeline: &currentPipeline) }
                    if w + 1 < waves.count { tailEncoder.memoryBarrier(scope: .buffers) }
                }
                tailEncoder.endEncoding()
                if draftMode != .none, let draft {
                    guard let draftEncoder = command.makeComputeCommandEncoder() else {
                        throw NativeMetalFailure("Cannot encode fused draft proposals.")
                    }
                    draftEncoder.setBuffer(draft.draftTokens, offset: 0, index: 10)
                    draftEncoder.setBuffer(draft.draftStep, offset: 0, index: 12)
                    var draftPipeline: MTLComputePipelineState?
                    for dop in draft.proposals {
                        dop.encode(draftEncoder, rows: 8, currentPipeline: &draftPipeline)
                    }
                    draftEncoder.endEncoding()
                }
            } else {
                if singleTailHead, headIndex > splitAt, headIndex + 1 < ops.count {
                    for idx in splitAt..<headIndex {
                        encodeStep(ops, index: idx, encoder: encoder, rows: tokens.count,
                                   position: position, isTarget: isTarget, useMultimodalChunk: useMultimodalChunk,
                                   currentPipeline: &currentPipeline)
                    }
                    encoder.setBytes(&headStep, length: 8, index: 12)
                    ops[headIndex].encode(encoder, rows: 1, currentPipeline: &currentPipeline, arg3Offset: headMixedOffset)
                    ops[headIndex + 1].encode(encoder, rows: 1, currentPipeline: &currentPipeline)
                    encoder.setBytes(&step, length: 8, index: 12)
                } else {
                    for idx in splitAt..<limit {
                        encodeStep(ops, index: idx, encoder: encoder, rows: tokens.count,
                                   position: position, isTarget: isTarget, useMultimodalChunk: useMultimodalChunk,
                                   currentPipeline: &currentPipeline)
                    }
                }
                if let waves = contextWaves {
                    for wave in waves {
                        for cop in wave { cop.encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline) }
                    }
                }
                encoder.endEncoding()
            }
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw NativeMetalFailure(command.error?.localizedDescription ?? "GPU execution failed.")
            }
        }
    }
}
#endif
