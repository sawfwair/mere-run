#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Single-request Qwen4 HC8 decoder. The generator owns it on one actor.
/// Prefill and decoding use identical recurrence and rounding. History before
/// position zero is masked inside each kernel, so new requests require no blit.
package final class QwenMetalDecoder {
    package static let capacity = 2048
    package static let maxCapacity = 65_536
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
    private var history: [Int] = []
    private var useQSA = false

    package static func supports(_ config: Q35Config) -> Bool {
        let t = config.textConfig
        return config.usesReleasedQwen4 && t.numHiddenLayers == 40 && t.hiddenSize == 2048
            && t.vocabSize == 248320 && t.hyperConnectionCount == 4 && t.hyperConnectionLowRank == 256
            && t.numAttentionHeads == 16 && t.numKeyValueHeads == 2 && t.headDim == 256
            && t.layerTypes == (0..<40).map { $0%4 == 3 ? "full_attention" : "linear_attention" }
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

    package func generate(
        prompt: [Int], limit: Int, eos: Set<Int>,
        shouldContinue: ((Int) -> Bool)? = nil, emit: (Int) -> Void
    ) throws {
        guard !prompt.isEmpty, prompt.count <= Self.maxCapacity, limit >= 0,
              limit <= Self.maxCapacity - prompt.count,
              prompt.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        history.removeAll(keepingCapacity: true)
        guard limit > 0 else { return }
        useQSA = (prompt.count + limit) > Self.capacity
        try plan.ensureCapacity(prompt.count + limit, program: &program)
        for start in stride(from: 0, to: prompt.count, by: maxPrefillWidth) {
            let end = min(start + maxPrefillWidth, prompt.count)
            let isLast = end == prompt.count
            try execute(Array(prompt[start..<end]), predict: isLast,
                        draftMode: (isLast && draft != nil && limit > 1) ? .prefill : .none)
        }
        let predictions = output.contents().assumingMemoryBound(to: UInt32.self)
        let lastChunkCount = ((prompt.count - 1) % maxPrefillWidth) + 1
        var anchor = Int(predictions[lastChunkCount > 8 ? 0 : (lastChunkCount - 1)])
        var remaining = limit
        while remaining > 0 {
            try Task.checkCancellation()
            guard anchor < 248320 else { throw NativeMetalFailure("No finite prediction.") }
            if eos.contains(anchor) { break }
            emit(anchor)
            remaining -= 1
            if remaining == 0 { break }
            if let shouldContinue, !shouldContinue(anchor) { break }

            let candidates: [Int]
            if let draft {
                let conf = draft.confidence.contents().assumingMemoryBound(to: Float.self)
                let scores = UnsafeBufferPointer(start: conf.advanced(by: 1), count: min(remaining, 7))
                let width = Self.verificationDepth(scores)
                let ids = draft.output.contents().assumingMemoryBound(to: UInt32.self)
                candidates = (1...7).prefix(width).map { Int(ids[$0]) }
            } else {
                candidates = []
            }
            try execute([anchor] + candidates, predict: true,
                        draftMode: (draft != nil && remaining > 1) ? .verify : .none)
            let accepted = Self.acceptedPrefix(candidates, predictions: UnsafeBufferPointer(
                start: predictions, count: candidates.count + 1
            ))
            // The GPU holds all prefixes. Move the logical cursor to the accepted
            // boundary before another draft can see the rejected suffix.
            history.removeLast(candidates.count - accepted)
            for token in candidates.prefix(accepted) {
                try Task.checkCancellation()
                if eos.contains(token) { return }
                emit(token)
                remaining -= 1
                if let shouldContinue, !shouldContinue(token) { return }
            }
            anchor = Int(predictions[accepted])
        }
    }

    /// Prefills a prompt and returns the 248,320 FP32 logits for the last prompt token.
    /// Used for sampled, penalized, constrained, and logprob-capturing native Metal decode.
    package func prefillLogits(prompt: [Int], maxTotalTokens: Int) throws -> UnsafeBufferPointer<Float> {
        guard !prompt.isEmpty, prompt.count <= Self.maxCapacity, maxTotalTokens <= Self.maxCapacity,
              prompt.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        history.removeAll(keepingCapacity: true)
        let needed = max(prompt.count, maxTotalTokens)
        useQSA = needed > Self.capacity
        try plan.ensureCapacity(needed, program: &program)
        for start in stride(from: 0, to: prompt.count, by: maxPrefillWidth) {
            let end = min(start + maxPrefillWidth, prompt.count)
            let isLast = end == prompt.count
            try executeForLogits(Array(prompt[start..<end]), readLogits: isLast)
        }
        return UnsafeBufferPointer(start: logitsBuffer.contents().assumingMemoryBound(to: Float.self), count: 248320)
    }

    /// Advances the native Metal session by one committed token and returns its 248,320 FP32 logits.
    package func decodeNextLogits(token: Int) throws -> UnsafeBufferPointer<Float> {
        guard (0..<248320).contains(token), history.count + 1 <= plan.kvCapacity else {
            throw NativeMetalFailure("Invalid token or out of range context.")
        }
        try executeForLogits([token], readLogits: true)
        return UnsafeBufferPointer(start: logitsBuffer.contents().assumingMemoryBound(to: Float.self), count: 248320)
    }

    private func executeForLogits(_ tokens: [Int], readLogits: Bool) throws {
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
                    if !program[idx].shouldSkip(useQSA: useQSA, position: position, count: tokens.count) {
                        program[idx].encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                    }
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
                if !program[idx].shouldSkip(useQSA: useQSA, position: position, count: tokens.count) {
                    program[idx].encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                }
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

    private func execute(_ tokens: [Int], predict: Bool, draftMode: DraftMode = .none) throws {
        guard (1...maxPrefillWidth).contains(tokens.count), history.count + tokens.count <= plan.kvCapacity,
              tokens.allSatisfy({ (0..<248320).contains($0) }) else {
            throw NativeMetalFailure("Invalid verification block.")
        }
        let position = history.count
        ngrams.populateBatch(input, tokens: tokens, history: &history)
        try submit(program, position: position, tokens: tokens, end: predict ? program.count : bodyCount,
                   contextWaves: draft?.contextWaves, isTarget: true, draftMode: draftMode)
    }

    private func submit(_ ops: [QwenMetalDispatch], position: Int, tokens: [Int],
                        end: Int? = nil, contextWaves: [[QwenMetalDispatch]]? = nil,
                        isTarget: Bool = false, draftMode: DraftMode = .none) throws {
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
            // Split early layers into a first serial command buffer committed immediately so the GPU
            // begins executing while the CPU encodes the remaining layers.
            let splitAt = (isTarget && earlyCommitCount > 0 && earlyCommitCount < limit) ? earlyCommitCount : 0
            let skipQSA = !isTarget
            if splitAt > 0 {
                for idx in 0..<splitAt {
                    if skipQSA || !ops[idx].shouldSkip(useQSA: useQSA, position: position, count: tokens.count) {
                        ops[idx].encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                    }
                }
                encoder.endEncoding()
                command.commit()
                (command, encoder) = try makeCommandAndEncoder(concurrent: false)
                currentPipeline = nil
            }
            if isTarget, let waves = contextWaves, limit == ops.count, headIndex > splitAt, headIndex + 1 < ops.count {
                // Run layers + final HC mix (up to headIndex) serially, then overlap
                // lmHeadArgmax with draft context wave0 (fc) so fc is completely hidden.
                let headIdx = headIndex
                for idx in splitAt..<headIdx {
                    if !ops[idx].shouldSkip(useQSA: useQSA, position: position, count: tokens.count) {
                        ops[idx].encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                    }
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
                        if skipQSA || !ops[idx].shouldSkip(useQSA: useQSA, position: position, count: tokens.count) {
                            ops[idx].encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                        }
                    }
                    encoder.setBytes(&headStep, length: 8, index: 12)
                    ops[headIndex].encode(encoder, rows: 1, currentPipeline: &currentPipeline, arg3Offset: headMixedOffset)
                    ops[headIndex + 1].encode(encoder, rows: 1, currentPipeline: &currentPipeline)
                    encoder.setBytes(&step, length: 8, index: 12)
                } else {
                    for idx in splitAt..<limit {
                        if skipQSA || !ops[idx].shouldSkip(useQSA: useQSA, position: position, count: tokens.count) {
                            ops[idx].encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                        }
                    }
                }
                if let waves = contextWaves {
                    for wave in waves {
                        for cop in wave {
                            cop.encode(encoder, rows: tokens.count, currentPipeline: &currentPipeline)
                        }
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
