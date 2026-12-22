import Foundation
import MereRunEnvironment
import Dispatch
import MLX

public enum MuseGlimmerDFlashPolicy {
    /// MLX affine-Q4 target verification is fastest with three proposals.
    /// The checkpoint supports up to 15, but longer blocks become compute-bound
    /// on Apple GPU quantized matmuls before their extra matches pay back.
    public static let defaultSpeculativeTokens = 3
    /// The official packed pair drafts a full block, then verifies one prefix.
    /// Seven proposals plus their anchor fit the short-query attention path.
    public static let packedSpeculativeTokens = 7
    public static let defaultMinimumOutputTokens = 32
    public static let defaultMinimumAcceptanceRate = 0.4
    public static let defaultAcceptanceEvaluationRounds = 2

    static func enabled(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        let value = environment["MERERUN_MUSE_GLIMMER_DFLASH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(value)
    }

    static func speculativeTokens(
        for config: MuseGlimmerAssistantConfig,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        speculativeTokens(maximum: config.blockSize - 1, packed: config.isPackedDFlash2, environment: environment)
    }

    static func speculativeTokens(
        maximum: Int,
        packed: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        let configured = environment["MERERUN_MUSE_GLIMMER_DFLASH_TOKENS"].flatMap(Int.init)
            ?? (packed ? packedSpeculativeTokens : defaultSpeculativeTokens)
        return min(max(1, configured), maximum)
    }

    static func minimumOutputTokens(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        max(
            1,
            environment["MERERUN_MUSE_GLIMMER_DFLASH_MIN_OUTPUT"].flatMap(Int.init)
                ?? defaultMinimumOutputTokens
        )
    }

    static func minimumAcceptanceRate(
        packed: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        let configured = environment["MERERUN_MUSE_GLIMMER_DFLASH_MIN_ACCEPTANCE"]
            .flatMap(Double.init)
        // A few rejected proposals can still be faster than serial decoding.
        // The affine model's two-round heuristic does not apply to packed tiles.
        return min(max(configured ?? (packed ? 0 : defaultMinimumAcceptanceRate), 0), 1)
    }
}

public struct MuseGlimmerDFlashStats: Codable, Equatable, Sendable {
    public var enabled: Bool
    public var active: Bool
    public var assistantModelPath: String?
    public var speculativeTokens: Int
    public var rounds: Int
    public var draftedTokens: Int
    public var acceptedTokens: Int
    public var rejectedTokens: Int
    public var fullAcceptanceRounds: Int
    public var targetVerificationForwards: Int
    public var targetRecoveryForwards: Int
    public var targetFallbackForwards: Int
    public var adaptiveFallbacks: Int
    public var reason: String?
    public var serialCalibrationSeconds: Double?
    public var speculativeSeconds: Double?
    public var serialCalibrationForwards: Int?
    public var calibrationSeconds: Double?

    public var acceptanceRate: Double {
        guard draftedTokens > 0 else { return 0 }
        return Double(acceptedTokens) / Double(draftedTokens)
    }

    public init(
        enabled: Bool = false,
        active: Bool = false,
        assistantModelPath: String? = nil,
        speculativeTokens: Int = 0,
        rounds: Int = 0,
        draftedTokens: Int = 0,
        acceptedTokens: Int = 0,
        rejectedTokens: Int = 0,
        fullAcceptanceRounds: Int = 0,
        targetVerificationForwards: Int = 0,
        targetRecoveryForwards: Int = 0,
        targetFallbackForwards: Int = 0,
        adaptiveFallbacks: Int = 0,
        reason: String? = nil
    ) {
        self.enabled = enabled
        self.active = active
        self.assistantModelPath = assistantModelPath
        self.speculativeTokens = speculativeTokens
        self.rounds = rounds
        self.draftedTokens = draftedTokens
        self.acceptedTokens = acceptedTokens
        self.rejectedTokens = rejectedTokens
        self.fullAcceptanceRounds = fullAcceptanceRounds
        self.targetVerificationForwards = targetVerificationForwards
        self.targetRecoveryForwards = targetRecoveryForwards
        self.targetFallbackForwards = targetFallbackForwards
        self.adaptiveFallbacks = adaptiveFallbacks
        self.reason = reason
    }
}

struct MuseGlimmerDFlashDecodeResult {
    let generatedTokens: [Int]
    let decodeSeconds: Double
    let firstTokenSeconds: Double?
    let stats: MuseGlimmerDFlashStats
}

enum MuseGlimmerDFlashScheduling: String, Decodable {
    case eager
    case deferred

    static var selected: Self {
        MereRunEnvironmentSwitch.isEnabled("MERERUN_MUSE_GLIMMER_DFLASH_DEFERRED", default: false) ? .deferred : .eager
    }
}

/// Diagnostic observers may synchronize at these boundaries. Ordinary serving
/// has no observer; profiling timings must remain separate from throughput.
enum MuseGlimmerDFlashEvent {
    case beginRound
    case drafted([MLXArray])
    case verificationSubmitted
    case verified
    case accepted(Int)
    case committed([MLXArray])
    case fallback([MLXArray])
}

private struct MuseGlimmerPreparedGreedyRound {
    let proposals: [Int]
    let targetTokens: [Int]
    let candidateTargetCache: [Gemma4AttentionCache]
    let candidate: MuseGlimmerForwardOutput
}

private struct MuseGlimmerProposalDistribution {
    let probabilities: MLXArray
    let candidateTokenIds: MLXArray?
}

enum MuseGlimmerDFlashDecoder {
    static func decode(
        initialLogits: MLXArray,
        target: MuseGlimmerModel,
        targetCache initialTargetCache: [Gemma4AttentionCache],
        assistant: MuseGlimmerAssistantModel,
        assistantCache: [Gemma4AttentionCache],
        generationConfig: GenerationConfig,
        eosTokens: Set<Int>,
        tokenBudget: Int,
        historySeedTokens: [Int],
        speculativeTokens: Int,
        assistantModelPath: String?,
        decodeToken: ((Int) -> String)? = nil,
        emitPiece: ((Int, String) -> Void)? = nil,
        decodeTokens: (([Int]) -> String)? = nil,
        shouldContinue: (() -> Bool)? = nil,
        checkCancellation: (() throws -> Void)? = nil,
        scheduling: MuseGlimmerDFlashScheduling = .selected,
        minimumAcceptanceRate: Double = MuseGlimmerDFlashPolicy.minimumAcceptanceRate(),
        acceptanceEvaluationRounds: Int = MuseGlimmerDFlashPolicy.defaultAcceptanceEvaluationRounds,
        fallback: MuseGlimmerDFlashFallback = .selected,
        observer: ((MuseGlimmerDFlashEvent) -> Void)? = nil,
        acceptanceDraw: () -> Float = { Float.random(in: 0..<1) }
    ) throws -> MuseGlimmerDFlashDecodeResult {
        let startedAt = Date()
        var targetCache = initialTargetCache
        var logits = initialLogits
        var generatedTokens: [Int] = []
        var repetitionHistory = historySeedTokens
        var firstTokenSeconds: Double?
        var pendingWhitespace = ""
        var textDecoder = IncrementalTokenTextDecoder()
        var stats = MuseGlimmerDFlashStats(
            enabled: true,
            active: true,
            assistantModelPath: assistantModelPath,
            speculativeTokens: speculativeTokens
        )
        var assistantActive = true
        var pendingAnchor: Int?
        let greedyBlock = generationConfig.temperature == 0 && !generationConfig.hasActivePenalties
            && generationConfig.bannedTokens.isEmpty

        func emit(_ token: Int) {
            generatedTokens.append(token)
            repetitionHistory.append(token)
            if firstTokenSeconds == nil {
                firstTokenSeconds = Date().timeIntervalSince(startedAt)
            }
            guard let decodeToken, let emitPiece else { return }
            let piece = decodeTokens.map { textDecoder.append(decodedText: $0(generatedTokens)) } ?? decodeToken(token)
            if piece.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                pendingWhitespace += piece
            } else if !piece.isEmpty {
                emitPiece(token, pendingWhitespace + piece)
                pendingWhitespace = ""
            }
        }

        func result() -> MuseGlimmerDFlashDecodeResult {
            MuseGlimmerDFlashDecodeResult(
                generatedTokens: generatedTokens,
                decodeSeconds: Date().timeIntervalSince(startedAt),
                firstTokenSeconds: firstTokenSeconds,
                stats: stats
            )
        }

        guard tokenBudget > 0 else { return result() }
        let captureLayers = Set(assistant.config.targetLayerIds)
        var cost: MuseGlimmerDFlashCost? = fallback == .throughput
            && minimumAcceptanceRate > 0 && tokenBudget >= 256 ? .init() : nil

        while generatedTokens.count < tokenBudget {
            try checkCancellation?()
            let roundStart = DispatchTime.now().uptimeNanoseconds
            observer?(.beginRound)
            let remainingAfterAnchor = tokenBudget - generatedTokens.count - 1
            let draftCount = min(
                speculativeTokens,
                min(assistant.config.blockSize - 1, max(0, remainingAfterAnchor))
            )
            // The target has already selected the anchor. Deliver it before
            // starting the next round so a stop or cancellation costs no draft.
            let anchor = pendingAnchor ?? sampleToken(
                logits: logits[0, -1, 0...],
                config: generationConfig,
                previousTokens: repetitionHistory
            )
            pendingAnchor = nil
            guard !eosTokens.contains(anchor) else { break }
            emit(anchor)
            if shouldContinue?() == false { return result() }
            guard generatedTokens.count < tokenBudget else { break }

            guard assistantActive, draftCount > 0 else {
                logits = target(
                    MLXArray([Int32(anchor)]).reshaped(1, 1),
                    cache: targetCache
                )
                MLX.eval(logits)
                evaluateGemma4CacheStorage(targetCache)
                stats.targetFallbackForwards += 1
                observer?(.fallback([logits]))
                continue
            }

            let anchorTokens = MLXArray([Int32(anchor)]).reshaped(1, 1)
            let proposals: [Int]
            let greedyTargets: [Int]?
            var sampledDecision: SpeculativeTopK.Decision?
            var proposalDistributions: [MuseGlimmerProposalDistribution] = []
            let candidateTargetCache: [Gemma4AttentionCache]
            let candidate: MuseGlimmerForwardOutput
            if greedyBlock {
                let prepared = prepareGreedyRound(
                    anchor: anchorTokens,
                    target: target,
                    targetCache: targetCache,
                    assistant: assistant,
                    assistantCache: assistantCache,
                    draftCount: draftCount,
                    captureLayers: captureLayers,
                    scheduling: scheduling,
                    observer: observer
                )
                greedyTargets = prepared.targetTokens
                proposals = prepared.proposals
                candidateTargetCache = prepared.candidateTargetCache
                candidate = prepared.candidate
            } else {
                greedyTargets = nil
                let candidateAssistantCache = assistantCache.map { $0.fork() }
                let draft = assistant.draft(
                    anchorTokens: anchorTokens,
                    speculativeTokenCount: draftCount,
                    cache: candidateAssistantCache,
                    target: target
                )
                let selectorDraft: MuseGlimmerAssistantDraftOutput
                if let banMask = tokenBanMask(
                    vocabularySize: draft.logits.dim(-1),
                    dtype: draft.logits.dtype,
                    tokens: generationConfig.bannedTokens
                ) {
                    selectorDraft = MuseGlimmerAssistantDraftOutput(
                        hidden: draft.hidden,
                        logits: draft.logits + banMask
                    )
                } else {
                    selectorDraft = draft
                }
                let selection = assistant.selectDFlash2Candidates(
                    draft: selectorDraft,
                    anchorTokens: anchorTokens,
                    temperature: generationConfig.temperature
                )
                let proposalTokens: MLXArray
                if let selection {
                    proposalTokens = selection.tokens
                } else {
                    MLX.eval(draft.logits)
                    var sampled: [Int] = []
                    var proposalHistory = repetitionHistory
                    sampled.reserveCapacity(draftCount)
                    proposalDistributions.reserveCapacity(draftCount)
                    for index in 0..<draftCount {
                        let probabilities = samplingProbabilities(
                            logits: draft.logits[0, index, 0...],
                            config: generationConfig,
                            previousTokens: proposalHistory
                        )
                        let token = sampleToken(probabilities: probabilities)
                        sampled.append(token)
                        proposalDistributions.append(MuseGlimmerProposalDistribution(
                            probabilities: probabilities,
                            candidateTokenIds: nil
                        ))
                        proposalHistory.append(token)
                    }
                    proposalTokens = MLXArray(sampled.map(Int32.init)).reshaped(1, draftCount)
                }
                observer?(.drafted([proposalTokens]))
                candidateTargetCache = targetCache.map { $0.fork() }
                candidate = target.forward(
                    concatenated([anchorTokens, proposalTokens], axis: 1),
                    cache: candidateTargetCache,
                    captureLayerIndices: captureLayers
                )
                observer?(.verificationSubmitted)
                if let selection, let probabilities = selection.candidateProbabilities {
                    if assistant.config.isPackedDFlash2,
                       let block = SpeculativeTopK(logits: candidate.logits, config: generationConfig) {
                        sampledDecision = block.verify(tokens: proposalTokens, candidates: selection.candidateTokenIds,
                                                       draft: probabilities)
                    }
                    if sampledDecision == nil {
                        proposalDistributions = (0..<draftCount).map { index in
                            MuseGlimmerProposalDistribution(
                                probabilities: probabilities[0, index, 0...],
                                candidateTokenIds: selection.candidateTokenIds[0, index, 0...]
                            )
                        }
                    }
                }
                if sampledDecision == nil {
                    MLX.eval([candidate.logits, proposalTokens] + Array(candidate.capturedHiddenStates.values))
                }
                proposals = proposalTokens.asArray(Int32.self).map(Int.init)
                if scheduling == .eager { evaluateGemma4CacheStorage(candidateTargetCache) }
                observer?(.verified)
            }

            stats.rounds += 1
            stats.draftedTokens += proposals.count
            stats.targetVerificationForwards += 1
            var accepted = 0
            var replacement: Int?
            var verificationHistory = repetitionHistory
            for (index, proposal) in proposals.enumerated() {
                let targetLogits = candidate.logits[0, index, 0...]
                if generationConfig.temperature == 0 {
                    let targetToken = greedyTargets?[index] ?? sampleToken(
                        logits: targetLogits,
                        config: generationConfig,
                        previousTokens: verificationHistory
                    )
                    guard targetToken == proposal else {
                        replacement = targetToken
                        break
                    }
                } else if let sampledDecision {
                    guard acceptanceDraw() < sampledDecision.acceptance[index] else {
                        replacement = sampledDecision.replacements[index]
                        break
                    }
                } else {
                    let targetProbabilities = samplingProbabilities(
                        logits: targetLogits,
                        config: generationConfig,
                        previousTokens: verificationHistory
                    )
                    let draftDistribution = proposalDistributions[index]
                    let draftProbability: Float
                    if let candidateTokenIds = draftDistribution.candidateTokenIds {
                        draftProbability = max(
                            (draftDistribution.probabilities
                                * (candidateTokenIds .== Int32(proposal))).sum().item(Float.self),
                            Float.leastNonzeroMagnitude
                        )
                    } else {
                        draftProbability = max(
                            draftDistribution.probabilities[proposal].item(Float.self),
                            Float.leastNonzeroMagnitude
                        )
                    }
                    let acceptanceProbability = min(
                        1,
                        targetProbabilities[proposal].item(Float.self) / draftProbability
                    )
                    guard acceptanceDraw() < acceptanceProbability else {
                        if let candidateTokenIds = draftDistribution.candidateTokenIds {
                            replacement = sampleToken(probabilities: sparseRejectionDistribution(
                                target: targetProbabilities,
                                candidateTokenIds: candidateTokenIds,
                                draft: draftDistribution.probabilities
                            ))
                        } else {
                            replacement = sampleToken(probabilities: rejectionDistribution(
                                target: targetProbabilities,
                                draft: draftDistribution.probabilities
                            ))
                        }
                        break
                    }
                }
                accepted += 1
                // A verified stop token ends the path. No proposal to its right
                // is part of this generation or its measured acceptance.
                if eosTokens.contains(proposal) { break }
                verificationHistory.append(proposal)
            }
            stats.acceptedTokens += accepted
            observer?(.accepted(accepted))

            if accepted == proposals.count { stats.fullAcceptanceRounds += 1 }
            for proposal in proposals.prefix(accepted) {
                guard !eosTokens.contains(proposal) else { return result() }
                emit(proposal)
                if shouldContinue?() == false { return result() }
                guard generatedTokens.count < tokenBudget else { return result() }
            }
            if accepted == proposals.count {
                targetCache = candidateTargetCache
                logits = candidate.logits[0..., (candidate.logits.dim(1) - 1)..., 0...]
                pendingAnchor = greedyTargets?.last ?? sampledDecision?.replacements.last
                assistant.appendTargetContext(
                    candidate.capturedHiddenStates,
                    cache: assistantCache
                )
                if scheduling == .eager { evaluateGemma4CacheStorage(assistantCache) }
            } else {
                stats.rejectedTokens += 1
                guard let replacement, !eosTokens.contains(replacement) else { break }
                let committedCount = accepted + 1
                targetCache = commitCandidatePrefix(
                    base: targetCache,
                    candidate: candidateTargetCache,
                    tokenCount: committedCount
                )
                if scheduling == .eager { evaluateGemma4CacheStorage(targetCache) }
                let committedStates = Dictionary(
                    uniqueKeysWithValues: assistant.config.targetLayerIds.map { layerId in
                        return (
                            layerId,
                            candidate.capturedHiddenStates[layerId]![
                                0...,
                                ..<committedCount,
                                0...
                            ]
                        )
                    }
                )
                assistant.appendTargetContext(committedStates, cache: assistantCache)
                if scheduling == .eager { evaluateGemma4CacheStorage(assistantCache) }
                logits = candidate.logits[0..., accepted..<(accepted + 1), 0...]
                pendingAnchor = replacement
            }
            observer?(.committed((targetCache + assistantCache).flatMap { $0.storageArraysForEvaluation() }))

            if cost != nil {
                let roundSeconds = Double(DispatchTime.now().uptimeNanoseconds - roundStart) / 1_000_000_000
                cost!.observe(accepted: accepted, seconds: roundSeconds)
                stats.speculativeSeconds = (stats.speculativeSeconds ?? 0) + roundSeconds
                if cost!.needsCalibration(acceptanceRate: stats.acceptanceRate,
                                          minimumAcceptanceRate: minimumAcceptanceRate) {
                    let calibration = try calibrateSerial(target: target, cache: targetCache,
                        logits: logits, checkCancellation: checkCancellation)
                    cost!.calibrate(serialSeconds: calibration.forwardSeconds)
                    stats.serialCalibrationSeconds = calibration.forwardSeconds
                    stats.serialCalibrationForwards = 3
                    stats.calibrationSeconds = calibration.totalSeconds
                }
            }

            let acceptanceFallback = cost == nil && stats.rounds >= acceptanceEvaluationRounds
                && stats.acceptanceRate < minimumAcceptanceRate
            let costFallback = stats.acceptanceRate < minimumAcceptanceRate && cost?.shouldFallback == true
            if acceptanceFallback || costFallback {
                assistantActive = false
                stats.active = false
                stats.adaptiveFallbacks = 1
                stats.reason = cost == nil ? String(
                    format: "draft acceptance fell below %.0f%%",
                    minimumAcceptanceRate * 100
                ) : "measured speculative throughput fell below serial calibration"
            }
        }

        return result()
    }

    private static func calibrateSerial(
        target: MuseGlimmerModel, cache: [Gemma4AttentionCache], logits: MLXArray,
        checkCancellation: (() throws -> Void)?
    ) throws -> (forwardSeconds: Double, totalSeconds: Double) {
        try checkCancellation?()
        let anchor = MLX.argMax(logits[0, -1, 0...]).asType(.int32).reshaped(1, 1)
        let probeCache = cache.map { $0.fork() }
        let start = DispatchTime.now().uptimeNanoseconds
        var seconds = Double.infinity
        // Give the serial path a warmed, disposable cache at the current
        // context length. No output, caller state, or sampling RNG is consumed.
        for _ in 0..<3 {
            try checkCancellation?()
            let probeStart = DispatchTime.now().uptimeNanoseconds
            MLX.eval(target(anchor, cache: probeCache))
            evaluateGemma4CacheStorage(probeCache)
            seconds = min(seconds, Double(DispatchTime.now().uptimeNanoseconds - probeStart) / 1_000_000_000)
        }
        return (seconds, Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000_000)
    }

    private static func prepareGreedyRound(
        anchor: MLXArray,
        target: MuseGlimmerModel,
        targetCache: [Gemma4AttentionCache],
        assistant: MuseGlimmerAssistantModel,
        assistantCache: [Gemma4AttentionCache],
        draftCount: Int,
        captureLayers: Set<Int>,
        scheduling: MuseGlimmerDFlashScheduling,
        observer: ((MuseGlimmerDFlashEvent) -> Void)?
    ) -> MuseGlimmerPreparedGreedyRound {
        let draft = assistant.draft(
            anchorTokens: anchor,
            speculativeTokenCount: draftCount,
            cache: assistantCache.map { $0.fork() },
            target: target
        )
        let proposalTokens = assistant.selectDFlash2Candidates(
            draft: draft,
            anchorTokens: anchor,
            temperature: 0
        )?.tokens ?? MLX.argMax(draft.logits, axis: -1).asType(.int32)
        observer?(.drafted([proposalTokens]))
        let candidateTargetCache = targetCache.map { $0.fork() }
        let candidate = target.forward(
            concatenated([anchor, proposalTokens], axis: 1),
            cache: candidateTargetCache,
            captureLayerIndices: captureLayers
        )
        observer?(.verificationSubmitted)
        // The last row is the next anchor on full acceptance. A rejection
        // carries the target token at the first mismatch instead.
        let targetTokens = MLX.argMax(candidate.logits[0], axis: -1).asType(.int32)
        let values: [Int]
        if scheduling == .deferred {
            values = concatenated([proposalTokens.reshaped(-1), targetTokens.reshaped(-1)])
                .asArray(Int32.self).map(Int.init)
        } else {
            MLX.eval([proposalTokens, targetTokens, candidate.logits] + Array(candidate.capturedHiddenStates.values))
            evaluateGemma4CacheStorage(candidateTargetCache)
            values = proposalTokens.asArray(Int32.self).map(Int.init)
                + targetTokens.asArray(Int32.self).map(Int.init)
        }
        observer?(.verified)
        return MuseGlimmerPreparedGreedyRound(
            proposals: Array(values.prefix(draftCount)),
            targetTokens: Array(values.dropFirst(draftCount)),
            candidateTargetCache: candidateTargetCache,
            candidate: candidate
        )
    }

    static func commitCandidatePrefix(
        base: [Gemma4AttentionCache],
        candidate: [Gemma4AttentionCache],
        tokenCount: Int
    ) -> [Gemma4AttentionCache] {
        precondition(base.count == candidate.count && tokenCount > 0)
        return zip(base, candidate).map { baseCache, candidateCache in
            let appendedCount = candidateCache.offset - baseCache.offset
            precondition(appendedCount >= tokenCount)
            let state = candidateCache.currentState()!
            let appendedStart = state.0.dim(2) - appendedCount
            let committed = baseCache.fork()
            committed.append(
                keys: state.0[
                    0...,
                    0...,
                    appendedStart..<(appendedStart + tokenCount),
                    0...
                ],
                values: state.1[
                    0...,
                    0...,
                    appendedStart..<(appendedStart + tokenCount),
                    0...
                ]
            )
            return committed
        }
    }

    static func rejectionDistribution(target: MLXArray, draft: MLXArray) -> MLXArray {
        let residual = MLX.maximum(target - draft, MLXArray(0))
        let mass = residual.sum().item(Float.self)
        return mass > 1e-6 ? residual / residual.sum() : target
    }

    static func sparseRejectionDistribution(
        target: MLXArray,
        candidateTokenIds: MLXArray,
        draft: MLXArray
    ) -> MLXArray {
        let candidateTarget = takeAlong(target, candidateTokenIds, axis: -1)
        let residual = putAlong(
            target,
            candidateTokenIds,
            values: candidateTarget - draft,
            axis: -1
        )
        let clipped = MLX.maximum(residual, MLXArray(0))
        let mass = clipped.sum().item(Float.self)
        return mass > 1e-6 ? clipped / clipped.sum() : target
    }
}
