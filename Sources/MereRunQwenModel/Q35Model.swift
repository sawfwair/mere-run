import MereRunKVCache
import MereRunTensor
import Foundation
import MereRunEnvironment
import MLX
import MLXFast
import MLXNN
#if os(macOS)
import Metal
#endif

enum Q35AttentionLayerType: String {
    case linear = "linear_attention"
    case full = "full_attention"

    init(_ raw: String) {
        self = Q35AttentionLayerType(rawValue: raw) ?? .linear
    }
}

public enum Q35LayerCache: @unchecked Sendable {
    case linear(Q35LinearCache)
    case full(KVCache)

    package func fork() -> Q35LayerCache {
        switch self {
        case .linear(let cache):
            return .linear(cache.fork())
        case .full(let cache):
            return .full(cache.fork())
        }
    }

    package func restoreVerificationPrefix(totalTokens: Int, tokenCount: Int) -> Bool {
        guard canRestoreVerificationPrefix(
            totalTokens: totalTokens,
            tokenCount: tokenCount
        ) else {
            return false
        }
        switch self {
        case .linear(let cache):
            return cache.restoreVerificationPrefix(tokenCount: tokenCount)
        case .full(let genericCache):
            if let cache = genericCache as? Q38QSACache {
                cache.rollback(toOffset: cache.offset - totalTokens + tokenCount)
                return true
            }
            guard let cache = genericCache as? KVCacheSimple else { return false }
            cache.rollback(toOffset: cache.offset - totalTokens + tokenCount)
            return true
        }
    }

    package func canRestoreVerificationPrefix(totalTokens: Int, tokenCount: Int) -> Bool {
        guard tokenCount > 0, tokenCount <= totalTokens else { return false }
        switch self {
        case .linear(let cache):
            return cache.canRestoreVerificationPrefix(tokenCount: tokenCount)
        case .full(let cache):
            if let cache = cache as? Q38QSACache {
                return cache.canRollback && cache.offset >= totalTokens
            }
            guard let cache = cache as? KVCacheSimple else { return false }
            return cache.offset >= totalTokens
        }
    }

    package func commitVerification() {
        if case .linear(let cache) = self {
            cache.commitVerification()
        }
    }

    package func batched(with caches: [Q35LayerCache]) -> Q35LayerCache? {
        guard !caches.isEmpty else { return nil }
        switch self {
        case .linear(let cache):
            let typed = caches.compactMap { entry -> Q35LinearCache? in
                if case .linear(let linear) = entry {
                    return linear
                }
                return nil
            }
            guard typed.count == caches.count,
                  let batched = cache.batched(with: typed) else {
                return nil
            }
            return .linear(batched)
        case .full(let cache):
            let typed = caches.compactMap { entry -> KVCache? in
                if case .full(let full) = entry {
                    return full
                }
                return nil
            }
            guard typed.count == caches.count,
                  let batched = cache.batched(with: typed) else {
                return nil
            }
            return .full(batched)
        }
    }

    package func unbatchedRows(count: Int) -> [Q35LayerCache]? {
        switch self {
        case .linear(let cache):
            return cache.unbatchedRows(count: count)?.map(Q35LayerCache.linear)
        case .full(let cache):
            return cache.unbatchedRows(count: count)?.map(Q35LayerCache.full)
        }
    }
}

final class Q35DecoderLayer: Module {
    @ModuleInfo(key: "linear_attn") var linearAttention: Q35LinearAttention
    @ModuleInfo(key: "self_attn") var selfAttention: Q35FullAttention
    @ModuleInfo(key: "mlp") var mlp: Q35FeedForward
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: Q35RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: Q35RMSNorm
    @ModuleInfo(key: "attn_hyper_connection") var attentionHyperConnection: Q38GatedResidual?
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Q38GatedResidual?
    @ModuleInfo(key: "ple") var ple: Q38PLELayer?

    let layerType: Q35AttentionLayerType
    let isMLPOnly: Bool

    init(
        config: Q35Config,
        layerIndex: Int,
        layerTypeOverride: Q35AttentionLayerType? = nil,
        includesPLE: Bool = true,
        mergedQwen4Residuals: Bool = false
    ) {
        let text = config.textConfig
        self.layerType = layerTypeOverride ?? Q35AttentionLayerType(text.layerTypes[layerIndex])
        self.isMLPOnly = layerTypeOverride == nil && text.mlpOnlyLayers.contains(layerIndex)

        self._linearAttention.wrappedValue = Q35LinearAttention(config: config, layerIndex: layerIndex)
        self._selfAttention.wrappedValue = Q35FullAttention(config: config)
        self._mlp.wrappedValue = Q35FeedForward(config: config)
        self._inputLayerNorm.wrappedValue = Q35RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps,
            zeroCenteredWeight: config.modelType != "prism_hadamard_qwen35",
            useFloat32Scale: config.modelType == "haru"
        )
        self._postAttentionLayerNorm.wrappedValue = Q35RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps,
            zeroCenteredWeight: config.modelType != "prism_hadamard_qwen35",
            useFloat32Scale: config.modelType == "haru"
        )
        self._attentionHyperConnection.wrappedValue = text.usesQwen4Architecture
            ? Q38GatedResidual(config: config, mergedInjection: mergedQwen4Residuals)
            : nil
        self._mlpHyperConnection.wrappedValue = text.usesQwen4Architecture
            ? Q38GatedResidual(config: config, mergedInjection: mergedQwen4Residuals)
            : nil
        let pleLayerIndex = includesPLE
            ? text.pleLayerIds.firstIndex(of: layerIndex + 1)
            : nil
        self._ple.wrappedValue = pleLayerIndex.map {
            Q38PLELayer(config: config, pleLayerIndex: $0)
        }

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        fullMask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: Q35LayerCache?,
        inputIds: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        targetVerify: Bool = false,
        preparedPLEInput: Q38PLELayer.PreparedInput? = nil
    ) -> MLXArray {
        if let attentionHyperConnection, let mlpHyperConnection {
            var hyper = x
            if let ple, let inputIds {
                let linearCache: Q35LinearCache?
                if case .linear(let cache)? = cache {
                    linearCache = cache
                } else {
                    linearCache = nil
                }
                hyper = hyper + ple(
                    hyper,
                    inputIds: inputIds,
                    cache: linearCache,
                    targetVerify: targetVerify,
                    preparedInput: preparedPLEInput
                )
            }

            let attentionMix = attentionHyperConnection.mix(hyper)
            Q35VerificationAttribution.observer?(.attentionNorm, [attentionMix.mixed, attentionMix.injectionWeights])
            let attentionOut: MLXArray
            switch layerType {
            case .linear:
                let linearCache: Q35LinearCache?
                if case .linear(let cache)? = cache {
                    linearCache = cache
                } else {
                    linearCache = nil
                }
                attentionOut = linearAttention(
                    attentionMix.mixed,
                    cache: linearCache,
                    targetVerify: targetVerify
                )
            case .full:
                let fullCache: KVCache?
                if case .full(let cache)? = cache {
                    fullCache = cache
                } else {
                    fullCache = nil
                }
                attentionOut = selfAttention(
                    attentionMix.mixed,
                    mask: fullMask,
                    cache: fullCache,
                    positionIds: positionIds,
                    targetVerify: targetVerify
                )
            }
            hyper = attentionHyperConnection.inject(
                blockOutput: attentionOut,
                residual: attentionMix.residual,
                injectionWeights: attentionMix.injectionWeights
            )
            Q35VerificationAttribution.observer?(.attentionResidual, [hyper])

            let mlpMix = mlpHyperConnection.mix(hyper)
            Q35VerificationAttribution.observer?(.feedForwardNorm, [mlpMix.mixed, mlpMix.injectionWeights])
            let mlpOut = mlp(mlpMix.mixed, targetVerify: targetVerify)
            Q35VerificationAttribution.observer?(.feedForwardDown, [mlpOut])
            let result = mlpHyperConnection.inject(
                blockOutput: mlpOut,
                residual: mlpMix.residual,
                injectionWeights: mlpMix.injectionWeights
            )
            Q35VerificationAttribution.observer?(.feedForwardResidual, [result])
            return result
        }

        var h = x
        if !isMLPOnly {
            let normed = inputLayerNorm(x)
            Q35VerificationAttribution.observer?(.attentionNorm, [normed])
            let attentionOut: MLXArray
            switch layerType {
            case .linear:
                let linearCache: Q35LinearCache?
                if case .linear(let cache)? = cache {
                    linearCache = cache
                } else {
                    linearCache = nil
                }
                attentionOut = linearAttention(
                    normed,
                    cache: linearCache,
                    targetVerify: targetVerify
                )
            case .full:
                let fullCache: KVCache?
                if case .full(let cache)? = cache {
                    fullCache = cache
                } else {
                    fullCache = nil
                }
                attentionOut = selfAttention(
                    normed,
                    mask: fullMask,
                    cache: fullCache,
                    positionIds: positionIds,
                    targetVerify: targetVerify
                )
            }
            h = x + attentionOut
            Q35VerificationAttribution.observer?(.attentionResidual, [h])
        }

        let mlpInput = postAttentionLayerNorm(h)
        Q35VerificationAttribution.observer?(.feedForwardNorm, [mlpInput])
        let mlpOut = mlp(mlpInput, targetVerify: targetVerify)
        let result = h + mlpOut
        Q35VerificationAttribution.observer?(.feedForwardResidual, [result])
        return result
    }
}

struct Q35TransformerOutput {
    let hidden: MLXArray
    let mtpHidden: MLXArray?
    let capturedHiddenStates: [Int: MLXArray]
    var greedySelection: Q35GreedyTreeSelection? = nil
    var acceptedAttention: [Int: Q35GreedyTreeKV] = [:]
    #if os(macOS)
    var nativeDraftTaps: [Int: Q35NativeDraftTap] = [:]
    #endif
}

final class Q35Transformer: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Q35DecoderLayer]
    @ModuleInfo(key: "norm") var norm: Q35RMSNorm
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Q38GatedResidual?

    #if os(macOS)
    private var nativeVerification: (any Q35NativeVerificationProgram)?
    @available(macOS 26.0, *)
    func nativeExecutionTarget(head: Linear, capacity: Int, capture: Set<Int>,
                               importingPrompt: Bool = false) throws -> Q35NativeVerification.Session? {
        guard nativeVerificationGeometry, let device = MTLCreateSystemDefaultDevice() else { return nil }
        if nativeVerification?.matches(layers: layers, norm: norm, embedding: embedTokens) != true {
            nativeVerification = try Q35NativeVerification(layers: layers, norm: norm, embedding: embedTokens,
                                                            epsilon: nativeVerificationEpsilon, device: device)
        }
        return try (nativeVerification as? Q35NativeVerification).map {
            try Q35NativeVerification.Session(program: $0, head: head, capacity: capacity, tapIDs: capture, importingPrompt: importingPrompt)
        }
    }

    var nativeVerificationRoundCount: Int { nativeVerification?.roundCount ?? 0 }
    var nativeGreedyRoundCount: Int { nativeVerification?.greedyRoundCount ?? 0 }
    var nativeStateCommitBatchCount: Int { nativeVerification?.commitBatchCount ?? 0 }
    var nativeStateHitLayers: Int { nativeVerification?.nativeStateHitLayers ?? 0 }
    private let nativeVerificationGeometry: Bool
    private let nativeVerificationEpsilon: Float
    #endif
    private let usesQwen4Architecture: Bool
    private let usesMoE: Bool
    private let hyperConnectionCount: Int
    private let supportsAsynchronousDecodeBlocks: Bool
    private let asynchronousDecodeBlocks: Bool

    init(config: Q35Config, asynchronousDecodeBlocks: Bool, mergedQwen4Residuals: Bool) {
        self.asynchronousDecodeBlocks = asynchronousDecodeBlocks
        let text = config.textConfig
        #if os(macOS)
        self.nativeVerificationGeometry = !text.usesQwen4Architecture && !text.usesMoE
            && text.hiddenSize == 5120 && text.intermediateSize == 17408 && text.numHiddenLayers == 64
            && text.linearNumKeyHeads == 16 && text.linearNumValueHeads == 48
            && text.linearKeyHeadDim == 128 && text.linearValueHeadDim == 128 && text.linearConvKernelDim == 4
            && text.numAttentionHeads == 24 && text.numKeyValueHeads == 4 && text.headDim == 256
            && text.attnOutputGate && ["silu", "swish"].contains(text.outputGateType)
            && text.ropeParameters.partialRotaryFactor == 0.25 && text.ropeParameters.ropeTheta == 10_000_000
            && config.quantization?.bits == 4 && config.quantization?.groupSize == 64
        self.nativeVerificationEpsilon = text.rmsNormEps
        #endif
        self.usesQwen4Architecture = text.usesQwen4Architecture
        self.usesMoE = text.usesMoE
        self.hyperConnectionCount = text.hyperConnectionCount
        let ornithGeometry = text.hiddenSize == 2_048 && text.moeIntermediateSize == 512
            && text.numExperts == 256 && text.numExpertsPerTok == 8
        let qwen27BGeometry = !text.usesMoE && text.hiddenSize == 5_120
            && text.intermediateSize == 17_408 && text.numHiddenLayers == 64
        self.supportsAsynchronousDecodeBlocks = (mergedQwen4Residuals
            || (!text.usesQwen4Architecture && (ornithGeometry || qwen27BGeometry)))
            && config.quantization?.bits == 4 && config.quantization?.groupSize == 64
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: text.vocabSize,
            dimensions: text.hiddenSize
        )
        self._layers.wrappedValue = (0..<text.numHiddenLayers).map { index in
            Q35DecoderLayer(config: config, layerIndex: index, mergedQwen4Residuals: mergedQwen4Residuals)
        }
        self._norm.wrappedValue = Q35RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps,
            zeroCenteredWeight: config.modelType != "prism_hadamard_qwen35",
            useFloat32Scale: config.modelType == "haru"
        )
        self._hyperConnectionMixer.wrappedValue = text.usesQwen4Architecture
            ? Q38GatedResidual(config: config, combinesBlockOutput: false)
            : nil
        super.init()
    }

    func embeddings(for inputIds: MLXArray) -> MLXArray {
        var tokenIds = inputIds
        if tokenIds.dtype != .int32 {
            tokenIds = tokenIds.asType(.int32)
        }
        return embedTokens(tokenIds)
    }

    private func firstFullCache(from cache: [Q35LayerCache?]?) -> KVCache? {
        guard let cache else { return nil }
        for entry in cache {
            if case .full(let kv)? = entry {
                return kv
            }
        }
        return nil
    }

    func forward(
        _ inputIds: MLXArray,
        cache: [Q35LayerCache?]?,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        targetVerify: Bool = false,
        captureLayerIndices: Set<Int> = [],
        greedy: Q35GreedyTreeRequest? = nil,
        verificationTokens: [Int]? = nil
    ) -> Q35TransformerOutput {
        var preparedPLEInputs: [Int: Q38PLELayer.PreparedInput] = [:]
        if usesQwen4Architecture {
            for (index, layer) in layers.enumerated() {
                let layerCache = cache?[index] ?? nil
                let linearCache: Q35LinearCache?
                if case .linear(let value)? = layerCache {
                    linearCache = value
                } else {
                    linearCache = nil
                }
                if let prepared = layer.ple?.prefetch(
                    inputIds: inputIds,
                    cache: linearCache,
                    targetVerify: targetVerify
                ) {
                    preparedPLEInputs[index] = prepared
                }
            }
        }

        var hidden = inputEmbeddings ?? embeddings(for: inputIds)
        if usesQwen4Architecture {
            hidden = MLX.tiled(hidden, repetitions: [1, 1, hyperConnectionCount])
        }

        #if os(macOS)
        if #available(macOS 26.0, *), Q35NativeVerificationPolicy.enabled, nativeVerificationGeometry,
           targetVerify, let tree = Q35TreeVerificationContext.current, let cache,
           Device.defaultDevice().deviceType == .gpu, !QuantizedVerificationContext.suppressM5, hidden.shape == [1, tree.count, 5120], hidden.dtype == .bfloat16,
           let device = MTLCreateSystemDefaultDevice() {
            do {
                if nativeVerification?.matches(layers: layers, norm: norm, embedding: embedTokens) != true {
                    nativeVerification = try Q35NativeVerification(layers: layers, norm: norm, embedding: embedTokens,
                        epsilon: nativeVerificationEpsilon, device: device)
                    if nativeVerification != nil {
                        FileHandle.standardError.write(Data("[q35] native_tree_verification=true layers=64\n".utf8))
                    }
                }
                if let nativeVerification {
                    return try nativeVerification.forward(hidden: hidden,
                        tokens: inputEmbeddings == nil ? verificationTokens : nil, caches: cache, tree: tree,
                        captureLayerIndices: captureLayerIndices, greedy: greedy)
                }
            } catch {
                preconditionFailure("Native Qwen verification failed: \(error)")
            }
        }
        #endif

        let fullMask = createAttentionMask(h: hidden, cache: firstFullCache(from: cache))
        Q35DebugLayerDump.record(stage: "embeddings", hidden)

        var capturedHiddenStates: [Int: MLXArray] = [:]
        for (index, layer) in layers.enumerated() {
            let layerCache = cache?[index] ?? nil
            hidden = layer(
                hidden,
                fullMask: fullMask,
                cache: layerCache,
                inputIds: usesQwen4Architecture ? inputIds : nil,
                positionIds: positionIds,
                targetVerify: targetVerify,
                preparedPLEInput: preparedPLEInputs[index]
            )
            if captureLayerIndices.contains(index) {
                capturedHiddenStates[index] = hidden
            }
            if QuantizedPrefillContext.mode.materializesWeights, hidden.dim(1) >= 512 {
                // Bound dequantized weight lifetimes to one layer. This scope
                // is absent during decode and does not retain dense copies.
                MLX.eval(hidden)
            }
            if !usesQwen4Architecture, !usesMoE, index + 1 < layers.count {
                let decode = hidden.dim(0) == 1 && (hidden.dim(1) == 1 || (targetVerify && hidden.dim(1) <= max(9, QuantizedVerificationContext.maximumM5Rows)))
                let stride = decode ? (asynchronousDecodeBlocks ? Q35DenseSubmissionPolicy.decodeStride : 0)
                    : Q35DenseSubmissionPolicy.prefillStride
                if stride > 0, (index + 1).isMultiple(of: stride) { MLX.asyncEval(hidden) }
            }
            if preparedPLEInputs[index + 1] != nil {
                // Start the preceding decoder block without waiting for it.
                // Its GPU work can overlap the already-running packed PLE row
                // reads; the next layer joins the reads only when it consumes
                // the exact dequantized embeddings.
                MLX.asyncEval(hidden)
            }
            if (usesQwen4Architecture || usesMoE),
               (index + 1).isMultiple(of: 4) || index + 1 == layers.count {
                // Materialize each four-layer hybrid block so a deep MoE
                // prefill is not submitted as one watchdog-sized lazy graph.
                // This is also required by full-BF16 Qwen3.5 checkpoints;
                // Qwen4Exp adds two hyper-connection projections per block.
                if supportsAsynchronousDecodeBlocks, asynchronousDecodeBlocks,
                   hidden.dim(0) == 1, hidden.dim(1) == 1 || (targetVerify && hidden.dim(1) <= max(9, QuantizedVerificationContext.maximumM5Rows)) {
                    // Bound graph submission without stalling the host after
                    // every four tiny decode layers. The caller evaluates the
                    // final logits before accepting tokens or mutating caches.
                    MLX.asyncEval(hidden)
                } else {
                    MLX.eval(hidden)
                }
            }
            Q35DebugLayerDump.record(stage: "layer\(index)", hidden)
        }

        let normed = hyperConnectionMixer?.combine(hidden) ?? norm(hidden)
        Q35DebugLayerDump.record(stage: "final_norm", normed)
        Q35DebugLayerDump.flush()
        return Q35TransformerOutput(
            hidden: normed,
            mtpHidden: usesQwen4Architecture ? hidden : nil,
            capturedHiddenStates: capturedHiddenStates
        )
    }

    func callAsFunction(
        _ inputIds: MLXArray,
        cache: [Q35LayerCache?]?,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        targetVerify: Bool = false
    ) -> MLXArray {
        forward(
            inputIds,
            cache: cache,
            inputEmbeddings: inputEmbeddings,
            positionIds: positionIds,
            targetVerify: targetVerify
        ).hidden
    }
}

package struct Q35ForwardOutput {
    package let hidden: MLXArray
    package let logits: MLXArray
    package let mtpHidden: MLXArray?
    package let capturedHiddenStates: [Int: MLXArray]
}

#if os(macOS) || os(iOS)
private let q35CompactDraftSelectKernel = MLXFast.metalKernel(
    name: "q35_compact_draft_select",
    inputNames: ["logits"],
    outputNames: ["token_id"],
    source: """
        uint lane = thread_position_in_threadgroup.x;
        float best_value = 0.0f;
        uint best_id = 0;
        bool have = false;

        for (uint index = lane; index < REAL_COUNT; index += TG_SIZE) {
            float value = float(logits[index]);
            bool value_nan = isnan(value);
            bool take;
            if (!have) {
                take = true;
            } else if (value_nan != isnan(best_value)) {
                take = !value_nan;
            } else if (value > best_value) {
                take = true;
            } else if (value < best_value) {
                take = false;
            } else {
                take = index < best_id;
            }
            if (take) {
                best_value = value;
                best_id = index;
                have = true;
            }
        }

        threadgroup float scratch_value[TG_SIZE];
        threadgroup uint scratch_id[TG_SIZE];
        scratch_value[lane] = have ? best_value : NAN;
        scratch_id[lane] = have ? best_id : 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = TG_SIZE / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                float lhs_value = scratch_value[lane];
                float rhs_value = scratch_value[lane + stride];
                uint lhs_id = scratch_id[lane];
                uint rhs_id = scratch_id[lane + stride];
                bool lhs_empty = lhs_id == 0xFFFFFFFFu;
                bool rhs_empty = rhs_id == 0xFFFFFFFFu;
                bool take_rhs;
                if (rhs_empty) {
                    take_rhs = false;
                } else if (lhs_empty) {
                    take_rhs = true;
                } else if (isnan(rhs_value) != isnan(lhs_value)) {
                    take_rhs = !isnan(rhs_value);
                } else if (rhs_value > lhs_value) {
                    take_rhs = true;
                } else if (rhs_value < lhs_value) {
                    take_rhs = false;
                } else {
                    take_rhs = rhs_id < lhs_id;
                }
                if (take_rhs) {
                    scratch_value[lane] = rhs_value;
                    scratch_id[lane] = rhs_id;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            uint id = scratch_id[0];
            token_id[0] = int(id < PREFIX_COUNT ? id : id + CONTROL_OFFSET);
        }
    """,
    header: "",
    ensureRowContiguous: false
)
#endif

public final class Q35Model: Module, @unchecked Sendable {
    @ModuleInfo(key: "model") var model: Q35Transformer
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public let config: Q35Config

    private var compactDraftHead: Linear?
    private var compactDraftHeadSource: ObjectIdentifier?
    private var coarseDraftHead: PortableQuantizedLinear?

    static let compactDraftPrefixCount = 98_304
    static let compactDraftControlStart = 248_044
    static let compactDraftControlEnd = 248_070
    static let compactDraftRealCount = compactDraftPrefixCount
        + compactDraftControlEnd - compactDraftControlStart
    static let compactDraftPaddedCount = 98_336

    public convenience init(
        config: Q35Config,
        asynchronousDecodeBlocks: Bool = MereRunEnvironmentSwitch.isEnabled("MERERUN_Q35_ASYNC_DECODE_BLOCKS", default: false)
    ) {
        self.init(config: config, asynchronousDecodeBlocks: asynchronousDecodeBlocks, mergedQwen4Residuals: false)
    }

    package init(
        config: Q35Config,
        asynchronousDecodeBlocks: Bool,
        mergedQwen4Residuals: Bool
    ) {
        self.config = config
        self._model.wrappedValue = Q35Transformer(
            config: config, asynchronousDecodeBlocks: asynchronousDecodeBlocks,
            mergedQwen4Residuals: mergedQwen4Residuals
        )
        self._lmHead.wrappedValue = config.tieWordEmbeddings
            ? nil
            : Linear(
                config.textConfig.hiddenSize,
                config.textConfig.vocabSize,
                bias: false
            )
        super.init()
    }

    /// A dense hybrid checkpoint stores the active attention branch and omits generated buffers.
    package func hybridCheckpointParameters() -> [(String, MLXArray)] {
        let inactive = config.textConfig.layerTypes.enumerated().map { index, type in
            let branch = Q35AttentionLayerType(type) == .linear ? "self_attn" : "linear_attn"
            return "model.layers.\(index).\(branch)."
        }
        return parameters().flattened().filter { key, _ in
            !key.hasSuffix(".linear_attn.qkNormWeightBF16") && !inactive.contains(where: key.hasPrefix)
        }
    }

    public func embeddings(for inputIds: MLXArray) -> MLXArray {
        model.embeddings(for: inputIds)
    }

    /// Classification consumes all final states without allocating vocabulary logits.
    package func decisionHiddenStates(
        _ inputIds: MLXArray, cache: [Q35LayerCache?]?,
        inputEmbeddings: MLXArray? = nil, positionIds: MLXArray? = nil
    ) -> MLXArray {
        model.forward(inputIds, cache: cache, inputEmbeddings: inputEmbeddings, positionIds: positionIds).hidden
    }

    /// Clef's lexical prior uses output embedding rows, rather than input embeddings.
    package func decisionLexicalEmbeddings(_ ids: MLXArray) -> MLXArray {
        if let output = lmHead {
            if let quantized = output as? QuantizedLinear {
                return dequantized(quantized.weight[ids], scales: quantized.scales[ids],
                                   biases: quantized.biases?[ids], groupSize: quantized.groupSize,
                                   bits: quantized.bits, mode: quantized.mode)
            }
            return output.weight[ids]
        }
        return embeddings(for: ids)
    }

    /// Bound fused expert preparation to one decoder layer's gate/up pair at a
    /// time. Each completed stack owns its evaluated storage before the source
    /// arrays are released and the MLX cache is cleared for the next layer.
    @discardableResult
    package func prepareFusedSwitchGLU() -> Int {
        guard Q35FusedSwitchGLUPolicy.enabled, config.textConfig.usesMoE else {
            return 0
        }
        var preparedLayers = 0
        for layer in model.layers where layer.mlp.prepareFusedSwitchGLU() {
            preparedLayers += 1
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        return preparedLayers
    }

    package func logits(from hidden: MLXArray) -> MLXArray {
        if config.textConfig.usesQwen4Architecture, let lmHead {
            return q38SmallBatchProjection(lmHead, hidden)
        }
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }

    package var q38NGramEmbeddings: [Q38NGramEmbedding] {
        model.layers.compactMap { $0.ple?.pleEmbedding }
    }

    /// Prepare the proposal-only compact projection after the exact target
    /// weights have loaded. This is called only when an MTP head is admitted.
    package func prepareGreedyMTPDrafting() {
        guard let head = resolvedCompactDraftHead() else { return }
        MLX.eval(head.weight)
        if let quantized = head as? PortableQuantizedLinear {
            MLX.eval(quantized.scales)
            if let biases = quantized.biases { MLX.eval(biases) }
        }
        if let coarseDraftHead {
            MLX.eval(coarseDraftHead.weight, coarseDraftHead.scales)
            if let biases = coarseDraftHead.biases { MLX.eval(biases) }
        }

        let hidden = MLXArray.zeros(
            [1, 1, config.textConfig.hiddenSize],
            dtype: .bfloat16
        )
        MLX.eval(greedyDraftToken(from: hidden))
    }

    /// Proposal-only greedy token selection. Target verification remains the
    /// sole authority for emitted tokens.
    package func greedyDraftToken(from hidden: MLXArray) -> MLXArray {
        guard let head = resolvedCompactDraftHead() else {
            return argMax(logits(from: hidden), axis: -1).asType(.int32).reshaped(1, 1)
        }
        if let coarseDraftHead,
           let coarseBiases = coarseDraftHead.biases,
           let exactHead = head as? PortableQuantizedLinear,
           let exactBiases = exactHead.biases {
            #if os(macOS) || os(iOS)
            let coarseOutput = Device.defaultDevice().deviceType == .gpu
                ? Q35DraftRerank.coarseLogits(
                    hidden: hidden,
                    weight: coarseDraftHead.weight,
                    scales: coarseDraftHead.scales,
                    biases: coarseBiases
                )
                : nil
            #else
            let coarseOutput: MLXArray? = nil
            #endif
            let coarseLogits = (coarseOutput ?? coarseDraftHead(hidden))[
                0..., 0..., 0..<Self.compactDraftRealCount
            ]
            #if os(macOS) || os(iOS)
            if Device.defaultDevice().deviceType == .gpu,
               hidden.shape == [1, 1, 5_120],
               exactHead.groupSize == 64,
               exactHead.bits == 4,
               exactHead.weight.shape == [Self.compactDraftPaddedCount, 640],
               exactHead.scales.shape == [Self.compactDraftPaddedCount, 80],
               exactBiases.shape == exactHead.scales.shape {
                return Q35DraftRerank.token(
                    hidden: hidden,
                    coarseLogits: coarseLogits,
                    exactWeight: exactHead.weight,
                    exactScales: exactHead.scales,
                    exactBiases: exactBiases,
                    prefixCount: Self.compactDraftPrefixCount,
                    controlOffset: Self.compactDraftControlStart
                        - Self.compactDraftPrefixCount
                )
            }
            #endif
            let shortlist = MLX.sorted(
                argPartition(-coarseLogits, kth: 31, axis: -1)[.ellipsis, 0..<32],
                axis: -1
            )
            let flatShortlist = shortlist.reshaped([32])
            let selectedWeight = MLX.take(exactHead.weight, flatShortlist, axis: 0)
            let selectedScales = MLX.take(exactHead.scales, flatShortlist, axis: 0)
            let selectedBiases = MLX.take(exactBiases, flatShortlist, axis: 0)
            let exactLogits = MLX.quantizedMM(
                hidden,
                selectedWeight,
                scales: selectedScales,
                biases: selectedBiases,
                transpose: true,
                groupSize: exactHead.groupSize,
                bits: exactHead.bits,
                mode: exactHead.mode
            )
            let best = argMax(exactLogits, axis: -1).asType(.int32)
            let compactID = takeAlong(
                shortlist,
                best.expandedDimensions(axis: -1),
                axis: -1
            ).reshaped(1, 1)
            return Self.compactTokenIDToVocabulary(compactID)
        }
        return Self.compactDraftTokenID(from: head(hidden))
    }

    package func installCoarseDraftHead(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) {
        guard weight.shape == [Self.compactDraftPaddedCount, config.textConfig.hiddenSize / 16],
              scales.shape == [Self.compactDraftPaddedCount, config.textConfig.hiddenSize / 64],
              biases.shape == scales.shape else {
            return
        }
        coarseDraftHead = PortableQuantizedLinear(
            weight: weight,
            bias: nil,
            scales: scales,
            biases: biases,
            groupSize: 64,
            bits: 2,
            mode: .affine
        )
    }

    static func compactDraftRows(_ array: MLXArray) -> MLXArray {
        let prefix = array[0..<compactDraftPrefixCount]
        let controls = array[compactDraftControlStart..<compactDraftControlEnd]
        let paddingCount = compactDraftPaddedCount - compactDraftRealCount
        let padding = array[0..<paddingCount]
        return MLX.concatenated([prefix, controls, padding], axis: 0)
    }

    static func compactDraftTokenID(from paddedLogits: MLXArray) -> MLXArray {
        #if os(macOS) || os(iOS)
        if Device.defaultDevice().deviceType == .gpu {
            let threadGroupSize = 1_024
            return q35CompactDraftSelectKernel(
                [paddedLogits.reshaped([compactDraftPaddedCount])],
                template: [
                    ("REAL_COUNT", compactDraftRealCount),
                    ("PREFIX_COUNT", compactDraftPrefixCount),
                    ("CONTROL_OFFSET", compactDraftControlStart - compactDraftPrefixCount),
                    ("TG_SIZE", threadGroupSize),
                ],
                grid: (threadGroupSize, 1, 1),
                threadGroup: (threadGroupSize, 1, 1),
                outputShapes: [[1, 1]],
                outputDTypes: [.int32]
            )[0]
        }
        #endif

        let compactID = argMax(
            paddedLogits[0..., 0..., 0..<compactDraftRealCount],
            axis: -1
        ).asType(.int32)
        return compactTokenIDToVocabulary(compactID)
    }

    static func compactTokenIDToVocabulary(_ compactID: MLXArray) -> MLXArray {
        MLX.which(
            compactID .< compactDraftPrefixCount,
            compactID,
            compactID + (compactDraftControlStart - compactDraftPrefixCount)
        )
    }

    private func resolvedCompactDraftHead() -> Linear? {
        guard config.textConfig.vocabSize == 248_320,
              let fullHead = lmHead else {
            return nil
        }

        let source = ObjectIdentifier(fullHead)
        if compactDraftHeadSource == source {
            return compactDraftHead
        }

        let resolved: Linear?
        if let quantized = fullHead as? PortableQuantizedLinear {
            resolved = PortableQuantizedLinear(
                weight: Self.compactDraftRows(quantized.weight),
                bias: quantized.bias.map(Self.compactDraftRows),
                scales: Self.compactDraftRows(quantized.scales),
                biases: quantized.biases.map(Self.compactDraftRows),
                groupSize: quantized.groupSize,
                bits: quantized.bits,
                mode: quantized.mode
            )
        } else if type(of: fullHead) == Linear.self {
            resolved = Linear(
                weight: Self.compactDraftRows(fullHead.weight),
                bias: fullHead.bias.map(Self.compactDraftRows)
            )
        } else {
            // Wrapped or corrected projections may carry behavior that cannot
            // be represented by slicing their stored base arrays.
            resolved = nil
        }

        compactDraftHead = resolved
        compactDraftHeadSource = source
        return resolved
    }

    package func forward(
        _ inputIds: MLXArray,
        cache: [Q35LayerCache?]?,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        targetVerify: Bool = false,
        captureLayerIndices: Set<Int> = [],
        verificationTokens: [Int]? = nil
    ) -> Q35ForwardOutput {
        MLXFast.withAffineNAXOnGeneration17(config.usesReleasedQwen4) {
            let rows = targetVerify ? Q35DFlash2VerificationPolicy.rowLimit(
                config: config, backend: (lmHead as? PortableQuantizedLinear)?.effectiveVerificationBackend
            ) : 8
            return QuantizedVerificationContext.$maximumM5Rows.withValue(rows) {
                let output = model.forward(
                    inputIds,
                    cache: cache,
                    inputEmbeddings: inputEmbeddings,
                    positionIds: positionIds,
                    targetVerify: targetVerify,
                    captureLayerIndices: captureLayerIndices,
                    verificationTokens: verificationTokens
                )
                let projected = logits(from: output.hidden)
                Q35VerificationAttribution.observer?(.head, [projected])
                return Q35ForwardOutput(
                    hidden: output.hidden,
                    logits: projected,
                    mtpHidden: output.mtpHidden,
                    capturedHiddenStates: output.capturedHiddenStates
                )
            }
        }
    }

    /// Forward for prefill chunks: hidden states flow through every position
    /// (the KV cache needs them all), but the lm_head projects only the
    /// final position. Prefill consumers — first-token sampling, the MTP
    /// hidden seed, and prefix-KV checkpoint restores — read exactly the
    /// last position, while a full-chunk projection is a
    /// [chunk, 150k-vocab] matmul plus its materialization per chunk and
    /// pins full-chunk logits inside stored prefix-cache entries.
    package func forwardPrefill(
        _ inputIds: MLXArray,
        cache: [Q35LayerCache?]?,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        retainAllHidden: Bool = false,
        captureLayerIndices: Set<Int> = []
    ) -> Q35ForwardOutput {
        MLXFast.withAffineNAXOnGeneration17(config.usesReleasedQwen4) {
            let policy = Q35PrefillProjectionPolicy.eligible(config) ? Q35PrefillProjectionPolicy.mode : .reference
            let output = QuantizedPrefillContext.$mode.withValue(policy) {
                model.forward(
                    inputIds,
                    cache: cache,
                    inputEmbeddings: inputEmbeddings,
                    positionIds: positionIds,
                    captureLayerIndices: captureLayerIndices
                )
            }
            let hidden = output.hidden
            let sequenceLength = hidden.dim(1)
            let lastHidden: MLXArray
            if sequenceLength > 1 {
                lastHidden = hidden[0..., (sequenceLength - 1)..., 0...]
            } else {
                lastHidden = hidden
            }
            let mtpHidden: MLXArray?
            if let fullMTPHidden = output.mtpHidden {
                if retainAllHidden || sequenceLength == 1 {
                    mtpHidden = fullMTPHidden
                } else {
                    mtpHidden = fullMTPHidden[0..., (sequenceLength - 1)..., 0...]
                }
            } else {
                mtpHidden = nil
            }
            return Q35ForwardOutput(
                hidden: retainAllHidden ? hidden : lastHidden,
                logits: logits(from: lastHidden),
                mtpHidden: mtpHidden,
                capturedHiddenStates: output.capturedHiddenStates
            )
        }
    }

    public func callAsFunction(
        _ inputIds: MLXArray,
        cache: [Q35LayerCache?]?,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        forward(
            inputIds,
            cache: cache,
            inputEmbeddings: inputEmbeddings,
            positionIds: positionIds
        ).logits
    }
}
