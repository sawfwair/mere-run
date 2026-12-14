import Foundation
import MereRunEnvironment
import MediaIO
import MLX
import MLXNN
import MereRunTensor
#if canImport(Darwin)
import Darwin
#endif

extension Q35Generator {
    static func shouldUseM5Verification(
        modelID: String, draftAvailable: Bool = false,
        hardwareSupported: Bool = QuantizedVerificationBackend.m5Supported,
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard modelID == Q35Resources.q38TwentySevenB4BitModelId else { return false }
        let value = environment["MERERUN_Q38_M5_VERIFICATION"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if value == nil { return draftAvailable && hardwareSupported && physicalMemory >= 64 * 1_024 * 1_024 * 1_024 }
        return value == "1" || value == "true" || value == "yes" || value == "on"
    }

    static func shouldUseM5Projection(
        path: String, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        switch environment["MERERUN_Q38_M5_PROJECTIONS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case nil, "all": return true
        case "head": return path == "lm_head"
        default: return false
        }
    }

    func ensureLoaded(
        rootURL: URL,
        lora requestedLoRA: LoRA? = nil,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) throws {
        #if os(macOS) && arch(arm64)
        nativeTextSession = nil
        #endif
        let normalizedRoot = Q35Resources.normalizedRootURL(rootURL)
        let lora = Q35Resources.isQ38ModelId(modelId) ? requestedLoRA : nil
        if loadedModelPath == normalizedRoot.path, loadedLoRA == lora, model != nil, tokenizerAndTemplate != nil {
            return
        }
        if lora != nil || loadedLoRA != nil {
            guard activeModelUsers == 0 else {
                throw Q35Error.generationFailed("Wait for active Qwen requests to finish before changing the LoRA or model.")
            }
            if let lora {
                guard modelId == Q35Resources.q38TwentySevenBModelId
                        || modelId == Q35Resources.q38TwentySevenB4BitModelId else {
                    throw Q35Error.generationFailed("Qwen PEFT LoRA requires a Qwen3.8-27B base model.")
                }
                guard case .local = lora else {
                    throw Q35Error.generationFailed("Use a local Qwen LoRA with adapter_config.json next to its weights.")
                }
            }
            unload()
        } else {
            resetPrefixKVCache()
        }

        progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Qwen-family config"))
        let configData = try Data(contentsOf: normalizedRoot.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Q35Config.self, from: configData)
        let allowsDFlash2 = lora == nil
            || (modelId == Q35Resources.q38TwentySevenB4BitModelId && Self.dflash2LoRAEnabled())
        let dflash2 = allowsDFlash2 ? try dflash2Configuration(target: config, targetRoot: normalizedRoot) : nil
        let generationConfigURL = normalizedRoot.appendingPathComponent("generation_config.json")
        let generationEOSTokenIds: [Int]
        if FileManager.default.fileExists(atPath: generationConfigURL.path) {
            let generationConfigData = try Data(contentsOf: generationConfigURL)
            generationEOSTokenIds = try JSONDecoder()
                .decode(Q35GenerationConfig.self, from: generationConfigData)
                .eosTokenIds
        } else {
            generationEOSTokenIds = []
        }

        progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Qwen-family tokenizer"))
        let maxPositionEmbeddings = config.textConfig.maxPositionEmbeddings
        let tokenizer = if config.modelType == "qwen4_moe" {
            try Q35TokenizerAndTemplate.loadQwen4(from: normalizedRoot, maxLengthOverride: maxPositionEmbeddings)
        } else {
            try Q35TokenizerAndTemplate.load(from: normalizedRoot, maxLengthOverride: maxPositionEmbeddings)
        }

        progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Qwen-family weights"))
        let resources = Q35Resources(rootURL: normalizedRoot)
        let usesMLXLMLayout = try Self.usesQwen4MLXLMLayout(config: config, resources: resources)
        let q35Model = Q35Model(
            config: config,
            asynchronousDecodeBlocks: Q35RuntimeTuning.isEnabled(.asynchronousDecode, modelID: modelId),
            mergedQwen4Residuals: usesMLXLMLayout
        )

        let groupSize = config.quantization?.groupSize ?? 64
        let bits = config.quantization?.bits ?? 4

        try loadTextWeights(
            into: q35Model,
            from: resources,
            groupSize: groupSize,
            bits: bits,
            usesMLXLMLayout: usesMLXLMLayout
        )
        if case .local(let path, let scale) = lora {
            progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Qwen3.8 LoRA"))
            try Q35PEFTLoRA.apply(from: URL(fileURLWithPath: path), scale: scale, to: q35Model)
        }
        if config.textConfig.usesQwen4Architecture {
            progressHandler?(ChatProgress(
                stage: .loadingModel,
                message: "Loading Qwen n-gram embedding shards"
            ))
            try loadQ38NGramEmbeddings(
                into: q35Model,
                from: resources,
                usesMLXLMLayout: usesMLXLMLayout,
                progressHandler: progressHandler
            )
        }
        #if DEBUG
        try checkpointTransformForTesting?(q35Model)
        #endif
        // The native verifier expects bare packed projections. Verify LoRA
        // proposals through the same MLX modules as the adapted target.
        if !(lora != nil && dflash2 != nil),
           Self.shouldUseM5Verification(modelID: modelId, draftAvailable: dflash2 != nil) {
            for (path, module) in q35Model.leafModules().flattened() where Self.shouldUseM5Projection(path: path) {
                (module as? PortableQuantizedLinear)?.verificationBackend = .m5Matrix
            }
        }
        if !config.usesReleasedQwen4, Q35FusedSwitchGLUPolicy.enabled, config.textConfig.usesMoE {
            progressHandler?(ChatProgress(
                stage: .loadingModel,
                message: "Preparing Qwen-family fused MoE weights"
            ))
            _ = q35Model.prepareFusedSwitchGLU()
        }
        let primaryResources = Q35Resources(rootURL: normalizedRoot)
        let visionConfigAndResources: (Q35Config, Q35Resources)?
        if config.visionConfig != nil {
            visionConfigAndResources = (config, primaryResources)
        } else if modelId == Q35Resources.q38TwentySevenB4BitModelId {
            let companionResources = primaryResources.q38VisionComponentResources
            let companionConfigData = try Data(contentsOf: companionResources.configURL)
            let companionConfig = try JSONDecoder().decode(Q35Config.self, from: companionConfigData)
            guard companionConfig.visionConfig != nil else {
                throw Q35Error.generationFailed("Qwen3.8 4-bit vision companion does not include a vision config.")
            }
            visionConfigAndResources = (companionConfig, companionResources)
        } else if modelId == Q35Resources.ornith35BMLX4BitModelId {
            let companionResources = primaryResources.ornithVisionComponentResources
            let companionConfigData = try Data(contentsOf: companionResources.configURL)
            let companionConfig = try JSONDecoder().decode(Q35Config.self, from: companionConfigData)
            guard companionConfig.visionConfig != nil else {
                throw Q35Error.generationFailed("Ornith 4-bit vision companion does not include a vision config.")
            }
            visionConfigAndResources = (companionConfig, companionResources)
        } else {
            visionConfigAndResources = nil
        }
        let tower = visionConfigAndResources.map { Q35VisionTower(config: $0.0) }
        // Load the MTP draft head whenever it ships with the model and isn't
        // explicitly disabled. Whether speculation is actually USED is decided
        // by the model-specific policy in Self.shouldSpeculate. BF16 Qwen3.8
        // remains opt-in, Q4 Qwen3.8 and Ornith use their short-context
        // paths, and Qwen3.6 hybrid MoE retains the measured long-context threshold.
        let mtpPolicy = MereRunEnvironmentSwitch.value("MERERUN_Q35_MTP_SPECULATION")
        let mtpExplicitlyDisabled = mtpPolicy == false
        let mtpExplicitlyEnabled = mtpPolicy == true
        let q38Q4 = modelId == Q35Resources.q38TwentySevenB4BitModelId
        // Qualify batched verification against the released Qwen4 arithmetic
        // before loading its draft weights.
        let shouldLoadMTP = !config.usesReleasedQwen4 && lora == nil && dflash2 == nil && !mtpExplicitlyDisabled
            && (config.textConfig.usesMoE || q38Q4 || mtpExplicitlyEnabled)
        let loadedMTP: (any Q35MTPDraftModel)?
        let ornithMTPCompanionRoot = Q35Resources.isOrnith35BMLXModelId(modelId)
            ? ManagedModelResolver.resolveInstalledModel(id: Q35Resources.ornith35BMTPModelId)
            : nil
        let bonsaiMTPWeights = normalizedRoot.appendingPathComponent(Q35Resources.bonsai25MTPWeightsPath)
        if shouldLoadMTP, modelId == Q35Resources.bonsai25ModelId,
           FileManager.default.fileExists(atPath: bonsaiMTPWeights.path) {
            progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Bonsai 2.5 MTP v2 weights"))
            let mtp = Q35MTPModel(config: config)
            try Self.loadBonsai25MTPWeights(into: mtp, from: bonsaiMTPWeights)
            loadedMTP = mtp
        } else if shouldLoadMTP,
           let mtpResources = Self.mtpResources(
               primary: resources,
               companionRootURL: ornithMTPCompanionRoot
           ) {
            if config.textConfig.usesQwen4Architecture {
                guard config.textConfig.mtp?.numHiddenLayers == 1 else {
                    throw Q35Error.generationFailed(
                        "Qwen4Exp MTP requires the published one-layer draft configuration."
                    )
                }
                progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Qwen4Exp MTP weights"))
                let mtp = Q38MTPModel(config: config)
                try loadQ38MTPWeights(
                    into: mtp,
                    from: mtpResources,
                    groupSize: groupSize,
                    bits: bits
                )
                if Q35FusedSwitchGLUPolicy.enabled {
                    progressHandler?(ChatProgress(
                        stage: .loadingModel,
                        message: "Preparing Qwen4Exp MTP fused MoE weights"
                    ))
                    _ = mtp.prepareFusedSwitchGLU()
                }
                loadedMTP = mtp
            } else {
                progressHandler?(ChatProgress(stage: .loadingModel, message: "Loading Qwen-family MTP weights"))
                let mtp = Q35MTPModel(config: config)
                try loadMTPWeights(
                    into: mtp,
                    baseModel: q35Model,
                    from: mtpResources,
                    groupSize: groupSize,
                    bits: bits
                )
                loadedMTP = mtp
            }
            progressHandler?(ChatProgress(stage: .loadingModel, message: "Preparing Qwen-family MTP drafting"))
            q35Model.prepareGreedyMTPDrafting()
        } else {
            loadedMTP = nil
        }

        let loadedDFlash2 = try loadDFlash2(configuration: dflash2, target: config, progressHandler: progressHandler)
        if let draft = loadedDFlash2, Self.dflash2CalibrationEnabled() {
            progressHandler?(ChatProgress(stage: .loadingModel, message: "Measuring Qwen DFlash 2 round costs"))
            let caches = makeLayerCaches(config: config)
            try QuantizedVerificationContext.$suppressM5.withValue(false) {
                let context = draft.makeCache()
                let prompt = MLXArray([Int32](repeating: 0, count: 32)).reshaped(1, 32)
                let output = q35Model.forwardPrefill(
                    prompt, cache: caches, captureLayerIndices: Set(draft.config.dflash.targetLayerIDs)
                )
                draft.appendTargetContext(output.capturedHiddenStates, cache: context)
                MLX.eval([output.logits] + context.flatMap(\.state))
                draft.decodeCosts = try Q35DFlash2Calibration.measure(
                    model: q35Model, draft: draft, initialLogits: output.logits,
                    layerCaches: caches, draftCache: context, checkCancellation: { try Task.checkCancellation() }
                )
            }
        }
        model = q35Model
        tokenizerAndTemplate = tokenizer
        visionTower = tower
        mtpModel = loadedMTP
        dflash2Model = loadedDFlash2
        loadedConfig = config
        loadedGenerationEOSTokenIds = generationEOSTokenIds
        loadedResources = resources
        loadedVisionResources = visionConfigAndResources?.1
        loadedModelPath = normalizedRoot.path
        loadedLoRA = lora
    }
    func resolveModelRoot(
        modelPath: String?,
        progressHandler: (@Sendable (ChatProgress) -> Void)?
    ) async throws -> URL {
        guard let profile = Q35Resources.profile(for: modelId) else {
            throw Q35Error.unsupportedModelId(modelId)
        }

        do {
            let root = try await ManagedModelResolver.resolveForRuntime(
                requestedModel: modelPath ?? modelId,
                defaultModelID: profile.modelId,
                progress: { event in
                    switch event {
                    case .downloading(let percent):
                        progressHandler?(ChatProgress(stage: .loadingModel, message: "Downloading model... \(percent)%"))
                    case .extracting:
                        progressHandler?(ChatProgress(stage: .loadingModel, message: "Extracting model..."))
                    }
                }
            )
            return Q35Resources.normalizedRootURL(root.url)
        } catch let error as ManagedModelResolver.ResolverError {
            throw Q35Error.downloadFailed(error.localizedDescription)
        }
    }

    private func mapLoaderError(_ error: PretrainedModelLoader.LoadError) -> Q35Error {
        switch error {
        case .unsupportedModelId(let modelId):
            return .unsupportedModelId(modelId)
        case .missingFiles(let files):
            return .missingFiles(files)
        case .downloadFailed(let message):
            return .downloadFailed(message)
        }
    }

    package nonisolated func makeLayerCaches(
        config: Q35Config,
        kvCacheMode: RuntimeKVCacheMode = .default
    ) -> [Q35LayerCache?] {
        let text = config.textConfig
        let mlpOnly = Set(text.mlpOnlyLayers)
        return (0..<text.numHiddenLayers).map { layerIndex in
            if mlpOnly.contains(layerIndex) {
                return nil
            }
            let layerType = layerIndex < text.layerTypes.count ? text.layerTypes[layerIndex] : "linear_attention"
            if layerType == "full_attention" {
                let attention: KVCache
                if kvCacheMode == .affine4 || kvCacheMode == .affine8 {
                    attention = AffineQuantizedKVCache(
                        groupSize: Self.affineKVGroupSize(headDimension: text.headDim),
                        bits: kvCacheMode == .affine4 ? 4 : 8,
                        step: 256
                    )
                } else {
                    attention = KVCacheSimple(step: 256)
                }
                return .full(text.usesQwen4Architecture ? Q38QSACache(attention: attention) : attention)
            }
            return .linear(Q35LinearCache())
        }
    }

    func cacheMode(for caches: [Q35LayerCache?]) -> RuntimeKVCacheMode {
        caches.contains { entry in
            guard case .full(let cache)? = entry else { return false }
            let main = (cache as? Q38QSACache)?.attention ?? cache
            guard let affine = main as? AffineQuantizedKVCache else { return false }
            return affine.bitWidth == 4
        } ? .affine4 : caches.contains { entry in
            guard case .full(let cache)? = entry else { return false }
            return ((cache as? Q38QSACache)?.attention ?? cache) is AffineQuantizedKVCache
        } ? .affine8 : .default
    }

    private static func affineKVGroupSize(headDimension: Int) -> Int {
        [64, 32, 16, 8].first { headDimension % $0 == 0 } ?? 1
    }
}
