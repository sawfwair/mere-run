#if os(macOS) || os(Linux)
import Foundation
import MereRunEnvironment
import MereRunContract

extension NativeChatRuntime {
    /// A command uses generator defaults; a server can explicitly override
    /// cache and batching policy when creating a resident runtime.
    public static func make(
        engine: RuntimeServingEngine, modelID: String, modelPath: String?,
        gemma4KVCacheQuantization: Gemma4KVCacheQuantization = Gemma4KVCacheQuantization(),
        prefixKVCacheEnabled: Bool? = nil, continuousBatchingEnabled: Bool? = nil,
        defaultQwenLoRA: LoRA? = nil
    ) -> Self {
        func option(_ value: Bool?, _ key: String) -> Bool {
            value ?? MereRunEnvironmentSwitch.isEnabled(key, default: false)
        }
        switch engine.known {
        case .textCode:
            return .textCode(CodeGenGenerator(modelId: modelID), modelPath: modelPath)
        case .textChatKlein:
            return .textChatKlein(
                Flux2KleinGenerator(), modelPath: modelPath,
                useStandalone: modelID == ModelResolver.ModelID.mebot.rawValue
                    && modelPath == MeBotModelCatalog.resolveModelPath()
            )
        case .textChatGemma4:
            return .textChatGemma4(
                Gemma4Generator(
                    modelId: modelID, kvCacheQuantization: gemma4KVCacheQuantization,
                    prefixKVCacheEnabled: option(prefixKVCacheEnabled, "MERERUN_GEMMA4_PREFIX_KV_CACHE"),
                    continuousBatchingEnabled: option(continuousBatchingEnabled, "MERERUN_GEMMA4_CONTINUOUS_BATCHING")
                ), modelPath: modelPath
            )
        case .textChatDiffusionGemma:
            return .textChatDiffusionGemma(DiffusionGemmaGenerator(modelID: modelID), modelPath: modelPath)
        case .textChatInkling2:
            return .textChatInkling2(Inkling2Generator(
                prefixKVCacheEnabled: option(prefixKVCacheEnabled, "MERERUN_INKLING2_PREFIX_KV_CACHE")
            ), modelPath: modelPath ?? Inkling2Resources.localModelRoot(for: modelID) ?? ManagedModelResolver.resolveInstalledModel(id: modelID)?.path)
        case .textChatNemoChonk:
            return .textChatNemoChonk(
                NemoChonkGenerator(prefixKVCacheEnabled: option(prefixKVCacheEnabled, "MERERUN_NEMOCHONK_PREFIX_KV_CACHE")),
                modelPath: modelPath ?? NemoChonkResources.localModelRoot(for: modelID)
                    ?? ManagedModelResolver.resolveInstalledModel(id: modelID)?.path
            )
        case .textChatFlint:
            return .textChatFlint(FlintGenerator(), modelPath: modelPath ?? FlintResources.localModelRoot(for: modelID) ?? ManagedModelResolver.resolveInstalledModel(id: modelID)?.path)
        case .textChatKolibri:
            return .textChatKolibri(KolibriGenerator(), modelPath: modelPath ?? KolibriResources.localModelRoot(for: modelID))
        case .textChatLaguna:
            return .textChatLaguna(
                LagunaGenerator(
                    continuousBatchingEnabled: option(continuousBatchingEnabled, "MERERUN_LAGUNA_CONTINUOUS_BATCHING"),
                    dflashModelPath: LagunaResources.installedDFlashPath(for: modelID)
                ), modelPath: modelPath
            )
        case .textChatQ35, .textChatQ36:
            return .textChatQ35(
                Q35Generator(
                    modelId: modelID,
                    prefixKVCacheEnabled: option(prefixKVCacheEnabled, "MERERUN_Q35_PREFIX_KV_CACHE"),
                    continuousBatchingEnabled: option(continuousBatchingEnabled, "MERERUN_Q35_CONTINUOUS_BATCHING"),
                    defaultLoRA: defaultQwenLoRA
                ), modelPath: modelPath
            )
        case .textChatLFM3:
            return .textChatLFM3(LFM3Generator(modelId: modelID), modelPath: modelPath)
        case .textChatLFM2:
            return .textChatLFM2(
                LFM2Generator(
                    modelId: modelID,
                    prefixKVCacheEnabled: option(prefixKVCacheEnabled, "MERERUN_LFM2_PREFIX_KV_CACHE"),
                    continuousBatchingEnabled: option(continuousBatchingEnabled, "MERERUN_LFM2_CONTINUOUS_BATCHING")
                ), modelPath: modelPath
            )
        case .textChatDeepseekV4Flash:
            return .textChatDeepseekV4Flash(DeepseekV4FlashGenerator(modelId: modelID), modelPath: modelPath)
        case .textChatMuseGlimmer:
            return .textChatMuseGlimmer(MuseGlimmerGenerator(modelID: modelID), modelPath: modelPath)
        case .textChatNemotronH:
            if NemotronBoltResources.handles(modelSpec: modelID) {
                return .textChatNemotronBolt(NemotronBoltGenerator(), modelPath: modelPath)
            }
            return .textChatNemotronH(NemotronHGenerator(), modelPath: modelPath)
        case .textChatNemotronOmni:
            return .textChatNemotronOmni(NemotronOmniGenerator(), modelPath: modelPath)
        }
    }

    /// The `text chat` family that runs `modelID`: the contract's exact managed ids first, then
    /// the identifier's reading of any other id.
    public static func commandFamily(modelID: String) -> MereRunCapabilityCatalog.TextChatFamily {
        MereRunCapabilityCatalog.TextChatFamily(managedModel: modelID)
            ?? ModelFamilyIdentifier.textChatFamily(matching: modelID)
    }

    /// Preserves command family selection, including command-only GLM-4.7-Flash and
    /// Inkling runtimes. API selection uses its managed serving profile.
    public static func command(
        modelID: String, modelPath: String?,
        gemma4KVCacheQuantization: Gemma4KVCacheQuantization = Gemma4KVCacheQuantization()
    ) throws -> Self {
        let engine: RuntimeServingEngine
        switch commandFamily(modelID: modelID).known {
        case .psi:
            return .textChatPsi(Psi3ChatGenerator(modelId: modelID), modelPath: modelPath)
        case .inkling:
            return .textChatInkling(InklingGenerator(modelID: modelID), modelPath: modelPath)
        case .diffusionGemma:
            engine = .textChatDiffusionGemma
        case .sovOmni:
            let managedID = SOVOmniResources.managedModelID(for: modelID)
            let local = managedID == nil ? SOVOmniResources.localModelRoot(for: modelID) : nil
            return make(
                engine: .textChatGemma4, modelID: managedID ?? local.map(SOVOmniResources.modelID(at:)) ?? SOVOmniResources.modelID,
                modelPath: modelPath ?? local?.path,
                gemma4KVCacheQuantization: gemma4KVCacheQuantization
            )
        case .gemma4, .gemma4Unified, .medGemma2E4B, .medGemma2A4B:
            engine = .textChatGemma4
        case .inkling2, .inkling2Mini, .inkling2MiniBase:
            engine = .textChatInkling2
        case .nemoChonk:
            engine = .textChatNemoChonk
        case .flint:
            engine = .textChatFlint
        case .kolibri:
            engine = .textChatKolibri
        case .laguna:
            guard modelPath != nil else {
                let id = LagunaResources.managedModelID(for: modelID) ?? modelID
                throw ChatRequestIssue("model", "'\(id)' is not installed. Run 'mere.run model pull \(id)' first.")
            }
            engine = .textChatLaguna
        case .gguf:
            engine = .textCode
        case .museGlimmer:
            engine = .textChatMuseGlimmer
        case .nemotronOmni:
            engine = .textChatNemotronOmni
        case .nemotronBolt, .nemotronH:
            engine = .textChatNemotronH
        case .lfm3, .lfm3VL:
            engine = .textChatLFM3
        case .lfm2, .lfm2A2B, .lfm2A1B, .lfm2VL:
            engine = .textChatLFM2
        case .q35, .q35VL, .q38, .qwen4, .bonsai25:
            engine = .textChatQ35
        }
        // Gemma4 claims an empty spec, so an empty ID must fall back to the selected
        // engine's own default rather than a Q35 ID the Gemma4 generator cannot use.
        let effectiveModelID: String
        if modelID.isEmpty {
            effectiveModelID = engine == .textChatGemma4
                ? Gemma4Resources.defaultModelId : Q35Resources.defaultModelId
        } else {
            effectiveModelID = modelID
        }
        return make(
            engine: engine, modelID: effectiveModelID, modelPath: modelPath,
            gemma4KVCacheQuantization: gemma4KVCacheQuantization
        )
    }
}
#endif
