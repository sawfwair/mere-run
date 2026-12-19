import Foundation
import AudioCore
import MereRunCore
import MereRunExecution

/// The backend a transcription runs on and the model override it keeps: a managed model of the
/// other backend is dropped so the backend's own default runs.
public struct SpeechTranscriptionRoute: Sendable, Hashable {
    public let decision: ASRBackendDecision
    public let modelOverride: String?
}

/// Resolves model locations and backend policy without loading a generator.
public enum SpeechTranscriptionResolver {
    public static func resolve(
        request: ASRRequest,
        preferredBackend: ASRBackend,
        modelOverride: String? = nil,
        parakeetExecutionProvider: ParakeetExecutionProvider = .mlx,
        captureModelMetadata: Bool = false
    ) throws -> SpeechTranscriptionPlan {
        let route = try route(
            task: request.task, language: request.language, preferredBackend: preferredBackend,
            modelOverride: modelOverride, parakeetExecutionProvider: parakeetExecutionProvider
        )
        let decision = route.decision
        let effectiveOverride = route.modelOverride
        var plan: SpeechTranscriptionPlan
        switch decision.backend {
        case .cohere:
            let root = existingPath(from: effectiveOverride)
            let id = root.flatMap(CohereASRResources.localModelID)
                ?? effectiveOverride.flatMap(CohereASRResources.managedModelID)
                ?? effectiveOverride ?? CohereASRResources.nanoID
            plan = SpeechTranscriptionPlan(request: request, decision: decision, modelID: id,
                                           modelPath: root?.path, provider: parakeetExecutionProvider)
        case .sov:
            let root = existingPath(from: effectiveOverride)
            plan = SpeechTranscriptionPlan(request: request, decision: decision,
                                           modelID: root == nil ? effectiveOverride ?? SOVTranscribeResources.modelID : SOVTranscribeResources.modelID,
                                           modelPath: root?.path, provider: parakeetExecutionProvider)
        case .nemotron:
            let root = existingPath(from: effectiveOverride)
            plan = SpeechTranscriptionPlan(
                request: request, decision: decision,
                modelID: effectiveOverride.flatMap { NemotronTranscribeResources.managedModelID(for: $0) }
                    ?? root.map(NemotronTranscribeResources.managedModelID(at:))
                    ?? effectiveOverride ?? NemotronTranscribeResources.modelID,
                modelPath: root?.path, provider: parakeetExecutionProvider
            )
        case .whistle:
            plan = SpeechTranscriptionPlan(
                request: request, decision: decision,
                modelID: existingPath(from: effectiveOverride) == nil ? effectiveOverride ?? WhistleGenerator.modelID : WhistleGenerator.modelID,
                modelPath: existingPath(from: effectiveOverride)?.path, provider: parakeetExecutionProvider
            )
        case .qwen:
            let qwenRoot = localQwenModelRoot()
            plan = SpeechTranscriptionPlan(
                request: request, decision: decision,
                modelID: qwenModelId(modelOverride: effectiveOverride),
                modelPath: qwenModelPath(modelOverride: effectiveOverride, localRoot: qwenRoot, localAvailable: hasConfig(qwenRoot)),
                provider: parakeetExecutionProvider
            )
        case .parakeet:
            let parakeetRoot = localParakeetModelRoot()
            plan = SpeechTranscriptionPlan(
                request: request, decision: decision,
                modelID: parakeetModelId(modelOverride: effectiveOverride),
                modelPath: parakeetModelPath(
                    modelOverride: effectiveOverride, localRoot: parakeetRoot, localAvailable: hasConfig(parakeetRoot)
                ),
                provider: parakeetExecutionProvider
            )
        }
        try plan.validate()
        if captureModelMetadata { plan = try recordingPlan(plan) }
        return plan
    }

    /// The routing half of `resolve`, without an audio file: file transcription, streaming, and
    /// the CLI's capability gate share it. Explicit Whistle validates task and language first.
    /// For other backends, translation and a language hint Parakeet does not list
    /// route to Qwen; otherwise an explicit backend wins, then the named model's backend
    /// (`ASRBackendRouting.select`). With `followsLocalModel`, a local model folder decides the
    /// backend whatever the language hint says: a stream has always run the folder it was given,
    /// and the hint only guides that backend's decoding.
    public static func route(
        task: ASRTask,
        language: String?,
        preferredBackend: ASRBackend,
        modelOverride: String? = nil,
        parakeetExecutionProvider: ParakeetExecutionProvider = .mlx,
        followsLocalModel: Bool = false
    ) throws -> SpeechTranscriptionRoute {
        let normalizedOverride = normalized(
            modelOverride ?? parakeetExecutionProvider.bundledModelURL?.path
        ).map { existingPath(from: $0) == nil ? ManagedModelID.canonicalID($0) : $0 }
        if let normalizedOverride, SOVTranscribeResources.isDraft(normalizedOverride) {
            throw SpeechTranscriptionIssue("draft_requires_target", "SOV DFlash requires SOV-Transcribe-1; pass it with --draft-model.")
        }
        let inferredBackend = inferredBackendFromModelOverride(normalizedOverride)
        let effectivePreferredBackend: ASRBackend = {
            guard preferredBackend == .auto, normalizedOverride != nil else { return preferredBackend }
            return inferredBackend
        }()

        if effectivePreferredBackend == .cohere {
            _ = try CohereASRGenerator.validate(task: task, language: language)
        }
        if effectivePreferredBackend == .sov {
            _ = try SOVTranscribeGenerator.validate(task: task, language: language)
        }
        if effectivePreferredBackend == .nemotron {
            _ = try NemotronTranscribeGenerator.validate(language: language)
        }
        if effectivePreferredBackend == .whistle {
            _ = try WhistleGenerator.validate(task: task, language: language)
        }

        let parakeetRoot = localParakeetModelRoot()
        let parakeetCodes = loadParakeetLanguageCodesIfAvailable(
            modelOverride: normalizedOverride,
            localRoot: parakeetRoot,
            localAvailable: hasConfig(parakeetRoot)
        )

        let routesByFolder = followsLocalModel && existingPath(from: normalizedOverride) != nil
        let decision = ASRBackendRouting.select(
            task: task,
            languageHint: routesByFolder ? nil : language,
            preferredBackend: effectivePreferredBackend,
            availableBackends: ASRBackendAvailability(parakeetAvailable: true, qwenAvailable: true, whistleAvailable: true, nemotronAvailable: true, sovAvailable: true, cohereAvailable: true),
            parakeetSupportedLanguageCodes: parakeetCodes
        )

        if case .coreML = parakeetExecutionProvider, decision.backend != .parakeet && decision.backend != .sov {
            throw SpeechTranscriptionIssue(
                "incompatible_execution_provider",
                "Core ML requires a Parakeet or SOV transcription request. "
                    + "This request selects \(decision.backend.rawValue) (\(decision.reason))."
            )
        }

        return SpeechTranscriptionRoute(
            decision: decision,
            modelOverride: try compatibleModelOverride(
                normalizedOverride, inferredBackend: inferredBackend, selectedBackend: decision.backend
            )
        )
    }

    private static func hasConfig(_ root: URL) -> Bool {
        FileManager.default.fileExists(atPath: root.appendingPathComponent("config.json").path)
    }

    /// Fingerprints local configuration and installation metadata, not tensor
    /// weights for most families. Whistle's binary vocabulary also carries neural weights.
    /// Native model loading still owns checkpoint integrity checks.
    private static func recordingPlan(_ plan: SpeechTranscriptionPlan) throws -> SpeechTranscriptionPlan {
        guard let modelPath = plan.modelPath else { return plan }
        let root = URL(fileURLWithPath: modelPath)
        let modelRoot = plan.decision.backend == .parakeet ? ParakeetResources.resolveNestedIfNeeded(base: root) : root
        var files = ["config.json", "tokenizer.json", "tokenizer_config.json", MereRunModelManifest.filename]
            .map { modelRoot.appendingPathComponent($0) }
        if plan.decision.backend == .cohere {
            files += ["processor_config.json", "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"]
                .map { root.appendingPathComponent($0) }
        }
        if plan.decision.backend == .sov {
            files.append(root.appendingPathComponent(SOVTranscribeBundleManifest.filename))
            files += ["preprocessor_config.json", "processor_config.json", "generation_config.json"].map { root.appendingPathComponent($0) }
            if let draft = plan.request.sov?.draftModel {
                let draftRoot = existingPath(from: draft) ?? MereRunModelPaths.modelDir(SOVTranscribeResources.draftModelID)
                files.append(draftRoot.appendingPathComponent("config.json"))
            }
        }
        if plan.decision.backend == .whistle {
            files.append(modelRoot.appendingPathComponent("whistle.cact"))
            if plan.request.whistle?.weights == .fp32 {
                files.append(modelRoot.appendingPathComponent("checkpoints/whistle.safetensors"))
            }
        }
        if case .coreML(let artifactURL) = plan.provider {
            files.append(artifactURL.appendingPathComponent(plan.decision.backend == .sov ? "sov-coreml.json" : ParakeetCoreMLManifest.filename))
        }
        return SpeechTranscriptionPlan(
            request: plan.request, decision: plan.decision, modelID: plan.modelID, modelPath: plan.modelPath,
            provider: plan.provider, modelMetadata: try files.map(RunFileSnapshot.capture)
        )
    }

    private static func compatibleModelOverride(
        _ modelOverride: String?, inferredBackend: ASRBackend, selectedBackend: ASRResolvedBackend
    ) throws -> String? {
        guard let modelOverride else { return nil }
        let matches = inferredBackend == .cohere && selectedBackend == .cohere
            || inferredBackend == .sov && selectedBackend == .sov
            || inferredBackend == .nemotron && selectedBackend == .nemotron
            || inferredBackend == .qwen && selectedBackend == .qwen
            || inferredBackend == .parakeet && selectedBackend == .parakeet
            || inferredBackend == .whistle && selectedBackend == .whistle
        guard !matches else { return modelOverride }
        if existingPath(from: modelOverride) != nil {
            throw SpeechTranscriptionIssue(
                "model_backend_mismatch",
                "The local model uses \(inferredBackend.rawValue), but this request requires \(selectedBackend.rawValue). "
                    + "Choose a compatible model path or omit the model override."
            )
        }
        // Task and language policy can switch a built-in default to another
        // backend. Its model identity must switch with it. Custom remote IDs
        // retain the caller's explicit backend choice.
        if ManagedModelCatalog.spec(for: modelOverride)?.category == .speechASR {
            return nil
        }
        return modelOverride
    }

    private static func localQwenModelRoot() -> URL {
        let fm = FileManager.default
        let base = MereRunModelPaths.resolveModelDir(Qwen3ASRResources.defaultModelId) { root in
            fm.fileExists(atPath: root.appendingPathComponent("config.json").path)
                || hasConfig(MereRunModelPaths.modelDir(Qwen3ASRResources.defaultModelId, in: root))
        }
        let nested = MereRunModelPaths.modelDir(Qwen3ASRResources.defaultModelId, in: base)
        if fm.fileExists(atPath: nested.appendingPathComponent("config.json").path) {
            return nested
        }
        return base
    }

    public static func defaultParakeetModelLocation() -> (modelID: String, modelPath: String?) {
        let localRoot = localParakeetModelRoot()
        let path = parakeetModelPath(
            modelOverride: nil,
            localRoot: localRoot,
            localAvailable: hasConfig(localRoot)
        )
        return (modelID: ParakeetResources.defaultModelId, modelPath: path)
    }

    private static func localParakeetModelRoot() -> URL {
        let fm = FileManager.default
        let base = MereRunModelPaths.resolveModelDir(ParakeetResources.defaultModelId) { root in
            fm.fileExists(atPath: root.appendingPathComponent("config.json").path)
                || hasConfig(MereRunModelPaths.modelDir(ParakeetResources.defaultModelId, in: root))
        }
        let nested = MereRunModelPaths.modelDir(ParakeetResources.defaultModelId, in: base)
        if fm.fileExists(atPath: nested.appendingPathComponent("config.json").path) {
            return nested
        }
        return base
    }

    private static func loadParakeetLanguageCodesIfAvailable(
        modelOverride: String?,
        localRoot: URL,
        localAvailable: Bool
    ) -> Set<String>? {
        if let overridePath = existingPath(from: modelOverride) {
            let resolved = ParakeetResources.resolveNestedIfNeeded(base: overridePath)
            let configURL = resolved.appendingPathComponent("config.json")
            if let config = try? ParakeetModelConfig.load(from: configURL) {
                return Set(config.supportedLanguageCodes.map { $0.lowercased() })
            }
        }

        guard localAvailable else { return nil }
        let localConfig = localRoot.appendingPathComponent("config.json")
        guard let config = try? ParakeetModelConfig.load(from: localConfig) else { return nil }
        return Set(config.supportedLanguageCodes.map { $0.lowercased() })
    }

    private static func qwenModelPath(
        modelOverride: String?,
        localRoot: URL,
        localAvailable: Bool
    ) -> String? {
        if let overridePath = existingPath(from: modelOverride) {
            return overridePath.path
        }
        if localAvailable, modelOverride == nil || modelOverride == Qwen3ASRResources.defaultModelId {
            return localRoot.path
        }
        return nil
    }

    private static func parakeetModelPath(
        modelOverride: String?,
        localRoot: URL,
        localAvailable: Bool
    ) -> String? {
        if let overridePath = existingPath(from: modelOverride) {
            return overridePath.path
        }
        if localAvailable, modelOverride == nil || modelOverride == ParakeetResources.defaultModelId {
            return localRoot.path
        }
        return nil
    }

    private static func qwenModelId(modelOverride: String?) -> String {
        if let modelOverride, existingPath(from: modelOverride) == nil {
            return modelOverride
        }
        return Qwen3ASRResources.defaultModelId
    }

    private static func parakeetModelId(modelOverride: String?) -> String {
        if let modelOverride, existingPath(from: modelOverride) == nil {
            return modelOverride
        }
        return ParakeetResources.defaultModelId
    }

    private static func inferredBackendFromModelOverride(_ modelOverride: String?) -> ASRBackend {
        guard let modelOverride else { return .auto }
        if let existingPath = existingPath(from: modelOverride) {
            if CohereASRResources.localModelID(at: existingPath) != nil { return .cohere }
            if SOVTranscribeResources.isLocalModel(existingPath) { return .sov }
            if NemotronTranscribeResources.isLocalModel(existingPath) { return .nemotron }
            if FileManager.default.fileExists(atPath: existingPath.appendingPathComponent("whistle.cact").path) {
                return .whistle
            }
            let resolved = ParakeetResources.resolveNestedIfNeeded(base: existingPath)
            if FileManager.default.fileExists(
                atPath: resolved.appendingPathComponent("config.json").path
            ),
                let config = try? ParakeetModelConfig.load(
                    from: resolved.appendingPathComponent("config.json")
                ),
                !config.target.isEmpty
            {
                return .parakeet
            }
            return .qwen
        }

        if CohereASRResources.managedModelID(for: modelOverride) != nil { return .cohere }
        if SOVTranscribeResources.handles(modelOverride) { return .sov }
        if NemotronTranscribeResources.handles(modelOverride) { return .nemotron }
        let lowered = modelOverride.lowercased()
        if lowered == WhistleGenerator.modelID || lowered == "cactus-compute/whistle" { return .whistle }
        if lowered.contains("parakeet") {
            return .parakeet
        }
        return .qwen
    }

    private static func existingPath(from value: String?) -> URL? {
        guard let value else { return nil }
        let url = URL(fileURLWithPath: value).standardizedFileURL
        if FileManager.default.fileExists(atPath: url.path) {
            return url
        }
        return nil
    }

    private static func normalized(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}
