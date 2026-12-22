import Foundation

public struct MereRunModelValidationReport: Hashable, Sendable {
    public let rootURL: URL
    public let manifest: MereRunModelManifest?
    public var warnings: [String]
    public var errors: [String]

    public init(
        rootURL: URL,
        manifest: MereRunModelManifest?,
        warnings: [String] = [],
        errors: [String] = []
    ) {
        self.rootURL = rootURL
        self.manifest = manifest
        self.warnings = warnings
        self.errors = errors
    }

    public var isValid: Bool { errors.isEmpty }
}

public enum MereRunModelValidator {
    public enum ValidationError: LocalizedError, Sendable {
        case invalidModelRoot(URL, details: [String])

        public var errorDescription: String? {
            switch self {
            case .invalidModelRoot(let url, let details):
                var lines: [String] = []
                lines.append("Invalid model directory: \(url.path)")
                if !details.isEmpty {
                    lines.append(contentsOf: details.map { "  - \($0)" })
                }
                return lines.joined(separator: "\n")
            }
        }
    }

    public static func validate(
        modelRoot rootURL: URL,
        expectedModelID: String? = nil,
        fileManager: FileManager = .default
    ) -> MereRunModelValidationReport {
        var warnings: [String] = []
        var errors: [String] = []

        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: rootURL.path, isDirectory: &isDir), isDir.boolValue else {
            return MereRunModelValidationReport(
                rootURL: rootURL,
                manifest: nil,
                warnings: [],
                errors: ["Missing model directory"]
            )
        }

        let manifest: MereRunModelManifest?
        do {
            manifest = try MereRunModelManifest.loadIfPresent(from: rootURL, fileManager: fileManager)
        } catch {
            manifest = nil
            errors.append("Failed to decode \(MereRunModelManifest.filename): \(error.localizedDescription)")
        }

        let supportsImagePipeline: Bool
        if let unwrappedManifest = manifest {
            let supports = Set(unwrappedManifest.supports ?? [])
            supportsImagePipeline = supports.contains(.txt2img) || supports.contains(.img2img) || supports.contains(.referenceEdit)
        } else {
            supportsImagePipeline = true
        }

        if let manifest = manifest {
            validateManifestSemantics(
                manifest,
                expectedModelID: expectedModelID,
                warnings: &warnings,
                errors: &errors
            )
        } else {
            errors.append("Missing \(MereRunModelManifest.filename). Manifests are required (no heuristic guessing).")
        }

        let manifestSpec = manifest.flatMap { ManagedModelCatalog.spec(for: $0.id) }
        let spec = expectedModelID.flatMap(ManagedModelCatalog.spec(for:)) ?? manifestSpec
        let usesMFluxZImage = spec?.validationKind == .zimageTurbo
            && ZImageTurboResources(rootURL: rootURL).hasMFluxWeights(fileManager: fileManager)

        // Root marker checks: diffusers-style models should have model_index.json, but allow fallback markers.
        let validationRoot = spec?.normalizedRootURL(rootURL, fileManager: fileManager) ?? rootURL
        let modelIndex = validationRoot.appendingPathComponent("model_index.json")
        let rootConfig = validationRoot.appendingPathComponent(spec?.validationKind == .nemoChonk ? "params.json" : "config.json")
        let sourceManifest = validationRoot.appendingPathComponent("manifest.json")

        let hasRootMarker = fileManager.fileExists(atPath: modelIndex.path)
            || fileManager.fileExists(atPath: rootConfig.path)
            || fileManager.fileExists(atPath: sourceManifest.path)
        let requiresRootMarker: Bool = {
            guard let spec else { return true }
            switch spec.installShape {
            case .singleFile:
                return false
            case .directoryRoot, .structuredRoot:
                return spec.validationKind != .codegenGGUF
                    && spec.validationKind != .embeddingGemma2CoreML
                    && spec.validationKind != .mingDesignLayer
                    && spec.validationKind != .laya
                    && spec.validationKind != .roFormer
                    && spec.validationKind != .deformer
                    && spec.validationKind != .auk
                    && spec.validationKind != .apBWE
                    && spec.validationKind != .univerSR
                    && spec.validationKind != .deepseekV4FlashIMatrixGGUF
                    && spec.validationKind != .magentaRT2
                    && spec.validationKind != .magentaRT3
                    && spec.validationKind != .woosh
                    && spec.validationKind != .wooshClap
                    && spec.validationKind != .wooshSynchformer
                    && spec.validationKind != .mmaudio
                    && spec.validationKind != .ltxVideo25
                    && spec.validationKind != .insightFaceBuffaloL
                    && spec.validationKind != .moge2
                    && spec.validationKind != .videoDepthAnything
                    && spec.validationKind != .depthAnything3
                    && spec.validationKind != .tripoSR
                    && spec.validationKind != .instantMesh
                    && spec.validationKind != .trellis2
                    && spec.validationKind != .flito
                    && spec.validationKind != .dreamXCausalMLX
                    && spec.id != Ideogram46Resources.mlx8BitModelID
            }
        }()
        if !hasRootMarker && !usesMFluxZImage && requiresRootMarker {
            warnings.append("Missing model root marker (expected model_index.json).")
        }

        let modelResolver = ModelResolver(fileManager: fileManager)
        let componentRefs = manifest?.components
        let usesUnifiedImageTransformer = manifest?.engine == .hidreamO1
            || manifest?.engine == .senseNovaU15
        let transformerDir: URL?
        let textEncoderDir: URL?
        let vaeDir: URL?
        let tokenizerDir: URL?

        if let manifest, manifest.engine == .nemotronImage, manifest.precision != .bf16 {
            do { _ = try NemotronImageQuantization.expertBits(manifest) } catch { errors.append(error.localizedDescription) }
            let community = NemotronImageCommunityPack.isPresent(at: rootURL)
            let files = community ? NemotronImageCommunityPack.files : NemotronImageResources.supportFiles + NemotronImageQuantization.files
            for name in files {
                let url = rootURL.appending(path: name)
                var directory: ObjCBool = false
                if !fileManager.fileExists(atPath: url.path, isDirectory: &directory) || directory.boolValue {
                    errors.append("Missing Nemotron Image file: \(name).")
                }
            }
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = nil
        } else if spec?.validationKind == .codegenGGUF
            || spec?.validationKind == .lfm3
            || spec?.validationKind == .deepseekV4FlashIMatrixGGUF {
            errors.append(contentsOf: spec?.validationMessages(in: rootURL, fileManager: fileManager) ?? [])
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = nil
        } else if spec?.validationKind == .gemma4MTPAssistant
            || spec?.validationKind == .gemma4AcousticProjector
            || spec?.validationKind == .q35MTPAssistant
            || spec?.validationKind == .lagunaDFlash
            || spec?.validationKind == .museGlimmerAssistant
            || spec?.validationKind == .nemotronHDSpark
            || spec?.validationKind == .lfm2DSpark {
            errors.append(contentsOf: spec?.validationMessages(in: rootURL, fileManager: fileManager) ?? [])
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = nil
        } else if spec?.validationKind == .embeddingGemma2CoreML
            || spec?.validationKind == .laya
            || spec?.validationKind == .clairic
            || spec?.validationKind == .nemotronDecision
            || spec?.validationKind == .clef
            || spec?.validationKind == .gliner25Decide
            || spec?.validationKind == .qwenImage21
            || spec?.validationKind == .flux3
            || spec?.validationKind == .nemotronImage
            || spec?.validationKind == .miniMaxH3Image
            || spec?.validationKind == .aceStep
            || spec?.validationKind == .aceStepLM
            || spec?.validationKind == .miniMaxMusic3
            || spec?.validationKind == .yue2
            || spec?.validationKind == .yue2VAE
            || spec?.validationKind == .sheetSage2
            || spec?.validationKind == .roFormer
            || spec?.validationKind == .deformer
            || spec?.validationKind == .auk
            || spec?.validationKind == .fishRealtimeATD
            || spec?.validationKind == .fishRealtimeThinker
            || spec?.validationKind == .dialogDCN17B
            || spec?.validationKind == .dialogDCN17BSmall
            || spec?.validationKind == .aukThinker
            || spec?.validationKind == .apBWE
            || spec?.validationKind == .univerSR
            || spec?.validationKind == .sortformer
            || spec?.validationKind == .whistle
            || spec?.validationKind == .sovTranscribe
            || spec?.validationKind == .sovTranscribeDFlash
            || spec?.validationKind == .magentaRT2
            || spec?.validationKind == .magentaRT3
            || spec?.validationKind == .muScriptor
            || spec?.validationKind == .woosh
            || spec?.validationKind == .wooshClap
            || spec?.validationKind == .wooshSynchformer
            || spec?.validationKind == .mmaudio
            || spec?.validationKind == .ltxVideo
            || spec?.validationKind == .ltxVideo23MLX
            || spec?.validationKind == .ltxVideo23A2VMLX
            || spec?.validationKind == .ltxVideo23FullMLX
            || spec?.validationKind == .ltxVideo25
            || spec?.validationKind == .insightFaceBuffaloL
            || spec?.validationKind == .moge2
            || spec?.validationKind == .videoDepthAnything
            || spec?.validationKind == .depthAnything3
            || spec?.validationKind == .marigoldV2
            || spec?.validationKind == .tripoSR
            || spec?.validationKind == .instantMesh
            || spec?.validationKind == .trellis2
            || spec?.validationKind == .flito
            || spec?.validationKind == .wan22TI2VMLX
            || spec?.validationKind == .dreamXCausalMLX
            || spec?.validationKind == .terramindFlood
            || spec?.validationKind == .terramindFire
            || spec?.validationKind == .tessera
            || spec?.validationKind == .olmoEarth
            || spec?.validationKind == .nemotronOmni
            || spec?.validationKind == .nemotronBolt
            || spec?.validationKind == .nemoChonk
            || spec?.validationKind == .inkling2
            || spec?.validationKind == .inkling {
            errors.append(contentsOf: spec?.validationMessages(in: rootURL, fileManager: fileManager) ?? [])
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = nil
        } else if spec?.validationKind == .ideogram4SDNQ || spec?.validationKind == .ideogram46 {
            errors.append(contentsOf: spec?.validationMessages(in: rootURL, fileManager: fileManager) ?? [])
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = nil
        } else if spec?.validationKind == .sam31 {
            errors.append(contentsOf: SAM31Resources.validateRoot(rootURL, fileManager: fileManager))
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = resolveComponentDirectory(
                componentRefs?.tokenizer ?? .local(path: "tokenizer"),
                modelRoot: rootURL,
                modelResolver: modelResolver,
                fileManager: fileManager,
                label: "tokenizer",
                report: { _ in }
            )
        } else if spec?.validationKind == .falconPerception {
            errors.append(contentsOf: FalconPerceptionResources.validateRoot(rootURL, fileManager: fileManager))
            transformerDir = nil
            textEncoderDir = nil
            vaeDir = nil
            tokenizerDir = resolveComponentDirectory(
                componentRefs?.tokenizer ?? .local(path: "."),
                modelRoot: rootURL,
                modelResolver: modelResolver,
                fileManager: fileManager,
                label: "tokenizer",
                report: { errors.append($0) }
            )
        } else {
            // Required components for generation/training.
            if supportsImagePipeline {
                transformerDir = resolveComponentDirectory(
                    componentRefs?.transformer ?? .local(path: "transformer"),
                    modelRoot: rootURL,
                    modelResolver: modelResolver,
                    fileManager: fileManager,
                    label: "transformer",
                    report: { errors.append($0) }
                )
            } else {
                transformerDir = nil
            }
            if let transformerDir {
                validateComponentDirectory(
                    componentDir: transformerDir,
                    label: "transformer",
                    requiredConfigFilename: usesMFluxZImage ? nil : "config.json",
                    requireWeights: true,
                    errors: &errors,
                    fileManager: fileManager
                )
            }

            textEncoderDir = resolveComponentDirectory(
                componentRefs?.textEncoder ?? .local(path: "text_encoder"),
                modelRoot: rootURL,
                modelResolver: modelResolver,
                fileManager: fileManager,
                label: "text_encoder",
                report: { errors.append($0) }
            )
            if let textEncoderDir {
                validateComponentDirectory(
                    componentDir: textEncoderDir,
                    label: "text_encoder",
                    requiredConfigFilename: usesMFluxZImage ? nil : "config.json",
                    requireWeights: true,
                    errors: &errors,
                    fileManager: fileManager
                )
            }

            if supportsImagePipeline && !usesUnifiedImageTransformer {
                vaeDir = resolveComponentDirectory(
                    componentRefs?.vae ?? .local(path: "vae"),
                    modelRoot: rootURL,
                    modelResolver: modelResolver,
                    fileManager: fileManager,
                    label: "vae",
                    report: { errors.append($0) }
                )
            } else {
                vaeDir = nil
            }
            if let vaeDir {
                validateComponentDirectory(
                    componentDir: vaeDir,
                    label: "vae",
                    requiredConfigFilename: usesMFluxZImage ? nil : "config.json",
                    requireWeights: true,
                    errors: &errors,
                    fileManager: fileManager
                )
            }

            tokenizerDir = resolveComponentDirectory(
                componentRefs?.tokenizer ?? .local(path: "tokenizer"),
                modelRoot: rootURL,
                modelResolver: modelResolver,
                fileManager: fileManager,
                label: "tokenizer",
                report: { _ in }
            )
            if let tokenizerDir {
                validateTokenizerDirectory(
                    tokenizerDir,
                    warnings: &warnings,
                    fileManager: fileManager
                )
            } else {
                errors.append("Missing tokenizer directory.")
            }

            let schedulerDir: URL?
            if supportsImagePipeline && !usesUnifiedImageTransformer {
                schedulerDir = resolveComponentDirectory(
                    componentRefs?.scheduler ?? .local(path: "scheduler"),
                    modelRoot: rootURL,
                    modelResolver: modelResolver,
                    fileManager: fileManager,
                    label: "scheduler",
                    report: { _ in }
                )
            } else {
                schedulerDir = nil
            }
            if let schedulerDir, !usesMFluxZImage {
                let schedulerConfig = schedulerDir.appendingPathComponent("scheduler_config.json")
                if !fileManager.fileExists(atPath: schedulerConfig.path) {
                    errors.append("Missing scheduler/scheduler_config.json.")
                }
            }
        }

        if spec?.validationKind == .qwenImageEdit {
            errors.append(contentsOf: spec?.validationMessages(in: rootURL, fileManager: fileManager) ?? [])
        }

        // Incomplete download markers (HF snapshot downloads).
        if containsIncompleteFiles(in: rootURL, fileManager: fileManager) {
            errors.append("Found incomplete download markers (*.incomplete / *.partial).")
        }
        if supportsImagePipeline, let transformerDir, containsIncompleteFiles(in: transformerDir, fileManager: fileManager) {
            errors.append("Found incomplete download markers under transformer component.")
        }
        if let textEncoderDir, containsIncompleteFiles(in: textEncoderDir, fileManager: fileManager) {
            errors.append("Found incomplete download markers under text_encoder component.")
        }
        if let vaeDir, containsIncompleteFiles(in: vaeDir, fileManager: fileManager) {
            errors.append("Found incomplete download markers under vae component.")
        }

        return MereRunModelValidationReport(rootURL: rootURL, manifest: manifest, warnings: warnings, errors: errors)
    }

    /// Validates a directory whose canonical identity is supplied by an explicit
    /// external binding rather than by a manifest stored beside the checkpoint.
    public static func validateRegisteredBinding(
        modelRoot rootURL: URL,
        expectedModelID: String,
        usageTermsAcknowledged: Bool,
        fileManager: FileManager = .default
    ) -> MereRunModelValidationReport {
        if fileManager.fileExists(
            atPath: rootURL.appendingPathComponent(MereRunModelManifest.filename).path
        ) {
            return validate(
                modelRoot: rootURL,
                expectedModelID: expectedModelID,
                fileManager: fileManager
            )
        }

        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: rootURL.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            return MereRunModelValidationReport(
                rootURL: rootURL,
                manifest: nil,
                errors: ["Missing model directory"]
            )
        }
        guard let spec = ManagedModelCatalog.spec(for: expectedModelID) else {
            return MereRunModelValidationReport(
                rootURL: rootURL,
                manifest: nil,
                errors: ["Unknown canonical model id: \(expectedModelID)"]
            )
        }

        var errors = spec.validationMessages(in: rootURL, fileManager: fileManager)
        if spec.usageRestriction != nil, !usageTermsAcknowledged {
            errors.append("Third-party model terms have not been acknowledged for this binding.")
        }
        return MereRunModelValidationReport(
            rootURL: rootURL,
            manifest: nil,
            warnings: [
                "Identity is supplied by the explicit external binding; no manifest was written to external storage.",
            ],
            errors: errors
        )
    }

    public static func assertValid(
        modelRoot rootURL: URL,
        expectedModelID: String? = nil,
        fileManager: FileManager = .default
    ) throws -> MereRunModelValidationReport {
        let report = validate(modelRoot: rootURL, expectedModelID: expectedModelID, fileManager: fileManager)
        guard report.isValid else {
            throw ValidationError.invalidModelRoot(rootURL, details: report.errors)
        }
        return report
    }

    // MARK: - Helpers

    private static func validateManifestSemantics(
        _ manifest: MereRunModelManifest,
        expectedModelID: String?,
        warnings: inout [String],
        errors: inout [String]
    ) {
        if let expectedModelID = expectedModelID.map(ManagedModelID.canonicalID), manifest.id != expectedModelID {
            if manifestIDIsCompatible(expected: expectedModelID, actual: manifest.id) {
                warnings.append("Resolved compatible manifest id: requested=\(expectedModelID) installed=\(manifest.id)")
            } else {
                errors.append("Manifest id mismatch: expected=\(expectedModelID) found=\(manifest.id)")
            }
        }

        if manifest.schemaVersion > MereRunModelManifest.currentSchemaVersion {
            warnings.append("Manifest schemaVersion=\(manifest.schemaVersion) is newer than this build supports (\(MereRunModelManifest.currentSchemaVersion)).")
        }

        if let inferredFamily = inferFamily(from: manifest.id), let family = manifest.family, family != inferredFamily {
            warnings.append("Manifest family mismatch: id implies \(inferredFamily.rawValue) but manifest says \(family.rawValue).")
        }
        if let inferredTier = inferTier(from: manifest.id), let tier = manifest.tier, tier != inferredTier {
            warnings.append("Manifest tier mismatch: id implies \(inferredTier.rawValue) but manifest says \(tier.rawValue).")
        }

        if let family = manifest.family, let engine = manifest.engine {
            switch family {
            case .flux1 where engine != .flux1:
                warnings.append("Manifest engine mismatch: family=flux1 expects flux1.")
            case .klein where engine != .flux2Klein:
                warnings.append("Manifest engine mismatch: family=klein expects flux2-klein.")
            case .flux3 where engine != .flux3:
                warnings.append("Manifest engine mismatch: family=flux3 expects flux3-klein.")
            case .zimage where engine != .zimageTurbo:
                warnings.append("Manifest engine mismatch: family=zimage expects zimage-turbo.")
            case .hidream where engine != .hidreamO1:
                warnings.append("Manifest engine mismatch: family=hidream expects hidream-o1.")
            case .senseNova where engine != .senseNovaU15:
                warnings.append("Manifest engine mismatch: family=sensenova expects sensenova-u1.5.")
            case .krea where engine != .krea2:
                warnings.append("Manifest engine mismatch: family=krea expects krea-2.")
            case .ideogram where engine != .ideogram4:
                warnings.append("Manifest engine mismatch: family=ideogram expects ideogram-4.")
            case .gemma where engine != .gemma4:
                warnings.append("Manifest engine mismatch: family=gemma expects gemma-4.")
            case .liquid where engine != .lfm2 && engine != .lfm3:
                warnings.append("Manifest engine mismatch: family=liquid expects lfm2 or lfm3.")
            case .laguna where engine != .laguna:
                warnings.append("Manifest engine mismatch: family=laguna expects laguna.")
            case .qwen where engine != .qwen35HybridMoE && engine != .qwenImageEdit && engine != .qwenImage21:
                warnings.append(
                    "Manifest engine mismatch: family=qwen expects qwen3.5-hybrid-moe, qwen-image-edit, or qwen-image-21."
                )
            case .sam where engine != .samSegmentation:
                warnings.append("Manifest engine mismatch: family=sam expects sam-segmentation.")
            case .falcon where engine != .falconPerception:
                warnings.append("Manifest engine mismatch: family=falcon expects falcon-perception.")
            case .terramind where engine != .terramindFlood && engine != .terramindFire:
                warnings.append("Manifest engine mismatch: family=terramind expects a TerraMind task engine.")
            case .tessera where engine != .tessera:
                warnings.append("Manifest engine mismatch: family=tessera expects tessera.")
            case .olmoEarth where engine != .olmoEarth:
                warnings.append("Manifest engine mismatch: family=olmoearth expects olmoearth.")
            case .face where engine != .insightFace:
                warnings.append("Manifest engine mismatch: family=face expects insightface.")
            case .tts where engine != .qwen3TTS && engine != .breezeTTS && engine != .phononTTS && engine != .drama3TTS:
                warnings.append("Manifest engine mismatch: family=tts expects qwen3-tts, breeze-tts, phonon-tts, or drama3-tts.")
            case .asr where engine != .qwen3ASR && engine != .parakeetASR && engine != .whistleASR && engine != .nemotronTranscribeASR && engine != .sovTranscribeASR && engine != .cohereTranscribeASR && engine != .sortformer:
                warnings.append("Manifest engine mismatch: family=asr expects qwen3-asr, parakeet-asr, whistle-asr, or sortformer.")
            case .embed where engine != .qwen3Embedding && engine != .embeddingGemma2 && engine != .embeddingGemma2CoreML:
                warnings.append("Manifest engine mismatch: family=embed expects qwen3-embedding, embeddinggemma2, or embeddinggemma2-coreml.")
            case .privacy where engine != .openAIPrivacyFilter:
                warnings.append("Manifest engine mismatch: family=privacy expects openai-privacy-filter.")
            case .code where engine != .qwen3Coder && engine != .northMiniCode && engine != .qwen35HybridMoE:
                warnings.append("Manifest engine mismatch: family=code expects qwen3-coder, north-mini-code, or qwen3.5-hybrid-moe.")
            case .ocr where engine != .lightOnOCR && engine != .qwen35HybridMoE && engine != .unlimitedOCR:
                warnings.append("Manifest engine mismatch: family=ocr expects lighton-ocr, unlimited-ocr, or qwen3.5-hybrid-moe.")
            case .vectorization where engine != .unlimitedSVG:
                warnings.append("Manifest engine mismatch: family=vectorization expects unlimited-svg.")
            case .music where engine != .aceStep
                && engine != .miniMaxMusic3
                && engine != .yue2
                && engine != .sheetSage2
                && engine != .roFormer
                && engine != .deformer
                && engine != .magentaRT2
                && engine != .magentaRT3
                && engine != .muScriptor:
                warnings.append("Manifest engine mismatch: family=music expects ace-step, minimax-music3, yue2, sheetsage2, bs-roformer, deformer, magenta-rt2, magenta-rt3, or muscriptor.")
            case .audio where engine != .apBWE && engine != .univerSR && engine != .auk
                && engine != .fishRealtimeATD && engine != .fishRealtimeThinker
                && engine != .dialogDCNCoreML:
                warnings.append("Manifest engine mismatch: family=audio expects ap-bwe, universr, auk, Fish Realtime1-Mini, or Dialog-DCN Core ML.")
            case .sfx where engine != .woosh && engine != .mmaudio:
                warnings.append("Manifest engine mismatch: family=sfx expects woosh or mmaudio.")
            case .video where engine != .ltxVideo && engine != .wanVideo && engine != .miniMaxH3:
                warnings.append("Manifest engine mismatch: family=video expects ltx-video, wan-video, or minimax-h3.")
            case .psi where engine != .psiChat:
                warnings.append("Manifest engine mismatch: family=psi expects psi-chat.")
            default:
                break
            }
        }

        if let precision = manifest.precision {
            switch precision {
            case .int1, .int2, .int3, .int4, .int6, .int8:
                guard let q = manifest.quantization else {
                    if manifestRequiresInlineQuantization(manifest) {
                        errors.append("Quantized precision (\(precision.rawValue)) requires quantization metadata.")
                    }
                    break
                }
                if let bits = q.bits, !(1...8).contains(bits) {
                    errors.append("Invalid quantization.bits=\(bits) (expected 1–8).")
                }
                if q.bits == nil {
                    errors.append("Quantized precision (\(precision.rawValue)) requires quantization.bits.")
                }
                if let groupSize = q.groupSize, groupSize <= 0 {
                    errors.append("Invalid quantization.groupSize=\(groupSize) (expected > 0).")
                }
                if q.groupSize == nil {
                    errors.append("Quantized precision (\(precision.rawValue)) requires quantization.groupSize.")
                }
                if let residualRank = q.svdResidualRank, residualRank < 0 {
                    errors.append("Invalid quantization.svdResidualRank=\(residualRank) (expected >= 0).")
                }
                if let maxLayers = q.svdMaxLayers, maxLayers < 0 {
                    errors.append("Invalid quantization.svdMaxLayers=\(maxLayers) (expected >= 0).")
                }
            case .bf16, .fp16, .fp32, .unknown:
                if manifest.quantization != nil {
                    warnings.append("Manifest includes quantization metadata but precision=\(precision.rawValue).")
                }
            }
        } else {
            errors.append("Manifest missing precision.")
        }

        if manifest.engine == nil { errors.append("Manifest missing engine.") }
        if manifest.family == nil { errors.append("Manifest missing family.") }
        if manifest.tier == nil { errors.append("Manifest missing tier.") }
        if manifest.variant == nil { errors.append("Manifest missing variant.") }

        if manifest.supports == nil {
            errors.append("Manifest missing supports[] capabilities.")
        }

        let supportsImagePipeline = {
            let supports = Set(manifest.supports ?? [])
            return supports.contains(.txt2img) || supports.contains(.img2img) || supports.contains(.referenceEdit)
        }()
        let usesUnifiedImageTransformer = manifest.engine == .hidreamO1
            || manifest.engine == .senseNovaU15
        let supportsVisionModel = {
            let supports = Set(manifest.supports ?? [])
            return supports.contains(.visionGrounding)
                || supports.contains(.visionDetection)
                || supports.contains(.visionSegmentation)
                || supports.contains(.visionTracking)
                || supports.contains(.visionChat)
                || manifest.family == .sam
                || manifest.family == .falcon
        }()
        let skipsComponentValidation = {
            if ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .gemma4MTPAssistant
                || ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .gemma4AcousticProjector
                || ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .q35MTPAssistant
                || ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .lagunaDFlash
                || ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .museGlimmerAssistant
                || ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .nemotronHDSpark
                || ManagedModelCatalog.spec(for: manifest.id)?.validationKind == .lfm2DSpark {
                return true
            }
            switch manifest.engine {
            case .lfm3?, .qwen3Coder?, .northMiniCode?, .nemoChonk?, .inkling2?, .inkling?, .deepseekV4Flash?, .aceStep?, .miniMaxMusic3?, .yue2?, .sheetSage2?, .magentaRT2?, .magentaRT3?, .muScriptor?, .roFormer?, .deformer?, .auk?, .apBWE?, .univerSR?, .woosh?, .mmaudio?, .ltxVideo?,
                 .wanVideo?, .moge2?, .videoDepthAnything?, .depthAnything3?, .marigoldV2?, .tripoSR?, .instantMesh?, .trellis2?, .flito?,
                 .insightFace?, .sortformer?, .whistleASR?, .nemotronTranscribeASR?, .sovTranscribeASR?, .cohereTranscribeASR?, .terramindFlood?, .terramindFire?, .tessera?, .olmoEarth?:
                return true
            default:
                return false
            }
        }()

        guard let components = manifest.components else {
            if skipsComponentValidation {
                return
            }
            errors.append("Manifest missing components.")
            return
        }

        if manifest.engine == .kandinskyImageSR {
            if components.transformer == nil { errors.append("Manifest components missing transformer.") }
            if components.vae == nil { errors.append("Manifest components missing vae.") }
            return
        }
        if components.tokenizer == nil { errors.append("Manifest components missing tokenizer.") }
        if supportsVisionModel {
            return
        }
        if skipsComponentValidation {
            return
        }

        if components.textEncoder == nil { errors.append("Manifest components missing text_encoder.") }
        if supportsImagePipeline && components.transformer == nil { errors.append("Manifest components missing transformer.") }
        if manifest.engine == .ideogram4 && !manifest.usesIdeogram46 && components.unconditionalTransformer == nil {
            errors.append("Manifest components missing unconditional_transformer.")
        }
        if supportsImagePipeline && !usesUnifiedImageTransformer && components.vae == nil { errors.append("Manifest components missing vae.") }
        if supportsImagePipeline && !usesUnifiedImageTransformer && manifest.engine != .flux3
            && manifest.engine != .miniMaxH3Image && manifest.engine != .nemotronImage && components.scheduler == nil {
            errors.append("Manifest components missing scheduler.")
        }
    }

    private static func manifestIDIsCompatible(expected: String, actual: String) -> Bool {
        ManagedModelCatalog.spec(for: expected)?.resolutionFallbackIDs.contains(actual) == true
    }

    private static func manifestRequiresInlineQuantization(_ manifest: MereRunModelManifest) -> Bool {
        switch manifest.engine {
        case .flux1?, .flux2Klein?, .zimageTurbo?, .ideogram4?, .qwen35HybridMoE?, .laguna?:
            return true
        default:
            return false
        }
    }

    private static func inferFamily(from modelId: String) -> MereRunModelManifest.Family? {
        if modelId.hasPrefix("image-flux1-") { return .flux1 }
        if modelId.hasPrefix("image-flux2-klein-") || modelId.hasPrefix("image-klein-") { return .klein }
        if modelId.hasPrefix("image-flux2-") { return .klein }
        if modelId.hasPrefix("image-zimage-") { return .zimage }
        if modelId.hasPrefix("image-hidream-") { return .hidream }
        if modelId.hasPrefix("image-sensenova-") { return .senseNova }
        if modelId.hasPrefix("image-krea2-") { return .krea }
        if modelId.hasPrefix("image-qwen-edit-") { return .qwen }
        if modelId.hasPrefix("image-ideogram4-") { return .ideogram }
        if modelId.hasPrefix("text-chat-laguna-") { return .laguna }
        if modelId.hasPrefix("vision-segment-") { return .sam }
        if modelId.hasPrefix("vision-ground-") { return .falcon }
        if modelId.hasPrefix("vision-flood-") { return .terramind }
        if modelId.hasPrefix("vision-fire-") { return .terramind }
        if modelId.hasPrefix("vision-embed-tessera-") { return .tessera }
        if modelId.hasPrefix("vision-embed-olmoearth-") { return .olmoEarth }
        if modelId.hasPrefix("vision-face-") { return .face }
        if modelId.hasPrefix("vision-geometry-") { return .geometry }
        if modelId.hasPrefix("vision-depth-") { return .depth }
        if modelId.hasPrefix("image-3d-") { return .threeD }
        if modelId.hasPrefix("speech-tts-") { return .tts }
        if modelId.hasPrefix("speech-asr-") { return .asr }
        if modelId.hasPrefix("speech-diarization-") { return .asr }
        if modelId.hasPrefix("text-embed-") { return .embed }
        if modelId.hasPrefix("text-anonymize-") { return .privacy }
        if modelId.hasPrefix("text-code-") { return .code }
        if modelId.hasPrefix("vision-ocr-") { return .ocr }
        if modelId.hasPrefix("music-") { return .music }
        if modelId.hasPrefix("sfx-") { return .sfx }
        if modelId.hasPrefix("video-") { return .video }
        if modelId == ManagedModelID.psiAgent.rawValue || modelId.hasPrefix("text-chat-psi-") { return .psi }
        if modelId == ModelResolver.ModelID.gemma4.rawValue
            || modelId == ModelResolver.ModelID.gemma4Nano.rawValue
            || modelId == ModelResolver.ModelID.gemma4Max.rawValue
            || modelId == ModelResolver.ModelID.gemma4Turbo.rawValue
            || modelId == ModelResolver.ModelID.gemma4TwelveB.rawValue
            || modelId == ModelResolver.ModelID.gemma4TwelveB4Bit.rawValue
            || modelId == ModelResolver.ModelID.ltxGemma3TwelveB4Bit.rawValue
            || modelId == ModelResolver.ModelID.gemma4VisionTwelveB.rawValue
            || Gemma4Resources.isMedGemma2(modelId) {
            return .gemma
        }
        if modelId == ModelResolver.ModelID.lfm3TextQAD4Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm3VisionQAD4Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm25A1B8Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm25Small1_2BBF16.rawValue
            || modelId == ModelResolver.ModelID.lfm25Small1_2BQAD4Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm25Dense2_6B4Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm25Dense2_6BQAD4Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm25VL3B8Bit.rawValue
            || modelId == ModelResolver.ModelID.lfm25VL3BBF16.rawValue
            || modelId == ModelResolver.ModelID.lfm25A1BDSpark.rawValue
            || modelId == ModelResolver.ModelID.lfm25Small1_2BDSpark.rawValue
            || modelId == ModelResolver.ModelID.lfm25Dense2_6BDSpark.rawValue
            || modelId == ModelResolver.ModelID.lfm25VL3BDSpark.rawValue {
            return .liquid
        }
        if modelId == ModelResolver.ModelID.q36Nano.rawValue
            || modelId == ModelResolver.ModelID.q36NanoGGUF.rawValue
            || modelId == ModelResolver.ModelID.q38TwentySevenB.rawValue
            || modelId == ModelResolver.ModelID.q38TwentySevenB4Bit.rawValue
            || modelId == ModelResolver.ModelID.q38FlashNextMixed.rawValue
            || modelId == ModelResolver.ModelID.q38FlashNext3Bit.rawValue
            || modelId == ModelResolver.ModelID.q38FlashNext3BitNativePLE.rawValue
            || modelId == ModelResolver.ModelID.q38FlashNext4Bit.rawValue
            || modelId == ModelResolver.ModelID.qwen4ThirtyFiveB4Bit.rawValue {
            return .qwen
        }
        return nil
    }

    private static func inferTier(from modelId: String) -> MereRunModelManifest.Tier? {
        if modelId.hasSuffix("-nano") { return .nano }
        if modelId.hasSuffix("-tiny") { return .tiny }
        if modelId.hasSuffix("-small") { return .small }
        if modelId.hasSuffix("-medium") { return .medium }
        if modelId.hasSuffix("-large") { return .large }
        if modelId.hasSuffix("-max") { return .max }
        // In IDs such as Inkling 2 Mini Base, "base" names the training variant.
        if modelId.hasSuffix("-base") {
            return ManagedModelCatalog.spec(forExactID: modelId)?.manifestTemplate?.tier ?? .base
        }
        return nil
    }

    private static func resolveComponentDirectory(
        _ ref: MereRunModelManifest.ComponentRef,
        modelRoot: URL,
        modelResolver: ModelResolver,
        fileManager: FileManager,
        label: String,
        report: (String) -> Void
    ) -> URL? {
        func existsDirectory(_ url: URL) -> Bool {
            var isDir: ObjCBool = false
            return fileManager.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
        }

        func resolveOne(_ ref: MereRunModelManifest.ComponentRef) -> URL? {
            switch ref {
            case .local(let path):
                return modelRoot.appendingPathComponent(path, isDirectory: true)
            case .absolute(let path):
                return URL(fileURLWithPath: path).standardizedFileURL
            case .model(let modelID, let path):
                guard let id = ModelResolver.ModelID(rawValue: modelID) else {
                    report("Component \(label) references unknown model id: \(modelID)")
                    return nil
                }
                do {
                    let resolved = try modelResolver.resolve(id)
                    return resolved.rootURL.appendingPathComponent(path, isDirectory: true)
                } catch {
                    report("Component \(label) references missing model: \(modelID)")
                    return nil
                }
            case .remote:
                report("Component \(label) references remote content, which is not yet resolvable in this validator.")
                return nil
            case .anyOf:
                return nil
            }
        }

        switch ref {
        case .anyOf(let candidates):
            var collected: [String] = []
            for candidate in candidates {
                if let url = resolveComponentDirectory(
                    candidate,
                    modelRoot: modelRoot,
                    modelResolver: modelResolver,
                    fileManager: fileManager,
                    label: label,
                    report: { collected.append($0) }
                ) {
                    return url
                }
            }
            report("Component \(label) could not be resolved from anyOf candidates.")
            for message in collected {
                report("  - \(message)")
            }
            return nil
        default:
            guard let url = resolveOne(ref) else { return nil }
            guard existsDirectory(url) else {
                report("Missing component directory for \(label): \(url.path)")
                return nil
            }
            return url
        }
    }

    private static func validateComponentDirectory(
        componentDir: URL,
        label: String,
        requiredConfigFilename: String?,
        requireWeights: Bool,
        errors: inout [String],
        fileManager: FileManager
    ) {
        if let requiredConfigFilename {
            let configURL = componentDir.appendingPathComponent(requiredConfigFilename)
            if !fileManager.fileExists(atPath: configURL.path) {
                errors.append("Missing \(label)/\(requiredConfigFilename)")
            }
        }

        if requireWeights, !hasAnyWeightFiles(in: componentDir, fileManager: fileManager) {
            errors.append("No *.safetensors weights found in \(label)/")
        }
    }

    private static func validateTokenizerDirectory(
        _ tokenizerDir: URL,
        warnings: inout [String],
        fileManager: FileManager
    ) {
        let tokenizerJSON = tokenizerDir.appendingPathComponent("tokenizer.json")
        let tokenizerConfig = tokenizerDir.appendingPathComponent("tokenizer_config.json")
        if !fileManager.fileExists(atPath: tokenizerJSON.path) && !fileManager.fileExists(atPath: tokenizerConfig.path) {
            warnings.append("Tokenizer directory missing tokenizer.json/tokenizer_config.json.")
        }
    }

    private static func hasAnyWeightFiles(in directory: URL, fileManager: FileManager) -> Bool {
        guard let children = try? fileManager.contentsOfDirectoryResolvingSymlinks(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }

        for url in children {
            if url.pathExtension == "safetensors" {
                return true
            }
            if url.lastPathComponent.hasSuffix(".safetensors.index.json") {
                return true
            }
        }
        return false
    }

    private static func containsIncompleteFiles(in rootURL: URL, fileManager: FileManager) -> Bool {
        guard let e = fileManager.enumeratorResolvingSymlinks(
            at: rootURL,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else {
            return false
        }

        for case let url as URL in e {
            guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
            let name = url.lastPathComponent
            if name.hasSuffix(".incomplete") || name.hasSuffix(".partial") {
                return true
            }
        }
        return false
    }
}
