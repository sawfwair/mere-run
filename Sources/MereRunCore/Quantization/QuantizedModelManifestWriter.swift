import Foundation

public enum QuantizedModelManifestWriter {
    public static func writeQuantizedModelManifest(
        engine: MereRunModelManifest.Engine,
        inputModelRoot: URL,
        outputModelRoot: URL,
        bits: Int,
        groupSize: Int,
        scheme: String = "mlx-quantized-linear",
        svdResidualRank: Int? = nil,
        svdTargets: [String]? = nil,
        svdMaxLayers: Int? = nil,
        createdAt: Date = Date(),
        fileManager: FileManager = .default
    ) throws -> MereRunModelManifest {
        let baseManifest = try MereRunModelManifest.loadRequired(from: inputModelRoot, fileManager: fileManager)

        let id = outputModelRoot.lastPathComponent.isEmpty
            ? baseManifest.id
            : outputModelRoot.lastPathComponent

        func inferFamily(from id: String) -> MereRunModelManifest.Family? {
            if id.hasPrefix("image-flux1-") { return .flux1 }
            if id.hasPrefix("image-flux2-klein-") || id.hasPrefix("image-klein-") { return .klein }
            if id.hasPrefix("image-flux2-") { return .klein }
            if id.hasPrefix("image-zimage-") { return .zimage }
            if id.hasPrefix("image-hidream-") { return .hidream }
            if id.hasPrefix("image-krea2-") { return .krea }
            if id.hasPrefix("image-ideogram4-") { return .ideogram }
            if id.hasPrefix("text-chat-laguna-") { return .laguna }
            if id.hasPrefix("vision-segment-") { return .sam }
            if id.hasPrefix("vision-ground-") { return .falcon }
            if id.hasPrefix("vision-geometry-") { return .geometry }
            if id.hasPrefix("vision-depth-") { return .depth }
            if id.hasPrefix("image-3d-") { return .threeD }
            if id.hasPrefix("speech-diarization-") { return .asr }
            if id.hasPrefix("vision-fire-") || id.hasPrefix("vision-flood-") { return .terramind }
            if id.hasPrefix("vision-embed-tessera-") { return .tessera }
            if id.hasPrefix("vision-embed-olmoearth-") { return .olmoEarth }
            if id.hasPrefix("text-code-north-mini") { return .code }
            return nil
        }

        func inferTier(from id: String) -> MereRunModelManifest.Tier? {
            if id.hasSuffix("-nano") { return .nano }
            if id.hasSuffix("-tiny") { return .tiny }
            if id.hasSuffix("-small") { return .small }
            if id.hasSuffix("-medium") { return .medium }
            if id.hasSuffix("-large") { return .large }
            if id.hasSuffix("-max") { return .max }
            if id.hasSuffix("-base") { return .base }
            return nil
        }

        let family = baseManifest.family ?? inferFamily(from: id) ?? {
            switch engine.known {
            case .kandinskyImageSR: return .kandinskyImageSR
            case .flux1: return .flux1
            case .flux2Klein: return .klein
            case .mingDesignLayer: return .mingDesignLayer
            case .nemotronImage: return .nemotronImage
            case .miniMaxH3Image: return .h3Image
            case .flux3: return .flux3
            case .cosmos3Super: return .cosmos
            case .zimageTurbo: return .zimage
            case .hidreamO1: return .hidream
            case .senseNovaU15: return .senseNova
            case .krea2: return .krea
            case .qwenImageEdit, .qwenImage21: return .qwen
            case .ideogram4: return .ideogram
            case .gemma4: return .gemma
            case .lfm2, .lfm3: return .liquid
            case .nemoChonk: return .nemoChonk
            case .flint: return .flint
            case .laguna: return .laguna
            case .qwen35HybridMoE: return .qwen
            case .samSegmentation: return .sam
            case .falconPerception: return .falcon
            case .terramindFlood, .terramindFire: return .terramind
            case .tessera: return .tessera
            case .olmoEarth: return .olmoEarth
            case .insightFace: return .face
            case .moge2, .depthAnything3: return .geometry
            case .videoDepthAnything: return .depth
            case .marigoldV2: return .depth
            case .tripoSR, .instantMesh, .trellis2, .flito: return .threeD
            case .qwen3TTS, .breezeTTS, .drama3TTS, .phononTTS: return .tts
            case .qwen3ASR, .parakeetASR, .whistleASR, .nemotronTranscribeASR, .sovTranscribeASR, .cohereTranscribeASR: return .asr
            case .sortformer: return .asr
            case .qwen3Embedding, .embeddingGemma2, .embeddingGemma2CoreML, .pplxEmbedV2: return .embed
            case .laya: return .laya
            case .d1: return .d1
            case .nemotronDecision: return .nemotronDecision
            case .clef: return .clef
            case .clairic: return .clairic
            case .gliner25Decide: return .gliner
            case .openAIPrivacyFilter: return .privacy
            case .qwen3Coder, .northMiniCode: return .code
            case .lightOnOCR, .unlimitedOCR: return .ocr
            case .unlimitedSVG: return .vectorization
            case .aceStep, .miniMaxMusic3, .yue2, .magentaRT2, .magentaRT3, .muScriptor, .sheetSage2, .roFormer, .deformer: return .music
            case .apBWE, .univerSR, .auk, .haru, .fishRealtimeATD, .fishRealtimeThinker, .dialogDCNCoreML: return .audio
            case .woosh, .mmaudio: return .sfx
            case .ltxVideo, .wanVideo, .miniMaxH3, .cosmos3Edge: return .video
            case .psiChat: return .psi
            case .deepseekV4Flash: return .deepseek
            case .inkling2, .inkling: return .inkling
            case .museGlimmer: return .muse
            case .nemotronH, .nemotronOmni: return .nemotron
            }
        }()

        let tier = baseManifest.tier ?? inferTier(from: id)

        let variant = baseManifest.variant ?? {
            if family == .sam || family == .falcon || family == .geometry || family == .depth || family == .threeD {
                return .standard
            }
            if tier == .base { return .base }
            return .distilled
        }()

        let precision: MereRunModelManifest.Precision = {
            switch bits {
            case 1: return .int1
            case 2: return .int2
            case 4: return .int4
            case 6: return .int6
            case 8: return .int8
            default: return .unknown
            }
        }()

        let supports: [MereRunModelManifest.Capability] = {
            let baseline: [MereRunModelManifest.Capability] = baseManifest.supports ?? {
                switch engine.known {
                case .flux1:
                    return [.txt2img, .loraInference]
                case .flux2Klein:
                    return [.txt2img, .referenceEdit, .loraInference]
                case .zimageTurbo:
                    return [.txt2img, .img2img, .loraInference]
                case .hidreamO1:
                    return [.txt2img, .referenceEdit, .subjectPersonalization]
                case .senseNovaU15:
                    return [.txt2img, .img2img, .referenceEdit, .subjectPersonalization]
                case .krea2, .cosmos3Super:
                    return [.txt2img]
                case .mingDesignLayer: return [.layerDecomposition]
                case .nemotronImage: return [.txt2img]
                case .qwenImage21:
                    return [.txt2img, .referenceEdit]
                case .miniMaxH3Image, .flux3:
                    return [.txt2img, .referenceEdit]
                case .qwenImageEdit:
                    return [.referenceEdit]
                case .ideogram4:
                    return [.txt2img]
                case .flint:
                    return [.chat, .codeGeneration]
                case .gemma4:
                    return [.chat]
                case .nemoChonk, .museGlimmer:
                    return [.chat, .codeGeneration, .visionChat]
                case .nemotronH:
                    return [.chat, .codeGeneration]
                case .nemotronOmni:
                    return [
                        .chat,
                        .codeGeneration,
                        .visionChat,
                        .visionOCR,
                        .audioUnderstanding,
                        .videoUnderstanding,
                        .documentUnderstanding,
                    ]
                case .lfm2, .lfm3:
                    return [.chat]
                case .laguna:
                    return [.chat, .codeGeneration]
                case .qwen35HybridMoE:
                    return [.chat]
                case .samSegmentation:
                    return [.visionSegmentation, .visionTracking]
                case .falconPerception:
                    return [.visionGrounding, .visionDetection, .visionSegmentation]
                case .terramindFlood:
                    return [.floodSegmentation]
                case .terramindFire:
                    return [.fireSegmentation]
                case .tessera, .olmoEarth:
                    return [.earthObservationEmbedding]
                case .insightFace:
                    return [.faceDetection, .faceLandmarks, .faceEmbedding, .faceVerification]
                case .moge2:
                    return [.metricDepth, .surfaceNormals, .pointMap, .cameraIntrinsics, .pointCloud]
                case .videoDepthAnything:
                    return [.temporalDepth]
                case .depthAnything3:
                    return [.relativeDepth, .cameraIntrinsics, .cameraExtrinsics, .pointCloud]
                case .marigoldV2:
                    return [.relativeDepth]
                case .tripoSR, .trellis2:
                    return [.imageTo3D, .meshGeneration]
                case .flito:
                    return [.imageTo3D, .gaussianSplatting, .meshGeneration]
                case .instantMesh:
                    return [.multiViewReconstruction, .meshGeneration]
                case .fishRealtimeATD:
                    return [.turnDetection]
                case .fishRealtimeThinker:
                    return [.audioUnderstanding]
                case .dialogDCNCoreML:
                    return [.turnDetection, .audioUnderstanding]
                case .haru:
                    return [.speechConversation]
                case .qwen3TTS, .breezeTTS, .drama3TTS, .phononTTS:
                    return [.speechSynthesis]
                case .qwen3ASR, .parakeetASR, .whistleASR, .nemotronTranscribeASR, .sovTranscribeASR, .cohereTranscribeASR:
                    return [.speechRecognition]
                case .sortformer:
                    return [.speakerDiarization]
                case .qwen3Embedding, .embeddingGemma2, .embeddingGemma2CoreML, .pplxEmbedV2:
                    return [.textEmbedding]
                case .openAIPrivacyFilter:
                    return [.textAnonymization]
                case .laya, .clef, .d1, .nemotronDecision:
                    return [.textDecision]
                case .clairic:
                    return [.textExtraction]
                case .gliner25Decide:
                    return [.textClassification, .textExtraction]
                case .qwen3Coder, .northMiniCode:
                    return [.chat, .codeGeneration]
                case .unlimitedSVG:
                    return [.visionVectorization]
                case .lightOnOCR, .unlimitedOCR:
                    return [.visionOCR]
                case .aceStep, .miniMaxMusic3, .yue2, .magentaRT2:
                    return [.musicGeneration]
                case .magentaRT3:
                    return [.musicAccompaniment]
                case .muScriptor, .sheetSage2:
                    return [.musicTranscription]
                case .roFormer, .deformer:
                    return [.musicSeparation]
                case .auk:
                    return []
                case .kandinskyImageSR:
                    return [.imageSuperResolution]
                case .apBWE, .univerSR:
                    return [.audioEnhancement]
                case .woosh:
                    return [.soundEffectGeneration]
                case .mmaudio:
                    return [.soundEffectGeneration, .videoToAudioGeneration]
                case .ltxVideo, .wanVideo, .miniMaxH3:
                    return [.videoGeneration]
                case .cosmos3Edge:
                    return [.videoGeneration, .actionGeneration, .worldSimulation, .visionReasoning]
                case .psiChat:
                    return [.chat]
                case .deepseekV4Flash:
                    return [.chat]
                case .inkling2:
                    return [.chat, .codeGeneration, .visionChat]
                case .inkling:
                    return [.chat, .codeGeneration]
                }
            }()
            return baseline.filter { $0 != .loraTraining }
        }()

        let components = baseManifest.components ?? MereRunModelManifest.Components(
            tokenizer: .local(path: "tokenizer"),
            textEncoder: .local(path: "text_encoder"),
            transformer: .local(path: "transformer"),
            vae: .local(path: "vae"),
            scheduler: .local(path: "scheduler")
        )

        let residualRank: Int? = {
            guard let svdResidualRank, svdResidualRank > 0 else { return nil }
            return svdResidualRank
        }()

        let quantization = MereRunModelManifest.Quantization(
            bits: bits,
            groupSize: groupSize,
            scheme: scheme,
            svdResidualRank: residualRank,
            svdTargets: residualRank == nil ? nil : svdTargets,
            svdMaxLayers: residualRank == nil ? nil : svdMaxLayers
        )

        var manifest = MereRunModelManifest(
            schemaVersion: MereRunModelManifest.currentSchemaVersion,
            id: id,
            engine: baseManifest.engine ?? engine,
            family: family,
            tier: tier,
            variant: variant,
            precision: precision,
            quantization: quantization,
            defaults: baseManifest.defaults,
            supports: supports,
            components: components,
            upstreamRepoId: baseManifest.upstreamRepoId,
            createdAt: createdAt
        )

        // If we couldn't infer defaults from the base manifest, set reasonable engine defaults.
        if manifest.defaults == nil {
            switch engine.known {
            case .flux1:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 28, cfg: 3.5)
            case .flux2Klein:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 4, cfg: 1.0)
            case .cosmos3Super:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 4, cfg: 1.0)
            case .zimageTurbo:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 4, cfg: 1.0)
            case .hidreamO1:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 28, cfg: 0.0)
            case .senseNovaU15:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 50, cfg: 4.0, sigmaShift: 3.0)
            case .krea2:
                manifest.defaults = MereRunModelManifest.Defaults(
                    steps: 8,
                    cfg: 0.0,
                    sigmaShift: Double(Krea2SampleBuilder.defaultMu)
                )
            case .qwenImage21:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 40, cfg: 1.0)
            case .mingDesignLayer:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 12, cfg: 2)
            case .nemotronImage, .kandinskyImageSR:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 1, cfg: 1)
            case .miniMaxH3Image:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 6, cfg: 1)
            case .flux3:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 16, cfg: 1.0)
            case .qwenImageEdit:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 40, cfg: 4.0)
            case .ideogram4:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 20, cfg: 7.0)
            case .nemoChonk, .flint, .gemma4:
                break
            case .museGlimmer, .nemotronH, .nemotronOmni:
                break
            case .lfm2, .lfm3:
                break
            case .laguna:
                break
            case .qwen35HybridMoE:
                break
            case .samSegmentation, .falconPerception, .terramindFlood, .terramindFire, .tessera,
                 .olmoEarth, .insightFace, .moge2,
                 .videoDepthAnything, .depthAnything3, .marigoldV2,
                 .tripoSR, .instantMesh, .trellis2, .flito:
                break
            case .laya, .clef, .clairic, .d1, .nemotronDecision, .gliner25Decide, .qwen3TTS, .breezeTTS, .drama3TTS, .phononTTS, .qwen3ASR, .parakeetASR, .whistleASR, .nemotronTranscribeASR, .sovTranscribeASR, .cohereTranscribeASR, .sortformer, .qwen3Embedding, .embeddingGemma2, .embeddingGemma2CoreML, .pplxEmbedV2, .openAIPrivacyFilter,
                 .qwen3Coder, .northMiniCode, .lightOnOCR, .unlimitedOCR, .unlimitedSVG, .woosh, .mmaudio, .psiChat, .deepseekV4Flash,
                 .magentaRT3, .muScriptor, .sheetSage2, .roFormer, .deformer, .apBWE, .univerSR, .auk, .inkling2, .inkling, .haru, .fishRealtimeATD, .fishRealtimeThinker, .dialogDCNCoreML:
                break
            case .aceStep, .magentaRT2, .ltxVideo:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 8, cfg: 1.0)
            case .miniMaxMusic3:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 30, cfg: 1.7)
            case .yue2:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 32, cfg: 1)
            case .wanVideo:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 40, cfg: 5.0, sigmaShift: 5.0)
            case .miniMaxH3:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 31, cfg: 1.0, sigmaShift: 12.0)
            case .cosmos3Edge:
                manifest.defaults = MereRunModelManifest.Defaults(steps: 35, cfg: 6.0, sigmaShift: 10.0)
            }
        }

        try manifest.write(to: outputModelRoot)
        return manifest
    }
}
