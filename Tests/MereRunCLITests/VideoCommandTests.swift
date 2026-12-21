import Foundation
@testable import MereRunVideo
import XCTest
@testable import MereRunCLI
@testable import MereRunCore

final class VideoCommandTests: XCTestCase {
    func testVideoGenerateParsesFullLTX25SamplerAndGuidanceSurface() throws {
        let command = try VideoGenerate.parse([
            "cinematic ocean storm",
            "--ltx-preset", "hq",
            "--ltx-sampler", "res2s",
            "--ltx-sigmas", "1", "0.5", "0",
            "--ltx-stage-2-sigmas", "0.9", "0.3", "0",
            "--distilled-lora-strength-stage-1", "0.2",
            "--distilled-lora-strength-stage-2", "0.45",
            "--ltx-sampler-eta", "0.4",
            "--video-stg-scale", "0.8",
            "--video-guidance-rescale", "0.45",
            "--video-stg-block", "27",
            "--video-stg-block", "28",
            "--video-guidance-skip-step", "1",
            "--audio-stg-scale", "0.6",
            "--audio-guidance-rescale", "1",
            "--audio-stg-block", "28",
            "--audio-guidance-skip-step", "2",
            "--no-res2s-bong-math",
            "--res2s-bong-max-iterations", "12",
            "--gradient-estimation-gamma", "1.5",
            "--video-decoder", "convolutional",
            "--ltx-transformer-execution", "compiled",
            "--ltx-guidance-projection-cache", "enabled",
            "--ltx-teacache",
            "--ltx-teacache-threshold", "0.75",
            "--ltx-teacache-calibration-output", "/tmp/ltx25-teacache.json",
        ])

        XCTAssertEqual(command.ltxPreset, .hq)
        XCTAssertEqual(command.ltxSampler, .res2s)
        XCTAssertEqual(command.ltxSigmas, [1, 0.5, 0])
        XCTAssertEqual(command.ltxStage2Sigmas, [0.9, 0.3, 0])
        XCTAssertEqual(command.distilledLoRAStrengthStage1, 0.2)
        XCTAssertEqual(command.distilledLoRAStrengthStage2, 0.45)
        XCTAssertEqual(command.ltxSamplerEta, 0.4)
        XCTAssertEqual(command.videoSTGScale, 0.8)
        XCTAssertEqual(command.videoGuidanceRescale, 0.45)
        XCTAssertEqual(command.videoSTGBlocks, [27, 28])
        XCTAssertEqual(command.videoGuidanceSkipStep, 1)
        XCTAssertEqual(command.audioSTGScale, 0.6)
        XCTAssertEqual(command.audioGuidanceRescale, 1)
        XCTAssertEqual(command.audioSTGBlocks, [28])
        XCTAssertEqual(command.audioGuidanceSkipStep, 2)
        XCTAssertTrue(command.noRes2sBongMath)
        XCTAssertEqual(command.res2sBongMaxIterations, 12)
        XCTAssertEqual(command.gradientEstimationGamma, 1.5)
        XCTAssertEqual(command.videoDecoder, .convolutional)
        XCTAssertEqual(command.ltxTransformerExecution, .compiled)
        XCTAssertEqual(command.ltxGuidanceProjectionCache, .enabled)
        XCTAssertTrue(command.ltxTeaCache)
        XCTAssertEqual(command.ltxTeaCacheThreshold, 0.75)
        XCTAssertEqual(command.ltxTeaCacheCalibrationOutput, "/tmp/ltx25-teacache.json")
        let settings = command.makeGenerationOptions(outputURL: makeTempOutput(name: "full-recipe.mp4"))
        let plan = try VideoGenerationPlan(options: settings, profile: .ltx25Full)
        let preparation = try VideoGenerationLTXPreparation(options: settings, profile: .ltx25Full, loras: [])
        let native = VideoGenerationLTXRequest(plan: plan, preparation: preparation, prompt: settings.prompt).unifiedOptions()
        XCTAssertEqual(native.sigmas, [1, 0.5, 0])
        XCTAssertEqual(native.stage2Sigmas, [0.9, 0.3, 0])
        XCTAssertEqual(native.distilledLoRAStrengthStage1, 0.2)
        XCTAssertEqual(native.distilledLoRAStrengthStage2, 0.45)
        XCTAssertEqual(native.sampler.eta, 0.4)
        XCTAssertFalse(native.sampler.res2sBongMath)
        XCTAssertEqual(native.sampler.res2sBongMathMaxIterations, 12)
        XCTAssertEqual(native.sampler.gradientEstimationGamma, 1.5)
        XCTAssertEqual(native.videoGuidance.spatioTemporalScale, 0)
        XCTAssertEqual(native.videoGuidance.skipStep, 1)
        XCTAssertEqual(native.audioGuidance.skipStep, 2)
        XCTAssertEqual(native.transformerExecution, .compiled)
        XCTAssertEqual(native.guidanceProjectionCache, .enabled)
        XCTAssertEqual(native.teaCache?.threshold, 0.75)
        XCTAssertEqual(native.teaCache?.calibrationOutputURL?.path, "/tmp/ltx25-teacache.json")
    }

    func testVideoGenerateParsesICLoRASpatialMaskAndStageOnePreview() throws {
        let command = try VideoGenerate.parse([
            "restyle only the masked performer",
            "--video-conditioning", "/tmp/reference.mp4=0.8",
            "--conditioning-attention-mask", "/tmp/mask.mp4",
            "--conditioning-attention-strength", "0.6",
            "--skip-stage-2",
        ])

        XCTAssertEqual(command.videoConditioningArguments, ["/tmp/reference.mp4=0.8"])
        XCTAssertEqual(command.conditioningAttentionMask, "/tmp/mask.mp4")
        XCTAssertEqual(command.conditioningAttentionStrength, 0.6)
        XCTAssertTrue(command.skipStage2)
    }

    func testVideoGenerateParsesHDRICLoRAPrecomputedEmbeddings() throws {
        let command = try VideoGenerate.parse([
            "unused when precomputed context is supplied",
            "--hdr", "srgb-linear",
            "--hdr-transfer", "logc3",
            "--high-quality-hdr",
            "--text-embeddings", "/tmp/contexts.safetensors",
            "--spatial-tile", "768",
            "--spatial-overlap", "128",
            "--skip-mp4",
        ])

        XCTAssertEqual(command.hdrColorSpace, .srgbLinear)
        XCTAssertEqual(command.hdrTransfer, .logC3)
        XCTAssertTrue(command.highQualityHDR)
        XCTAssertEqual(command.textEmbeddings, "/tmp/contexts.safetensors")
        XCTAssertEqual(command.vaeSpatialTileSize, 768)
        XCTAssertEqual(command.vaeSpatialTileOverlap, 128)
        XCTAssertTrue(command.skipHDRMP4)
    }

    func testVideoGenerateParsesDevOneStagePipeline() throws {
        let command = try VideoGenerate.parse([
            "a still lake under moonlight",
            "--ltx-pipeline", "dev-one-stage",
            "--distilled-lora-strength-stage-1", "0",
            "--distilled-lora-strength-stage-2", "0",
        ])

        XCTAssertEqual(command.ltxPipeline, .devOneStage)
        XCTAssertEqual(command.distilledLoRAStrengthStage1, 0)
        XCTAssertEqual(command.distilledLoRAStrengthStage2, 0)
    }

    func testVideoGenerateParsesKeyframeInterpolationPipeline() throws {
        let command = try VideoGenerate.parse([
            "move smoothly between the supplied moments",
            "--ltx-pipeline", "keyframe-interpolation",
            "--image-conditioning", "0:/tmp/opening.png:1",
            "--image-conditioning", "120:/tmp/ending.png:1",
        ])

        XCTAssertEqual(command.ltxPipeline, .keyframeInterpolation)
        XCTAssertEqual(command.imageConditioningArguments.count, 2)
        XCTAssertEqual(command.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)
        XCTAssertEqual(command.resolvedOutputWidth, 1_536)
        XCTAssertEqual(command.resolvedOutputHeight, 1_024)
    }

    func testVideoGenerateUsesOfficialLTX25RecipeGeometryWhenOmitted() throws {
        let standard = try VideoGenerate.parse([
            "a wide cinematic landscape",
            "--model", ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue,
        ])
        XCTAssertNil(standard.width)
        XCTAssertNil(standard.height)
        XCTAssertEqual(standard.resolvedOutputWidth, 1_536)
        XCTAssertEqual(standard.resolvedOutputHeight, 1_024)

        let hq = try VideoGenerate.parse([
            "a wide cinematic landscape",
            "--ltx-preset", "hq",
        ])
        XCTAssertEqual(hq.resolvedOutputWidth, 1_920)
        XCTAssertEqual(hq.resolvedOutputHeight, 1_088)

        let dev = try VideoGenerate.parse([
            "a wide cinematic landscape",
            "--ltx-pipeline", "dev-one-stage",
        ])
        XCTAssertEqual(dev.resolvedOutputWidth, 768)
        XCTAssertEqual(dev.resolvedOutputHeight, 512)

        let explicit = try VideoGenerate.parse([
            "a compact test",
            "--model", ModelResolver.ModelID.ltxVideo25FullBF16.rawValue,
            "--width", "320",
            "--height", "192",
        ])
        XCTAssertEqual(explicit.resolvedOutputWidth, 320)
        XCTAssertEqual(explicit.resolvedOutputHeight, 192)
    }

    func testVideoCommandExposesCosmos3NativeSurface() {
        XCTAssertTrue(
            Video.configuration.subcommands.contains {
                $0.configuration.commandName == "cosmos3"
            }
        )
    }

    func testCosmos3CommandParsesActionParityOptions() throws {
        let command = try VideoCosmos3.parse([
            "move through the existing scene",
            "--mode", "forward-dynamics",
            "--image", "/tmp/source.png",
            "--action-file", "/tmp/actions.json",
            "--action-domain", "camera_pose",
            "--action-chunk-size", "16",
            "--action-resolution", "256",
            "--action-viewpoint", "ego_view",
            "--steps", "30",
            "--guidance-scale", "1",
            "--shift", "5",
        ])
        XCTAssertEqual(command.mode, .forwardDynamics)
        XCTAssertEqual(command.actionDomain, "camera_pose")
        XCTAssertEqual(command.actionChunkSize, 16)
        XCTAssertEqual(command.actionResolution, 256)
        XCTAssertEqual(command.steps, 30)
        XCTAssertEqual(command.guidanceScale, 1)
        XCTAssertEqual(command.shift, 5)
    }

    func testCosmos3CommandParsesImageEditAndReasonerParityModes() throws {
        let edit = try VideoCosmos3.parse([
            "replace the sky",
            "--mode", "image-to-image",
            "--image", "/tmp/source.png",
        ])
        XCTAssertEqual(edit.mode, .imageToImage)

        let reasoner = try VideoCosmos3.parse([
            "What changes across the clip?",
            "--mode", "reasoner",
            "--video", "/tmp/source.mp4",
            "--max-new-tokens", "96",
            "--temperature", "0",
            "--top-p", "0.95",
            "--max-video-frames", "12",
        ])
        XCTAssertEqual(reasoner.mode, .reasoner)
        XCTAssertEqual(reasoner.maxNewTokens, 96)
        XCTAssertEqual(reasoner.temperature, 0)
        XCTAssertEqual(reasoner.topP, 0.95)
        XCTAssertEqual(reasoner.maxVideoFrames, 12)
    }

    private var temporaryDirectories: [URL] = []

    override func tearDown() {
        for directory in temporaryDirectories {
            try? FileManager.default.removeItem(at: directory)
        }
        temporaryDirectories.removeAll()
        super.tearDown()
    }

    func testVideoCommandExposesGenerateMaskPreparationExportLatentsAndSession() {
        let commandNames = Set(Video.configuration.subcommands.map { $0.configuration.commandName })
        XCTAssertEqual(
            commandNames,
            Set([
                "animate", "cosmos3", "dub-it", "generate", "prepare-masks",
                "export-latents", "retake", "session",
            ])
        )
    }

    func testVideoRetakeParsesNativeLTX25EditingSurface() throws {
        let command = try VideoRetake.parse([
            "replace the middle performance",
            "--source", "/tmp/source.mp4",
            "--start-time", "1.25",
            "--end-time", "3.5",
            "--preserve-audio",
            "--video-decoder", "convolutional",
            "--steps", "24",
            "--sigmas", "1", "0.5", "0",
            "--lora", "/tmp/style.safetensors=0.7",
            "--enhance-prompt",
            "--video-cfg-guidance-scale", "3.5",
            "--video-stg-block", "28",
            "--audio-guidance-skip-step", "2",
        ])
        XCTAssertEqual(command.source, "/tmp/source.mp4")
        XCTAssertEqual(command.startTime, 1.25)
        XCTAssertEqual(command.endTime, 3.5)
        XCTAssertTrue(command.preserveAudio)
        XCTAssertFalse(command.preserveVideo)
        XCTAssertTrue(command.retakeOptions.regenerateVideo)
        XCTAssertFalse(command.retakeOptions.regenerateAudio)
        XCTAssertEqual(command.retakeOptions.sourceVideoURL, URL(fileURLWithPath: "/tmp/source.mp4"))
        XCTAssertEqual(command.videoDecoder, .convolutional)
        XCTAssertEqual(command.steps, 24)
        XCTAssertEqual(command.sigmas, [1, 0.5, 0])
        XCTAssertEqual(command.loraArguments, ["/tmp/style.safetensors=0.7"])
        XCTAssertTrue(command.enhancePrompt)
        XCTAssertEqual(command.videoCFGScale, 3.5)
        XCTAssertEqual(command.videoSTGBlocks, [28])
        XCTAssertEqual(command.audioSkipStep, 2)
        XCTAssertEqual(command.model, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)
    }

    func testVideoRetakeUsesOfficialLTX25Defaults() throws {
        let command = try VideoRetake.parse([
            "replace the middle performance",
            "--source", "/tmp/source.mp4",
            "--start-time", "1",
            "--end-time", "2",
        ])

        XCTAssertEqual(command.seed, 10)
        XCTAssertTrue(command.retakeOptions.regenerateVideo)
        XCTAssertTrue(command.retakeOptions.regenerateAudio)
        XCTAssertEqual(command.videoSTGBlocks, [28])
        XCTAssertEqual(command.audioSTGBlocks, [28])
    }

    func testVideoRetakePreserveVideoStillGeneratesAudio() throws {
        let arguments = ["edit", "--source", "clip.mp4", "--start-time", "0", "--end-time", "1", "--preserve-video"]
        let command = try VideoRetake.parse(arguments)
        XCTAssertFalse(command.retakeOptions.regenerateVideo)
        XCTAssertTrue(command.retakeOptions.regenerateAudio)
        XCTAssertThrowsError(try VideoRetake.parse(arguments + ["--preserve-audio"]))
    }

    func testVideoDubItParsesNativeLTX25ReferenceSurface() throws {
        let command = try VideoDubIt.parse([
            "restage the performance in a snowy mountain village",
            "--reference-video", "/tmp/performer.mp4",
            "--ic-lora", "/tmp/dub-it.safetensors",
            "--ic-lora-strength", "0.8",
            "--reference-strength", "0.7",
            "--width", "1024",
            "--height", "768",
            "--stage-1-sigmas", "1", "0.5", "0",
            "--stage-2-sigmas", "0.9", "0.4", "0",
            "--enhance-prompt",
            "--video-decoder", "convolutional",
        ])

        XCTAssertEqual(command.referenceVideo, "/tmp/performer.mp4")
        XCTAssertEqual(command.icLoRA, "/tmp/dub-it.safetensors")
        XCTAssertEqual(command.icLoRAStrength, 0.8)
        XCTAssertEqual(command.referenceStrength, 0.7)
        XCTAssertEqual(command.width, 1024)
        XCTAssertEqual(command.height, 768)
        XCTAssertEqual(command.stage1Sigmas, [1, 0.5, 0])
        XCTAssertEqual(command.stage2Sigmas, [0.9, 0.4, 0])
        XCTAssertTrue(command.enhancePrompt)
        XCTAssertEqual(command.videoDecoder, .convolutional)
        XCTAssertEqual(command.model, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)
    }

    func testVideoAnimateParsesNativeSCAIL2DefaultsAndReferences() throws {
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", "/tmp/ref.png",
            "--reference-mask", "/tmp/ref-mask.png",
            "--driving-video", "/tmp/pose.mp4",
            "--driving-mask", "/tmp/pose-mask.mp4",
            "--additional-reference", "/tmp/ref-2.png",
            "--additional-reference-mask", "/tmp/ref-mask-2.png",
        ])

        XCTAssertEqual(command.model, SCAIL2Resources.modelID)
        XCTAssertEqual(command.mode, .animation)
        XCTAssertEqual(command.profile, .fast)
        XCTAssertEqual(command.width, 832)
        XCTAssertEqual(command.height, 480)
        XCTAssertNil(command.steps)
        XCTAssertNil(command.guidanceScale)
        XCTAssertNil(command.shift)
        XCTAssertNil(command.sampler)
        XCTAssertNil(command.distilledAdapter)
        XCTAssertEqual(command.distilledAdapterStrength, 1)
        XCTAssertEqual(command.fps, 16)
        XCTAssertEqual(command.segmentLength, 81)
        XCTAssertEqual(command.segmentOverlap, 5)
        XCTAssertEqual(command.tailPolicy, .drop)
        XCTAssertEqual(command.audioSource, .none)
        XCTAssertEqual(command.additionalReferences, ["/tmp/ref-2.png"])
        XCTAssertEqual(command.additionalReferenceMasks, ["/tmp/ref-mask-2.png"])

        var effectiveCommand = command
        effectiveCommand.distilledAdapter = "/tmp/lightx2v.safetensors"
        let options = try effectiveCommand.makeOptions(
            prompt: effectiveCommand.prompt,
            outputURL: URL(fileURLWithPath: "/tmp/result.mp4")
        )
        XCTAssertEqual(options.steps, 4)
        XCTAssertEqual(options.guidanceScale, 1)
        XCTAssertEqual(options.shift, 5)
        XCTAssertEqual(options.sampler, .euler)
        XCTAssertEqual(options.denoisingSchedule, .lightX2VFourStep)
        XCTAssertEqual(options.distilledAdapterURL?.path, "/tmp/lightx2v.safetensors")
    }

    func testVideoAnimateQualityProfileRemainsExplicitlyAvailable() throws {
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", "/tmp/ref.png",
            "--reference-mask", "/tmp/ref-mask.png",
            "--driving-video", "/tmp/pose.mp4",
            "--driving-mask", "/tmp/pose-mask.mov",
            "--profile", "quality",
        ])

        let options = try command.makeOptions(
            prompt: command.prompt,
            outputURL: URL(fileURLWithPath: "/tmp/result.mp4")
        )
        XCTAssertEqual(command.profile, .quality)
        XCTAssertEqual(options.steps, 40)
        XCTAssertEqual(options.guidanceScale, 5)
        XCTAssertEqual(options.shift, 3)
        XCTAssertEqual(options.sampler, .unipc)
        XCTAssertEqual(options.denoisingSchedule, .standard)
        XCTAssertNil(options.distilledAdapterURL)
    }

    func testVideoAnimateParsesPadTrimAndDrivingAudio() throws {
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", "/tmp/ref.png",
            "--reference-mask", "/tmp/ref-mask.png",
            "--driving-video", "/tmp/pose.mp4",
            "--driving-mask", "/tmp/pose-mask.mov",
            "--tail-policy", "pad-trim",
            "--audio-source", "driving",
        ])

        XCTAssertEqual(command.tailPolicy, .padTrim)
        XCTAssertEqual(command.audioSource, .driving)
    }

    func testVideoAnimateParsesDistilledFastRecipe() throws {
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", "/tmp/ref.png",
            "--reference-mask", "/tmp/ref-mask.png",
            "--driving-video", "/tmp/pose.mp4",
            "--driving-mask", "/tmp/pose-mask.mov",
            "--steps", "6",
            "--guidance-scale", "1",
            "--shift", "5",
            "--sampler", "euler",
            "--distilled-adapter", "/tmp/lightx2v.safetensors",
            "--distilled-adapter-strength", "0.8",
        ])

        XCTAssertEqual(command.steps, 6)
        XCTAssertEqual(command.guidanceScale, 1)
        XCTAssertEqual(command.shift, 5)
        XCTAssertEqual(command.sampler, .euler)
        XCTAssertEqual(command.distilledAdapter, "/tmp/lightx2v.safetensors")
        XCTAssertEqual(command.distilledAdapterStrength, 0.8)
    }

    func testVideoAnimateFastProfileUsesPinnedManagedRecipe() throws {
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", "/tmp/ref.png",
            "--reference-mask", "/tmp/ref-mask.png",
            "--driving-video", "/tmp/pose.mp4",
            "--driving-mask", "/tmp/pose-mask.mov",
            "--profile", "fast",
            "--distilled-adapter", "/tmp/lightx2v.safetensors",
        ])

        XCTAssertEqual(command.profile, .fast)
        let options = try command.makeOptions(
            prompt: command.prompt,
            outputURL: URL(fileURLWithPath: "/tmp/result.mp4")
        )
        XCTAssertEqual(options.steps, 4)
        XCTAssertEqual(options.guidanceScale, 1)
        XCTAssertEqual(options.shift, 5)
        XCTAssertEqual(options.sampler, .euler)
        XCTAssertEqual(options.denoisingSchedule, .lightX2VFourStep)
    }

    func testVideoPrepareMasksParsesPreviewAndJSON() throws {
        let command = try VideoPrepareMasks.parse([
            "--plan", "/tmp/request.json",
            "--output-dir", "/tmp/artifacts",
            "--preview-frame", "12",
            "--preflight",
            "--json",
        ])

        XCTAssertEqual(command.plan, "/tmp/request.json")
        XCTAssertEqual(command.outputDirectory, "/tmp/artifacts")
        XCTAssertEqual(command.previewFrame, 12)
        XCTAssertTrue(command.preflight)
        XCTAssertTrue(command.json)
    }

    func testVideoPrepareMasksRecordsTheManagedSAMRevision() throws {
        let modelID = ModelResolver.ModelID.visionSegmentSAM31.rawValue
        let resolved = VisionSegment.ResolvedModel(
            modelID: modelID,
            rootURL: URL(fileURLWithPath: "/tmp/sam31"),
            isManaged: true
        )

        XCTAssertEqual(
            VideoPrepareMasks.modelRevision(for: resolved),
            try XCTUnwrap(ManagedModelCatalog.spec(for: modelID)?.upstreamRevision)
        )
    }

    func testVideoAnimatePreflightReportsMissingInputsWithoutLoading() throws {
        let adaptersRoot = try makeTempDirectory()
        let adapterSpec = try XCTUnwrap(
            ManagedAdapterCatalog.spec(for: ManagedAdapterCatalog.scail2LightX2VFourStepID)
        )
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", "/tmp/missing-ref.png",
            "--reference-mask", "/tmp/missing-ref-mask.png",
            "--driving-video", "/tmp/missing-pose.mp4",
            "--driving-mask", "/tmp/missing-pose-mask.mp4",
            "--preflight",
            "--json",
        ])
        let options = try command.makeOptions(
            prompt: command.prompt,
            outputURL: URL(fileURLWithPath: "/tmp/result.mp4"),
            requireInstalledAdapter: false,
            adaptersRoot: adaptersRoot
        )
        let report = command.makePreflightReport(
            options: options,
            modelRootURL: nil,
            adaptersRoot: adaptersRoot
        )

        XCTAssertEqual(report.status, "blocked")
        XCTAssertFalse(report.modelInstalled)
        XCTAssertEqual(report.missingInputFiles.count, 5)
        XCTAssertTrue(
            report.missingInputFiles.contains(
                adapterSpec.installedFileURL(adaptersRoot: adaptersRoot).path
            )
        )
        XCTAssertEqual(report.mode, "animation")
    }

    func testVideoAnimatePreflightRejectsUnverifiedManagedAdapter() throws {
        let adaptersRoot = try makeTempDirectory()
        let adapterSpec = try XCTUnwrap(
            ManagedAdapterCatalog.spec(for: ManagedAdapterCatalog.scail2LightX2VFourStepID)
        )
        let adapterURL = adapterSpec.installedFileURL(adaptersRoot: adaptersRoot)
        try createFile(adapterURL)
        let reference = try makeTempFile(name: "ref.png")
        let referenceMask = try makeTempFile(name: "ref-mask.png")
        let drivingVideo = try makeTempFile(name: "driving.mp4")
        let drivingMask = try makeTempFile(name: "driving-mask.mov")
        let command = try VideoAnimate.parse([
            "a dancer turns",
            "--reference", reference.path,
            "--reference-mask", referenceMask.path,
            "--driving-video", drivingVideo.path,
            "--driving-mask", drivingMask.path,
            "--preflight",
            "--json",
        ])
        let options = try command.makeOptions(
            prompt: command.prompt,
            outputURL: URL(fileURLWithPath: "/tmp/result.mp4"),
            requireInstalledAdapter: false,
            adaptersRoot: adaptersRoot
        )
        let report = command.makePreflightReport(
            options: options,
            modelRootURL: nil,
            adaptersRoot: adaptersRoot
        )

        XCTAssertEqual(report.status, "blocked")
        XCTAssertEqual(report.missingInputFiles, [adapterURL.path])
    }

    func testVideoGenerateParsesDefaults() throws {
        let cmd = try VideoGenerate.parse([
            "a cinematic drone flythrough"
        ])

        XCTAssertEqual(cmd.prompt, "a cinematic drone flythrough")
        XCTAssertEqual(cmd.variant, .distilled)
        XCTAssertNil(cmd.quality)
        XCTAssertNil(cmd.outputMode)
        XCTAssertNil(cmd.legacyVariant)
        XCTAssertEqual(cmd.requestedQuality, .draft)
        XCTAssertEqual(cmd.effectiveOutputMode, .videoOnly)
        XCTAssertEqual(cmd.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)
        XCTAssertNil(cmd.width)
        XCTAssertNil(cmd.height)
        XCTAssertEqual(cmd.resolvedOutputWidth, 1536)
        XCTAssertEqual(cmd.resolvedOutputHeight, 1024)
        XCTAssertNil(cmd.numFrames)
        XCTAssertNil(cmd.duration)
        XCTAssertTrue(cmd.autoDuration.isEmpty)
        XCTAssertEqual(cmd.fps, 24)
        XCTAssertNil(cmd.steps)
        XCTAssertEqual(cmd.h3WeightMode, .automatic)
        XCTAssertEqual(cmd.h3Acceleration, .quality)
        XCTAssertTrue(cmd.h3FrameArguments.isEmpty)
        XCTAssertNil(cmd.h3WindowFrames)
        XCTAssertEqual(cmd.h3WindowOverlap, 18)
        XCTAssertEqual(cmd.imageStrength, 1.0)
        XCTAssertNil(cmd.endImage)
        XCTAssertEqual(cmd.endImageStrength, 1.0)
        XCTAssertTrue(cmd.imageConditioningArguments.isEmpty)
        XCTAssertEqual(cmd.numGeneratedKeyframes, 0)
        XCTAssertTrue(cmd.generatedKeyframeIndices.isEmpty)
        XCTAssertNil(cmd.modelRoot)
        XCTAssertFalse(cmd.preflight)
        XCTAssertFalse(cmd.json)
        XCTAssertFalse(cmd.timings)
        XCTAssertNil(cmd.timingsOutput)
    }

    func testVideoGenerateParsesLTX25PromptEnhancementAndAutoDuration() throws {
        let cmd = try VideoGenerate.parse([
            "a fox crosses a creek",
            "--model", ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue,
            "--auto-duration", "2", "18",
            "--enhance-prompt",
            "--prompt-enhancer-model", "vision-chat-gemma4-12b",
            "--prompt-enhancer-model-root", "/tmp/gemma4",
        ])

        XCTAssertEqual(cmd.autoDuration, [2, 18])
        XCTAssertEqual(cmd.autoDurationRange, LTX25AutoDuration(minimumSeconds: 2, maximumSeconds: 18))
        XCTAssertTrue(cmd.enhancePrompt)
        XCTAssertEqual(cmd.promptEnhancerModel, "vision-chat-gemma4-12b")
        XCTAssertEqual(cmd.promptEnhancerModelRoot, "/tmp/gemma4")

        let envelope = cmd.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "ltx25-auto-duration.mp4")
        )
        XCTAssertEqual(envelope.request.autoDuration, [2, 18])
        XCTAssertEqual(envelope.request.enhancePrompt, true)
        XCTAssertEqual(envelope.request.promptEnhancerModel, "vision-chat-gemma4-12b")
        XCTAssertEqual(envelope.request.promptEnhancerModelRoot, "/tmp/gemma4")
    }

    func testVideoGenerateParsesA2VidAudioWindow() throws {
        let command = try VideoGenerate.parse([
            "animate the performance",
            "--audio", "/tmp/performance.wav",
            "--audio-start-time", "1.25",
            "--audio-max-duration", "6.5",
        ])

        XCTAssertEqual(command.audioStartTime, 1.25)
        XCTAssertEqual(command.audioMaxDuration, 6.5)
    }

    func testVideoGenerateAcceptsManagedLTX25ModelID() throws {
        let cmd = try VideoGenerate.parse([
            "a small robot walks across a wooden table",
            "--model", ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue,
            "--quality", "final",
            "--output-mode", "audio-video",
        ])

        XCTAssertEqual(cmd.resolvedRequestedModel, LTX25Resources.modelID)
        XCTAssertEqual(cmd.requestedQuality, .final)
        XCTAssertEqual(cmd.effectiveOutputMode, .audioVideo)
    }

    func testVideoGenerateParsesMiniMaxH3ReferencesAndStepsInOrder() throws {
        let cmd = try VideoGenerate.parse([
            "preserve the references",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            "--reference", "image:/tmp/subject.png",
            "--reference", "video:/tmp/motion.mp4",
            "--reference", "audio:/tmp/voice.wav",
            "--steps", "31",
            "--h3-weight-mode", "resident-bf16",
            "--h3-acceleration", "maximum",
        ])

        XCTAssertEqual(cmd.model, ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue)
        XCTAssertEqual(cmd.steps, 31)
        XCTAssertEqual(cmd.h3WeightMode, .residentBF16)
        XCTAssertEqual(cmd.h3WeightMode.generationMode, .residentBF16)
        XCTAssertEqual(cmd.h3Acceleration, .maximum)
        XCTAssertEqual(cmd.h3Acceleration.generationMode, .maximum)
        XCTAssertEqual(cmd.references, [
            "image:/tmp/subject.png",
            "video:/tmp/motion.mp4",
            "audio:/tmp/voice.wav",
        ])
    }

    func testVideoGenerateParsesExperimentalH3VelocityReuseArm() throws {
        let command = try VideoGenerate.parse([
            "a controlled velocity reuse comparison",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VAMLX.rawValue,
            "--h3-acceleration", "velocity-reuse-2",
        ])

        XCTAssertEqual(command.h3Acceleration, .velocityReuse2)
        XCTAssertEqual(command.h3Acceleration.generationMode, .velocityReuse2)
    }

    func testVideoGenerateParsesExperimentalH3LayerThinningArms() throws {
        let fast = try VideoGenerate.parse([
            "a controlled layer thinning comparison",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VAMLX.rawValue,
            "--h3-acceleration", "layers-45",
        ])
        let aggressive = try VideoGenerate.parse([
            "a controlled aggressive layer comparison",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            "--h3-acceleration", "layers-40",
        ])

        XCTAssertEqual(fast.h3Acceleration.generationMode, .layers45)
        XCTAssertEqual(aggressive.h3Acceleration.generationMode, .layers40)
    }

    func testVideoGenerateParsesExperimentalH3TokenReductionArm() throws {
        let command = try VideoGenerate.parse([
            "a horizontal token reduction comparison",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            "--h3-acceleration", "token-reduction",
        ])

        XCTAssertEqual(command.h3Acceleration, .tokenReduction)
        XCTAssertEqual(command.h3Acceleration.generationMode, .tokenReduction)
    }

    func testVideoGenerateParsesReducedH3RenderCanvas() throws {
        let command = try VideoGenerate.parse([
            "an internal canvas comparison",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            "--width", "512",
            "--height", "512",
            "--h3-render-width", "384",
            "--h3-render-height", "384",
        ])

        XCTAssertEqual(command.h3RenderWidth, 384)
        XCTAssertEqual(command.h3RenderHeight, 384)
    }

    func testVideoGenerateParsesH3FrameInjectionAndSlidingWindow() throws {
        let temporaryDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("h3-frame-preflight-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: temporaryDirectory,
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: temporaryDirectory) }
        let secondSet = temporaryDirectory.appendingPathComponent("second-set.png")
        let thirdSet = temporaryDirectory.appendingPathComponent("third-set.png")
        XCTAssertTrue(FileManager.default.createFile(atPath: secondSet.path, contents: Data()))
        XCTAssertTrue(FileManager.default.createFile(atPath: thirdSet.path, contents: Data()))
        let secondArgument = "72:\(secondSet.path)"
        let thirdArgument = "144:\(thirdSet.path)"
        let command = try VideoGenerate.parse([
            "the actor moves through a continuous scene",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            "--h3-frame", secondArgument,
            "--h3-frame", thirdArgument,
            "--num-frames", "175",
            "--h3-window-frames", "124",
            "--h3-window-overlap", "35",
        ])

        XCTAssertEqual(command.h3FrameArguments, [
            secondArgument,
            thirdArgument,
        ])
        XCTAssertEqual(command.h3WindowFrames, 124)
        XCTAssertEqual(command.h3WindowOverlap, 35)

        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-sliding.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )
        XCTAssertEqual(envelope.request.h3FrameInputs, [
            secondArgument,
            thirdArgument,
        ])
        XCTAssertEqual(envelope.request.h3WindowFrames, 124)
        XCTAssertEqual(envelope.request.h3WindowOverlap, 35)
        XCTAssertEqual(envelope.result.plan.h3FrameCount, 2)
        XCTAssertEqual(envelope.result.plan.h3WindowFrames, 124)
        XCTAssertEqual(envelope.result.plan.h3WindowOverlap, 35)
        XCTAssertEqual(envelope.result.plan.h3WindowCount, 2)
        XCTAssertEqual(envelope.result.inputs.h3Frames?.map(\.path), [
            secondSet.path,
            thirdSet.path,
        ])
        XCTAssertEqual(envelope.result.inputs.missingCount, 0)
        let actionArguments = envelope.actions.first {
            $0.id == "start-video-generation"
        }?.command?.argv
        XCTAssertTrue(actionArguments?.contains("--h3-frame") == true)
        XCTAssertTrue(actionArguments?.contains(secondArgument) == true)
        XCTAssertTrue(actionArguments?.contains("--h3-window-frames") == true)
        XCTAssertTrue(actionArguments?.contains("124") == true)
        XCTAssertTrue(actionArguments?.contains("--h3-window-overlap") == true)
        XCTAssertTrue(actionArguments?.contains("35") == true)
    }

    func testVideoGenerateParsesMiniMaxH3TurboAdapter() throws {
        let command = try VideoGenerate.parse([
            "a superhero at a bus stop",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            "--h3-adapter", ManagedAdapterCatalog.miniMaxH3TurboFourStepID,
            "--h3-adapter-strength", "0.9",
        ])
        XCTAssertEqual(command.h3Adapter, ManagedAdapterCatalog.miniMaxH3TurboFourStepID)
        XCTAssertEqual(command.h3AdapterStrength, 0.9)
    }

    func testMiniMaxH3TurboPreflightPreservesAdapterAndFourEvaluations() throws {
        let missingAdapter = FileManager.default.temporaryDirectory
            .appendingPathComponent("missing-h3-turbo-\(UUID().uuidString).safetensors")
        let command = try VideoGenerate.parse([
            "a superhero at a bus stop",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            "--h3-adapter", missingAdapter.path,
            "--h3-adapter-strength", "0.9",
        ])
        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-turbo.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.request.h3Adapter, missingAdapter.path)
        XCTAssertEqual(envelope.request.h3AdapterStrength, 0.9)
        XCTAssertEqual(envelope.result.plan.resolvedSteps, 5)
        XCTAssertEqual(envelope.result.inputs.adapter?.path, missingAdapter.path)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "h3_adapter_missing" })
        let action = envelope.actions.first { $0.id == "start-video-generation" }
        XCTAssertTrue(action?.command?.argv.contains("--h3-adapter") == true)
        XCTAssertTrue(action?.command?.argv.contains(missingAdapter.path) == true)
    }

    func testManagedFastH3PreflightUsesEmbeddedAdapterWithoutAnotherDownload() throws {
        let command = try VideoGenerate.parse([
            "a red kite crosses a bright coastal sky",
            "--model", ModelResolver.ModelID.miniMaxH3FastH3VSADataFreeMLX.rawValue,
        ])
        XCTAssertNil(command.h3Adapter)

        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-fasth3-managed.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )
        XCTAssertNil(envelope.request.h3Adapter)
        XCTAssertEqual(envelope.result.plan.resolvedSteps, 5)
        XCTAssertEqual(
            envelope.result.plan.h3Adapter,
            MiniMaxH3TurboAdapter.fastH3VSADataFreeFilename
        )
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_adapter_missing" })
        let actionArguments = envelope.actions.first {
            $0.id == "start-video-generation"
        }?.command?.argv
        XCTAssertFalse(actionArguments?.contains("--h3-adapter") == true)
    }

    func testMiniMaxH3LightX2VV1PreflightSelectsPublishedEightEvaluations() throws {
        let command = try VideoGenerate.parse([
            "a train crosses a bright alpine valley",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            "--width", "960",
            "--height", "544",
            "--h3-adapter", ManagedAdapterCatalog.miniMaxH3LightX2VEightStepV1ID,
        ])
        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-lightx2v-v1-8step.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.result.plan.resolvedSteps, 9)
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_adapter_steps_invalid" })
        XCTAssertEqual(
            envelope.result.inputs.adapter?.path,
            ManagedAdapterCatalog.spec(
                for: ManagedAdapterCatalog.miniMaxH3LightX2VEightStepV1ID
            )?.installedFileURL().path
        )
    }

    func testMiniMaxH3LightX2V768pPreflightSelectsPublishedEightEvaluations() throws {
        let command = try VideoGenerate.parse([
            "a train crosses a bright alpine valley",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            "--width", "1344",
            "--height", "768",
            "--h3-adapter", ManagedAdapterCatalog.miniMaxH3LightX2VEightStepV1_768pID,
        ])
        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-lightx2v-v1-8step-768p.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.result.plan.resolvedSteps, 9)
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_adapter_steps_invalid" })
        XCTAssertEqual(
            envelope.result.inputs.adapter?.path,
            ManagedAdapterCatalog.spec(
                for: ManagedAdapterCatalog.miniMaxH3LightX2VEightStepV1_768pID
            )?.installedFileURL().path
        )
    }

    func testMiniMaxH3LightX2VRef2VAPreflightSelectsPublishedRecipe() throws {
        let reference = FileManager.default.temporaryDirectory
            .appendingPathComponent("h3-ref2va-turbo-\(UUID().uuidString).png")
        XCTAssertTrue(FileManager.default.createFile(atPath: reference.path, contents: Data()))
        defer { try? FileManager.default.removeItem(at: reference) }
        let command = try VideoGenerate.parse([
            "preserve the reference subject in a cinematic tracking shot",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            "--reference", "image:\(reference.path)",
            "--h3-adapter", ManagedAdapterCatalog.miniMaxH3LightX2VRef2VFourStepV01ID,
            "--h3-weight-mode", "resident-bf16",
        ])
        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-ref2va-turbo.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.result.plan.resolvedSteps, 5)
        XCTAssertEqual(envelope.result.plan.h3WeightMode, "resident-bf16")
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_adapter_task_mismatch" })
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_adapter_base_model_mismatch" })
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_ref2va_adapter_without_references" })
        XCTAssertEqual(
            envelope.result.inputs.adapter?.path,
            ManagedAdapterCatalog.spec(
                for: ManagedAdapterCatalog.miniMaxH3LightX2VRef2VFourStepV01ID
            )?.installedFileURL().path
        )
    }

    func testVideoGenerateSeparatesCheckpointQualityFromOutputMode() throws {
        let finalVideo = try VideoGenerate.parse([
            "a cinematic final shot",
            "--quality", "final",
        ])
        XCTAssertEqual(finalVideo.requestedQuality, .final)
        XCTAssertEqual(finalVideo.effectiveOutputMode, .videoOnly)
        XCTAssertEqual(finalVideo.variant, .distilled)
        XCTAssertEqual(finalVideo.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)

        let draftAV = try VideoGenerate.parse([
            "a fast synchronized draft",
            "--quality", "draft",
            "--output-mode", "audio-video",
        ])
        XCTAssertEqual(draftAV.requestedQuality, .draft)
        XCTAssertEqual(draftAV.effectiveOutputMode, .audioVideo)
        XCTAssertEqual(draftAV.variant, .unifiedAV)
        XCTAssertEqual(draftAV.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)

        let finalAV = try VideoGenerate.parse([
            "a final synchronized shot",
            "--quality", "final",
            "--output-mode", "audio-video",
        ])
        XCTAssertEqual(finalAV.requestedQuality, .final)
        XCTAssertEqual(finalAV.effectiveOutputMode, .audioVideo)
        XCTAssertEqual(finalAV.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)
    }

    func testLTX25DraftPreflightAcceptsBothImageAnchors() throws {
        let root = try makeValidLTX25ModelRoot()
        let first = try makeTempFile(name: "first.png")
        let last = try makeTempFile(name: "last.png")
        let command = try VideoGenerate.parse([
            "a crane turns", "--quality", "draft", "--model-root", root.path,
            "--image", first.path, "--end-image", last.path, "--num-frames", "121"
        ])
        let result = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "turn.mp4"))
        XCTAssertEqual(result.status, .ok)
        XCTAssertEqual(result.result.plan.quality, "draft")
        XCTAssertEqual(result.result.inputs.sourceImage?.path, first.path)
        XCTAssertEqual(result.result.inputs.endImage?.path, last.path)
    }

    func testLTX25FullPreflightCombinesAudioAndImageAnchors() throws {
        let root = try makeValidLTX25FullModelRoot()
        let audio = try makeTempFile(name: "performance.wav")
        let first = try makeTempFile(name: "open.png")
        let last = try makeTempFile(name: "close.png")
        let command = try VideoGenerate.parse([
            "a live performance", "--model-root", root.path, "--audio", audio.path,
            "--image", first.path, "--end-image", last.path, "--num-frames", "121"
        ])
        let result = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "performance.mp4"))
        XCTAssertEqual(result.status, .ok)
        XCTAssertEqual(result.result.model.layout, "ltx25_full")
        XCTAssertEqual(result.result.plan.variant, "audio-to-video")
        XCTAssertTrue(result.result.plan.preservesSourceAudio)
        XCTAssertEqual(result.result.inputs.sourceImage?.path, first.path)
        XCTAssertEqual(result.result.inputs.endImage?.path, last.path)
    }

    func testVideoGenerateTreatsOfficialLTX25RootAsFinalQuality() throws {
        let root = try makeValidLTX25ModelRoot()
        let command = try VideoGenerate.parse([
            "a native synchronized shot",
            "--model-root", root.path,
            "--quality", "final",
            "--output-mode", "audio-video",
        ])

        XCTAssertEqual(command.requestedQuality, .final)
        XCTAssertEqual(command.effectiveOutputMode, .audioVideo)

        let envelope = command.makePreflightEnvelope(
            outputURL: makeTempOutput(name: "ltx25.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )
        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "ltx25_distilled")
        XCTAssertEqual(envelope.result.plan.quality, "final")
        XCTAssertEqual(envelope.result.plan.seed, 10)
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "video_quality_model_mismatch" })
    }

    func testVideoGenerateLegacyVariantDefaultsRemainCompatible() throws {
        let distilled = try VideoGenerate.parse([
            "a draft",
            "--variant", "distilled",
        ])
        XCTAssertEqual(distilled.requestedQuality, .draft)
        XCTAssertEqual(distilled.effectiveOutputMode, .videoOnly)
        XCTAssertEqual(distilled.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)

        let unified = try VideoGenerate.parse([
            "a final synchronized shot",
            "--variant", "unified-av",
        ])
        XCTAssertEqual(unified.requestedQuality, .final)
        XCTAssertEqual(unified.effectiveOutputMode, .audioVideo)
        XCTAssertEqual(unified.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)
    }

    func testVideoGenerateParsesTimingOptions() throws {
        let cmd = try VideoGenerate.parse([
            "a cinematic drone flythrough",
            "--timings",
            "--timings-output", "/tmp/ltx-timings.json",
        ])

        XCTAssertTrue(cmd.timings)
        XCTAssertEqual(cmd.timingsOutput, "/tmp/ltx-timings.json")
    }

    func testVideoGenerateRejectsTimingOptionsForUnsupportedLane() async throws {
        let modelRoot = try makeValidLTXModelRoot()
        let cmd = try VideoGenerate.parse([
            "a cinematic drone flythrough",
            "--timings",
            "--model-root", modelRoot.path,
        ])

        do {
            try await cmd.run()
            XCTFail("Expected timing options with the legacy distilled lane to fail validation.")
        } catch {
            XCTAssertTrue(String(describing: error).contains("require a split LTX model"))
        }
    }

    func testLTXVideoGenerationRoutePreservesLayoutAndAudioContracts() throws {
        let legacyRoot = try makeValidLTXModelRoot()
        let splitRoot = try makeValidSplitDistilledModelRoot()
        let a2vRoot = try makeValidA2VidModelRoot()
        let fullRoot = try makeValidFullModelRoot()
        let ltx25Root = try makeValidLTX25ModelRoot()
        let ltx25FullRoot = try makeValidLTX25FullModelRoot()

        let legacy = try XCTUnwrap(VideoGenerationModelProfile.observe(root: legacyRoot).ltxRoute(outputMode: .videoOnly))
        XCTAssertEqual(legacy, .legacyDistilledVideo)
        XCTAssertFalse(legacy.writesAudio)
        XCTAssertFalse(legacy.supportsPhaseTimings)

        let split = try XCTUnwrap(VideoGenerationModelProfile.observe(root: splitRoot).ltxRoute(outputMode: .videoOnly))
        XCTAssertEqual(split, .splitDistilledVideo)
        XCTAssertFalse(split.writesAudio)
        XCTAssertTrue(split.supportsPhaseTimings)

        let fullVideo = try XCTUnwrap(VideoGenerationModelProfile.observe(root: fullRoot).ltxRoute(outputMode: .videoOnly))
        XCTAssertEqual(fullVideo, .fullQualityVideo)
        XCTAssertFalse(fullVideo.writesAudio)
        XCTAssertTrue(fullVideo.supportsPhaseTimings)

        let compatibleFullVideo = try XCTUnwrap(VideoGenerationModelProfile.observe(root: a2vRoot).ltxRoute(outputMode: .videoOnly))
        XCTAssertEqual(compatibleFullVideo, .fullQualityVideo)
        XCTAssertFalse(compatibleFullVideo.writesAudio)

        let ltx25Video = try XCTUnwrap(VideoGenerationModelProfile.observe(root: ltx25Root).ltxRoute(outputMode: .videoOnly))
        XCTAssertEqual(ltx25Video, .splitDistilledVideo)
        XCTAssertFalse(ltx25Video.writesAudio)
        XCTAssertTrue(ltx25Video.supportsPhaseTimings)

        let ltx25AV = try XCTUnwrap(VideoGenerationModelProfile.observe(root: ltx25Root).ltxRoute(outputMode: .audioVideo))
        XCTAssertEqual(ltx25AV, .unifiedAV)
        XCTAssertTrue(ltx25AV.writesAudio)

        let ltx25FullVideo = try XCTUnwrap(VideoGenerationModelProfile.observe(root: ltx25FullRoot).ltxRoute(outputMode: .videoOnly))
        XCTAssertEqual(ltx25FullVideo, .fullQualityVideo)

        let ltx25FullAV = try XCTUnwrap(VideoGenerationModelProfile.observe(root: ltx25FullRoot).ltxRoute(outputMode: .audioVideo))
        XCTAssertEqual(ltx25FullAV, .unifiedAV)

        let unified = try XCTUnwrap(VideoGenerationModelProfile.observe(root: splitRoot).ltxRoute(outputMode: .audioVideo))
        XCTAssertEqual(unified, .unifiedAV)
        XCTAssertTrue(unified.writesAudio)
        XCTAssertTrue(unified.supportsPhaseTimings)
    }

    func testVideoSessionParsesDefaults() throws {
        let cmd = try VideoSession.parse([])

        XCTAssertEqual(cmd.model, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)
        XCTAssertNil(cmd.modelRoot)
        XCTAssertNil(cmd.videoDecoder)
        XCTAssertEqual(cmd.transformerExecution, .eager)
        XCTAssertEqual(cmd.guidanceProjectionCache, .disabled)
        XCTAssertFalse(cmd.teaCache)
        XCTAssertNil(cmd.teaCacheThreshold)
        XCTAssertEqual(cmd.promptCacheCapacity, 8)
        XCTAssertFalse(cmd.quiet)
    }

    func testVideoSessionParsesLTX25ResidentControls() throws {
        let cmd = try VideoSession.parse([
            "--model", "video-ltx25-distilled-bf16",
            "--video-decoder", "convolutional",
            "--ltx-transformer-execution", "compiled",
            "--ltx-guidance-projection-cache", "disabled",
            "--ltx-teacache",
            "--ltx-teacache-threshold", "0.6",
            "--prompt-cache-capacity", "4",
        ])

        XCTAssertEqual(cmd.model, ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue)
        XCTAssertEqual(cmd.videoDecoder, .convolutional)
        XCTAssertEqual(cmd.transformerExecution, .compiled)
        XCTAssertEqual(cmd.guidanceProjectionCache, .disabled)
        XCTAssertTrue(cmd.teaCache)
        XCTAssertEqual(cmd.teaCacheThreshold, 0.6)
        XCTAssertEqual(cmd.promptCacheCapacity, 4)
    }

    func testVideoSessionRequestDecodesSnakeCase() throws {
        let data = Data(
            """
            {
              "id": "fox-1",
              "prompt": "a fox runs across snow",
              "output": "/tmp/fox.mp4",
              "width": 512,
              "height": 320,
              "num_frames": 33,
              "fps": 24,
              "seed": 7,
              "image_strength": 0.8,
              "end_image_strength": 0.7,
              "transformer_execution": "compiled",
              "guidance_projection_cache": "enabled",
              "tea_cache": true,
              "tea_cache_threshold": 0.7,
              "tea_cache_calibration_output": "/tmp/calibration.json",
              "inference_steps": 2,
              "pipeline": "dev-one-stage",
              "sampler": "res2s",
              "video_cfg_guidance_scale": 1,
              "audio_cfg_guidance_scale": 2,
              "video_stg_scale": 0.1,
              "audio_stg_scale": 0.2,
              "audio_to_video_scale": 1.5,
              "video_to_audio_scale": 1.75,
              "distilled_lora_strength_stage_1": 0,
              "distilled_lora_strength_stage_2": 0
            }
            """.utf8
        )
        let request = try JSONDecoder().decode(LTXVideoSessionRequest.self, from: data)

        XCTAssertEqual(request.id, "fox-1")
        XCTAssertEqual(request.prompt, "a fox runs across snow")
        XCTAssertEqual(request.output, "/tmp/fox.mp4")
        XCTAssertEqual(request.width, 512)
        XCTAssertEqual(request.height, 320)
        XCTAssertEqual(request.numFrames, 33)
        XCTAssertEqual(request.imageStrength ?? 0, 0.8, accuracy: 0.0001)
        XCTAssertEqual(request.endImageStrength ?? 0, 0.7, accuracy: 0.0001)
        XCTAssertEqual(request.transformerExecution, .compiled)
        XCTAssertEqual(request.guidanceProjectionCache, .enabled)
        XCTAssertEqual(request.teaCache, true)
        XCTAssertEqual(request.teaCacheThreshold, 0.7)
        XCTAssertEqual(request.teaCacheCalibrationOutput, "/tmp/calibration.json")
        XCTAssertEqual(request.inferenceSteps, 2)
        XCTAssertEqual(request.pipeline, .devOneStage)
        XCTAssertEqual(request.sampler, .res2s)
        XCTAssertEqual(request.videoCFGGuidanceScale, 1)
        XCTAssertEqual(request.audioCFGGuidanceScale, 2)
        XCTAssertEqual(request.videoSTGScale ?? 0, 0.1, accuracy: 0.0001)
        XCTAssertEqual(request.audioSTGScale ?? 0, 0.2, accuracy: 0.0001)
        XCTAssertEqual(request.audioToVideoScale ?? 0, 1.5, accuracy: 0.0001)
        XCTAssertEqual(request.videoToAudioScale ?? 0, 1.75, accuracy: 0.0001)
        XCTAssertEqual(request.distilledLoRAStrengthStage1, 0)
        XCTAssertEqual(request.distilledLoRAStrengthStage2, 0)
    }

    func testVideoGenerateParsesPreflightJSONFlags() throws {
        let cmd = try VideoGenerate.parse([
            "a cinematic drone flythrough",
            "--preflight",
            "--json",
        ])

        XCTAssertTrue(cmd.preflight)
        XCTAssertTrue(cmd.json)
    }

    func testMiniMaxH3PreflightPreservesResolvedSpeedPolicy() throws {
        let output = makeTempOutput(name: "h3-maximum.mp4")
        let cmd = try VideoGenerate.parse([
            "a superhero waits under an umbrella as a portal opens",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VAMLX.rawValue,
            "--width", "832",
            "--height", "480",
            "--num-frames", "243",
            "--h3-weight-mode", "resident-bf16",
            "--h3-acceleration", "maximum",
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.request.h3WeightMode, "resident-bf16")
        XCTAssertEqual(envelope.request.h3AccelerationMode, "maximum")
        XCTAssertEqual(envelope.result.plan.resolvedSteps, 12)
        XCTAssertEqual(envelope.result.plan.h3WeightMode, "resident-bf16")
        XCTAssertEqual(envelope.result.plan.h3AccelerationMode, "maximum")
        let actionArguments = envelope.actions.first { $0.id == "start-video-generation" }?.command?.argv
        XCTAssertTrue(actionArguments?.contains("--h3-weight-mode") == true)
        XCTAssertTrue(actionArguments?.contains("resident-bf16") == true)
        XCTAssertTrue(actionArguments?.contains("--h3-acceleration") == true)
        XCTAssertTrue(actionArguments?.contains("maximum") == true)
    }

    func testMiniMaxH3PreflightPreservesReducedRenderCanvas() throws {
        let output = makeTempOutput(name: "h3-reduced-canvas.mp4")
        let command = try VideoGenerate.parse([
            "an internal canvas comparison",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue,
            "--width", "512",
            "--height", "512",
            "--h3-render-width", "384",
            "--h3-render-height", "384",
            "--preflight",
            "--json",
        ])

        let envelope = command.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.request.h3RenderWidth, 384)
        XCTAssertEqual(envelope.request.h3RenderHeight, 384)
        XCTAssertEqual(envelope.result.plan.h3RenderWidth, 384)
        XCTAssertEqual(envelope.result.plan.h3RenderHeight, 384)
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "h3_render_canvas_invalid" })
        let actionArguments = envelope.actions.first {
            $0.id == "start-video-generation"
        }?.command?.argv
        XCTAssertTrue(actionArguments?.contains("--h3-render-width") == true)
        XCTAssertTrue(actionArguments?.contains("--h3-render-height") == true)
    }

    func testMiniMaxH3PreflightRejectsInvalidOrSlidingReducedCanvas() throws {
        let invalid = try VideoGenerate.parse([
            "an invalid internal canvas",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VAMLX.rawValue,
            "--width", "512",
            "--height", "512",
            "--h3-render-width", "384",
            "--h3-render-height", "320",
            "--preflight",
        ]).makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-invalid-canvas.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )
        XCTAssertTrue(invalid.diagnostics.contains { $0.id == "h3_render_canvas_invalid" })

        let sliding = try VideoGenerate.parse([
            "a reduced sliding canvas",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VAMLX.rawValue,
            "--width", "512",
            "--height", "512",
            "--num-frames", "124",
            "--h3-render-width", "384",
            "--h3-render-height", "384",
            "--h3-window-frames", "39",
            "--preflight",
        ]).makePreflightEnvelope(
            outputURL: makeTempOutput(name: "h3-reduced-sliding.mp4"),
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )
        XCTAssertTrue(sliding.diagnostics.contains {
            $0.id == "h3_render_canvas_sliding_window_unsupported"
        })
    }

    func testMiniMaxH3PreflightAllowsAdapterAttentionAcceleration() throws {
        let adapter = FileManager.default.temporaryDirectory
            .appendingPathComponent("h3-adapter-\(UUID().uuidString).safetensors")
        XCTAssertTrue(FileManager.default.createFile(
            atPath: adapter.path,
            contents: Data()
        ))
        defer { try? FileManager.default.removeItem(at: adapter) }

        let output = makeTempOutput(name: "h3-adapter-maximum.mp4")
        let cmd = try VideoGenerate.parse([
            "a cinematic dialogue scene",
            "--model", ModelResolver.ModelID.miniMaxH3FL2VABF16MLX.rawValue,
            "--h3-adapter", adapter.path,
            "--h3-acceleration", "maximum",
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertFalse(envelope.diagnostics.contains {
            $0.id == "h3_adapter_acceleration_conflict"
        })
        XCTAssertEqual(envelope.result.plan.resolvedSteps, 5)
        XCTAssertEqual(envelope.result.plan.h3AccelerationMode, "maximum")
        XCTAssertEqual(envelope.result.plan.h3Adapter, adapter.path)
    }

    func testVideoGenerateParsesStartAndEndKeyframes() throws {
        let cmd = try VideoGenerate.parse([
            "a flower opens from bud to bloom",
            "--image", "/tmp/start.png",
            "--image-strength", "0.85",
            "--end-image", "/tmp/end.png",
            "--end-image-strength", "0.7",
        ])

        XCTAssertEqual(cmd.image, "/tmp/start.png")
        XCTAssertEqual(cmd.imageStrength, 0.85, accuracy: 0.0001)
        XCTAssertEqual(cmd.endImage, "/tmp/end.png")
        XCTAssertEqual(cmd.endImageStrength, 0.7, accuracy: 0.0001)
    }

    func testVideoGenerateParsesArbitraryLTX25ImageGuidesAndGeneratedSlots() throws {
        let cmd = try VideoGenerate.parse([
            "a flower opens across several guided moments",
            "--image-conditioning", "12:/tmp/first.png:0.8",
            "--image-conditioning", "47:/tmp/second.png",
            "--image-conditioning", "56:/tmp/third.png:0.9:0",
            "--generated-keyframe", "24",
            "--generated-keyframe", "40",
        ])

        XCTAssertEqual(
            cmd.imageConditioningArguments,
            ["12:/tmp/first.png:0.8", "47:/tmp/second.png", "56:/tmp/third.png:0.9:0"]
        )
        XCTAssertEqual(cmd.generatedKeyframeIndices, [24, 40])
    }

    func testVideoGeneratePreservesGeneratedKeyframeCountInPreflight() throws {
        let output = makeTempOutput(name: "generated-keyframes.mp4")
        let command = try VideoGenerate.parse([
            "a long continuous camera move",
            "--num-generated-keyframes", "3",
            "--preflight",
            "--json",
        ])

        XCTAssertEqual(command.numGeneratedKeyframes, 3)
        let envelope = command.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )
        XCTAssertEqual(envelope.request.numGeneratedKeyframes, 3)
        let action = try XCTUnwrap(
            envelope.actions.first { $0.id == "start-video-generation" }
        )
        XCTAssertTrue(action.command?.argv.contains("--num-generated-keyframes") == true)
    }

    func testVideoGenerateParsesLTX25DFRControls() throws {
        let cmd = try VideoGenerate.parse([
            "a sweeping cinematic shoreline reveal",
            "--dfr",
            "--temporal-upsample-rounds", "2",
        ])

        XCTAssertTrue(cmd.dfr)
        XCTAssertEqual(cmd.temporalUpsampleRounds, 2)
        XCTAssertEqual(cmd.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)
        XCTAssertEqual(cmd.effectiveOutputMode, .audioVideo)
    }

    func testDFRChecksImplicitDetailerAndPreservesExplicitStrength() throws {
        let root = try makeValidLTX25FullModelRoot()
        let adapters = try makeTempDirectory()
        let spec = try XCTUnwrap(ManagedAdapterCatalog.spec(for: ManagedAdapterCatalog.ltx25PixelSpatialUpscalerID))
        let revision = try XCTUnwrap(spec.upstreamRevision)
        let directory = root.appendingPathComponent("adapters/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler@\(revision)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("invalid".utf8).write(to: directory.appendingPathComponent(spec.artifact.filename))
        let output = makeTempOutput(name: "implicit-detailer.mp4")
        let args = ["shoreline", "--model-root", root.path, "--dfr", "--preflight", "--json"]
        let command = try VideoGenerate.parse(args)
        let envelope = command.makePreflightEnvelope(outputURL: output, adaptersRoot: adapters)
        XCTAssertEqual(envelope.result.inputs.detailingLoRAs?.first?.requested, ManagedAdapterCatalog.ltx25PixelSpatialUpscalerID)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "detailing_lora_0_missing" })

        func detailers(_ command: VideoGenerate) throws -> [LTXLoRAConfiguration] {
            try VideoGenerationArgumentParser(
                options: command.makeGenerationOptions(outputURL: output),
                adaptersRoot: adapters, requireFiles: false
            ).parseDetailingLoRAs(modelRoot: root)
        }
        XCTAssertEqual(try detailers(command).map(\.strength), [0.5])
        let custom = try VideoGenerate.parse(args + ["--detailing-lora", "/tmp/custom.safetensors=0.8"])
        XCTAssertEqual(try detailers(custom).map(\.strength), [0.8])
    }

    func testVideoGeneratePreflightResolvesManagedLTX25Detailer() throws {
        let modelRoot = try makeValidLTX25FullModelRoot()
        let output = makeTempOutput(name: "dfr-managed-detailer.mp4")
        let adaptersRoot = try makeTempDirectory()
        let command = try VideoGenerate.parse([
            "a detailed shoreline",
            "--model-root", modelRoot.path,
            "--dfr",
            "--detailing-lora", ManagedAdapterCatalog.ltx25PixelSpatialUpscalerID,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = command.makePreflightEnvelope(
            outputURL: output,
            adaptersRoot: adaptersRoot
        )
        let summary = try XCTUnwrap(envelope.result.inputs.detailingLoRAs?.first)
        XCTAssertEqual(summary.requested, ManagedAdapterCatalog.ltx25PixelSpatialUpscalerID)
        let installedFile = try XCTUnwrap(
            ManagedAdapterCatalog.spec(for: ManagedAdapterCatalog.ltx25PixelSpatialUpscalerID)
        ).installedFileURL(adaptersRoot: adaptersRoot)
        XCTAssertEqual(summary.path, installedFile.path)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "detailing_lora_0_missing" })
    }

    func testLTX25SpecificControlsSelectTheDistilledCatalogModel() throws {
        let command = try VideoGenerate.parse([
            "a controlled identity transfer",
            "--video-conditioning", "/tmp/reference.mp4=1",
            "--lora", "/tmp/control.safetensors",
        ])

        XCTAssertEqual(
            command.resolvedRequestedModel,
            ModelResolver.ModelID.ltxVideo25DistilledBF16.rawValue
        )
    }

    func testVideoGeneratePreflightPreservesLTX25AdvancedArguments() throws {
        let output = makeTempOutput(name: "dfr-clip.mp4")
        let cmd = try VideoGenerate.parse([
            "a sweeping cinematic shoreline reveal",
            "--output", output.path,
            "--image-conditioning", "12:/tmp/first.png:0.8",
            "--generated-keyframe", "24",
            "--lora", "/tmp/creative.safetensors=0.7",
            "--video-conditioning", "/tmp/reference.mp4=0.6",
            "--conditioning-attention-strength", "0.75",
            "--conditioning-attention-mask", "/tmp/mask.mp4",
            "--skip-stage-2",
            "--reference-downscale-factor", "2",
            "--reference-temporal-scale-factor", "3",
            "--dfr",
            "--temporal-upsample-rounds", "1",
            "--detailing-lora", "/tmp/detailer.safetensors=0.9",
            "--detailing-reference-downscale-factor", "2",
            "--hdr", "acescg",
            "--hdr-transfer", "acescct",
            "--high-quality-hdr",
            "--text-embeddings", "/tmp/contexts.safetensors",
            "--spatial-tile", "768",
            "--spatial-overlap", "128",
            "--skip-mp4",
            "--ltx-preset", "hq",
            "--ltx-pipeline", "dev-one-stage",
            "--ltx-sampler", "res2s",
            "--ltx-sigmas", "1", "0.5", "0",
            "--ltx-stage-2-sigmas", "0.9", "0",
            "--distilled-lora-strength-stage-1", "0.25",
            "--distilled-lora-strength-stage-2", "0.5",
            "--ltx-sampler-eta", "0.4",
            "--video-stg-scale", "0.8",
            "--video-guidance-rescale", "0.6",
            "--video-stg-block", "29",
            "--video-guidance-skip-step", "1",
            "--audio-stg-scale", "0.7",
            "--audio-guidance-rescale", "0.5",
            "--audio-stg-block", "28",
            "--audio-guidance-skip-step", "2",
            "--no-res2s-bong-math",
            "--res2s-bong-max-iterations", "12",
            "--gradient-estimation-gamma", "1.5",
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.request.imageConditionings, ["12:/tmp/first.png:0.8"])
        XCTAssertEqual(envelope.request.generatedKeyframeIndices, [24])
        XCTAssertEqual(envelope.request.loras, ["/tmp/creative.safetensors=0.7"])
        XCTAssertEqual(envelope.request.videoConditionings, ["/tmp/reference.mp4=0.6"])
        XCTAssertEqual(envelope.request.conditioningAttentionStrength, 0.75)
        XCTAssertEqual(envelope.request.conditioningAttentionMask, "/tmp/mask.mp4")
        XCTAssertEqual(envelope.request.skipStage2, true)
        XCTAssertEqual(envelope.request.referenceDownscaleFactor, 2)
        XCTAssertEqual(envelope.request.referenceTemporalScaleFactor, 3)
        XCTAssertEqual(envelope.request.dfr, true)
        XCTAssertEqual(envelope.request.temporalUpsampleRounds, 1)
        XCTAssertEqual(envelope.request.detailingLoRAs, ["/tmp/detailer.safetensors=0.9"])
        XCTAssertEqual(envelope.request.detailingReferenceDownscaleFactor, 2)
        XCTAssertEqual(envelope.request.hdrColorSpace, "acescg")
        XCTAssertEqual(envelope.request.hdrTransfer, "acescct")
        XCTAssertEqual(envelope.request.highQualityHDR, true)
        XCTAssertEqual(envelope.request.textEmbeddings, "/tmp/contexts.safetensors")
        XCTAssertEqual(envelope.request.vaeSpatialTileSize, 768)
        XCTAssertEqual(envelope.request.vaeSpatialTileOverlap, 128)
        XCTAssertEqual(envelope.request.skipHDRMP4, true)
        XCTAssertEqual(envelope.request.ltxPreset, "hq")
        XCTAssertEqual(envelope.request.ltxPipeline, "dev-one-stage")
        XCTAssertEqual(envelope.request.ltxSampler, "res2s")
        XCTAssertEqual(envelope.request.ltxSigmas, [1, 0.5, 0])
        XCTAssertEqual(envelope.request.ltxStage2Sigmas, [0.9, 0])
        XCTAssertEqual(envelope.request.distilledLoRAStrengthStage1, 0.25)
        XCTAssertEqual(envelope.request.distilledLoRAStrengthStage2, 0.5)
        XCTAssertEqual(envelope.request.ltxSamplerEta, 0.4)
        XCTAssertEqual(envelope.request.videoSTGScale, 0.8)
        XCTAssertEqual(envelope.request.videoGuidanceRescale, 0.6)
        XCTAssertEqual(envelope.request.videoSTGBlocks, [29])
        XCTAssertEqual(envelope.request.videoGuidanceSkipStep, 1)
        XCTAssertEqual(envelope.request.audioSTGScale, 0.7)
        XCTAssertEqual(envelope.request.audioGuidanceRescale, 0.5)
        XCTAssertEqual(envelope.request.audioSTGBlocks, [28])
        XCTAssertEqual(envelope.request.audioGuidanceSkipStep, 2)
        XCTAssertEqual(envelope.request.noRes2sBongMath, true)
        XCTAssertEqual(envelope.request.res2sBongMaxIterations, 12)
        XCTAssertEqual(envelope.request.gradientEstimationGamma, 1.5)
        let action = envelope.actions.first { $0.id == "start-video-generation" }
        XCTAssertTrue(action?.command?.argv.contains("--dfr") == true)
        XCTAssertTrue(action?.command?.argv.contains("--temporal-upsample-rounds") == true)
        XCTAssertTrue(action?.command?.argv.contains("--image-conditioning") == true)
        XCTAssertTrue(action?.command?.argv.contains("--generated-keyframe") == true)
        XCTAssertTrue(action?.command?.argv.contains("--lora") == true)
        XCTAssertTrue(action?.command?.argv.contains("--video-conditioning") == true)
        XCTAssertTrue(action?.command?.argv.contains("--conditioning-attention-strength") == true)
        XCTAssertTrue(action?.command?.argv.contains("--reference-downscale-factor") == true)
        XCTAssertTrue(action?.command?.argv.contains("--reference-temporal-scale-factor") == true)
        XCTAssertTrue(action?.command?.argv.contains("--detailing-lora") == true)
        XCTAssertTrue(action?.command?.argv.contains("--conditioning-attention-mask") == true)
        XCTAssertTrue(action?.command?.argv.contains("--skip-stage-2") == true)
        XCTAssertTrue(action?.command?.argv.contains("--hdr") == true)
        XCTAssertTrue(action?.command?.argv.contains("--text-embeddings") == true)
        XCTAssertTrue(action?.command?.argv.contains("--ltx-preset") == true)
        XCTAssertTrue(action?.command?.argv.contains("--ltx-sampler") == true)
    }

    func testVideoGenerateRejectsEndImageWithoutStartImage() async throws {
        let cmd = try VideoGenerate.parse([
            "a car drives from dawn into sunset",
            "--end-image", "/tmp/end.png",
        ])

        do {
            try await cmd.run()
            XCTFail("Expected --end-image without --image to fail validation.")
        } catch {
            let message = "\(error) \(error.localizedDescription)"
            XCTAssertTrue(message.contains("--end-image requires --image"))
        }
    }

    func testVideoGenerateParsesDurationOverride() throws {
        let cmd = try VideoGenerate.parse([
            "dialogue with background music",
            "--variant", "unified-av",
            "--duration", "15",
            "--fps", "24",
        ])

        XCTAssertEqual(cmd.variant, .unifiedAV)
        XCTAssertEqual(cmd.duration, 15)
        XCTAssertEqual(cmd.fps, 24)
        XCTAssertEqual(cmd.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)
    }

    func testVideoGenerateAudioSelectsNativeA2VidDefaults() throws {
        let cmd = try VideoGenerate.parse([
            "the singer performs beneath sweeping blue spotlights",
            "--audio", "/tmp/song.wav",
            "--audio-start-time", "42",
            "--a2v-guidance-scale", "2.5",
            "--video-cfg-guidance-scale", "3.5",
            "--audio-cfg-guidance-scale", "6.5",
            "--v2a-guidance-scale", "2.75",
            "--a2v-steps", "28",
        ])

        XCTAssertEqual(cmd.audio, "/tmp/song.wav")
        XCTAssertEqual(cmd.audioStartTime, 42)
        XCTAssertEqual(cmd.a2vGuidanceScale, 2.5, accuracy: 0.0001)
        XCTAssertEqual(cmd.videoCFGGuidanceScale, 3.5, accuracy: 0.0001)
        XCTAssertEqual(cmd.audioCFGGuidanceScale, 6.5, accuracy: 0.0001)
        XCTAssertEqual(cmd.v2aGuidanceScale, 2.75, accuracy: 0.0001)
        XCTAssertEqual(cmd.a2vSteps, 28)
        XCTAssertEqual(cmd.resolvedRequestedModel, ModelResolver.ModelID.ltxVideo25FullBF16.rawValue)
    }

    func testVideoGenerateA2VidPreflightReportsSourceAudioContract() throws {
        let modelRoot = try makeValidA2VidModelRoot()
        let sourceAudio = try makeTempFile(name: "song.wav")
        let sourceImage = try makeTempFile(name: "artist.png")
        let output = makeTempOutput(name: "shot.mp4")
        let cmd = try VideoGenerate.parse([
            "the singer performs beneath sweeping blue spotlights",
            "--model-root", modelRoot.path,
            "--audio", sourceAudio.path,
            "--audio-start-time", "42",
            "--duration", "5",
            "--image", sourceImage.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "ltx23_a2vid_split")
        XCTAssertEqual(envelope.result.inputs.mode, "audio_and_image_to_video")
        XCTAssertEqual(envelope.result.inputs.sourceAudio?.path, sourceAudio.path)
        XCTAssertEqual(envelope.result.plan.variant, "audio-to-video")
        XCTAssertEqual(envelope.result.plan.resolvedNumFrames, 121)
        XCTAssertEqual(envelope.result.plan.resolvedDurationSeconds ?? 0, 121.0 / 24.0, accuracy: 0.0001)
        XCTAssertEqual(envelope.result.plan.resolvedAudioStartTime, 42)
        XCTAssertTrue(envelope.result.plan.audioConditioning)
        XCTAssertTrue(envelope.result.plan.preservesSourceAudio)
        XCTAssertTrue(envelope.result.plan.writesAudio)
        XCTAssertTrue(envelope.actions.contains { $0.id == "reveal-source-audio" && $0.enabled })
    }

    func testVideoGenerateFullModelPreflightReportsUnifiedBundle() throws {
        let modelRoot = try makeValidFullModelRoot()
        let output = makeTempOutput(name: "clip.mp4")
        let cmd = try VideoGenerate.parse([
            "dialogue with synchronized ambience",
            "--variant", "unified-av",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "ltx23_full_split")
        XCTAssertEqual(envelope.result.plan.variant, "unified-av")
        XCTAssertTrue(envelope.result.plan.writesAudio)
    }

    func testVideoGenerateFinalQualityDefaultsToVideoOnlyFullPipeline() throws {
        let modelRoot = try makeValidFullModelRoot()
        let output = makeTempOutput(name: "final.mp4")
        let cmd = try VideoGenerate.parse([
            "a cinematic final shot",
            "--quality", "final",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "ltx23_full_split")
        XCTAssertEqual(envelope.result.plan.quality, "final")
        XCTAssertEqual(envelope.result.plan.outputMode, "video-only")
        XCTAssertFalse(envelope.result.plan.writesAudio)
        let action = try XCTUnwrap(envelope.actions.first { $0.id == "start-video-generation" })
        XCTAssertTrue(action.command?.argv.contains("--quality") == true)
        XCTAssertTrue(action.command?.argv.contains("final") == true)
        XCTAssertFalse(action.command?.argv.contains("--variant") == true)
    }

    func testVideoGenerateDraftAudioVideoKeepsDistilledCheckpoint() throws {
        let modelRoot = try makeValidSplitDistilledModelRoot()
        let output = makeTempOutput(name: "draft-av.mp4")
        let cmd = try VideoGenerate.parse([
            "a synchronized draft",
            "--quality", "draft",
            "--output-mode", "audio-video",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "ltx23_distilled_split")
        XCTAssertEqual(envelope.result.plan.quality, "draft")
        XCTAssertEqual(envelope.result.plan.outputMode, "audio-video")
        XCTAssertTrue(envelope.result.plan.writesAudio)
    }

    func testVideoGeneratePreflightBlocksAmbiguousLegacyAndProductSelectors() throws {
        let modelRoot = try makeValidFullModelRoot()
        let output = makeTempOutput(name: "ambiguous.mp4")
        let cmd = try VideoGenerate.parse([
            "an ambiguous request",
            "--variant", "unified-av",
            "--quality", "final",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "video_product_selection_conflict" })
    }

    func testVideoGeneratePreflightBlocksQualityModelMismatch() throws {
        let modelRoot = try makeValidFullModelRoot()
        let output = makeTempOutput(name: "mismatch.mp4")
        let cmd = try VideoGenerate.parse([
            "a mismatched request",
            "--quality", "draft",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "video_quality_model_mismatch" })
    }

    func testVideoGenerateSplitDistilledPreflightReportsVideoOnlyContract() throws {
        let modelRoot = try makeValidSplitDistilledModelRoot()
        let output = makeTempOutput(name: "draft.mp4")
        let timingsOutput = makeTempOutput(name: "draft-timings.json")
        let cmd = try VideoGenerate.parse([
            "a fox runs across snow",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--timings",
            "--timings-output", timingsOutput.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "ltx23_distilled_split")
        XCTAssertEqual(envelope.result.plan.variant, "distilled")
        XCTAssertFalse(envelope.result.plan.writesAudio)
        XCTAssertEqual(envelope.request.timings, true)
        XCTAssertEqual(envelope.request.timingsOutput, timingsOutput.path)
        XCTAssertFalse(envelope.diagnostics.contains { $0.id == "timings_lane_unsupported" })
    }

    func testVideoGenerateLegacyDistilledPreflightBlocksPhaseTimings() throws {
        let modelRoot = try makeValidLTXModelRoot()
        let output = makeTempOutput(name: "draft.mp4")
        let cmd = try VideoGenerate.parse([
            "a fox runs across snow",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--timings",
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "timings_lane_unsupported" })
    }

    func testVideoGenerateA2VidPreflightBlocksIncompatibleManagedModel() throws {
        let sourceAudio = try makeTempFile(name: "song.wav")
        let output = makeTempOutput(name: "shot.mp4")
        let cmd = try VideoGenerate.parse([
            "a kinetic live performance",
            "--model", ModelResolver.ModelID.wan22TI2V5BMLX.rawValue,
            "--audio", sourceAudio.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "audio_model_incompatible" })
    }

    func testNearestLTXFrameCountUsesClosestLegalFrameCount() {
        XCTAssertEqual(nearestLTXFrameCount(duration: 15, fps: 24), 361)
        XCTAssertEqual(nearestLTXFrameCount(duration: 5, fps: 24), 121)
        XCTAssertEqual(nearestLTXFrameCount(duration: 15, fps: 8), 121)
        XCTAssertEqual(nearestLTXFrameCount(duration: 5, fps: 23.976), 121)
    }

    func testVideoGeneratePreservesFractionalLTXFrameRateInPreflight() throws {
        let modelRoot = try makeValidLTX25ModelRoot()
        let output = makeTempOutput(name: "fractional-fps.mp4")
        let command = try VideoGenerate.parse([
            "a precisely timed shot",
            "--model-root", modelRoot.path,
            "--fps", "23.976",
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = command.makePreflightEnvelope(outputURL: output)
        XCTAssertEqual(command.fps, 23.976, accuracy: 1e-9)
        XCTAssertEqual(envelope.request.fps, 23.976, accuracy: 1e-9)
        XCTAssertEqual(envelope.result.plan.fps, 23.976, accuracy: 1e-9)
        XCTAssertNil(envelope.request.numFrames)
        XCTAssertEqual(envelope.request.autoDuration ?? [], [1, 20])
        XCTAssertEqual(envelope.result.plan.autoDuration ?? [], [1, 20])
        XCTAssertNil(envelope.result.plan.resolvedNumFrames)
    }

    func testNearestWanFrameCountUsesFourFrameLatentCadence() {
        XCTAssertEqual(nearestWanFrameCount(duration: 1, fps: 24), 25)
        XCTAssertEqual(nearestWanFrameCount(duration: 0.5, fps: 24), 13)
        XCTAssertEqual(nearestWanFrameCount(duration: 0.1, fps: 24), 5)
    }

    func testVideoGeneratePreflightReportsResolvedPlan() throws {
        let modelRoot = try makeValidLTXModelRoot()
        let sourceImage = try makeTempFile(name: "start.png")
        let endImage = try makeTempFile(name: "end.png")
        let output = makeTempOutput(name: "clip.mp4")
        let cmd = try VideoGenerate.parse([
            "a flower opens from bud to bloom",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--width", "1025",
            "--height", "578",
            "--num-frames", "66",
            "--image", sourceImage.path,
            "--end-image", endImage.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.command, ["video", "generate"])
        XCTAssertEqual(envelope.mode, .preflight)
        XCTAssertEqual(envelope.result.model.kind, "model_root")
        XCTAssertTrue(envelope.result.model.installed)
        XCTAssertEqual(envelope.result.output.path, output.path)
        XCTAssertEqual(envelope.result.inputs.mode, "directed_image_to_video")
        XCTAssertEqual(envelope.result.plan.resolvedWidth, 1024)
        XCTAssertEqual(envelope.result.plan.resolvedHeight, 576)
        XCTAssertEqual(envelope.result.plan.resolvedNumFrames, 65)
        XCTAssertEqual(envelope.result.plan.seed, 42)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "dimensions_will_be_adjusted" })
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "num_frames_will_be_adjusted" })
        XCTAssertTrue(envelope.actions.contains { $0.id == "start-video-generation" && $0.enabled })

        let encoded = try StructuredRunOutput.encode(envelope)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(VideoGenerationPreflightEnvelope.self, from: Data(encoded.utf8))
        XCTAssertEqual(decoded, envelope)
    }

    func testVideoGeneratePreflightBlocksMissingSourceImage() throws {
        let modelRoot = try makeValidLTXModelRoot()
        let output = makeTempOutput(name: "clip.mp4")
        let missingImage = makeTempOutput(name: "missing.png")
        let cmd = try VideoGenerate.parse([
            "woman walking in neon rain",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--image", missingImage.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "source_image_missing" })
        XCTAssertTrue(envelope.actions.contains { $0.id == "start-video-generation" && !$0.enabled })
    }

    func testVideoGeneratePreflightBlocksEndImageWithoutSourceImage() throws {
        let modelRoot = try makeValidLTXModelRoot()
        let endImage = try makeTempFile(name: "end.png")
        let output = makeTempOutput(name: "clip.mp4")
        let cmd = try VideoGenerate.parse([
            "a car drives from dawn into sunset",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--end-image", endImage.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "end_image_requires_source_image" })
    }

    func testVideoGeneratePreflightWarnsForUnifiedAVNon24FPS() throws {
        let modelRoot = try makeValidLTXModelRoot()
        let output = makeTempOutput(name: "clip.mp4")
        let cmd = try VideoGenerate.parse([
            "dialogue with background music",
            "--variant", "unified-av",
            "--fps", "8",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .warning)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "unified_av_fps_unusual" })
        XCTAssertTrue(envelope.actions.contains { $0.id == "start-video-generation" && $0.enabled })
    }

    func testVideoExportLatentsParsesOverrides() throws {
        let cmd = try VideoExportLatents.parse([
            "a neon city skyline",
            "--model-root", "/tmp/ltx",
            "--output", "/tmp/out.safetensors",
            "--width", "1024",
            "--height", "576",
            "--num-frames", "33",
            "--seed", "7",
        ])

        XCTAssertEqual(cmd.prompt, "a neon city skyline")
        XCTAssertEqual(cmd.modelRoot, "/tmp/ltx")
        XCTAssertEqual(cmd.output, "/tmp/out.safetensors")
        XCTAssertEqual(cmd.width, 1024)
        XCTAssertEqual(cmd.height, 576)
        XCTAssertEqual(cmd.numFrames, 33)
        XCTAssertEqual(cmd.seed, 7)
    }

    func testValidateNativeModelRootRejectsMissingTokenizerDirectory() throws {
        let rootURL = try makeTempDirectory()
        try createFile(rootURL.appendingPathComponent("text_encoder/config.json"))
        try createFile(rootURL.appendingPathComponent("text_encoder/model.safetensors.index.json"))
        try createFile(rootURL.appendingPathComponent("ltx-2-19b-distilled.safetensors"))
        try createFile(rootURL.appendingPathComponent("ltx-2-spatial-upscaler-x2-1.0.safetensors"))

        XCTAssertThrowsError(try validateNativeModelRoot(rootURL))
    }

    func testValidateNativeModelRootAcceptsExpectedLayout() throws {
        let rootURL = try makeTempDirectory()
        try createFile(rootURL.appendingPathComponent("text_encoder/config.json"))
        try createFile(rootURL.appendingPathComponent("text_encoder/model.safetensors.index.json"))
        try FileManager.default.createDirectory(
            at: rootURL.appendingPathComponent("tokenizer", isDirectory: true),
            withIntermediateDirectories: true
        )
        try createFile(rootURL.appendingPathComponent("ltx-2-19b-distilled.safetensors"))
        try createFile(rootURL.appendingPathComponent("ltx-2-spatial-upscaler-x2-1.0.safetensors"))

        XCTAssertNoThrow(try validateNativeModelRoot(rootURL))
    }

    func testValidateNativeModelRootAcceptsFullLTX23Layout() throws {
        XCTAssertNoThrow(try validateNativeModelRoot(makeValidFullModelRoot()))
    }

    func testValidateNativeModelRootAcceptsCompatibleA2VidLayoutForFinalVideo() throws {
        XCTAssertNoThrow(try validateNativeModelRoot(makeValidA2VidModelRoot()))
    }

    func testValidateNativeModelRootAcceptsOfficialLTX25Layout() throws {
        XCTAssertNoThrow(try validateNativeModelRoot(makeValidLTX25ModelRoot()))
    }

    func testValidateNativeAudioToVideoModelRootAcceptsOfficialFullLTX25Layout() throws {
        XCTAssertNoThrow(try validateNativeAudioToVideoModelRoot(makeValidLTX25FullModelRoot()))
    }

    func testWanPreflightUsesNativeSpatialAndTemporalGeometry() throws {
        let modelRoot = try makeValidWanModelRoot()
        let sourceImage = try makeTempFile(name: "start.png")
        let output = makeTempOutput(name: "clip.mp4")
        let cmd = try VideoGenerate.parse([
            "the camera walks forward",
            "--model-root", modelRoot.path,
            "--output", output.path,
            "--width", "1057",
            "--height", "577",
            "--num-frames", "18",
            "--image", sourceImage.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            outputURL: output,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.result.model.layout, "wan22_ti2v_mlx")
        XCTAssertEqual(envelope.result.plan.variant, "wan22-ti2v")
        XCTAssertEqual(envelope.result.plan.resolvedWidth, 1_056)
        XCTAssertEqual(envelope.result.plan.resolvedHeight, 576)
        XCTAssertEqual(envelope.result.plan.resolvedNumFrames, 17)
        XCTAssertFalse(envelope.result.plan.writesAudio)
        let settings = cmd.makeGenerationOptions(outputURL: output)
        let native = try VideoGenerationPlan(options: settings, profile: .wan).wanOptions(sourceImageURL: sourceImage)
        XCTAssertEqual(native.width, 1056)
        XCTAssertEqual(native.height, 576)
        XCTAssertEqual(native.numFrames, 17)
        XCTAssertEqual(native.steps, 40)
        XCTAssertEqual(native.fps, 24)
        XCTAssertEqual(native.seed, 42)
    }

    func testSharedVideoPlanPreservesLTXRecipesAndNativeRequests() throws {
        let cases: [([String], VideoGenerationModelProfile, Int, Int, Int, Float, Float)] = [
            ([], .ltx25Distilled, 1536, 1024, 10, 0, 1),
            (["--quality", "final"], .ltx25Full, 1536, 1024, 10, 0, 1),
            (["--model", "video-ltx23-av-mlx"], .ltx23Distilled, 768, 512, 42, 0, 1),
            (["--model", "video-ltx25-distilled-bf16"], .ltx25Distilled, 1536, 1024, 10, 0, 1),
            (["--ltx-preset", "hq"], .ltx25Full, 1920, 1088, 10, 0.25, 0.5),
            (["--ltx-pipeline", "dev-one-stage"], .ltx25Full, 768, 512, 10, 0, 0),
            (["--dfr"], .ltx25Full, 1536, 1024, 10, 0, 0),
        ]
        for (arguments, profile, width, height, seed, stage1, stage2) in cases {
            let command = try VideoGenerate.parse(["A boat on calm water.", "--num-frames", "25"] + arguments)
            let output = makeTempOutput(name: "planned.mp4")
            let settings = command.makeGenerationOptions(outputURL: output)
            let plan = try VideoGenerationPlan(options: settings, profile: profile)
            let preparation = try VideoGenerationLTXPreparation(options: settings, profile: profile, loras: [])
            let request = VideoGenerationLTXRequest(plan: plan, preparation: preparation, prompt: settings.prompt)
            let native = request.unifiedOptions()
            let preview = command.makePreflightEnvelope(outputURL: output).result.plan
            XCTAssertEqual(native.width, width, "\(arguments)")
            XCTAssertEqual(native.height, height)
            XCTAssertEqual(native.seed, seed)
            XCTAssertEqual(native.numFrames, 25)
            XCTAssertEqual(native.distilledLoRAStrengthStage1, stage1)
            XCTAssertEqual(native.distilledLoRAStrengthStage2, stage2)
            XCTAssertEqual(preview.resolvedWidth, native.width)
            XCTAssertEqual(preview.resolvedHeight, native.height)
            XCTAssertEqual(preview.resolvedNumFrames, native.numFrames)
            XCTAssertEqual(preview.seed, native.seed)
            if arguments.contains("hq") {
                XCTAssertEqual(native.inferenceSteps, 15)
                XCTAssertEqual(native.sampler.mode, .res2s)
                XCTAssertEqual(native.sampler.noiseSeedOffset, -1)
                XCTAssertEqual(native.sampler.substepNoiseSeedOffset, 9999)
                XCTAssertEqual(native.videoGuidance.spatioTemporalScale, 0)
                XCTAssertEqual(native.videoGuidance.rescale, 0.45)
                XCTAssertEqual(native.audioGuidance.rescale, 1)
                XCTAssertTrue(native.videoGuidance.spatioTemporalBlocks.isEmpty)
            }
        }
    }

    func testSharedVideoPlanRejectsUnrepresentableDurationBeforeSideEffects() async throws {
        for value in ["inf", "nan", "1e308"] {
            let output = makeTempOutput(name: "must-not-create/result.mp4")
            let command = try VideoGenerate.parse([
                "A boat on calm water.", "--duration", value,
                "--model-root", output.appendingPathComponent("missing-model").path,
                "--output", output.path,
            ])
            let envelope = command.makePreflightEnvelope(outputURL: output)
            XCTAssertEqual(envelope.status, .blocked)
            XCTAssertTrue(envelope.diagnostics.contains { ["duration_invalid", "frame_count_overflow"].contains($0.id) })
            XCTAssertNil(envelope.result.plan.resolvedNumFrames)
            XCTAssertNoThrow(try VideoGenerate.encodePreflight(envelope))
            do {
                try await command.run()
                XCTFail("Unrepresentable duration should fail before model resolution")
            } catch {
                XCTAssertTrue("\(error) \(error.localizedDescription)".contains("duration"), error.localizedDescription)
            }
            XCTAssertFalse(FileManager.default.fileExists(atPath: output.deletingLastPathComponent().path))
        }
    }

    func testInvalidAutomaticDurationNeverConstructsUncheckedDurationRange() throws {
        for range in [["0", "1"], ["4", "2"], ["nan", "2"], ["1", "inf"], ["1", "1e308"]] {
            let command = try VideoGenerate.parse(["A boat on calm water.", "--auto-duration"] + range)
            let envelope = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "invalid-auto.mp4"))
            XCTAssertEqual(envelope.status, .blocked)
            XCTAssertTrue(envelope.diagnostics.contains { ["auto_duration_invalid", "frame_count_overflow"].contains($0.id) })
            XCTAssertNoThrow(try VideoGenerate.encodePreflight(envelope))
        }
    }

    func testVideoDurationDiagnosticPreservesFractionalFPS() throws {
        let command = try VideoGenerate.parse(["A boat on calm water.", "--duration", "5", "--fps", "23.976"])
        let envelope = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "fractional.mp4"))
        let diagnostic = try XCTUnwrap(envelope.diagnostics.first { $0.id == "duration_resolved_to_frame_count" })
        XCTAssertTrue(diagnostic.message.contains("121 frames at 23.976 fps"), diagnostic.message)
    }

    func testSharedVideoValidationReportsGenerationOnlyConflictsInPreflight() throws {
        let cases: [([String], String)] = [
            (["--steps", "0"], "steps_invalid"),
            (["--shift", "0"], "shift_invalid"),
            (["--ltx-preset", "hq", "--ltx-pipeline", "dev-one-stage"], "hq_pipeline_conflict"),
            (["--temporal-upsample-rounds", "1"], "dfr_controls_without_dfr"),
            (["--ltx-stage-2-sigmas", "0.5", "0.8", "0"], "ltx_sigma_schedule_invalid"),
        ]
        for (arguments, expectedID) in cases {
            let command = try VideoGenerate.parse(["A boat on calm water."] + arguments)
            let envelope = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "invalid.mp4"))
            XCTAssertEqual(envelope.status, .blocked)
            XCTAssertTrue(envelope.diagnostics.contains { $0.id == expectedID }, "\(arguments): \(envelope.diagnostics)")
        }
    }

    func testHDRPreflightPreservesNativeICLoRACanvasAndReferenceScale() throws {
        struct Header: Encodable { let __metadata__: [String: String] }
        let header = try JSONEncoder().encode(Header(__metadata__: ["hdr_transform": "logc3", "reference_downscale_factor": "2"]))
        var length = UInt64(header.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(header)
        let lora = try makeTempDirectory().appendingPathComponent("hdr.safetensors")
        try data.write(to: lora)
        let reference = try makeTempFile(name: "reference.mp4")
        let modelRoot = try makeValidLTX25ModelRoot()
        let command = try VideoGenerate.parse([
            "Preserve the lighting.", "--model-root", modelRoot.path,
            "--width", "1057", "--height", "577", "--num-frames", "17",
            "--lora", lora.path, "--video-conditioning", reference.path,
        ])
        let output = makeTempOutput(name: "hdr.mp4")
        let settings = command.makeGenerationOptions(outputURL: output)
        let preparation = try VideoGenerationLTXPreparation(options: settings, profile: .ltx25Distilled, loras: [.init(url: lora)])
        let plan = try VideoGenerationPlan(options: settings, profile: .ltx25Distilled, preparation: preparation)
        let preview = command.makePreflightEnvelope(outputURL: output)
        XCTAssertEqual(preview.status, .ok, "\(preview.diagnostics)")
        XCTAssertEqual(preview.result.plan.resolvedWidth, 1057)
        XCTAssertEqual(preview.result.plan.resolvedHeight, 577)
        XCTAssertEqual(plan.width, 1057)
        XCTAssertEqual(plan.height, 577)
        XCTAssertEqual(preparation.referenceDownscaleFactor, 2)
        XCTAssertEqual(preparation.hdrTransfer, .logC3)
    }

    func testTimedImageArgumentPreservesStrengthWhenCRFIsPresent() throws {
        let image = try makeTempFile(name: "guide.png")
        let command = try VideoGenerate.parse([
            "A boat on calm water.", "--image-conditioning", "8:\(image.path):0.4:18",
        ])
        let options = command.makeGenerationOptions(outputURL: makeTempOutput(name: "guide.mp4"))
        let guides = try VideoGenerationArgumentParser(options: options).parseLTXImageConditionings()
        XCTAssertEqual(guides.count, 1)
        XCTAssertEqual(guides.first?.strength, 0.4)
        XCTAssertEqual(guides.first?.crf, 18)
    }

    func testH3PreflightUsesNativeFastH3ConditioningValidation() throws {
        let image = try makeTempFile(name: "frame.png")
        let command = try VideoGenerate.parse([
            "A boat on calm water.", "--model", "video-minimax-h3-fasth3-vsa-datafree-mlx",
            "--num-frames", "22", "--image", image.path,
        ])
        let envelope = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "h3.mp4"))
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "h3_generation_options_invalid" && $0.message.contains("text-to-audio/video only") })
        XCTAssertNil(envelope.result.plan.resolvedSteps)
    }

    func testSharedA2VidRequestPreservesLTX25DefaultsAndAudioWindow() throws {
        let command = try VideoGenerate.parse([
            "A boat on calm water.", "--model", "video-ltx25-full-bf16",
            "--audio", "/tmp/source.wav", "--audio-start-time", "2.5", "--audio-max-duration", "3",
        ])
        let settings = command.makeGenerationOptions(outputURL: makeTempOutput(name: "a2v.mp4"))
        let plan = try VideoGenerationPlan(options: settings, profile: .ltx25Full)
        let preparation = try VideoGenerationLTXPreparation(options: settings, profile: .ltx25Full, loras: [])
        let native = VideoGenerationLTXRequest(plan: plan, preparation: preparation, prompt: settings.prompt)
            .audioToVideoOptions(audioURL: URL(fileURLWithPath: "/tmp/source.wav"))
        XCTAssertEqual(native.numFrames, 121)
        XCTAssertEqual(native.seed, 10)
        XCTAssertEqual(native.audioStartTime, 2.5)
        XCTAssertEqual(native.audioMaxDuration, 3)
        XCTAssertEqual(native.inferenceSteps, 30)
        XCTAssertNil(plan.autoDuration)
    }

    private func makeTempDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("VideoCommandTests.\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        temporaryDirectories.append(directory)
        return directory
    }

    private func createFile(_ url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let data = Data("fixture".utf8)
        try data.write(to: url)
    }

    private func makeValidLTXModelRoot() throws -> URL {
        let rootURL = try makeTempDirectory()
        try createFile(rootURL.appendingPathComponent("text_encoder/config.json"))
        try createFile(rootURL.appendingPathComponent("text_encoder/model.safetensors.index.json"))
        try FileManager.default.createDirectory(
            at: rootURL.appendingPathComponent("tokenizer", isDirectory: true),
            withIntermediateDirectories: true
        )
        try createFile(rootURL.appendingPathComponent("ltx-2-19b-distilled.safetensors"))
        try createFile(rootURL.appendingPathComponent("ltx-2-spatial-upscaler-x2-1.0.safetensors"))
        return rootURL
    }

    private func makeValidA2VidModelRoot() throws -> URL {
        let rootURL = try makeTempDirectory()
        for name in [
            "split_model.json",
            "config.json",
            "connector.safetensors",
            "transformer-dev.safetensors",
            "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "audio_vae.safetensors",
            "spatial_upscaler_x2_v1_1.safetensors",
        ] {
            try createFile(rootURL.appendingPathComponent(name))
        }
        return rootURL
    }

    private func makeValidSplitDistilledModelRoot() throws -> URL {
        let rootURL = try makeTempDirectory()
        for name in [
            "split_model.json",
            "transformer-distilled.safetensors",
            "vae_decoder.safetensors",
            "spatial_upscaler_x2_v1_1.safetensors",
        ] {
            try createFile(rootURL.appendingPathComponent(name))
        }
        try Data(#"{"model_version":"2.3"}"#.utf8).write(
            to: rootURL.appendingPathComponent("config.json")
        )
        return rootURL
    }

    private func makeValidFullModelRoot() throws -> URL {
        let rootURL = try makeValidA2VidModelRoot()
        try createFile(rootURL.appendingPathComponent("vocoder.safetensors"))
        return rootURL
    }

    private func makeValidLTX25ModelRoot() throws -> URL {
        let rootURL = try makeTempDirectory()
        for relativePath in LTX25Resources.requiredRelativePaths {
            try createFile(rootURL.appendingPathComponent(relativePath))
        }
        try createFile(rootURL.appendingPathComponent(LTX25Resources.textEncoderRelativePath))
        return rootURL
    }

    private func makeValidLTX25FullModelRoot() throws -> URL {
        let rootURL = try makeTempDirectory()
        for relativePath in LTX25Resources.fullRequiredRelativePaths {
            try createFile(rootURL.appendingPathComponent(relativePath))
        }
        return rootURL
    }

    private func makeValidWanModelRoot() throws -> URL {
        let rootURL = try makeTempDirectory()
        let config = """
        {
          "model_type": "ti2v",
          "model_version": "2.2",
          "patch_size": [1, 2, 2],
          "text_len": 512,
          "in_dim": 48,
          "dim": 3072,
          "ffn_dim": 14336,
          "text_dim": 4096,
          "out_dim": 48,
          "num_heads": 24,
          "num_layers": 30,
          "vae_stride": [4, 16, 16],
          "vae_z_dim": 48,
          "sample_shift": 5.0,
          "sample_steps": 40,
          "sample_guide_scale": 5.0,
          "sample_fps": 24,
          "frame_num": 81,
          "max_area": 901120
        }
        """
        try Data(config.utf8).write(to: rootURL.appendingPathComponent("config.json"))
        for name in ["model.safetensors", "t5_encoder.safetensors", "tokenizer.json", "vae.safetensors"] {
            try createFile(rootURL.appendingPathComponent(name))
        }
        return rootURL
    }

    private func makeTempFile(name: String) throws -> URL {
        let directory = try makeTempDirectory()
        let url = directory.appendingPathComponent(name)
        try createFile(url)
        return url
    }

    /// Every `video generate` flag is either replayed by the preflight action
    /// argv or listed as a preflight-only flag, so adding a flag to the command
    /// without adding it to `generationActionArguments` fails here.
    func testPreflightActionReplaysEveryGenerationFlag() throws {
        let output = makeTempOutput(name: "argv-round-trip.mp4")
        let ltxArguments = [
            "a fox crosses a creek",
            "--model", ModelResolver.ModelID.ltxVideo25FullBF16.rawValue,
            "--quality", "final", "--output-mode", "audio-video", "--variant", "unified-av",
            "--width", "1024", "--height", "576", "--num-frames", "97", "--duration", "4",
            "--auto-duration", "2", "6", "--fps", "25", "--seed", "7", "--steps", "12",
            "--guidance-scale", "4.5", "--shift", "3",
            "--video-decoder", "diffusion", "--ltx-transformer-execution", "compiled",
            "--ltx-guidance-projection-cache", "enabled", "--ltx-teacache",
            "--ltx-teacache-threshold", "0.15", "--ltx-teacache-calibration-output", "/tmp/teacache.json",
            "--hdr", "acescg", "--hdr-transfer", "logc3", "--high-quality-hdr",
            "--text-embeddings", "/tmp/embeddings.safetensors",
            "--spatial-tile", "512", "--spatial-overlap", "128", "--skip-mp4",
            "--negative-prompt", "blurry", "--enhance-prompt",
            "--prompt-enhancer-model", "vision-chat-gemma4-12b", "--prompt-enhancer-model-root", "/tmp/gemma4",
            "--audio", "/tmp/source.wav", "--audio-start-time", "1.5", "--audio-max-duration", "3",
            "--a2v-guidance-scale", "2", "--video-cfg-guidance-scale", "4",
            "--audio-cfg-guidance-scale", "6", "--v2a-guidance-scale", "2.5", "--a2v-steps", "20",
            "--ltx-preset", "hq", "--ltx-pipeline", "keyframe-interpolation", "--ltx-sampler", "res2s",
            "--ltx-sigmas", "1", "0.5", "0", "--ltx-stage-2-sigmas", "0.9", "0.3", "0",
            "--distilled-lora-strength-stage-1", "0.2", "--distilled-lora-strength-stage-2", "0.6",
            "--ltx-sampler-eta", "0.3",
            "--video-stg-scale", "1.5", "--video-guidance-rescale", "0.5",
            "--video-stg-block", "3", "--video-stg-block", "5", "--video-guidance-skip-step", "2",
            "--audio-stg-scale", "1.2", "--audio-guidance-rescale", "0.4",
            "--audio-stg-block", "4", "--audio-guidance-skip-step", "1",
            "--no-res2s-bong-math", "--res2s-bong-max-iterations", "50", "--gradient-estimation-gamma", "1.5",
            "--image", "/tmp/start.png", "--image-strength", "0.8",
            "--end-image", "/tmp/end.png", "--end-image-strength", "0.7",
            "--image-conditioning", "/tmp/mid.png:8:0.5",
            "--num-generated-keyframes", "2", "--generated-keyframe", "8", "--generated-keyframe", "16",
            "--lora", "/tmp/style.safetensors:0.8",
            "--video-conditioning", "/tmp/reference.mp4:0.5", "--conditioning-attention-strength", "0.9",
            "--conditioning-attention-mask", "/tmp/mask.png", "--skip-stage-2",
            "--reference-downscale-factor", "2", "--reference-temporal-scale-factor", "4",
            "--dfr", "--temporal-upsample-rounds", "1", "--detailing-lora", "/tmp/detail.safetensors",
            "--detailing-reference-downscale-factor", "3",
            "--timings", "--timings-output", "/tmp/timings.json", "--quiet",
        ]
        let h3Arguments = [
            "a lantern festival",
            "--model", ModelResolver.ModelID.miniMaxH3Ref2VAMLX.rawValue, "--model-root", "/tmp/h3-root",
            "--width", "768", "--height", "512", "--fps", "24", "--seed", "3",
            "--h3-weight-mode", "resident-bf16", "--h3-acceleration", "maximum",
            "--h3-render-width", "512", "--h3-render-height", "320",
            "--h3-adapter", "/tmp/adapter.safetensors", "--h3-adapter-strength", "0.5",
            "--h3-frame", "image:/tmp/first.png", "--h3-window-frames", "49", "--h3-window-overlap", "9",
            "--reference", "image:/tmp/reference.png", "--reference", "audio:/tmp/reference.wav",
        ]

        let helpFlags = Set(Self.flags(in: VideoGenerate.helpMessage()))
        var exercised = Set<String>()
        for arguments in [ltxArguments, h3Arguments] {
            let command = try VideoGenerate.parse(arguments)
            let argv = command.generationActionArguments(outputURL: output)
            XCTAssertEqual(Array(argv.prefix(3)), ["mere.run", "video", "generate"])
            for flag in argv.filter({ $0.hasPrefix("--") }) {
                XCTAssertTrue(helpFlags.contains(flag), "\(flag) is not a video generate flag")
            }
            let replay = try VideoGenerate.parse(Array(argv.dropFirst(3)))
            XCTAssertEqual(
                replay.makeGenerationOptions(outputURL: output),
                command.makeGenerationOptions(outputURL: output),
                "The preflight action must rerun the generation that was preflighted"
            )
            XCTAssertEqual(replay.quiet, command.quiet)
            exercised.formUnion(arguments.filter { $0.hasPrefix("--") })
        }

        let preflightOnly: Set<String> = [
            "--help", "--output", "--preflight", "--json",
            "--\(CLIGenerationProgressPrinter.flagName)", "--\(RunReceipt.flagName)",
        ]
        XCTAssertEqual(
            helpFlags.subtracting(exercised).subtracting(preflightOnly), [],
            "Add new video generate flags to this round trip and to generationActionArguments"
        )
    }

    func testPreflightEchoesLTXCacheAndWanGuidanceSettings() throws {
        let command = try VideoGenerate.parse([
            "harbor",
            "--ltx-transformer-execution", "compiled", "--ltx-guidance-projection-cache", "enabled",
            "--ltx-teacache", "--ltx-teacache-threshold", "0.15",
            "--ltx-teacache-calibration-output", "/tmp/teacache.json",
            "--guidance-scale", "4.5", "--shift", "3",
        ])
        let envelope = command.makePreflightEnvelope(outputURL: makeTempOutput(name: "cache-echo.mp4"))
        XCTAssertEqual(envelope.request.ltxTransformerExecution, "compiled")
        XCTAssertEqual(envelope.request.ltxGuidanceProjectionCache, "enabled")
        XCTAssertEqual(envelope.request.ltxTeaCache, true)
        XCTAssertEqual(envelope.request.ltxTeaCacheThreshold, 0.15)
        XCTAssertEqual(envelope.request.ltxTeaCacheCalibrationOutput, "/tmp/teacache.json")
        XCTAssertEqual(envelope.request.guidanceScale, 4.5)
        XCTAssertEqual(envelope.request.shift, 3)
        let argv = envelope.actions.first { $0.id == "start-video-generation" }?.command?.argv ?? []
        for flag in [
            "--ltx-transformer-execution", "--ltx-guidance-projection-cache", "--ltx-teacache",
            "--ltx-teacache-threshold", "--ltx-teacache-calibration-output", "--guidance-scale", "--shift",
        ] {
            XCTAssertTrue(argv.contains(flag), "\(flag) is missing from the start-video-generation action")
        }

        let defaults = try VideoGenerate.parse(["harbor"])
            .makePreflightEnvelope(outputURL: makeTempOutput(name: "cache-echo-defaults.mp4"))
        XCTAssertNil(defaults.request.ltxTransformerExecution)
        XCTAssertNil(defaults.request.ltxGuidanceProjectionCache)
        XCTAssertNil(defaults.request.ltxTeaCache)
        XCTAssertNil(defaults.request.ltxTeaCacheThreshold)
        XCTAssertNil(defaults.request.ltxTeaCacheCalibrationOutput)
        XCTAssertNil(defaults.request.guidanceScale)
        XCTAssertNil(defaults.request.shift)
    }

    private static func flags(in help: String) -> [String] {
        help.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "-" })
            .map(String.init)
            .filter { $0.hasPrefix("--") && $0.count > 2 }
    }

    private func makeTempOutput(name: String) -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("VideoCommandTests.\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        temporaryDirectories.append(directory)
        return directory.appendingPathComponent(name)
    }
}
