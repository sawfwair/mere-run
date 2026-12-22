import Foundation

public enum MereRunCapabilityCatalog {
    public static let schemaVersion = 1

    /// The `--progress-json` stderr event shape, one JSON object per line.
    /// `step` is 0-based while a stage is in progress; every determinate stage
    /// ends with exactly one event whose `step == total_steps`, written when
    /// the stage completes or at the end of the run at the latest.
    /// `total_steps == 0` marks an indeterminate stage (token streaming with no
    /// known length) that carries no terminal event.
    public static let progressEventExample =
        #"{"event":"progress","stage":"denoising","step":2,"total_steps":4}"#

    /// The `--receipt` final stdout line. The first output is the primary
    /// artifact; sidecars follow with a `role`. It is printed only after a
    /// successful run, so `exit` is always `0`; `--receipt` is rejected
    /// together with `--preflight` or `--dry-run`, which produce no result.
    public static let resultReceiptExample =
        #"{"event":"result","exit":0,"outputs":[{"kind":"image","path":"/abs/out.png"}]}"#

    /// Capability ids whose commands print the `--receipt` line.
    public static let receiptCapabilityIDs: [String] = [
        "image.generate", "image.decompose", "video.generate", "music.generate", "sfx.generate",
        "speech.synthesize", "speech.transcribe",
        "vision.ground", "vision.segment", "vision.track", "vision.depth"
    ]

    /// Capability ids whose commands stream `--progress-json` events.
    public static let progressJSONCapabilityIDs: [String] = [
        "image.generate", "image.decompose", "video.generate", "music.generate", "sfx.generate", "speech.synthesize"
    ]

    public static let document = MereRunCapabilityDocument(
        schemaVersion: schemaVersion,
        commands: [
            textChat,
            textCode,
            textEmbed,
            textAnonymize,
            textDecide,
            textClassify,
            textExtract,
            textTrainLoRA,
            imageGenerate,
            imageUpscale,
            imageDecompose,
            imageTrainLoRA,
            imageValidate,
            imageDatasetDiscover,
            imageRunPlan,
            imageVisualizeRun,
            imageReconstruct3D,
            imageReconstruct3DTrellis2,
            imageReconstruct3DMultiview,
            visionImageTo3DIdol,
            visionImageTo3DFLiTo,
            visionEmbed,
            visionInspect,
            visionCaption,
            visionOCR,
            visionVectorize,
            visionGround,
            visionSegment,
            visionTrack,
            visionTrackLive,
            visionWatch,
            visionFaceDetect,
            visionFaceEmbed,
            visionFaceCompare,
            visionFaceBatch,
            visionPose,
            visionFlow,
            visionDepth,
            visionDepthVideo,
            visionGeometry,
            visionGeometryMultiview,
            audioEnhance,
            audioEdit,
            audioGenerate,
            musicGenerate,
            musicAccompany,
            musicACE,
            musicACEServe,
            musicACEExamples,
            musicAnalyze,
            musicTranscribe,
            musicSeparate,
            musicRealtime,
            musicTrainAdapter,
            musicServe,
            videoGenerate,
            videoRetake,
            videoDubIt,
            videoAnimate,
            videoCosmos3,
            videoPrepareMasks,
            videoExportLatents,
            videoSession,
            adapterList,
            adapterPull,
            runList,
            runInspect,
            runWatch,
            runFetch,
            runCancel,
            runRetry,
            evaluationPackValidate,
            evaluationRun,
            evaluationPromote,
            worldServe,
            visionServe,
            status,
            gate,
            modelStorage,
            modelLocationList,
            modelLocationAdd,
            modelLocationRemove,
            modelLocationBind,
            modelLocationUnbind,
            modelGarbageCollect,
            modelRuntimeGet,
            modelRuntimeSet,
            setup,
            agentOnboard,
            agentStatus,
            agentInstallPi,
            agentStart,
            modelList,
            modelCapabilities,
            modelPull,
            modelInfo,
            modelRemove,
            modelRepairManifests,
            modelOptimize,
            modelBenchmarkQ36MTP,
            modelBenchmarkKolibriLogprobs,
            modelBenchmarkLagunaDFlash,
            modelBenchmarkParakeetCoreML,
            modelBenchmarkChat,
            modelBenchmarkCode,
            modelBenchmarkFused,
            modelBenchmarkFusedFixture,
            modelBenchmarkVLM,
            modelBenchmarkToolCalls,
            modelBenchmarkToolContinuations,
            modelBenchmarkGemma4KV,
            modelBenchmarkGemma4MTP,
            modelBenchmarkAPIWorkload,
            speechSynthesize,
            speechTranscribe,
            speechDiarize,
            speechDiarizeLive,
            speechProfileList,
            speechProfileCreate,
            speechProfileDelete,
            speechListen,
            speechConverse,
            speechRealtime,
            speechDecide,
            speechRoute,
            sfxGenerate,
            sfxVideoGenerate,
            sfxAEEncode,
            sfxAEDecode,
            sfxCLAPScore,
            sfxConditionText,
            pluginList,
            pluginInfo,
            pluginInstall,
            pluginDoctor,
            pluginRun,
            pluginRollback,
            openWebUIQuickstart,
            apiServe,
            guide,
            catalogResolve,
            configSet,
            configGet,
            configUnset,
            configList,
            configPath,
            geoFlood,
            geoFire,
            geoTessera,
            geoOlmoEarth
        ] + musicYuE2
    )

    public static func command(id: String) -> MereRunCommandCapability? {
        document.commands.first { $0.id == id }
    }

}
