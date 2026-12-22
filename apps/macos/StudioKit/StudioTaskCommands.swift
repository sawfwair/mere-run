import Foundation

extension CommandTemplateID {
    /// The one owning task; secondary entry points can share a command without changing its history identity.
    package var studioTask: StudioTask {
        switch self {
        case .imageGenerate, .imageUpscale: return .imageGenerate
        case .imageDecompose: return .imageDecompose
        case .imageValidate, .imageDatasetDiscover, .imageRunPlan: return .imageDatasets
        case .imageTrainLoRA, .imageVisualizeRun: return .imageTrain
        case .videoGenerate: return .videoGenerate
        case .videoRetake, .videoDubIt: return .videoEdit
        case .videoCosmos3: return .videoCosmos
        case .videoAnimate, .videoPrepareMasks, .videoExportLatents, .videoSession: return .videoSubjects
        case .musicGenerate, .musicACE, .musicACEExamples, .musicYue2Plan, .musicYue2Semantic, .musicYue2Synthesize, .musicYue2Decode, .musicYue2Inspect, .musicYue2Validate, .musicYue2Instrumentalize, .musicYue2Cover, .musicYue2Export, .musicYue2Batch: return .musicCompose
        case .musicAccompany: return .musicAccompany
        case .musicRealtime: return .musicRealtime
        case .musicAnalyze: return .musicAnalyze
        case .musicTranscribe, .musicYue2Transcribe: return .musicTranscribe
        case .musicSeparate: return .musicSeparate
        case .musicTrainAdapter: return .musicTrain
        case .sfxGenerate, .audioGenerate: return .soundGenerate
        case .sfxVideo: return .soundFoley
        case .sfxAEEncode, .sfxAEDecode, .sfxConditionText: return .soundLatents
        case .sfxClapScore: return .soundScore
        case .speechSynthesize: return .voiceSpeak
        case .speechProfileList, .speechProfileCreate, .speechProfileDelete: return .voiceVoices
        case .imageReconstruct3D, .imageReconstruct3DTrellis2, .imageReconstruct3DMultiview,
             .visionImageTo3DIdol, .visionImageTo3DFLiTo: return .threeDFromImage
        case .textChat: return .chatChat
        case .speechConverse: return .chatConversation
        case .textCode: return .chatCode
        case .textTrainLoRA: return .chatTrain
        case .visionInspect, .visionEmbed, .visionCaption, .visionVectorize, .visionWatch: return .visionRead
        case .visionOCR: return .visionDocument
        case .visionGround: return .visionFind
        case .visionSegment: return .visionSegment
        case .visionTrack: return .visionTrack
        case .visionDepth, .visionDepthVideo: return .visionDepth
        case .visionPose: return .visionPose
        case .visionFaceDetect, .visionFaceEmbed, .visionFaceCompare, .visionFaceBatch: return .visionFaces
        case .visionFlow: return .visionFlow
        case .visionGeometry, .visionGeometryMultiview: return .visionGeometry
        case .visionTrackLive: return .visionLive
        case .speechTranscribe, .speechDecide, .speechRoute: return .audioTranscribe
        case .speechDiarize: return .audioWhoSpoke
        case .speechRealtime: return .audioRealtime
        case .speechDiarizeLive: return .audioLive
        case .audioEnhance: return .audioEnhance
        case .audioEdit: return .voiceEdit
        case .speechListen: return .audioLive
        case .textEmbed: return .textEmbeddings
        case .textAnonymize: return .textAnonymize
        case .textDecide: return .textDecide
        case .textClassify: return .textClassify
        case .textExtract: return .textExtract
        case .geoFlood: return .earthFlood
        case .geoFire: return .earthFire
        case .geoTessera: return .earthTessera
        case .geoOlmoEarth: return .earthOlmoEarth
        case .modelList, .modelCapabilities, .modelPull, .modelInfo,
             .modelRemove, .modelStorage, .modelRuntimeGet, .modelRuntimeSet: return .modelsInstalled
        case .modelLocationList, .modelLocationAdd, .modelLocationRemove, .modelLocationBind,
             .modelLocationUnbind: return .modelsLocations
        case .modelRepairManifests, .modelOptimize, .modelGarbageCollect, .qualityGate: return .modelsHealth
        case .modelBenchmark, .modelBenchmarkLagunaDFlash, .modelBenchmarkKolibriLogprobs, .modelBenchmarkChat, .modelBenchmarkCode,
             .modelBenchmarkFused, .modelBenchmarkFusedFixture, .modelBenchmarkVLM, .modelBenchmarkToolCalls,
             .modelBenchmarkToolContinuations, .modelBenchmarkGemma4KV, .modelBenchmarkGemma4MTP,
             .modelBenchmarkParakeetCoreML, .modelBenchmarkAPIWorkload: return .modelsBenchmarks
        case .adapterList, .adapterPull: return .modelsAdapters
        case .worldServe: return .serverWorld
        case .apiServe, .openWebui,
             .statusSnapshot, .agentOnboard, .agentStatus, .agentInstallPi,
             .agentStart, .setup, .graphStudio, .nodeConsole,
             .custom: return .serverServing
        case .musicServe, .musicYue2Serve, .musicACEServe: return .serverMusic
        case .visionServe: return .serverVision
        case .runList, .runInspect, .runWatch, .runFetch,
             .runCancel, .runRetry, .evaluationPackValidate, .evaluationRun,
             .evaluationPromote: return .runsRuns
        case .pluginList, .pluginInstall, .pluginDoctor, .pluginInfo,
             .pluginRun, .pluginRollback: return .pluginsCatalog
        }
    }
}

extension StudioTask {
    package var commandTemplates: [CommandTemplate] {
        CommandCatalog.templates.filter { $0.id.studioTask == self && $0.externalURL == nil }
    }

    /// Whether this task runs `templateID`: one of its own variants. The feed and Stop read a
    /// row's task through this, so a run shows on the page that started it.
    package func runs(_ templateID: CommandTemplateID) -> Bool {
        variantTemplates.contains { $0.id == templateID }
    }
}

extension CommandTemplateID {
    /// The commands that run until stopped and that Studio starts in the `.service` lane.
    package var isResidentServer: Bool {
        switch self {
        case .apiServe, .visionServe, .musicServe, .musicYue2Serve, .musicACEServe, .worldServe: return true
        default: return false
        }
    }
}
