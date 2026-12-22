import Foundation
import MereRunContract
import UniformTypeIdentifiers

package enum StudioMode: String, CaseIterable, Codable, Identifiable {
    case createImage
    case chat
    case code
    case speak
    case listen
    case readImage
    case findObjects
    case segment
    case track
    case music
    case video
    case sfx

    package var id: String { rawValue }

    /// Chat and Code are multi-turn conversations; every other mode is a single-shot run.
    package var isConversational: Bool {
        self == .chat || self == .code
    }

    package var title: String {
        switch self {
        case .createImage: return "Create image"
        case .chat: return "Chat"
        case .code: return "Code"
        case .speak: return "Speak"
        case .listen: return "Listen"
        case .readImage: return "Read image"
        case .findObjects: return "Find"
        case .segment: return "Segment"
        case .track: return "Track"
        case .music: return "Music"
        case .video: return "Video"
        case .sfx: return "Sound FX"
        }
    }

    package var subtitle: String {
        switch self {
        case .createImage: return "Text or reference image to PNG"
        case .chat: return "Ask a local model"
        case .code: return "Draft code locally"
        case .speak: return "Text to natural speech"
        case .listen: return "Audio to text"
        case .readImage: return "Inspect or caption an image"
        case .findObjects: return "Ground prompted objects"
        case .segment: return "Cut out prompted objects"
        case .track: return "Follow objects through video"
        case .music: return "Prompt to song"
        case .video: return "Prompt to clip"
        case .sfx: return "Prompt to sound effect"
        }
    }

    package var systemImage: String {
        switch self {
        case .createImage: return "photo"
        case .chat: return "bubble.left.and.bubble.right"
        case .code: return "chevron.left.forwardslash.chevron.right"
        case .speak: return "waveform"
        case .listen: return "waveform.badge.mic"
        case .readImage: return "doc.viewfinder"
        case .findObjects: return "scope"
        case .segment: return "square.dashed"
        case .track: return "point.topleft.down.curvedto.point.bottomright.up"
        case .music: return "music.note"
        case .video: return "film"
        case .sfx: return "speaker.wave.2"
        }
    }

    package var defaultTemplateID: CommandTemplateID {
        switch self {
        case .createImage: return .imageGenerate
        case .chat: return .textChat
        case .code: return .textCode
        case .speak: return .speechSynthesize
        case .listen: return .speechTranscribe
        case .readImage: return .visionInspect
        case .findObjects: return .visionGround
        case .segment: return .visionSegment
        case .track: return .visionTrack
        case .music: return .musicGenerate
        case .video: return .videoGenerate
        case .sfx: return .sfxGenerate
        }
    }

    package var acceptedTypes: [UTType] {
        switch self {
        case .createImage, .readImage, .findObjects, .segment, .chat:
            return [.image]
        case .listen:
            return [.audio]
        case .track:
            return [.movie, .video]
        case .video:
            return [.image]
        default:
            return []
        }
    }

    package var requiresAttachment: Bool {
        switch self {
        case .listen, .readImage, .findObjects, .segment, .track:
            return true
        default:
            return false
        }
    }

    package var promptPlaceholder: String {
        switch self {
        case .createImage: return "Describe the image"
        case .chat: return "Ask anything"
        case .code: return "Describe the code you want"
        case .speak: return "Type what to say"
        case .listen: return "Attach audio to transcribe"
        case .readImage: return "Ask about the image"
        case .findObjects: return "What should mere.run find?"
        case .segment: return "What should mere.run segment?"
        case .track: return "What should mere.run track?"
        case .music: return "Describe the song"
        case .video: return "Describe the video"
        case .sfx: return "Describe the sound"
        }
    }

    package var emptyTitle: String {
        switch self {
        case .createImage: return "Generate an image"
        case .chat: return "Chat with a local model"
        case .code: return "Write code with a local model"
        case .speak: return "Turn text into speech"
        case .listen: return "Transcribe a recording"
        case .readImage: return "Ask about an image"
        case .findObjects: return "Find objects in an image"
        case .segment: return "Cut a subject out of its scene"
        case .track: return "Track objects through a clip"
        case .music: return "Compose a song"
        case .video: return "Generate a video"
        case .sfx: return "Generate a sound effect"
        }
    }

    package var emptyMessage: String {
        switch self {
        case .createImage: return "Write a prompt, attach a reference if you have one, then create."
        case .chat: return "Ask a question, and a local model answers it."
        case .code: return "Describe a function, script, or refactor, and a local model writes it."
        case .speak: return "Enter the line, choose a voice style, and render a WAV."
        case .listen: return "Attach an audio file to create a transcript."
        case .readImage: return "Attach an image and ask about it, or caption it. To read text from pages, use Document."
        case .findObjects: return "Attach an image and name the thing to locate."
        case .segment: return "Attach an image and name the object to isolate."
        case .track: return "Attach a video and name the subject to follow."
        case .music: return "Describe the sound, add lyrics if needed, and create audio."
        case .video: return "Describe a shot, optionally attach a starting image, and create a clip."
        case .sfx: return "Describe a sound effect and render a WAV."
        }
    }

    /// `emptyMessage` for the wells the model the draft runs takes: guidance that offers an
    /// optional picture says so only while a well takes one (FastH3 has no start frame, Krea 2 no
    /// reference well).
    package func emptyMessage(slots: [StudioAttachmentSlot]) -> String {
        let takesImage = slots.contains { $0.acceptedTypes.contains(.image) }
        switch self {
        case .video where !slots.contains(where: { $0.id == "startFrame" }): return "Describe a shot and create a clip."
        case .createImage where !takesImage: return "Write a prompt, then create."
        default: return emptyMessage
        }
    }

    /// One-click starters shown on the empty canvas. They fill the composer, never auto-run.
    /// Attachment-first modes keep prompts short (they name the subject, not the scene).
    package var examplePrompts: [String] {
        switch self {
        case .createImage:
            return [
                "A lighthouse at dusk, gouache on rough paper",
                "Brass mechanical keyboard, studio product shot",
                "Isometric cutaway of a tiny bakery, morning light"
            ]
        case .chat:
            return [
                "Explain how attention works in a transformer, briefly",
                "Draft a friendly reply declining a meeting",
                "What can I cook with mushrooms, eggs, and spinach?"
            ]
        case .code:
            return [
                "A Swift function that debounces async work",
                "A zsh script that renames photos by EXIF date",
                "A tiny Python HTTP server that logs request headers"
            ]
        case .speak:
            return [
                "Welcome aboard. Let's make something worth keeping.",
                "The forecast calls for slow mornings and warm coffee.",
                "Three… two… one… liftoff."
            ]
        case .listen:
            return []
        case .readImage:
            return [
                "Describe this scene in one paragraph",
                "What's written on the receipt?",
                "List every object on the desk"
            ]
        case .findObjects:
            return ["the red bicycle", "every coffee cup", "the person wearing a hat"]
        case .segment:
            return ["the foreground subject", "the dog", "the nearest car"]
        case .track:
            return ["the skateboarder", "the white van", "the ball"]
        case .music:
            return [
                "Slow-burn synthwave with a hopeful bridge",
                "Acoustic folk waltz, brushed drums, dusty piano",
                "90s boom-bap beat over upright bass"
            ]
        case .video:
            return [
                "Steam rising from a street-food stall at night",
                "A paper boat drifting down a rain gutter, macro",
                "Slow dolly through a sunlit greenhouse"
            ]
        case .sfx:
            return [
                "Heavy wooden door creaking open",
                "Retro arcade power-up",
                "Distant thunder rolling over hills"
            ]
        }
    }
}

/// What Vision ▸ Read does with one picture. OCR moved to Vision ▸ Document, which reads ordered
/// pages with every backend; a saved draft that still says `ocr` decodes as Inspect.
package enum StudioReadImageAction: String, CaseIterable, Codable, Identifiable, Sendable {
    case inspect
    case caption

    package init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = Self(rawValue: raw) ?? .inspect
    }

    package var id: String { rawValue }

    package var title: String {
        switch self {
        case .inspect: return "Inspect"
        case .caption: return "Caption"
        }
    }

    package var templateID: CommandTemplateID {
        switch self {
        case .inspect: return .visionInspect
        case .caption: return .visionCaption
        }
    }
}

package struct StudioDraft: Codable, Equatable, Sendable {
    /// Every stored property carries a default; this stands in for the synthesized
    /// memberwise initializer so views outside StudioKit can start from an empty draft.
    package init() {}

    package var parentID: UUID?
    package var prompt = ""
    package var secondaryText = ""
    package var inputPath = ""
    package var model = ""
    package var modelSource: StudioModelSource?
    /// Explicit sampling choices, including choices equal to an old app default.
    package var samplingOverrides: Set<String>? = []
    package var width = 1024
    package var height = 1024
    package var steps = 4
    package var seed = ""
    package var durationSeconds = 10.0
    package var readImageAction: StudioReadImageAction = .inspect
    /// Mask confidence floor for Segment and Track (the CLI `--threshold`); Find has none.
    package var visionThreshold = 0.05
    /// The boxes and points drawn on the Segment or Track input, in its own pixels (the CLI's
    /// `--box` / `--point`). Optional preserves saved Studio drafts from before drawn prompts.
    package var visionRegionPrompts: [StudioRegionPrompt]?
    /// Track's seed frame, where the prompts are drawn (`--init-frame`), and the optional last
    /// frame (`--end-frame`). Optional for the same reason; nil reads as frame 0 and the whole clip.
    package var visionInitFrame: Int?
    package var visionEndFrame: Int?
    /// The files the input slot runs one at a time when it batches (`batchInputPaths`). Optional
    /// preserves saved Studio drafts from before batches; nil is a single run.
    package var batchInputs: [String]?
    // Speak voice cloning (Studio surface). "style" uses the voice description; "clone" uses a
    // saved profile or reference audio.
    package var voiceMode = "style"
    package var voiceProfile = ""
    package var refAudioPath = ""
    package var refText = ""
    package var speechCFGScale: Double?
    package var speechMaxNewTokens: Int?
    package var saveProfileName = ""
    /// A CustomVoice named speaker (`--speaker`) in style mode. Optional preserves saved Studio
    /// drafts from before speakers were exposed; nil sends none.
    package var voiceSpeaker: String?
    // Advanced depth the contract-driven inspector binds. Defaults are seeded from the matching
    // template's CommandDraft so the two surfaces never drift.
    package var temperature = 0.7
    package var topP = 0.9
    package var minP = 0.0
    package var maxTokens = 2048
    package var contextSize = 0
    package var topK = 0
    package var kvBits = 0
    package var kvQuantScheme = ""
    package var kvGroupSize = 0
    package var quantizedKVStart = 0
    package var responseFormat: TextResponseFormat = .text
    package var thinkingMode: TextThinkingMode = .automatic
    /// Optional preserves saved Studio drafts from before Inkling reasoning effort was exposed.
    package var reasoningEffort: Double?
    package var loraPath = ""
    package var loraScale = 1.0
    package var stats = false
    package var tools = ""
    package var toolLoop = false
    package var allowShellExec = false
    package var allowAbsoluteToolPaths = false
    package var autoApproveTools = false
    package var sandboxDir = ""
    package var requireInstalled = false
    package var preflightJSON = false
    package var cfgScale = 1.0
    package var strength = 0.75
    package var sigmaShift = 0.0
    package var imageMaskPath = ""
    package var imageOutpaintTop = 0
    package var imageOutpaintRight = 0
    package var imageOutpaintBottom = 0
    package var imageOutpaintLeft = 0
    package var imageMaskFeather = 8
    package var referenceImagePaths = ""
    package var keepOriginalAspect = false
    package var structuredPrompt = false
    package var structuredPromptModel = "text-chat-gemma4-12b-4bit"
    package var structuredPromptMaxTokens = 2048
    package var imageMaxSequenceLength = 512
    package var kreaConditioningMultiplier = 0.0
    package var kreaConditioningLayerWeights = ""
    package var kreaBaseQuantizationBits = ""
    package var progressJSON = false
    package var musicQuality = "song"
    package var musicTask = "text2music"
    package var musicSourceAudio = ""
    package var musicReferenceAudioPaths = ""
    package var musicLRCFile = ""
    package var musicLMMode = "auto"
    package var musicLMTemperature = 0.85
    package var musicLMRepetitionPenalty = 1.0
    package var musicLMCFGScale = 2.0
    package var musicLMNegativePrompt = "NO USER INPUT"
    package var musicInstrumental = false
    package var musicAnalyzeSourceAudio = false
    package var musicOverrideSteps = false
    package var musicCandidates = 0
    package var musicKeepCandidates = false
    package var musicCoverStrength = 1.0
    package var musicCoverNoiseStrength = 0.0
    package var musicRetakeSeed = ""
    package var musicRetakeVariance = 0.0
    package var musicRepaintStart = 0.0
    package var musicRepaintEnd = -1.0
    package var musicRepaintMode = "balanced"
    package var musicRepaintStrength = 0.5
    package var musicFlowEdit = false
    package var musicSourceCaption = ""
    package var musicSourceLyrics = ""
    package var musicAdapterPaths = ""
    package var musicAdapterKind = "auto"
    package var musicAdapterScales = ""
    package var musicStems = ""
    package var musicDAWBundle = ""
    package var musicExportFormat = "pcm24"
    package var musicNoRecipe = false
    package var language = "auto"
    package var timestamps = true
    package var backend = "auto"
    package var fps = 24
    package var numFrames = 65
    package var useDuration = false
    package var videoQuality: LTXVideoQuality = .final
    package var videoOutputMode: LTXVideoOutputMode = .videoOnly
    package var audioPath = ""
    package var audioStartTime = 0.0
    package var audioMaxDuration = 0.0
    package var endImagePath = ""
    package var endImageStrength = 1.0
    package var scheduleShift = 5.0
    package var a2vGuidanceScale = 3.0
    package var videoCFGGuidanceScale = 3.0
    package var audioCFGGuidanceScale = 7.0
    package var v2aGuidanceScale = 3.0
    package var a2vSteps = 30
    package var preflight = false
    package var timings = false
    package var timingsOutputPath = ""
    /// Optional fields preserve saved Studio drafts from before MiniMax-H3 support.
    package var h3WeightMode: String?
    package var h3AccelerationMode: String?
    package var h3Steps: Int?
    package var h3ReferenceInputs: [String]?
    /// Optional fields preserve saved Studio drafts from before the inspector bound these
    /// options; nil leaves the flag off so the CLI (or the model's recipe) applies its own value.
    package var musicBPM: Int?
    package var musicKeyScale: String?
    package var musicTimeSignature: String?
    package var musicVocalLanguage: String?
    package var musicGuidanceScale: Double?
    /// Transcribe's `--task`, `--provider`, `--beam-size`, and `--keyword` (one phrase per line or
    /// separated by commas).
    package var transcribeTask: String?
    package var speechProvider: String?
    package var speechBeamSize: Int?
    package var speechKeywords: String?
    package var speechInstruction: String?
    package var speechDraftModel: String?
    package var speechPackedWeights: String?
    package var cohereTranscriptMode: String?
    /// Video's LTX LoRAs as `PATH[=STRENGTH]`, one per line or separated by commas.
    package var videoLoRAs: String?
    package var videoDirection: StudioVideoDirection?
    package var videoEnhancePrompt: Bool?
    /// Segment's and Track's `--show-boxes`, and Segment's `--multimask`.
    package var visionShowBoxes: Bool?
    package var visionMultimask: Bool?
    /// Read Image's `--max-tokens`, nil for the action's own default (Inspect's and Caption's
    /// differ), and Caption's `--focus` and `--trigger-token`.
    package var readMaxTokens: Int?
    package var captionFocus: String?
    package var captionTriggerToken: String?
    package var chatCheckpointFolder: String?

    package var localChatCheckpointPath: String? {
        guard let folder = chatCheckpointFolder, !folder.isBlank else { return nil }
        return NSString(string: folder).expandingTildeInPath
    }

    /// The audio and video a Chat turn carries to an omni model (`--audio`, `--video`); the
    /// image rides in `inputPath`. Optional preserves saved Studio drafts from before them.
    package var chatAudioPath: String?
    package var chatVideoPath: String?

    package mutating func reset(for mode: StudioMode) {
        let base = CommandCatalog.template(id: mode.defaultTemplateID)?.defaultDraft()
        samplingOverrides = []
        prompt = modeDefaultPrompt(mode)
        secondaryText = modeDefaultSecondaryText(mode)
        inputPath = ""
        batchInputs = nil
        model = CommandCatalog.template(id: mode.defaultTemplateID)?.defaultModel ?? ""
        width = mode == .video ? (base?.width ?? 1536) : 1024
        height = mode == .video ? (base?.height ?? 1024) : 1024
        steps = mode == .music ? 8 : mode == .video ? 40 : 4
        seed = ""
        durationSeconds = 10
        readImageAction = .inspect
        visionThreshold = base?.visionThreshold ?? 0.05
        visionRegionPrompts = nil
        visionInitFrame = nil
        visionEndFrame = nil
        voiceMode = "style"
        voiceProfile = ""
        refAudioPath = ""
        refText = ""
        speechCFGScale = nil
        speechMaxNewTokens = nil
        saveProfileName = ""
        voiceSpeaker = nil
        temperature = base?.temperature ?? 0.7
        topP = base?.topP ?? 0.9
        minP = base?.minP ?? 0
        maxTokens = base?.maxTokens ?? 2048
        contextSize = base?.contextSize ?? 0
        topK = base?.topK ?? 0
        kvBits = base?.kvBits ?? 0
        kvQuantScheme = base?.kvQuantScheme ?? ""
        kvGroupSize = base?.kvGroupSize ?? 0
        quantizedKVStart = base?.quantizedKVStart ?? 0
        responseFormat = base?.responseFormat ?? .text
        thinkingMode = base?.thinkingMode ?? .automatic
        reasoningEffort = nil
        loraPath = ""
        loraScale = base?.loraScale ?? 1
        stats = false
        tools = ""
        toolLoop = false
        allowShellExec = false
        allowAbsoluteToolPaths = false
        autoApproveTools = false
        sandboxDir = ""
        requireInstalled = false
        preflightJSON = false
        cfgScale = base?.cfgScale ?? 1.0
        strength = base?.strength ?? 0.75
        sigmaShift = base?.sigmaShift ?? 0
        imageMaskPath = ""
        imageOutpaintTop = 0
        imageOutpaintRight = 0
        imageOutpaintBottom = 0
        imageOutpaintLeft = 0
        imageMaskFeather = 8
        referenceImagePaths = ""
        keepOriginalAspect = false
        structuredPrompt = false
        structuredPromptModel = base?.structuredPromptModel ?? "text-chat-gemma4-12b-4bit"
        structuredPromptMaxTokens = base?.structuredPromptMaxTokens ?? 2048
        imageMaxSequenceLength = base?.maxSequenceLength ?? 512
        kreaConditioningMultiplier = 0
        kreaConditioningLayerWeights = ""
        kreaBaseQuantizationBits = ""
        progressJSON = false
        musicQuality = "song"
        musicTask = "text2music"
        musicSourceAudio = ""
        musicReferenceAudioPaths = ""
        musicLRCFile = ""
        musicLMMode = "auto"
        musicLMTemperature = 0.85
        musicLMRepetitionPenalty = 1
        musicLMCFGScale = 2
        musicLMNegativePrompt = "NO USER INPUT"
        musicInstrumental = false
        musicAnalyzeSourceAudio = false
        musicOverrideSteps = false
        musicCandidates = 0
        musicKeepCandidates = false
        musicCoverStrength = 1
        musicCoverNoiseStrength = 0
        musicRetakeSeed = ""
        musicRetakeVariance = 0
        musicRepaintStart = 0
        musicRepaintEnd = -1
        musicRepaintMode = "balanced"
        musicRepaintStrength = 0.5
        musicFlowEdit = false
        musicSourceCaption = ""
        musicSourceLyrics = ""
        musicAdapterPaths = ""
        musicAdapterKind = "auto"
        musicAdapterScales = ""
        musicStems = ""
        musicDAWBundle = ""
        musicExportFormat = "pcm24"
        musicNoRecipe = false
        language = base?.language ?? "auto"
        timestamps = base?.timestamps ?? true
        backend = base?.backend ?? "auto"
        fps = base?.fps ?? 24
        numFrames = base?.numFrames ?? 65
        useDuration = base?.useDuration ?? false
        videoQuality = base?.videoQuality ?? .final
        videoOutputMode = base?.videoOutputMode ?? .videoOnly
        audioPath = ""
        audioStartTime = base?.audioStartTime ?? 0
        audioMaxDuration = base?.audioMaxDuration ?? 0
        endImagePath = ""
        endImageStrength = base?.endImageStrength ?? 1
        scheduleShift = base?.scheduleShift ?? 5
        a2vGuidanceScale = base?.a2vGuidanceScale ?? 3
        videoCFGGuidanceScale = base?.videoCFGGuidanceScale ?? 3
        audioCFGGuidanceScale = base?.audioCFGGuidanceScale ?? 7
        v2aGuidanceScale = base?.v2aGuidanceScale ?? 3
        a2vSteps = base?.a2vSteps ?? 30
        preflight = false
        timings = false
        timingsOutputPath = ""
        h3WeightMode = nil
        h3AccelerationMode = nil
        h3Steps = nil
        h3ReferenceInputs = nil
        musicBPM = nil
        musicKeyScale = nil
        musicTimeSignature = nil
        musicVocalLanguage = nil
        musicGuidanceScale = nil
        transcribeTask = nil
        speechProvider = nil
        speechBeamSize = nil
        speechKeywords = nil
        speechInstruction = nil
        speechDraftModel = nil
        speechPackedWeights = nil
        cohereTranscriptMode = nil
        videoLoRAs = nil
        videoDirection = nil
        videoEnhancePrompt = nil
        visionShowBoxes = nil
        visionMultimask = nil
        readMaxTokens = nil
        captionFocus = nil
        captionTriggerToken = nil
        chatCheckpointFolder = nil
        chatAudioPath = nil
        chatVideoPath = nil
    }

    private func modeDefaultPrompt(_ mode: StudioMode) -> String {
        switch mode {
        case .listen:
            return ""
        default:
            return CommandCatalog.template(id: mode.defaultTemplateID)?.defaultPrompt ?? ""
        }
    }

    private func modeDefaultSecondaryText(_ mode: StudioMode) -> String {
        CommandCatalog.template(id: mode.defaultTemplateID)?.defaultSecondaryText ?? ""
    }
}

package struct StudioRunRequest: Identifiable, Equatable {
    package let id: UUID
    package let mode: StudioMode
    package let templateID: CommandTemplateID
    package let template: CommandTemplate
    package let draft: CommandDraft
    package let execution: StudioExecution?
    package let parentID: UUID?
    package let createdAt: Date
    /// The conversation this run is a turn of, when chat/code. The run's `id` is a per-turn id;
    /// `conversationID` routes completion back to the owning thread.
    package let conversationID: UUID?

    package init(
        id: UUID = UUID(),
        mode: StudioMode,
        templateID: CommandTemplateID,
        template: CommandTemplate,
        draft: CommandDraft,
        createdAt: Date = Date(),
        conversationID: UUID? = nil,
        execution: StudioExecution? = nil,
        parentID: UUID? = nil
    ) {
        self.id = id
        self.mode = mode
        self.templateID = templateID
        self.template = template
        self.draft = execution?.project(onto: draft) ?? draft
        self.execution = execution
        self.parentID = parentID
        self.createdAt = createdAt
        self.conversationID = conversationID
    }

    package var expectedOutputURL: URL? {
        guard !draft.outputPath.isBlank else { return nil }
        return URL(fileURLWithPath: NSString(string: draft.outputPath).expandingTildeInPath)
    }
}

package enum StudioCapabilityRequirement: Equatable {
    case managedModel(String)
    case unavailable(String)
}

package enum StudioCommandError: LocalizedError, Equatable {
    case missingPrompt(String)
    case missingInput(String)
    case invalidVideo(String)
    /// Every drawn prompt is a negative point, which only ever refines a box or a positive point.
    case negativePointsOnly
    case missingTemplate(CommandTemplateID)
    case checkpointFolderUnavailable(String)
    /// A per-turn attachment the chosen model does not read: the model's name, what it can't
    /// read ("audio"), and the kind of model that can ("an omni model").
    case unreadAttachment(model: String, kind: String, alternative: String)

    package var errorDescription: String? {
        switch self {
        case .missingPrompt(let label):
            return "\(label) is required."
        case .missingInput(let label):
            return "Attach \(label.lowercased()) first."
        case .invalidVideo(let reason): return reason
        case .negativePointsOnly:
            return "Add a box or a positive point for the negative points to refine."
        case .missingTemplate(let id):
            return "No command template found for \(id.rawValue)."
        case .checkpointFolderUnavailable(let path):
            return "The checkpoint folder is unavailable: \(path). Choose the folder again."
        case .unreadAttachment(let model, let kind, let alternative):
            return "\(model) can't read \(kind). Choose \(alternative) or remove the attachment."
        }
    }
}

package enum StudioCommandAdapter {
    /// Translates the composer's draft into the command it runs. `validating: false` skips the
    /// prompt/attachment checks so a preview (the Command view) can show an incomplete draft.
    ///
    /// The command is scoped to the model it runs (`StudioOptionScope`): a value the model does
    /// not use stays in `studioDraft`, so switching back brings it back, but is reset to its
    /// baseline in the copy this validates and launches.
    package static func makeRequest(
        mode: StudioMode,
        draft studioDraft: StudioDraft,
        conversationID: UUID? = nil,
        validating: Bool = true,
        source: StudioScopeSource
    ) throws -> StudioRunRequest {
        let templateID = templateID(for: mode, draft: studioDraft)
        guard let template = CommandCatalog.template(id: templateID) else {
            throw StudioCommandError.missingTemplate(templateID)
        }
        let scope = source.scope(mode: mode, draft: studioDraft)
        let effective = scope.map { studioDraft.scoped(to: $0, mode: mode) } ?? studioDraft

        if validating {
            try validate(mode: mode, templateID: templateID, draft: effective)
            if mode == .video, let scope, scope.supportsVideoDirection,
               let issue = studioDraft.videoWorkflowIssue(scope: scope) {
                throw StudioCommandError.invalidVideo(issue)
            }
            // Scoping would drop a file the model can't read; a run says so instead.
            if let scope, let slot = mode.unreadAttachmentSlots(for: studioDraft, scope: scope).first {
                throw StudioCommandError.unread(slot, family: scope.family?.title)
            }
        }

        return StudioRunRequest(
            mode: mode, templateID: templateID, template: template,
            draft: commandDraft(mode: mode, draft: effective, template: template, conversationID: conversationID),
            conversationID: conversationID, parentID: studioDraft.parentID
        )
    }

    /// The command draft the composer's draft builds, unscoped: every field copied the way the
    /// mode forwards it. `makeRequest` builds it from the scoped copy; the scope itself is read
    /// from the argv this builds from the draft as it stands.
    package static func commandDraft(
        mode: StudioMode,
        draft studioDraft: StudioDraft,
        template: CommandTemplate,
        conversationID: UUID? = nil
    ) -> CommandDraft {
        let templateID = template.id
        var draft = template.defaultDraft()
        draft.samplingOverrides = studioDraft.samplingOverrides
        let prompt = studioDraft.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let secondary = studioDraft.secondaryText.trimmingCharacters(in: .whitespacesAndNewlines)

        // Name the file after what the user asked for, before the per-mode branches derive their
        // sidecars (the vision result document, the mask directory) from it. Input-first tasks have
        // no prompt to name themselves after, so they take the attachment's name instead.
        draft.outputPath = StudioOutputLocation.namedOutputPath(
            templateID: templateID,
            outputKind: template.outputKind,
            prompt: prompt,
            seed: studioDraft.seed,
            fingerprint: "\(templateID.rawValue)\u{1}\(prompt)\u{1}\(studioDraft.model)\u{1}\(studioDraft.inputPath)",
            fallbackStem: studioDraft.inputPath.isBlank
                ? template.title
                : URL(fileURLWithPath: studioDraft.inputPath).deletingPathExtension().lastPathComponent,
            existing: draft.outputPath
        )

        switch mode {
        case .createImage:
            draft.prompt = prompt
            draft.secondaryText = secondary
            draft.inputPath = studioDraft.inputPath
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.width = studioDraft.width
            draft.height = studioDraft.height
            draft.steps = studioDraft.steps
            draft.seed = studioDraft.seed
            draft.cfgScale = studioDraft.cfgScale
            draft.strength = studioDraft.strength
            draft.sigmaShift = studioDraft.sigmaShift
            draft.imageMaskPath = studioDraft.imageMaskPath
            if [
                studioDraft.imageOutpaintTop,
                studioDraft.imageOutpaintRight,
                studioDraft.imageOutpaintBottom,
                studioDraft.imageOutpaintLeft,
            ].contains(where: { $0 > 0 }) {
                draft.imageOutpaint = [
                    studioDraft.imageOutpaintTop,
                    studioDraft.imageOutpaintRight,
                    studioDraft.imageOutpaintBottom,
                    studioDraft.imageOutpaintLeft,
                ].map(String.init).joined(separator: ",")
            }
            draft.imageMaskFeather = studioDraft.imageMaskFeather
            draft.referenceImagePaths = studioDraft.referenceImagePaths
            draft.keepOriginalAspect = studioDraft.keepOriginalAspect
            draft.structuredPrompt = studioDraft.structuredPrompt
            draft.structuredPromptModel = studioDraft.structuredPromptModel
            draft.structuredPromptMaxTokens = studioDraft.structuredPromptMaxTokens
            draft.maxSequenceLength = studioDraft.imageMaxSequenceLength
            draft.loraPath = studioDraft.loraPath
            draft.loraScale = studioDraft.loraScale
            draft.kreaConditioningMultiplier = studioDraft.kreaConditioningMultiplier
            draft.kreaConditioningLayerWeights = studioDraft.kreaConditioningLayerWeights
            draft.kreaBaseQuantizationBits = studioDraft.kreaBaseQuantizationBits
            draft.preflight = studioDraft.preflight
            draft.json = studioDraft.preflightJSON
            draft.progressJSON = studioDraft.progressJSON

        case .chat, .code:
            draft.prompt = prompt
            draft.secondaryText = secondary
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.temperature = studioDraft.temperature
            draft.topP = studioDraft.topP
            draft.minP = studioDraft.minP
            draft.maxTokens = studioDraft.maxTokens
            draft.thinkingMode = studioDraft.thinkingMode
            if mode == .chat {
                draft.contextSize = studioDraft.contextSize
                draft.topK = studioDraft.topK
                draft.kvBits = studioDraft.kvBits
                draft.kvQuantScheme = studioDraft.kvQuantScheme
                draft.kvGroupSize = studioDraft.kvGroupSize
                draft.quantizedKVStart = studioDraft.quantizedKVStart
                draft.responseFormat = studioDraft.responseFormat
                draft.reasoningEffort = studioDraft.reasoningEffort
                draft.loraPath = studioDraft.loraPath
                draft.loraScale = studioDraft.loraScale
                draft.force = studioDraft.stats
                draft.tools = studioDraft.tools
                draft.toolLoop = studioDraft.toolLoop
                draft.allowShellExec = studioDraft.allowShellExec
                draft.allowAbsoluteToolPaths = studioDraft.allowAbsoluteToolPaths
                draft.autoApproveTools = studioDraft.autoApproveTools
                draft.sandboxDir = studioDraft.sandboxDir
                draft.preflight = studioDraft.preflight
                draft.json = studioDraft.preflightJSON
                draft.modelRoot = studioDraft.localChatCheckpointPath ?? ""
                draft.requireInstalled = studioDraft.requireInstalled || !draft.modelRoot.isBlank
            }
            // Conversation turns stream so the canvas renders tokens live; the reply is
            // accumulated and think-stripped app-side.
            if conversationID != nil { draft.stream = true }
            // Vision and omni chat: the turn's image, audio, and video ride with it (chat only).
            if mode == .chat {
                if !studioDraft.inputPath.isBlank { draft.imagePath = studioDraft.inputPath }
                draft.chatAudioPath = studioDraft.chatAudioPath.flatMap { $0.isBlank ? nil : $0 }
                draft.chatVideoPath = studioDraft.chatVideoPath.flatMap { $0.isBlank ? nil : $0 }
            }

        case .speak:
            draft.prompt = prompt
            draft.seed = studioDraft.seed
            draft.speechCFGScale = studioDraft.speechCFGScale
            draft.speechMaxNewTokens = studioDraft.speechMaxNewTokens
            draft.secondaryText = secondary.isEmpty ? draft.secondaryText : secondary
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.voiceMode = studioDraft.voiceMode
            if studioDraft.voiceMode == "clone" {
                draft.voiceProfile = studioDraft.voiceProfile
                draft.refAudioPath = studioDraft.refAudioPath
                draft.refText = studioDraft.refText
                draft.saveProfileName = studioDraft.saveProfileName
            } else {
                draft.voiceSpeaker = studioDraft.voiceSpeaker
            }
            draft.language = studioDraft.language
            draft.temperature = studioDraft.temperature

        case .listen:
            draft.inputPath = studioDraft.inputPath
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.language = studioDraft.language
            draft.backend = studioDraft.backend
            draft.timestamps = studioDraft.timestamps
            draft.maxTokens = studioDraft.maxTokens
            draft.task = studioDraft.transcribeTask ?? draft.task
            draft.speechProvider = studioDraft.speechProvider
            draft.speechBeamSize = studioDraft.speechBeamSize
            draft.speechKeywords = studioDraft.speechKeywords
            draft.speechInstruction = studioDraft.speechInstruction
            draft.speechDraftModel = studioDraft.speechDraftModel
            draft.speechPackedWeights = studioDraft.speechPackedWeights
            draft.cohereTranscriptMode = studioDraft.cohereTranscriptMode

        case .readImage:
            draft.inputPath = studioDraft.inputPath
            draft.prompt = prompt.isEmpty ? draft.prompt : prompt
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            // Inspect and Caption keep their own defaults until a value is chosen: one draft
            // serves both actions, so a value only rides along once it is an explicit choice.
            if let maxTokens = studioDraft.readMaxTokens { draft.maxTokens = maxTokens }
            if studioDraft.samplingOverrides?.contains("--temperature") == true { draft.temperature = studioDraft.temperature }
            if studioDraft.samplingOverrides?.contains("--top-p") == true { draft.topP = studioDraft.topP }
            draft.visionFocus = studioDraft.captionFocus ?? ""
            draft.visionTriggerToken = studioDraft.captionTriggerToken ?? ""

        case .findObjects, .segment, .track:
            draft.prompt = prompt
            draft.inputPath = studioDraft.inputPath
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.visionThreshold = studioDraft.visionThreshold
            // What was drawn on the picture becomes the CLI's `--box` / `--point` text; Find takes
            // neither. Track's seed and end frames come from the frame scrubber.
            if mode != .findObjects {
                let region = studioDraft.visionRegionPrompts ?? []
                draft.visionBoxPrompts = StudioRegionPromptText.boxText(region)
                draft.visionPointPrompts = StudioRegionPromptText.pointText(region)
            }
            if mode != .findObjects { draft.force = studioDraft.visionShowBoxes ?? false }
            if mode == .segment { draft.visionMultimask = studioDraft.visionMultimask ?? false }
            if mode == .track {
                draft.visionInitFrame = studioDraft.visionInitFrame ?? 0
                draft.visionEndFrame = studioDraft.visionEndFrame.map(String.init) ?? ""
            }
            // Studio renders these results natively, so it always asks for the structured
            // document beside the annotated output. Masks are per-detection PNG sidecars; a
            // tracked clip writes one set per frame, so only the still tasks request them.
            StudioVisionResultPaths.apply(to: &draft, wantsMasks: mode != .track)

        case .music:
            draft.prompt = prompt
            draft.secondaryText = secondary
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.durationSeconds = studioDraft.durationSeconds
            draft.steps = studioDraft.steps
            draft.seed = studioDraft.seed
            draft.useDuration = studioDraft.useDuration
            draft.musicQuality = studioDraft.musicQuality
            draft.musicTask = studioDraft.musicTask
            draft.musicSourceAudio = studioDraft.musicSourceAudio
            draft.musicReferenceAudioPaths = studioDraft.musicReferenceAudioPaths
            draft.musicLRCFile = studioDraft.musicLRCFile
            draft.musicLMMode = studioDraft.musicLMMode
            draft.musicLMTemperature = studioDraft.musicLMTemperature
            draft.musicLMRepetitionPenalty = studioDraft.musicLMRepetitionPenalty
            draft.musicLMCFGScale = studioDraft.musicLMCFGScale
            draft.musicLMNegativePrompt = studioDraft.musicLMNegativePrompt
            draft.musicInstrumental = studioDraft.musicInstrumental
            draft.musicAnalyzeSourceAudio = studioDraft.musicAnalyzeSourceAudio
            draft.musicOverrideSteps = studioDraft.musicOverrideSteps
            draft.musicCandidates = studioDraft.musicCandidates
            draft.musicKeepCandidates = studioDraft.musicKeepCandidates
            draft.musicCoverStrength = studioDraft.musicCoverStrength
            draft.musicCoverNoiseStrength = studioDraft.musicCoverNoiseStrength
            draft.musicRetakeSeed = studioDraft.musicRetakeSeed
            draft.musicRetakeVariance = studioDraft.musicRetakeVariance
            draft.musicRepaintStart = studioDraft.musicRepaintStart
            draft.musicRepaintEnd = studioDraft.musicRepaintEnd
            draft.musicRepaintMode = studioDraft.musicRepaintMode
            draft.musicRepaintStrength = studioDraft.musicRepaintStrength
            draft.musicFlowEdit = studioDraft.musicFlowEdit
            draft.musicSourceCaption = studioDraft.musicSourceCaption
            draft.musicSourceLyrics = studioDraft.musicSourceLyrics
            draft.musicAdapterPaths = studioDraft.musicAdapterPaths
            draft.musicAdapterKind = studioDraft.musicAdapterKind
            draft.musicAdapterScales = studioDraft.musicAdapterScales
            draft.musicStems = studioDraft.musicStems
            draft.musicDAWBundle = studioDraft.musicDAWBundle
            draft.musicExportFormat = studioDraft.musicExportFormat
            draft.musicNoRecipe = studioDraft.musicNoRecipe
            draft.musicBPM = studioDraft.musicBPM.map(String.init) ?? ""
            draft.musicKey = studioDraft.musicKeyScale ?? ""
            draft.musicTimeSignature = studioDraft.musicTimeSignature ?? ""
            draft.musicVocalLanguage = studioDraft.musicVocalLanguage ?? draft.musicVocalLanguage
            draft.musicGuidanceScale = studioDraft.musicGuidanceScale.map(CommandArguments.format) ?? ""

        case .video:
            draft.prompt = prompt
            draft.secondaryText = secondary
            draft.inputPath = studioDraft.inputPath
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.width = studioDraft.width
            draft.height = studioDraft.height
            draft.steps = studioDraft.steps
            draft.cfgScale = studioDraft.cfgScale
            draft.seed = studioDraft.seed
            draft.fps = studioDraft.fps
            draft.numFrames = studioDraft.numFrames
            draft.useDuration = studioDraft.useDuration
            draft.durationSeconds = studioDraft.durationSeconds
            draft.strength = studioDraft.strength
            draft.videoQuality = studioDraft.videoQuality
            draft.videoOutputMode = studioDraft.videoOutputMode
            draft.audioPath = studioDraft.audioPath
            draft.audioStartTime = studioDraft.audioStartTime
            draft.audioMaxDuration = studioDraft.audioMaxDuration
            draft.endImagePath = studioDraft.endImagePath
            draft.endImageStrength = studioDraft.endImageStrength
            draft.scheduleShift = studioDraft.scheduleShift
            draft.a2vGuidanceScale = studioDraft.a2vGuidanceScale
            draft.videoCFGGuidanceScale = studioDraft.videoCFGGuidanceScale
            draft.audioCFGGuidanceScale = studioDraft.audioCFGGuidanceScale
            draft.v2aGuidanceScale = studioDraft.v2aGuidanceScale
            draft.a2vSteps = studioDraft.a2vSteps
            draft.preflight = studioDraft.preflight
            draft.timings = studioDraft.timings
            draft.timingsOutputPath = studioDraft.timingsOutputPath
            draft.h3WeightMode = studioDraft.h3WeightMode
            draft.h3AccelerationMode = studioDraft.h3AccelerationMode
            draft.h3Steps = studioDraft.h3Steps
            draft.h3ReferenceInputs = studioDraft.h3ReferenceInputs
            draft.videoLoRAs = studioDraft.videoLoRAs
            draft.videoDirection = studioDraft.videoDirection?.forRun
            if let direction = studioDraft.videoDirection {
                let workflow = direction.workflow
                if workflow != .audio { draft.audioPath = "" }
                if workflow != .audio && workflow != .endpoints { draft.endImagePath = "" }
                if workflow != .audio && workflow != .endpoints && workflow != .image { draft.inputPath = "" }
            }
            draft.videoEnhancePrompt = studioDraft.videoEnhancePrompt

        case .sfx:
            draft.prompt = prompt
            draft.secondaryText = secondary
            draft.model = studioDraft.model.isBlank ? draft.model : studioDraft.model
            draft.cfgScale = studioDraft.cfgScale
            draft.durationSeconds = studioDraft.durationSeconds
            draft.steps = studioDraft.steps
            draft.seed = studioDraft.seed
        }

        if mode == .music, studioDraft.musicOverrideSteps {
            if draft.samplingOverrides == nil { draft.samplingOverrides = [] }
            draft.samplingOverrides?.insert("--steps")
        }
        if mode == .video, studioDraft.h3Steps != nil { draft.samplingOverrides?.insert("--steps") }
        return draft
    }

    package static func pullRequest(for mode: StudioMode, draft: StudioDraft, source: StudioScopeSource) throws -> StudioRunRequest? {
        guard let requirement = capabilityRequirement(for: mode, draft: draft, source: source),
              case .managedModel(let model) = requirement else {
            return nil
        }
        guard !model.isBlank else { return nil }
        guard let template = CommandCatalog.template(id: .modelPull) else {
            throw StudioCommandError.missingTemplate(.modelPull)
        }

        var commandDraft = template.defaultDraft()
        commandDraft.model = model
        return StudioRunRequest(mode: mode, templateID: .modelPull, template: template, draft: commandDraft)
    }

    /// The managed model the composer's run needs, for its pull progress; empty when none.
    package static func requiredModel(for mode: StudioMode, draft: StudioDraft, source: StudioScopeSource) -> String {
        if mode == .chat, draft.localChatCheckpointPath != nil { return "" }
        guard case .managedModel(let model)? = capabilityRequirement(for: mode, draft: draft, source: source) else {
            if !draft.model.isBlank { return draft.model }
            return CommandCatalog.template(id: templateID(for: mode, draft: draft))?.defaultModel ?? ""
        }
        return model
    }

    /// What the readiness check asks for before the composer runs. For a command the contract
    /// routes, the one resolution every surface shares (`StudioOptionScope`): the managed model
    /// the argv names or defaults to; nothing for a local folder, or a default the CLI downloads
    /// by repository (Read Image's inspect and caption); and a model the command excludes, or
    /// whose selectors match no family, blocks the run with the gate's reason. Otherwise the
    /// draft's model, else the template's.
    package static func capabilityRequirement(
        for mode: StudioMode,
        draft: StudioDraft,
        source: StudioScopeSource
    ) -> StudioCapabilityRequirement? {
        let scope = source.scope(mode: mode, draft: draft)
        if let reason = scope?.blockingReason { return .unavailable(reason) }
        if mode == .chat, draft.localChatCheckpointPath != nil { return nil }
        if let scope, scope.capability.routing != nil {
            if case .unidentified(let model) = scope.resolution {
                return StudioTaskSchema.isLocalPath(model) ? nil : .managedModel(model)
            }
            return scope.managedModel.map(StudioCapabilityRequirement.managedModel)
        }
        return managedCapabilityModelID(for: mode, draft: draft).map(StudioCapabilityRequirement.managedModel)
    }

    package static func templateID(for mode: StudioMode, draft: StudioDraft) -> CommandTemplateID {
        if mode == .readImage {
            return draft.readImageAction.templateID
        }
        return mode.defaultTemplateID
    }

    private static func managedCapabilityModelID(for mode: StudioMode, draft: StudioDraft) -> String? {
        if !draft.model.isBlank { return draft.model }
        let model = CommandCatalog.template(id: templateID(for: mode, draft: draft))?.defaultModel ?? ""
        if !model.isBlank {
            return model
        }

        if mode == .listen {
            return "speech-asr-parakeet-tdt-0.6b-v3"
        }

        return nil
    }

    package static func validate(
        mode: StudioMode,
        templateID: CommandTemplateID,
        draft: StudioDraft
    ) throws {
        let prompt = draft.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let input = draft.inputPath.trimmingCharacters(in: .whitespacesAndNewlines)

        if mode == .chat, let path = draft.localChatCheckpointPath {
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory), isDirectory.boolValue else {
                throw StudioCommandError.checkpointFolderUnavailable(path)
            }
        }

        if mode.requiresAttachment && input.isEmpty {
            throw StudioCommandError.missingInput(mode.acceptedTypes.first == .audio ? "audio" : mode.acceptedTypes.first == .movie ? "video" : "image")
        }

        // Clone voice needs a source the CLI accepts; otherwise `speech synthesize` hard-fails with
        // "Clone mode requires --profile or --ref-audio." Validate it up front instead.
        if mode == .speak, draft.voiceMode == "clone",
           draft.voiceProfile.isBlank, draft.refAudioPath.isBlank {
            throw StudioCommandError.missingPrompt("A saved voice profile or reference audio")
        }
        if mode == .speak, draft.voiceMode == "clone", draft.model == "speech-tts-breeze-2",
           draft.voiceProfile.isBlank, draft.refText.isBlank {
            throw StudioCommandError.missingPrompt("The exact reference transcript")
        }
        if mode == .music {
            let sourceTasks = ["repaint", "cover", "cover-nofsq", "extract", "lego", "complete"]
            if (sourceTasks.contains(draft.musicTask) || draft.musicFlowEdit)
                && draft.musicSourceAudio.isBlank {
                throw StudioCommandError.missingInput("source audio")
            }
        }

        let promptRequired: Bool
        switch mode {
        case .listen:
            promptRequired = false
        case .readImage:
            promptRequired = templateID != .visionOCR
        case .segment, .track:
            // A box or point drawn on the picture is a prompt in its own right.
            promptRequired = (draft.visionRegionPrompts ?? []).isEmpty
        default:
            promptRequired = true
        }

        if promptRequired && prompt.isEmpty {
            throw StudioCommandError.missingPrompt(
                mode == .segment || mode == .track ? "A prompt or a drawn box or point" : "Prompt"
            )
        }
        // The CLI runs a negative point on its own as an object with nothing to include
        // (`SAM31PromptSet.normalized`), so a drawing of only negative points cannot mean anything.
        if mode == .segment || mode == .track, let drawn = draft.visionRegionPrompts, !drawn.isEmpty,
           drawn.allSatisfy(\.isNegativePoint) {
            throw StudioCommandError.negativePointsOnly
        }
        if mode == .track, let end = draft.visionEndFrame, end < (draft.visionInitFrame ?? 0) {
            throw StudioCommandError.missingPrompt("An end frame at or after the start frame")
        }
    }
}

package enum StudioLibraryStatus: String, Codable, Equatable, CaseIterable {
    case queued
    case running
    case completed
    case failed
    case cancelled
    case interrupted
}

package enum StudioMessageRole: String, Codable, Equatable {
    case user
    case assistant
}

/// One turn in a chat/code conversation. The app owns conversation history (the CLI is
/// stateless per invocation), so these are persisted in the owning `StudioLibraryItem`.
package struct StudioMessage: Codable, Identifiable, Equatable {
    package let id: UUID
    package var role: StudioMessageRole
    package var content: String
    package var createdAt: Date
    /// True for an assistant turn whose run exited non-zero; the thread is kept either way.
    package var failed: Bool
    /// Records user cancellation separately from a runtime failure. Absent in older threads.
    package var cancelled: Bool?
    /// The image attached to this user turn (vision chat), so edit/retry resend it. Optional so
    /// older persisted threads decode unchanged.
    package var imagePath: String?
    /// The audio and video attached to this user turn (omni chat), optional for the same reason.
    package var audioPath: String?
    package var videoPath: String?
    /// The model that produced this assistant turn, recorded when the reply lands so a thread
    /// whose model changed mid-way says which turn ran on what. nil on user turns and on threads
    /// persisted before turns recorded it.
    package var model: String?
    /// The system prompt in effect for this assistant turn (nil = the command's default).
    package var systemPrompt: String?
    /// Decode throughput the CLI reported for this assistant turn (`--stats`), when it did.
    package var tokensPerSecond: Double?
    /// Effective settings at this turn; optional for legacy history.
    package var preset: StudioMode?
    /// The model's reasoning for this assistant turn, when the turn ran with thinking shown.
    /// Display only: `ConversationTranscript.render` replays `content`, so reasoning never
    /// re-enters a later prompt. nil when thinking was hidden and in threads persisted before it
    /// was kept.
    package var reasoning: String?
    /// Why a failed assistant turn failed, in one line, read from the run's stderr when it exited.
    /// Display only, like `logTail` (a failed turn is never replayed at all).
    package var failureReason: String?
    /// The last lines a failed run wrote to stderr, secrets masked, and its exit note, for the
    /// turn's "Show log" disclosure. Never the launched command line, which carries the prompt.
    package var logTail: [String]?

    package init(
        id: UUID = UUID(),
        role: StudioMessageRole,
        content: String,
        createdAt: Date = Date(),
        failed: Bool = false,
        cancelled: Bool? = nil,
        imagePath: String? = nil,
        audioPath: String? = nil,
        videoPath: String? = nil,
        model: String? = nil,
        systemPrompt: String? = nil,
        tokensPerSecond: Double? = nil,
        preset: StudioMode? = nil,
        reasoning: String? = nil,
        failureReason: String? = nil,
        logTail: [String]? = nil
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.createdAt = createdAt
        self.failed = failed
        self.cancelled = cancelled
        self.imagePath = imagePath
        self.audioPath = audioPath
        self.videoPath = videoPath
        self.model = model
        self.systemPrompt = systemPrompt
        self.tokensPerSecond = tokensPerSecond
        self.preset = preset
        self.reasoning = reasoning
        self.failureReason = failureReason
        self.logTail = logTail
    }
}

/// Translation from a layer’s generated position in output pixels, measured from the top left.
package struct StudioLayerOffset: Codable, Equatable, Sendable {
    package let x: Int
    package let y: Int

    package init(x: Int, y: Int) {
        self.x = x
        self.y = y
    }

    package static let zero = Self(x: 0, y: 0)
}

package struct StudioLibraryItem: Codable, Identifiable, Equatable {
    package let id: UUID
    package var mode: StudioMode
    package var prompt: String
    package var inputURL: URL?
    package var outputURL: URL?
    package var createdAt: Date
    package var updatedAt: Date
    package var status: StudioLibraryStatus
    package var exitCode: Int32?
    package var commandPreview: String
    package var outputText: String?
    package var customTitle: String?
    /// Exact command identity for specialist/Advanced runs. Legacy Studio rows decode as nil.
    package var templateID: CommandTemplateID? = nil
    /// A durable, typed retry/edit snapshot. This intentionally stores app state rather than
    /// reparsing the masked command preview.
    package var commandDraft: CommandDraft? = nil
    /// The exact `mere.run` arguments the run launched, for rows the Command Console started:
    /// its form edits the contract's options rather than a `CommandDraft`, so this is what
    /// "Edit command" reopens. Optional and additive; rows written elsewhere leave it nil.
    package var commandArguments: [String]? = nil
    /// Every materialized artifact associated with the run. `outputURL` remains the primary item
    /// for backward compatibility and Quick Look.
    package var artifactURLs: [URL]? = nil
    /// What each sidecar in `artifactURLs` is, keyed by its standardized path: the CLI receipt's
    /// role (`detections`, `masks`, `recipe`, …) so a result surface labels it rather than
    /// guessing from the file extension. Absent for rows written before receipts and for files
    /// whose role could not be determined. See `StudioArtifactRole`.
    package var artifactRoles: [String: String]? = nil
    /// Manual layer placements keyed by filename so a moved result bundle keeps its arrangement.
    package var layerOffsets: [String: StudioLayerOffset]? = nil
    // Conversation channel — non-nil only for .chat / .code threads. Optional + additive so
    // legacy library.json rows (which lack these keys) decode unchanged with nil.
    package var messages: [StudioMessage]? = nil
    package var systemPrompt: String? = nil
    package var model: String? = nil
    /// Origin for entries imported by an external local launcher. nil means a Studio-owned run.
    package var source: StudioLibrarySource? = nil
    /// Starred in the Library column. Optional + additive so rows written before favorites
    /// existed decode unchanged (nil reads as not favorite).
    package var isFavorite: Bool? = nil
    /// The original result from which this request was derived.
    package var parentID: UUID? = nil
    package var inputIdentity: StudioInputIdentity? = nil
    /// The Library rows whose output files this run read as inputs, recorded when it was
    /// submitted (see `StudioLibraryLineage`). Optional and additive: nil means nothing was
    /// recorded, so the links are inferred from the run's input paths; an empty list means the
    /// user removed every link.
    package var sourceItemIDs: [UUID]? = nil

    /// The batch this run was submitted in: every file of one Run over a batched input shares
    /// it (`StudioInputBatch`). Optional and additive; a single run leaves it nil.
    package var batchGroup: UUID? = nil
    /// The "Run variations" submission this row is one of (`StudioVariations`): every run of the
    /// group shares the id. Optional and additive, so rows written before variations decode as nil.
    package var variationGroup: UUID? = nil

    package var isStarred: Bool { isFavorite == true }

    /// The model this row ran with: a thread records it directly, a run carries it in its draft,
    /// and a row from before drafts were recorded still names it in its `--model` argument.
    package var recordedModelID: String? {
        if let model, !model.isBlank { return model }
        if let model = commandDraft?.model, !model.isBlank { return model }
        return Self.modelFlagValue(in: commandPreview)
    }

    /// The value after `--model` (or `-m`, or `--model=`) in a command line, if any.
    package static func modelFlagValue(in commandPreview: String) -> String? {
        let tokens = commandPreview.split(whereSeparator: \.isWhitespace).map(String.init)
        if let flag = tokens.firstIndex(where: { $0 == "--model" || $0 == "-m" }), flag + 1 < tokens.count {
            return tokens[flag + 1]
        }
        return tokens.lazy.compactMap { token in
            token.hasPrefix("--model=") ? String(token.dropFirst("--model=".count)) : nil
        }.first
    }

    package var displayTitle: String {
        if let customTitle, !customTitle.isBlank { return customTitle }
        if let firstUser = messages?.first(where: { $0.role == .user })?.content,
           !firstUser.isBlank {
            return firstUser
        }
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { return trimmed }
        // A run on the shared task workspace without a prompt is known by what it read (the
        // folder Discover scanned, the plan Run plan checked), else by its command rather than
        // the mode it files under.
        if templateID?.studioTask.usesTaskDraft == true {
            if let inputURL, !inputURL.lastPathComponent.isEmpty { return inputURL.lastPathComponent }
            return displayKindTitle
        }
        return mode.title
    }

    package var displayKindTitle: String {
        guard let templateID, let template = CommandCatalog.template(id: templateID) else {
            return mode.title
        }
        return template.title
    }

    package var displaySystemImage: String {
        guard let templateID, let template = CommandCatalog.template(id: templateID) else {
            return mode.systemImage
        }
        return template.systemImage
    }

    package var allArtifactURLs: [URL] {
        var seen = Set<URL>()
        return ([outputURL].compactMap { $0 } + (artifactURLs ?? [])).filter { seen.insert($0).inserted }
    }

    package var isConversation: Bool {
        messages != nil
    }

    /// The receipt role recorded for one artifact, or nil for the primary output and for rows
    /// whose run predates receipts.
    package func layerOffset(for url: URL) -> StudioLayerOffset {
        layerOffsets?[url.lastPathComponent] ?? .zero
    }

    package func artifactRole(for url: URL) -> String? {
        artifactRoles?[url.standardizedFileURL.path]
    }

    /// A display label for one artifact's role ("Detections", "DAW bundle"), or nil when the run
    /// reported none.
    package func artifactRoleLabel(for url: URL) -> String? {
        StudioArtifactRole.label(for: artifactRole(for: url))
    }
}

package enum ModelReadinessState: Equatable {
    /// No check has run for this mode yet. Distinct from `.unknown` so the card before the first
    /// probe never reads as a failure.
    case notChecked
    case checking
    case ready
    case missingModel(String)
    case unsupported(String)
    /// The check itself failed. `detail` is the CLI's own last meaningful line, kept beside the
    /// plain message because a wrong model location or missing binary is undiagnosable without it.
    case unknown(String, detail: String? = nil)

    package var blocksRun: Bool {
        switch self {
        case .notChecked, .checking, .missingModel, .unsupported, .unknown:
            return true
        case .ready:
            return false
        }
    }

    package var canPull: Bool {
        if case .missingModel = self {
            return true
        }
        return false
    }

    package var isChecking: Bool {
        if case .checking = self {
            return true
        }
        return false
    }

    /// The readiness card's heading. Plain words: the card is the first thing a new user meets.
    package var title: String {
        switch self {
        case .notChecked: return "Not checked yet"
        case .checking: return "Checking the model"
        case .ready: return "Ready"
        case .missingModel: return "Model needed"
        case .unsupported: return "Can't run on this Mac"
        case .unknown: return "Couldn't check the model"
        }
    }

    /// One sentence under the heading. Models are named the way the Models page names them
    /// (`titles`); the id stays in the model chip's tooltip.
    package func message(titles: StudioModelTitles) -> String {
        switch self {
        case .notChecked:
            return "The model hasn't been checked yet."
        case .checking:
            return "Checking whether the model is on this Mac…"
        case .ready:
            return "Ready to run on this Mac."
        case .missingModel(let model):
            return "\(StudioModelNaming.displayName(model, titles: titles)) isn't on this Mac. Download it once and it stays."
        case .unsupported(let reason):
            return reason
        case .unknown(let reason, _):
            return reason
        }
    }

    /// The CLI's own words behind a failed check, for the card's muted second line.
    package var detail: String? {
        if case .unknown(_, let detail) = self { return detail }
        return nil
    }
}

package struct StudioModelCapability: Equatable {
    package let modelID: String
    package let isSupported: Bool
    package var blockedOnlyByMemory = false
    package let minimumUnifiedMemoryGB: Int?
    package let recommendedUnifiedMemoryGB: Int?
    package let download: String?
    package let reason: String?

    package func unavailableMessage(titles: StudioModelTitles) -> String? {
        guard !isSupported else { return nil }
        if let reason, !reason.isBlank {
            return reason
        }
        let name = StudioModelNaming.displayName(modelID, titles: titles)
        if let minimumUnifiedMemoryGB {
            return "\(name) needs at least \(minimumUnifiedMemoryGB) GB of unified memory."
        }
        return "\(name) can't run on this Mac."
    }
}

package struct StudioModelCapabilityReport: Equatable {
    package let capabilitiesByID: [String: StudioModelCapability]
    package let recommendedChatModelID: String?
    package let recommendedCodeModelID: String?
}

package enum ModelCapabilitiesParser {
    package static func report(from output: String) -> StudioModelCapabilityReport {
        if let jsonReport = jsonReport(from: output) {
            return jsonReport
        }
        return StudioModelCapabilityReport(
            capabilitiesByID: capabilities(from: output),
            recommendedChatModelID: nil,
            recommendedCodeModelID: nil
        )
    }

    package static func capabilities(from output: String) -> [String: StudioModelCapability] {
        var capabilities: [String: StudioModelCapability] = [:]
        var current: CapabilityBuilder?

        func flushCurrent() {
            guard let built = current?.build() else { return }
            capabilities[built.modelID] = built
        }

        for line in output.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }

            if trimmed.hasPrefix("- ") {
                flushCurrent()
                current = CapabilityBuilder(header: trimmed)
                continue
            }

            guard var builder = current else { continue }
            builder.read(fieldLine: trimmed)
            current = builder
        }

        flushCurrent()
        return capabilities
    }

    private static func jsonReport(from output: String) -> StudioModelCapabilityReport? {
        guard let data = jsonObjectData(in: output) else { return nil }

        struct Payload: Decodable {
            package struct ChatBand: Decodable {
                package let modelID: String
            }
            package struct RecommendedModel: Decodable {
                package let id: String?
                package let modelID: String?
            }
            package struct Model: Decodable {
                package let id: String
                package let aliases: [String]?
                package let supported: Bool
                package let blockedOnlyByMemory: Bool?
                package let minimumUnifiedMemoryGB: Int?
                package let recommendedUnifiedMemoryGB: Int?
                package let download: String?
                package let reasons: [String]?
            }

            package let recommendedChatModel: ChatBand?
            package let recommendedCodeModel: RecommendedModel?
            package let models: [Model]
        }

        guard let payload = try? JSONDecoder().decode(Payload.self, from: data) else { return nil }
        var capabilities = Dictionary(uniqueKeysWithValues: payload.models.map { model in
            (
                model.id,
                StudioModelCapability(
                    modelID: model.id,
                    isSupported: model.supported,
                    blockedOnlyByMemory: model.blockedOnlyByMemory == true,
                    minimumUnifiedMemoryGB: model.minimumUnifiedMemoryGB,
                    recommendedUnifiedMemoryGB: model.recommendedUnifiedMemoryGB,
                    download: model.download,
                    reason: model.reasons?.joined(separator: " ")
                )
            )
        })
        // Saved drafts can name an older ID. Keep one inventory row and index
        // readiness and hardware restrictions by every spelling the CLI accepts.
        for model in payload.models {
            for alias in model.aliases ?? [] where capabilities[alias] == nil {
                capabilities[alias] = capabilities[model.id]
            }
        }
        return StudioModelCapabilityReport(
            capabilitiesByID: capabilities,
            recommendedChatModelID: payload.recommendedChatModel?.modelID,
            recommendedCodeModelID: payload.recommendedCodeModel?.modelID
                ?? payload.recommendedCodeModel?.id
        )
    }

    private static func jsonObjectData(in text: String) -> Data? {
        guard let start = text.firstIndex(of: "{"),
              let end = text.lastIndex(of: "}"),
              start < end else { return nil }
        return String(text[start...end]).data(using: .utf8)
    }
}

private struct CapabilityBuilder {
    var modelID: String
    var isSupported: Bool
    var minimumUnifiedMemoryGB: Int?
    var recommendedUnifiedMemoryGB: Int?
    var download: String?
    var reason: String?

    init?(header: String) {
        let statusSuffix: String
        if header.hasSuffix("[supported]") {
            statusSuffix = "[supported]"
            isSupported = true
        } else if header.hasSuffix("[unsupported]") {
            statusSuffix = "[unsupported]"
            isSupported = false
        } else {
            return nil
        }

        let id = header
            .dropFirst(2)
            .dropLast(statusSuffix.count)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { return nil }
        modelID = id
    }

    mutating func read(fieldLine: String) {
        if fieldLine.hasPrefix("memory:") {
            let values = Self.memoryValues(from: fieldLine)
            minimumUnifiedMemoryGB = values.minimum
            recommendedUnifiedMemoryGB = values.recommended
        } else if fieldLine.hasPrefix("download:") {
            download = Self.value(after: "download:", in: fieldLine)
        } else if fieldLine.hasPrefix("reason:") {
            reason = Self.value(after: "reason:", in: fieldLine)
        }
    }

    func build() -> StudioModelCapability {
        StudioModelCapability(
            modelID: modelID,
            isSupported: isSupported,
            minimumUnifiedMemoryGB: minimumUnifiedMemoryGB,
            recommendedUnifiedMemoryGB: recommendedUnifiedMemoryGB,
            download: download,
            reason: reason
        )
    }

    private static func value(after prefix: String, in line: String) -> String {
        String(line.dropFirst(prefix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func memoryValues(from line: String) -> (minimum: Int?, recommended: Int?) {
        let parts = line
            .replacingOccurrences(of: "memory:", with: "")
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }

        let minimum = parts.first { $0.hasPrefix("minimum ") }.flatMap { Self.firstInteger(in: $0) }
        let recommended = parts.first { $0.hasPrefix("recommended ") }.flatMap { Self.firstInteger(in: $0) }
        return (minimum, recommended)
    }

    private static func firstInteger(in text: String) -> Int? {
        let digits = text.drop { !$0.isNumber }.prefix { $0.isNumber }
        return Int(digits)
    }
}

/// A parsed progress update emitted by long-running CLI commands (e.g. `model pull`).
package struct StudioRunProgress: Equatable {
    package let label: String
    /// 0...1 when a percentage is known; nil for indeterminate (bytes-only) progress.
    package let fractionCompleted: Double?
    /// Human-readable detail such as "1.2 GB / 3.4 GB" or "(45 MB/s)" or "extracting…".
    package let detail: String?
}

/// Parses the progress lines `mere.run` writes to stderr — model download/extraction
/// (`[image-zimage-turbo-4bit] 45%  1.2 GB / 3.4 GB`) and per-step generation, in both the
/// human `Generating (2/4)` form and the `--progress-json` NDJSON event stream — into a
/// single determinate-or-indeterminate value the canvas can render.
package enum StudioProgressParser {
    private struct GenerationProgressEvent: Decodable {
        let event: String
        let stage: String
        let step: Int
        let totalSteps: Int

        enum CodingKeys: String, CodingKey {
            case event
            case stage
            case step
            case totalSteps = "total_steps"
        }
    }

    package static func parse(_ rawLine: String) -> StudioRunProgress? {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)

        // Structured generation progress (from `--progress-json`):
        // {"event":"progress","stage":"denoising","step":2,"total_steps":4}
        if line.hasPrefix("{"), let generation = parseGenerationJSON(line) {
            return generation
        }

        // Human generation progress the CLI prints during denoising, e.g. "Generating (2/4)".
        if let generation = parseGeneratingLine(line) {
            return generation
        }

        if let task = parseTaskProgressLine(line) {
            return task
        }

        return parseDownloadLine(line)
    }

    /// "Generating (2/4)" → a determinate step fraction (the CLI prints 1-based steps).
    private static func parseGeneratingLine(_ line: String) -> StudioRunProgress? {
        guard let marker = line.range(of: "Generating (") else { return nil }
        let inner = line[marker.upperBound...]
        guard let slash = inner.firstIndex(of: "/"),
              let close = inner.firstIndex(of: ")"), slash < close else { return nil }
        let stepText = inner[inner.startIndex..<slash].trimmingCharacters(in: .whitespaces)
        let totalText = inner[inner.index(after: slash)..<close].trimmingCharacters(in: .whitespaces)
        guard let step = Int(stepText), let total = Int(totalText), total > 0 else { return nil }
        let current = min(max(step, 0), total)
        return StudioRunProgress(
            label: "Generating",
            fractionCompleted: Double(current) / Double(total),
            detail: "Step \(current) of \(total)"
        )
    }

    /// Human labels for the stage names the `--progress-json` lanes emit: the image and video
    /// generation stages (`GenerationStage`), the speech stages (`TTSStage`), and the music
    /// milestones. The label names the stage the CLI reported, so the feed card and the Activity
    /// popover read "Denoising 15/24". A stage this build does not know is humanized from its own
    /// name, so a newer CLI still renders a labelled bar.
    private static let jsonStageLabels: [String: String] = [
        "loadingModel": "Loading model",
        "loadingEncoder": "Loading encoder",
        "encodingText": "Encoding prompt",
        "encodingReferenceImages": "Encoding references",
        "loadingVAE": "Loading VAE",
        "loadingTransformer": "Loading transformer",
        "loadingLoRA": "Loading adapter",
        "denoising": "Denoising",
        "decoding": "Decoding",
        "saving": "Saving output",
        "preprocessingReference": "Preparing reference",
        "encodingReference": "Encoding reference",
        "buildingPrompt": "Building prompt",
        "tokenizing": "Tokenizing",
        "generating": "Generating",
        "semantic": "Semantic frames",
        "window": "Window",
    ]

    /// One NDJSON progress event, in the convention every `--progress-json` lane follows:
    /// `step` is 0-based while a stage runs, each determinate stage ends with exactly one event
    /// whose `step == total_steps`, and `total_steps == 0` marks an indeterminate stage (token
    /// streaming with no known length). Indeterminate stages resolve to a labelled value with no
    /// fraction, which every progress surface renders as a spinner rather than a 0% bar.
    private static func parseGenerationJSON(_ line: String) -> StudioRunProgress? {
        guard let data = line.data(using: .utf8),
              let progress = try? JSONDecoder().decode(GenerationProgressEvent.self, from: data),
              progress.event == "progress",
              !progress.stage.isBlank else { return nil }
        let label = jsonStageLabels[progress.stage] ?? humanizedStage(progress.stage)
        guard progress.totalSteps > 0 else {
            // Indeterminate: report how far it has come without claiming a percentage.
            let detail = progress.step > 0 ? "Step \(progress.step)" : nil
            return StudioRunProgress(label: label, fractionCompleted: nil, detail: detail)
        }
        let current = min(progress.step + 1, progress.totalSteps) // the CLI emits a 0-based step index
        return StudioRunProgress(
            label: label,
            fractionCompleted: Double(current) / Double(progress.totalSteps),
            detail: "Step \(current) of \(progress.totalSteps)"
        )
    }

    /// "encodingSomething" / "encoding-something" → "Encoding something".
    private static func humanizedStage(_ stage: String) -> String {
        var words = ""
        for character in stage.replacingOccurrences(of: "-", with: " ")
            .replacingOccurrences(of: "_", with: " ") {
            if character.isUppercase, !words.isEmpty, words.last != " " {
                words.append(" ")
                words.append(contentsOf: character.lowercased())
            } else {
                words.append(character)
            }
        }
        return words.prefix(1).uppercased() + words.dropFirst()
    }

    /// Specialist workflows use concise human progress lines rather than the image-generation
    /// JSON stream. Recognize their stable step ratios so Advanced and Library runs get the same
    /// determinate feedback as the primary canvas.
    private static func parseTaskProgressLine(_ line: String) -> StudioRunProgress? {
        let descriptors: [(marker: String, label: String)] = [
            ("Training (", "Training"),
            ("ACE-Step adapter step ", "Training"),
            ("Denoising ", "Denoising"),
            ("Encoding dataset (", "Encoding dataset"),
            ("Realtime frame ", "Realtime music"),
            ("Sampling sparse structure ", "Sparse structure"),
            ("Sampling O-Voxel shape latent ", "Shape"),
            ("Sampling PBR texture latent ", "PBR texture"),
            ("Running temporal window ", "Temporal depth"),
        ]
        if let descriptor = descriptors.first(where: { line.contains($0.marker) }),
           let markerRange = line.range(of: descriptor.marker) {
            let tail = line[markerRange.upperBound...]
            let separatorRange = tail.range(of: "/") ?? tail.range(of: " of ")
            if let separatorRange {
                let stepDigits = tail[..<separatorRange.lowerBound].reversed().prefix { $0.isNumber }.reversed()
                let totalDigits = tail[separatorRange.upperBound...].prefix { $0.isNumber }
                if let step = Int(String(stepDigits)),
                   let total = Int(String(totalDigits)),
                   total > 0 {
                    let current = min(max(step, 0), total)
                    var detail = "Step \(current) of \(total)"
                    if let lossRange = line.range(of: "loss", options: .caseInsensitive) {
                        let loss = line[lossRange.lowerBound...]
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        if !loss.isEmpty { detail += " · \(loss)" }
                    }
                    return StudioRunProgress(
                        label: descriptor.label,
                        fractionCompleted: Double(current) / Double(total),
                        detail: detail
                    )
                }
            }
        }

        return parseSpecialistStage(line)
    }

    private static func parseSpecialistStage(_ line: String) -> StudioRunProgress? {
        let scailStages: [String: String] = [
            "loadingModel": "Loading model",
            "loadingEncoder": "Loading encoder",
            "encodingText": "Encoding prompt",
            "encodingReferenceImages": "Encoding references",
            "loadingVAE": "Loading VAE",
            "loadingTransformer": "Loading transformer",
            "loadingLoRA": "Loading adapter",
            "decoding": "Decoding video",
            "saving": "Saving output",
        ]
        if let label = scailStages[line] {
            return StudioRunProgress(label: label, fractionCompleted: nil, detail: nil)
        }

        let prefixes: [(String, String)] = [
            ("[image-to-3d]", "TripoSR"),
            ("[image-to-3d-trellis2]", "TRELLIS.2"),
            ("[image-to-3d-multiview]", "InstantMesh"),
            ("[image-to-3d-flito]", "FLiTo"),
            ("[depth-video]", "Video depth"),
            ("[geometry]", "Geometry"),
            ("[geometry-multiview]", "Multi-view geometry"),
        ]
        guard let entry = prefixes.first(where: { line.hasPrefix($0.0) }) else { return nil }
        let detail = line.dropFirst(entry.0.count)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return StudioRunProgress(
            label: entry.1,
            fractionCompleted: nil,
            detail: detail.isEmpty ? nil : detail
        )
    }

    private static func parseDownloadLine(_ line: String) -> StudioRunProgress? {
        guard line.hasPrefix("["), let close = line.firstIndex(of: "]") else { return nil }
        let label = String(line[line.index(after: line.startIndex)..<close])
            .trimmingCharacters(in: .whitespaces)
        guard !label.isEmpty else { return nil }

        var rest = String(line[line.index(after: close)...]).trimmingCharacters(in: .whitespaces)
        guard !rest.isEmpty else { return nil }

        var fraction: Double?
        let tokens = rest.split(separator: " ").map(String.init)
        if let first = tokens.first, first.hasSuffix("%"), let pct = Double(first.dropLast()) {
            fraction = min(100, max(0, pct)) / 100.0
            rest = tokens.dropFirst().joined(separator: " ").trimmingCharacters(in: .whitespaces)
        }

        let collapsed = rest
            .replacingOccurrences(of: "  ", with: " ")
            .trimmingCharacters(in: .whitespaces)
        let detail = collapsed.isEmpty ? nil : collapsed

        let looksLikeProgress = fraction != nil
            || collapsed.contains("/")
            || collapsed.lowercased().contains("extracting")
            || collapsed.range(
                of: #"\b\d+(\.\d+)?\s?(B|KB|MB|GB|TB)\b"#,
                options: .regularExpression
            ) != nil
        guard looksLikeProgress else { return nil }

        return StudioRunProgress(label: label, fractionCompleted: fraction, detail: detail)
    }
}

/// Extracts the output-artifact path a `mere.run` command reports on stdout.
///
/// The CLI's contract (AGENTS.md: stdout is machine-readable, stderr is diagnostic) is that
/// media commands print the artifact path as a bare line, e.g. `/Users/me/out.png`, while the
/// directory/OCR commands print `input -> output` pairs. Progress and logs go to stderr, so a
/// media command's stdout is effectively just its result path(s). Transcription prints
/// transcript text and reports no path here — the explicit `--output` location covers it.
package enum StudioResultParser {
    /// Output-artifact paths parsed from `stdout`, most-recently-emitted first.
    package static func outputPaths(fromStdout stdout: String) -> [String] {
        var paths: [String] = []
        let lines = stdout
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        for line in lines.reversed() {
            if let separator = line.range(of: " -> ") ?? line.range(of: " → ") {
                // `input -> output` pair (vision ocr/caption): the artifact is the right side.
                let rhs = String(line[separator.upperBound...]).trimmingCharacters(in: .whitespaces)
                if isPathLike(rhs) { paths.append(rhs) }
            } else if isPathLike(line) {
                paths.append(line)
            }
        }
        return paths
    }

    /// True when a line is an absolute or tilde-rooted filesystem path rather than prose.
    package static func isPathLike(_ candidate: String) -> Bool {
        candidate.hasPrefix("/") || candidate.hasPrefix("~/")
    }
}

/// The CLI's structured result line, printed as the final stdout line when a run was launched
/// with `--receipt`:
///
///     {"event":"result","exit":0,"outputs":[{"kind":"image","path":"/abs/out.png"}]}
///
/// The first output is the run's primary artifact; the rest are sidecars carrying a `role`
/// (`detections`, `masks`, `recipe`, …). Only a successful run prints one, so `exit` is always
/// `0`. Human output above the line is unchanged, which is why parsing scans the trailing lines
/// rather than assuming the receipt is last: a resident process or a shell wrapper may print
/// after it.
package struct StudioRunReceipt: Decodable, Equatable {
    package struct Output: Decodable, Equatable {
        package let path: String
        /// The CLI's output kind (`image`, `video`, `audio`, `text`, `json`, `directory`). Kept
        /// as a string so a kind the app does not know yet still decodes.
        package let kind: String
        /// The sidecar's purpose; nil for the primary artifact.
        package let role: String?

        package var url: URL {
            URL(fileURLWithPath: NSString(string: path).expandingTildeInPath)
        }
    }

    package static let eventName = "result"
    /// How many trailing stdout lines are searched for the receipt.
    package static let trailingLineLimit = 40

    package let event: String
    package let exit: Int32
    package let outputs: [Output]
    /// The CLI's "has no effect" warnings for the run; absent when there were none.
    package var warnings: [String]?

    /// The last receipt in `stdout`, or nil when the run predates `--receipt` or did not emit one.
    /// Lines that merely look like JSON are skipped, so a trailing progress or protocol line
    /// after the receipt does not hide it.
    package static func parse(stdout: String) -> StudioRunReceipt? {
        let candidates = stdout
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { $0.hasPrefix("{") && $0.contains("\"\(eventName)\"") }
            .suffix(trailingLineLimit)
        for line in candidates.reversed() {
            guard let data = line.data(using: .utf8),
                  let receipt = try? JSONDecoder().decode(StudioRunReceipt.self, from: data),
                  receipt.event == eventName else {
                continue
            }
            return receipt
        }
        return nil
    }

    /// `stdout` without its receipt lines, so a receipt never reaches the console log, a library
    /// row's captured text, or a transcript the CLI printed to stdout.
    package static func strippingReceiptLines(from stdout: String) -> String {
        guard stdout.contains("\"\(eventName)\"") else { return stdout }
        return stdout
            .components(separatedBy: "\n")
            .filter { !isReceiptLine($0) }
            .joined(separator: "\n")
    }

    package static func isReceiptLine(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("{"), trimmed.contains("\"\(eventName)\""),
              let data = trimmed.data(using: .utf8),
              let receipt = try? JSONDecoder().decode(StudioRunReceipt.self, from: data) else {
            return false
        }
        return receipt.event == eventName
    }
}

/// The receipt vocabulary for what a sidecar file is, so the output grid and the Analyze result
/// column label sidecars instead of guessing from a file extension. Unknown roles (a newer CLI
/// than this build) keep their raw string and are humanized for display.
package enum StudioArtifactRole {
    package static let structuredPrompt = "structured-prompt"
    package static let timings = "timings"
    package static let detections = "detections"
    package static let tracking = "tracking"
    package static let masks = "masks"
    package static let candidate = "candidate"
    package static let stem = "stem"
    package static let lyrics = "lyrics"
    package static let recipe = "recipe"
    package static let composition = "composition"
    package static let profile = "profile"
    package static let dawBundle = "daw-bundle"

    /// Every role the CLI emits today, in the order the receipt lists them per family.
    package static let known = [
        structuredPrompt, timings, detections, tracking, masks,
        candidate, stem, lyrics, recipe, composition, profile, dawBundle,
    ]

    private static let labels: [String: String] = [
        structuredPrompt: "Structured prompt",
        timings: "Timings",
        detections: "Detections",
        tracking: "Tracking",
        masks: "Masks",
        candidate: "Candidate",
        stem: "Stem",
        lyrics: "Lyrics",
        recipe: "Recipe",
        composition: "Composition",
        profile: "Profile",
        dawBundle: "DAW bundle",
    ]

    /// A display label for a role: the known title, or the raw role humanized ("foo-bar" → "Foo bar").
    package static func label(for role: String?) -> String? {
        guard let role, !role.isBlank else { return nil }
        if let label = labels[role] { return label }
        let words = role.replacingOccurrences(of: "-", with: " ")
            .replacingOccurrences(of: "_", with: " ")
        return words.prefix(1).uppercased() + words.dropFirst()
    }

    /// The role of a file discovered by probing rather than reported by a receipt. It reads the
    /// same draft fields `StudioArtifactDiscovery` used to find the file, so older CLIs label
    /// their sidecars the same way a receipt would.
    package static func inferred(for url: URL, templateID: CommandTemplateID, draft: CommandDraft) -> String? {
        let path = url.standardizedFileURL.path
        func matches(_ candidate: String) -> Bool {
            guard !candidate.isBlank else { return false }
            let expanded = URL(fileURLWithPath: NSString(string: candidate).expandingTildeInPath)
            return expanded.standardizedFileURL.path == path
        }
        func isInside(_ candidate: String) -> Bool {
            guard !candidate.isBlank else { return false }
            let expanded = URL(fileURLWithPath: NSString(string: candidate).expandingTildeInPath)
                .standardizedFileURL.path
            return path == expanded || path.hasPrefix(expanded + "/")
        }

        if matches(draft.visionJSONOutputPath) || matches(draft.visionJSONLOutput) {
            return templateID == .visionTrack || templateID == .visionTrackLive ? tracking : detections
        }
        if isInside(draft.visionMaskOutputDirectory) { return masks }
        if matches(draft.musicRecipeOutput) { return recipe }
        if matches(draft.musicLRCOutput) { return lyrics }
        if isInside(draft.musicDAWBundle) { return dawBundle }

        let name = url.lastPathComponent
        if name.contains(".candidate-") { return candidate }
        if name.contains(".stem-") { return stem }
        if name.hasSuffix(".recipe.json") { return recipe }
        if name.hasSuffix(".lrc") { return lyrics }
        return nil
    }
}

package enum StudioArtifactDiscovery {
    /// Discovers deterministic sidecars and bundles produced by one typed run. The primary output
    /// stays first, followed by related files in stable filename order.
    package static func urls(
        templateID: CommandTemplateID,
        draft: CommandDraft,
        primaryOutput: URL?,
        reportedOutputs: [URL] = [],
        fileManager: FileManager = .default
    ) -> [URL] {
        var candidates = [URL]()
        if let primaryOutput { candidates.append(primaryOutput) }
        candidates.append(contentsOf: reportedOutputs)

        if [
            .visionGround, .visionSegment, .visionTrack, .visionTrackLive,
            .visionFaceDetect, .visionFaceEmbed, .visionFaceCompare,
            .visionPose, .visionFlow,
        ].contains(templateID) {
            appendPath(draft.visionJSONOutputPath, to: &candidates)
        }
        if templateID == .visionFaceBatch {
            appendPath(draft.visionJSONLOutput, to: &candidates)
        }
        if templateID == .visionSegment || templateID == .visionTrack {
            appendDirectory(
                draft.visionMaskOutputDirectory,
                to: &candidates,
                fileManager: fileManager
            )
        }

        if templateID == .musicGenerate, let primaryOutput {
            let directory = primaryOutput.deletingLastPathComponent()
            let stem = primaryOutput.deletingPathExtension().lastPathComponent
            if let siblings = try? fileManager.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            ) {
                candidates.append(contentsOf: siblings.filter { url in
                    let name = url.lastPathComponent
                    return name.hasPrefix("\(stem).candidate-")
                        || name.hasPrefix("\(stem).stem-")
                        || name == "\(stem).recipe.json"
                        || name == "\(stem).lrc"
                })
            }
            appendPath(draft.musicRecipeOutput, to: &candidates)
            appendPath(draft.musicLRCOutput, to: &candidates)
            appendDirectory(draft.musicDAWBundle, to: &candidates, fileManager: fileManager)
        }

        if [.imageTrainLoRA, .textTrainLoRA, .musicTrainAdapter].contains(templateID),
           let primaryOutput {
            let directory = primaryOutput.deletingLastPathComponent()
            let stem = primaryOutput.deletingPathExtension().lastPathComponent
            if let siblings = try? fileManager.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            ) {
                candidates.append(contentsOf: siblings.filter {
                    $0.deletingPathExtension().lastPathComponent.hasPrefix(stem)
                        || $0.lastPathComponent.hasPrefix(stem)
                })
            }
            appendDirectory(
                directory.appendingPathComponent("samples", isDirectory: true).path,
                to: &candidates,
                fileManager: fileManager
            )
        }

        if let primaryOutput,
           (try? primaryOutput.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
            appendDirectory(primaryOutput.path, to: &candidates, fileManager: fileManager)
        }

        var seen = Set<String>()
        return candidates
            .filter { fileManager.fileExists(atPath: $0.path) }
            .filter { seen.insert($0.standardizedFileURL.path).inserted }
            .sorted { lhs, rhs in
                if lhs == primaryOutput { return true }
                if rhs == primaryOutput { return false }
                return lhs.lastPathComponent.localizedStandardCompare(rhs.lastPathComponent) == .orderedAscending
            }
    }

    private static func appendPath(_ path: String, to urls: inout [URL]) {
        guard !path.isBlank else { return }
        urls.append(URL(fileURLWithPath: NSString(string: path).expandingTildeInPath))
    }

    private static func appendDirectory(
        _ path: String,
        to urls: inout [URL],
        fileManager: FileManager
    ) {
        guard !path.isBlank else { return }
        let directory = URL(
            fileURLWithPath: NSString(string: path).expandingTildeInPath,
            isDirectory: true
        )
        guard fileManager.fileExists(atPath: directory.path) else { return }
        urls.append(directory)
        guard let enumerator = fileManager.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return }
        for case let url as URL in enumerator.prefix(200) {
            if (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
                urls.append(url)
            }
        }
    }
}

package enum ModelReadinessParser {
    package static func state(
        for modelID: String,
        modelListOutput: String,
        titles: StudioModelTitles = .none
    ) -> ModelReadinessState {
        guard !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .ready
        }

        let rows = modelListOutput
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        for row in rows {
            let fields = row.components(separatedBy: .whitespaces).filter { !$0.isEmpty }
            guard fields.first == modelID else { continue }

            let normalized = row.lowercased()
            if normalized.contains("unsupported") {
                return .unsupported("\(StudioModelNaming.displayName(modelID, titles: titles)) can't run on this Mac.")
            }
            if normalized.contains("installed") || normalized.contains("ready") || normalized.contains("present") {
                return .ready
            }
            return .missingModel(modelID)
        }

        return .unknown(
            "\(StudioModelNaming.displayName(modelID, titles: titles)) isn't in the model list. "
                + "Check the model location in Settings, or choose another model."
        )
    }
}

/// A model location the CLI's inventory skipped: a drive that did not answer in time (often
/// because macOS is waiting on its removable- or network-volume access prompt) or one macOS denied.
package struct StudioSkippedModelLocation: Equatable {
    package enum Problem: String, Decodable {
        case unresponsive
        case denied
    }

    package let path: String
    package let problem: Problem

    package init(path: String, problem: Problem) {
        self.path = path
        self.problem = problem
    }
}

/// A parsed snapshot of `mere.run status --json` for the Studio status pill.
package struct StudioServerStatus: Equatable {
    package let health: String
    package let loadedModels: [String]
    package let installedCount: Int
    /// Older CLIs omit the field and never skip a location.
    package var skippedLocations: [StudioSkippedModelLocation] = []

    package var isReachable: Bool {
        let normalized = health.lowercased()
        return normalized == "ok" || normalized == "up" || normalized == "healthy"
            || normalized == "reachable" || !loadedModels.isEmpty
    }

    package var loadedModelSummary: String? {
        loadedModels.first
    }

    package static func parse(jsonStdout: String) -> StudioServerStatus? {
        guard let data = jsonObjectData(in: jsonStdout) else { return nil }
        struct Snapshot: Decodable {
            package struct Server: Decodable {
                package let health: String?
                package let loadedModels: [String]?
            }
            package struct InstalledModel: Decodable { let id: String }
            package struct LocationIssue: Decodable {
                let path: String
                let problem: StudioSkippedModelLocation.Problem
            }
            package let server: Server?
            package let installedModels: [InstalledModel]?
            package let modelLocationIssues: [LocationIssue]?
        }
        guard let snapshot = try? JSONDecoder().decode(Snapshot.self, from: data) else { return nil }
        return StudioServerStatus(
            health: snapshot.server?.health ?? "unknown",
            loadedModels: snapshot.server?.loadedModels ?? [],
            installedCount: snapshot.installedModels?.count ?? 0,
            skippedLocations: (snapshot.modelLocationIssues ?? []).map {
                StudioSkippedModelLocation(path: $0.path, problem: $0.problem)
            }
        )
    }

    /// The CLI may emit diagnostics around the JSON; isolate the top-level object.
    private static func jsonObjectData(in text: String) -> Data? {
        guard let start = text.firstIndex(of: "{"),
              let end = text.lastIndex(of: "}"),
              start < end else { return nil }
        return String(text[start...end]).data(using: .utf8)
    }
}

/// One offline `guide` topic from `guide --list --json`, with the command path used to fetch it.
package struct StudioGuideTopic: Identifiable, Equatable {
    package let id: String
    package let title: String
    package let commandPath: [String]
    package var models: [String] = []
    package var category: String = ""

    package var isModelGuide: Bool { commandPath.isEmpty }

    package func matches(_ query: String) -> Bool {
        let words = query.split(whereSeparator: \.isWhitespace)
        let searchable = ([title, category] + models + commandPath).joined(separator: " ")
        return words.allSatisfy { searchable.localizedCaseInsensitiveContains(String($0)) }
    }

    package static func parseModels(listJSON: String) -> [StudioGuideTopic] {
        guard let data = jsonArrayData(in: listJSON) else { return [] }
        struct Item: Decodable {
            let topic: String
            let title: String
            let category: String
            let models: [String]
        }
        guard let items = try? JSONDecoder().decode([Item].self, from: data) else { return [] }
        return items.map {
            StudioGuideTopic(
                id: $0.topic, title: $0.title, commandPath: [], models: $0.models,
                category: $0.category
            )
        }
    }

    package static func parse(listJSON: String) -> [StudioGuideTopic] {
        guard let data = jsonArrayData(in: listJSON) else { return [] }
        struct Item: Decodable { let topic: String; let title: String; let commands: [String] }
        guard let items = try? JSONDecoder().decode([Item].self, from: data) else { return [] }
        return items.map { item in
            let path = (item.commands.first ?? item.topic).split(separator: " ").map(String.init)
            return StudioGuideTopic(id: item.topic, title: item.title, commandPath: path)
        }
    }

    package static func parseContent(payloadJSON: String) -> String? {
        guard let data = jsonObjectData(in: payloadJSON) else { return nil }
        struct Payload: Decodable { let content: String }
        return (try? JSONDecoder().decode(Payload.self, from: data))?.content
    }

    private static func jsonArrayData(in text: String) -> Data? {
        guard let start = text.firstIndex(of: "["),
              let end = text.lastIndex(of: "]"),
              start < end else { return nil }
        return String(text[start...end]).data(using: .utf8)
    }

    private static func jsonObjectData(in text: String) -> Data? {
        guard let start = text.firstIndex(of: "{"),
              let end = text.lastIndex(of: "}"),
              start < end else { return nil }
        return String(text[start...end]).data(using: .utf8)
    }
}

/// A saved voice-clone profile from `speech profile list` (tab-separated id/name/updatedAt).
package struct StudioVoiceProfile: Identifiable, Equatable {
    package let id: String
    package let name: String
    package let updatedAt: String

    package static func parse(listOutput: String) -> [StudioVoiceProfile] {
        listOutput.components(separatedBy: .newlines).compactMap { line in
            let parts = line.components(separatedBy: "\t")
            guard parts.count >= 2 else { return nil }
            let id = parts[0].trimmingCharacters(in: .whitespaces)
            let name = parts[1].trimmingCharacters(in: .whitespaces)
            guard !id.isEmpty, !name.isEmpty else { return nil }
            return StudioVoiceProfile(id: id, name: name, updatedAt: parts.count > 2 ? parts[2] : "")
        }
    }
}
