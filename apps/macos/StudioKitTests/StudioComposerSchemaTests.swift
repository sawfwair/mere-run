@testable import StudioKit
import Foundation
import MereRunContract
import UniformTypeIdentifiers
import XCTest

final class StudioComposerSchemaTests: XCTestCase {
    // MARK: - Slots

    func testEveryPromptModeDeclaresItsSlotsAndTheyMapToRealDraftFields() {
        let expectedSlotIDs: [StudioMode: [String]] = [
            .createImage: ["input", "references"],
            .video: ["startFrame", "endFrame", "audio"],
            .music: ["source", "timbre"],
            .speak: ["referenceAudio"],
            .chat: ["image", "chatAudio", "chatVideo"],
            .code: [],
            .readImage: ["input"],
            .findObjects: ["input"],
            .segment: ["input"],
            .track: ["input"],
            .listen: ["input"],
            .sfx: [],
        ]
        for mode in StudioMode.allCases {
            let slots = mode.attachmentSlots
            XCTAssertEqual(slots.map(\.id), expectedSlotIDs[mode], "\(mode) slot declaration drifted")
            XCTAssertEqual(Set(slots.map(\.id)).count, slots.count, "\(mode) declares a duplicate slot id")
            for slot in slots {
                XCTAssertFalse(slot.acceptedTypes.isEmpty, "\(mode).\(slot.id) accepts nothing")
                var draft = StudioDraft()
                draft.reset(for: mode)
                XCTAssertFalse(slot.isFilled(in: draft), "\(mode).\(slot.id) starts filled")
                let url = URL(fileURLWithPath: "/tmp/sample.\(Self.sampleExtension(for: slot))")
                slot.attach([url], to: &draft)
                XCTAssertEqual(slot.paths(in: draft), [url.path], "\(mode).\(slot.id) did not store the attachment")
                XCTAssertEqual(slot.caption(in: draft), url.lastPathComponent)
                slot.clear(in: &draft)
                XCTAssertFalse(slot.isFilled(in: draft), "\(mode).\(slot.id) did not clear")
            }
        }
    }

    func testRequiredSlotsMatchTheModesThatRequireAnAttachment() {
        for mode in StudioMode.allCases {
            let hasRequiredSlot = mode.attachmentSlots.contains(where: \.isRequired)
            XCTAssertEqual(hasRequiredSlot, mode.requiresAttachment, "\(mode) required-slot flag drifted")
        }
    }

    func testSlotsFeedTheCommandTheModeBuilds() throws {
        var image = StudioDraft()
        image.reset(for: .createImage)
        // FLUX.2 Klein edits an input image and takes references.
        image.model = "image-flux2-klein-9b-bf16"
        image.prompt = "a mug"
        let slots = StudioMode.createImage.attachmentSlots
        slots[0].attach([URL(fileURLWithPath: "/tmp/in.png")], to: &image)
        slots[1].attach([URL(fileURLWithPath: "/tmp/ref-a.png"), URL(fileURLWithPath: "/tmp/ref-b.jpg")], to: &image)
        let request = try StudioCommandAdapter.makeRequest(mode: .createImage, draft: image, source: .contract)
        let arguments = request.template.arguments(from: request.draft, source: .contract)
        XCTAssertTrue(arguments.contains("/tmp/in.png"))
        XCTAssertTrue(arguments.contains("/tmp/ref-a.png"))
        XCTAssertTrue(arguments.contains("/tmp/ref-b.jpg"))

        var find = StudioDraft()
        find.reset(for: .findObjects)
        find.prompt = "every coffee cup"
        StudioMode.findObjects.attachmentSlots[0].attach([URL(fileURLWithPath: "/tmp/mug.png")], to: &find)
        let findRequest = try StudioCommandAdapter.makeRequest(mode: .findObjects, draft: find, source: .contract)
        let findArguments = findRequest.template.arguments(from: findRequest.draft, source: .contract)
        XCTAssertTrue(findArguments.contains("/tmp/mug.png"))
        XCTAssertFalse(findArguments.contains("--threshold"), "vision ground has no threshold flag")

        var segment = StudioDraft()
        segment.reset(for: .segment)
        segment.prompt = "the cup"
        segment.visionThreshold = 0.3
        StudioMode.segment.attachmentSlots[0].attach([URL(fileURLWithPath: "/tmp/mug.png")], to: &segment)
        let segmentRequest = try StudioCommandAdapter.makeRequest(mode: .segment, draft: segment, source: .contract)
        let segmentArguments = segmentRequest.template.arguments(from: segmentRequest.draft, source: .contract)
        let thresholdIndex = try XCTUnwrap(segmentArguments.firstIndex(of: "--threshold"))
        XCTAssertEqual(segmentArguments[thresholdIndex + 1], "0.3")
    }

    func testListSlotAppendsWithoutDuplicatesAndSingleSlotReplaces() {
        var draft = StudioDraft()
        draft.reset(for: .music)
        let slots = StudioMode.music.attachmentSlots
        let source = slots[0]
        let timbre = slots[1]
        source.attach([URL(fileURLWithPath: "/tmp/a.wav")], to: &draft)
        source.attach([URL(fileURLWithPath: "/tmp/b.wav")], to: &draft)
        XCTAssertEqual(draft.musicSourceAudio, "/tmp/b.wav")
        timbre.attach([URL(fileURLWithPath: "/tmp/t1.wav")], to: &draft)
        timbre.attach([URL(fileURLWithPath: "/tmp/t1.wav"), URL(fileURLWithPath: "/tmp/t2.mp3")], to: &draft)
        XCTAssertEqual(timbre.paths(in: draft), ["/tmp/t1.wav", "/tmp/t2.mp3"])
        XCTAssertEqual(timbre.caption(in: draft), "t1.wav +1")
    }

    func testSlotsRejectFilesOfTheWrongKind() {
        var draft = StudioDraft()
        draft.reset(for: .video)
        let audio = StudioMode.video.attachmentSlots[2]
        audio.attach([URL(fileURLWithPath: "/tmp/frame.png")], to: &draft)
        XCTAssertTrue(draft.audioPath.isEmpty)
        audio.attach([URL(fileURLWithPath: "/tmp/track.wav")], to: &draft)
        XCTAssertEqual(draft.audioPath, "/tmp/track.wav")
        // Attaching LTX audio keeps the run producing audio + video, as the popover picker did.
        XCTAssertEqual(draft.videoOutputMode, .audioVideo)
        XCTAssertEqual(draft.videoQuality, .final)
    }

    func testReferenceVoiceSwitchesSpeakToCloneMode() {
        var draft = StudioDraft()
        draft.reset(for: .speak)
        XCTAssertEqual(draft.voiceMode, "style")
        StudioMode.speak.attachmentSlots[0].attach([URL(fileURLWithPath: "/tmp/me.wav")], to: &draft)
        XCTAssertEqual(draft.voiceMode, "clone")
        XCTAssertEqual(draft.refAudioPath, "/tmp/me.wav")
    }

    func testBreezeCloneComposerSendsReferenceTranscript() throws {
        var draft = StudioDraft()
        draft.reset(for: .speak)
        draft.model = "speech-tts-breeze-2"
        draft.prompt = "A new sentence."
        draft.voiceMode = "clone"
        draft.refAudioPath = "/tmp/reference.wav"
        XCTAssertThrowsError(try StudioCommandAdapter.makeRequest(mode: .speak, draft: draft, source: .contract))

        draft.refText = "The exact reference words."
        let request = try StudioCommandAdapter.makeRequest(mode: .speak, draft: draft, source: .contract)
        let arguments = request.template.arguments(from: request.draft, source: .contract)
        let index = try XCTUnwrap(arguments.firstIndex(of: "--ref-text"))
        XCTAssertEqual(arguments[index + 1], draft.refText)
    }

    func testCanvasDropRoutesToTheFirstEmptySlotThatAcceptsTheFile() {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        draft.model = "image-flux2-klein-9b-bf16"
        XCTAssertTrue(draft.attach(dropped: [URL(fileURLWithPath: "/tmp/one.png")], for: .createImage, source: .contract))
        XCTAssertEqual(draft.inputPath, "/tmp/one.png")
        XCTAssertTrue(draft.attach(dropped: [URL(fileURLWithPath: "/tmp/two.png")], for: .createImage, source: .contract))
        XCTAssertEqual(draft.inputPath, "/tmp/one.png")
        XCTAssertEqual(draft.referenceImagePaths, "/tmp/two.png")
        XCTAssertFalse(draft.attach(dropped: [URL(fileURLWithPath: "/tmp/song.wav")], for: .createImage, source: .contract))

        var code = StudioDraft()
        code.reset(for: .code)
        XCTAssertFalse(code.attach(dropped: [URL(fileURLWithPath: "/tmp/one.png")], for: .code, source: .contract))
    }

    func testChatImageSlotCollapsesToThePaperclipUntilFilled() {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.model = "vision-chat-gemma4-12b"
        XCTAssertFalse(StudioMode.chat.showsAttachmentWell(for: draft, source: .contract))
        StudioMode.chat.attachmentSlots[0].attach([URL(fileURLWithPath: "/tmp/photo.png")], to: &draft)
        XCTAssertTrue(StudioMode.chat.showsAttachmentWell(for: draft, source: .contract))

        var image = StudioDraft()
        image.reset(for: .createImage)
        XCTAssertTrue(StudioMode.createImage.showsAttachmentWell(for: image, source: .contract))
        var sfx = StudioDraft()
        sfx.reset(for: .sfx)
        XCTAssertFalse(StudioMode.sfx.showsAttachmentWell(for: sfx, source: .contract))
    }

    func testChatWellsFollowWhatTheModelsFamilyReads() {
        let cases: [(model: String, slots: [String])] = [
            // Gemma 4 text: no well and no paperclip.
            ("text-chat-gemma4-12b-4bit", []),
            // Vision families read an image only.
            ("vision-chat-gemma4-12b", ["image"]),
            ("vision-chat-lfm25-3b-8bit", ["image"]),
            ("vision-chat-medgemma-2-e4b-4bit", ["image", "chatAudio", "chatVideo"]),
            ("vision-chat-medgemma-2-26b-a4b-4bit", ["image", "chatVideo"]),
            // Nemotron 3 Nano Omni reads all three.
            ("omni-chat-nemotron3-nano-30b-a3b-bf16", ["image", "chatAudio", "chatVideo"]),
        ]
        for (model, expected) in cases {
            var draft = StudioDraft()
            draft.reset(for: .chat)
            draft.model = model
            XCTAssertEqual(StudioMode.chat.attachmentSlots(for: draft, source: .contract).map(\.id), expected, model)
            XCTAssertFalse(StudioMode.chat.showsAttachmentWell(for: draft, source: .contract), "\(model) starts collapsed")
        }

        var vision = StudioDraft()
        vision.reset(for: .chat)
        vision.model = "vision-chat-gemma4-12b"
        XCTAssertEqual(StudioMode.chat.paperclipSlots(for: vision, source: .contract).map(\.id), ["image"])
        XCTAssertFalse(vision.attach(dropped: [URL(fileURLWithPath: "/tmp/clip.wav")], for: .chat, source: .contract))
        XCTAssertNil(vision.chatAudioPath)
    }

    func testChatDropsAndPastesRouteByFileType() {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        XCTAssertEqual(StudioMode.chat.paperclipSlots(for: draft, source: .contract).map(\.id), ["image", "chatAudio", "chatVideo"])
        let files = ["/tmp/clip.mp4", "/tmp/voice.m4a", "/tmp/photo.jpg"].map { URL(fileURLWithPath: $0) }
        XCTAssertTrue(draft.attach(dropped: files, for: .chat, source: .contract))
        XCTAssertEqual(draft.inputPath, "/tmp/photo.jpg")
        XCTAssertEqual(draft.chatAudioPath, "/tmp/voice.m4a")
        XCTAssertEqual(draft.chatVideoPath, "/tmp/clip.mp4")
        XCTAssertEqual(StudioMode.chat.wellSlots(for: draft, source: .contract).map(\.id), ["image", "chatAudio", "chatVideo"])
        XCTAssertTrue(StudioMode.chat.paperclipSlots(for: draft, source: .contract).isEmpty, "a full well hides the paperclip")

        // A second clip replaces the first: a turn carries one of each.
        XCTAssertTrue(draft.attach(dropped: [URL(fileURLWithPath: "/tmp/other.wav")], for: .chat, source: .contract))
        XCTAssertEqual(draft.chatAudioPath, "/tmp/other.wav")

        // Clearing a slot stores nil, so the draft encodes as one that never held it.
        StudioMode.chat.attachmentSlots[1].clear(in: &draft)
        XCTAssertNil(draft.chatAudioPath)
    }

    func testAChatAttachmentTheNewModelCannotReadStaysInTheWell() {
        var draft = StudioDraft()
        draft.reset(for: .chat)
        draft.model = "omni-chat-nemotron3-nano-30b-a3b-bf16"
        draft.attach(dropped: [URL(fileURLWithPath: "/tmp/voice.wav")], for: .chat, source: .contract)
        draft.model = "vision-chat-gemma4-12b"
        XCTAssertEqual(StudioMode.chat.attachmentSlots(for: draft, source: .contract).map(\.id), ["image"])
        XCTAssertEqual(StudioMode.chat.unreadAttachmentSlots(for: draft, source: .contract).map(\.id), ["chatAudio"])
        XCTAssertEqual(StudioMode.chat.wellSlots(for: draft, source: .contract).map(\.id), ["chatAudio"])
        XCTAssertTrue(StudioMode.chat.showsAttachmentWell(for: draft, source: .contract))
    }

    // MARK: - Chips

    func testEveryPromptModeShowsTwoToFourChipsEndingWithOrIncludingTheModel() {
        for mode in StudioMode.allCases {
            let chips = mode.composerChips
            XCTAssertTrue((1...4).contains(chips.count), "\(mode) shows \(chips.count) chips")
            XCTAssertTrue(chips.contains(.model), "\(mode) has no model chip")
            XCTAssertEqual(Set(chips).count, chips.count, "\(mode) repeats a chip")
        }
        XCTAssertEqual(StudioMode.createImage.composerChips, [.dimensions, .steps, .seed, .model])
        XCTAssertEqual(StudioMode.chat.composerChips, [.model, .thinking])
        XCTAssertEqual(StudioMode.findObjects.composerChips, [.model], "vision ground has no threshold")
        XCTAssertEqual(StudioMode.segment.composerChips, [.threshold, .model])
    }

    func testAspectPresetsRoundTripThroughTheDraft() throws {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        let presets = StudioAspectPreset.presets(for: .createImage)
        let square = try XCTUnwrap(presets.first { $0.label == "1:1" })
        XCTAssertTrue(square.matches(draft))

        let wide = try XCTUnwrap(presets.first { $0.label == "16:9" })
        wide.apply(to: &draft)
        XCTAssertEqual(draft.width, 1344)
        XCTAssertEqual(draft.height, 768)
        XCTAssertTrue(wide.matches(draft))
        XCTAssertEqual(StudioComposerPresets.dimensionsTitle(draft), "1344 × 768")
        XCTAssertFalse(square.matches(draft))

        for preset in StudioAspectPreset.presets(for: .video) {
            XCTAssertEqual(preset.width % 64, 0, "\(preset.label) video width is not a multiple of 64")
            XCTAssertEqual(preset.height % 64, 0, "\(preset.label) video height is not a multiple of 64")
        }
        var video = StudioDraft()
        video.reset(for: .video)
        XCTAssertEqual(video.width, 1536)
        XCTAssertEqual(video.height, 1024)
        XCTAssertTrue(StudioAspectPreset.presets(for: .video).contains { $0.matches(video) })
    }

    func testSeedModesReadAndWriteTheDraftSeed() {
        var draft = StudioDraft()
        draft.reset(for: .createImage)
        XCTAssertEqual(StudioSeedMode(draft: draft), .random)
        XCTAssertEqual(StudioSeedMode(draft: draft).chipTitle, "Seed random")

        StudioSeedMode.fixed(8812).apply(to: &draft)
        XCTAssertEqual(draft.seed, "8812")
        XCTAssertEqual(StudioSeedMode(draft: draft), .fixed(8812))
        XCTAssertEqual(StudioSeedMode(draft: draft).chipTitle, "Seed 8812")

        draft.seed = " 42 "
        XCTAssertEqual(StudioSeedMode(draft: draft), .fixed(42))
        draft.seed = "random"
        XCTAssertEqual(StudioSeedMode(draft: draft), .random)

        StudioSeedMode.random.apply(to: &draft)
        XCTAssertEqual(draft.seed, "")
    }

    func testChipTitlesFollowTheDraft() {
        var image = StudioDraft()
        image.reset(for: .createImage)
        XCTAssertEqual(StudioComposerPresets.stepsTitle(image, mode: .createImage), "Model steps")
        image.steps = 1
        XCTAssertEqual(StudioComposerPresets.stepsTitle(image, mode: .createImage), "1 step")

        var music = StudioDraft()
        music.reset(for: .music)
        XCTAssertEqual(StudioComposerPresets.stepsTitle(music, mode: .music), "Preset steps")
        XCTAssertEqual(StudioComposerPresets.durationTitle(music, mode: .music), "Preset length")
        music.useDuration = true
        music.durationSeconds = 90
        XCTAssertEqual(StudioComposerPresets.durationTitle(music, mode: .music), "90 s")

        var video = StudioDraft()
        video.reset(for: .video)
        XCTAssertEqual(StudioComposerPresets.durationTitle(video, mode: .video), "65 frames")

        var sfx = StudioDraft()
        sfx.reset(for: .sfx)
        XCTAssertEqual(StudioComposerPresets.durationTitle(sfx, mode: .sfx), "10 s")
        sfx.durationSeconds = 2.5
        XCTAssertEqual(StudioComposerPresets.durationTitle(sfx, mode: .sfx), "2.5 s")

        var segment = StudioDraft()
        segment.reset(for: .segment)
        XCTAssertEqual(StudioComposerPresets.thresholdTitle(segment), "Threshold 0.05")
        segment.visionThreshold = 0.3
        XCTAssertEqual(StudioComposerPresets.thresholdTitle(segment), "Threshold 0.3")

        XCTAssertEqual(StudioComposerPresets.thinkingTitle(.hide), "Thinking off")
        XCTAssertEqual(StudioComposerPresets.thinkingTitle(.automatic), "Thinking auto")
    }

    // MARK: - Model chip

    func testModelChoicesAreFilteredToTheModeCategoryWithInstalledFirst() {
        let inventory = [
            row("image-zimage-turbo-4bit", category: "image", status: "installed"),
            row("image-flux2-klein-9b-bf16", category: "image", status: "missing"),
            row("text-chat-qwen36-35b-a3b-optiq-4bit", category: "text-chat", status: "installed"),
            row("vision-chat-gemma4-12b", category: "vision-chat", status: "installed"),
            row("vision-ground-falcon-perception", category: "vision-ground", status: "missing"),
            row("speech-tts-qwen3-1.7b-voicedesign", category: "speech-tts", status: "installed"),
            row("music-acestep-1.5-turbo", category: "music", status: "installed"),
        ]

        XCTAssertEqual(
            StudioMode.createImage.modelChoices(from: inventory, source: .contract).map(\.id),
            ["image-zimage-turbo-4bit", "image-flux2-klein-9b-bf16"]
        )
        XCTAssertEqual(
            StudioMode.chat.modelChoices(from: inventory, source: .contract).map(\.id),
            ["text-chat-qwen36-35b-a3b-optiq-4bit", "vision-chat-gemma4-12b"]
        )
        XCTAssertEqual(StudioMode.findObjects.modelChoices(from: inventory, source: .contract).map(\.id), ["vision-ground-falcon-perception"])
        XCTAssertEqual(StudioMode.speak.modelChoices(from: inventory, source: .contract).map(\.id), ["speech-tts-qwen3-1.7b-voicedesign"])
        XCTAssertEqual(StudioMode.music.modelChoices(from: inventory, source: .contract).map(\.id), ["music-acestep-1.5-turbo"])
        XCTAssertTrue(StudioMode.video.modelChoices(from: inventory, source: .contract).isEmpty)
    }

    func testSavedAliasSelectsTheInstalledCheckpoint() {
        let row = StudioModelInventoryRow(
            id: "image-flux2-klein-4b-bf16", category: "image", status: "installed", size: "8 GB",
            usageTerms: nil, aliases: ["image-klein-max"]
        )
        let scope = StudioModelScope(mode: .createImage, draft: StudioDraft(), source: .contract)
        XCTAssertEqual(scope.selectingInstalledDefault(model: "image-klein-max", from: [row]), row.id)
        XCTAssertEqual(scope.selectingInstalledDefault(model: "/tmp/image-klein-max", from: [row]), "/tmp/image-klein-max")
    }

    func testEveryModeDefaultModelFallsInsideItsOwnCategories() throws {
        for mode in StudioMode.allCases {
            let template = try XCTUnwrap(CommandCatalog.template(id: mode.defaultTemplateID))
            guard !template.defaultModel.isEmpty else { continue }
            // Managed model ids start with their `model list` category ("image-", "vision-ground-").
            XCTAssertTrue(
                mode.modelCategories.contains { template.defaultModel.hasPrefix($0 + "-") },
                "\(mode) default model \(template.defaultModel) is outside its chip categories"
            )
        }
    }

    func testDisplayModelNameDropsCategoryPrefixes() {
        XCTAssertEqual(StudioModelNaming.displayName("image-zimage-turbo-4bit", titles: .none), "Z-Image Turbo 4-bit")
        XCTAssertEqual(StudioModelNaming.displayName("vision-ground-falcon-perception", titles: .none), "Falcon Perception")
        XCTAssertEqual(StudioModelNaming.displayName("speech-tts-qwen3-1.7b-voicedesign", titles: .none), "Qwen3 1.7B VoiceDesign")
        XCTAssertEqual(StudioModelNaming.displayName("text-agent-deepseek-v4-flash", titles: .none), "Deepseek V4 Flash")
    }

    /// One helper serves the chip, the picker, the thread list, the Models page and the Activity
    /// popover, so a model that the cards print as "Qwen3.6-VL 4B" never reads "Qwen3.6 Vl 4b".
    func testDisplayModelNameKeepsTheCasingModelCardsPrint() {
        XCTAssertEqual(StudioModelNaming.displayName("vision-chat-qwen3.6-vl-4b", titles: .none), "Qwen3.6-VL 4B")
        XCTAssertEqual(StudioModelNaming.displayName("text-chat-qwen3.6-4b", titles: .none), "Qwen3.6 4B")
        XCTAssertEqual(StudioModelNaming.displayName("speech-asr-parakeet-tdt", titles: .none), "Parakeet TDT")
        XCTAssertEqual(StudioModelNaming.displayName("music-magenta-rt2-medium", titles: .none), "Magenta RT2 Medium")
        XCTAssertEqual(StudioModelNaming.displayName("video-ltx2-fast", titles: .none), "LTX-2 Fast")
        XCTAssertEqual(StudioModelNaming.displayName("speech-tts-kokoro-82m", titles: .none), "Kokoro 82M")
        XCTAssertEqual(StudioModelNaming.displayName("text-chat-q38-mtp", titles: .none), "Q38 MTP")
        XCTAssertEqual(StudioModelNaming.displayName("image-zimage-nano-lora", titles: .none), "Z-Image Nano LoRA")
        // A repository-qualified id keeps only its leaf, and an unknown token still title-cases.
        XCTAssertEqual(StudioModelNaming.displayName("mere-run/image-zimage-turbo", titles: .none), "Z-Image Turbo")
    }

    /// The inventory's title wins wherever it is known, so the Library chip, the picker, and
    /// the readiness card print what the Models page prints; ids the inventory has not named
    /// keep the formatted fallback. Titles are a value the caller holds, so nothing here can
    /// leak into another test or another window.
    func testDisplayModelNamePrefersTheInventoryTitleWhenKnown() {
        let titled = StudioModelInventoryRow(
            id: "image-zimage-turbo-4bit", category: "image", status: "installed", size: "2.1 GB",
            usageTerms: nil, title: "Z-Image Turbo (4-bit)"
        )
        let untitled = StudioModelInventoryRow(
            id: "video-ltx2-fast", category: "video", status: "installed", size: "9 GB", usageTerms: nil
        )
        let titles = StudioModelTitles(rows: [titled, untitled])
        XCTAssertEqual(StudioModelNaming.displayName("image-zimage-turbo-4bit", titles: titles), "Z-Image Turbo (4-bit)")
        XCTAssertEqual(StudioModelNaming.displayName(titled), "Z-Image Turbo (4-bit)")
        XCTAssertEqual(StudioModelNaming.displayName("video-ltx2-fast", titles: titles), "LTX-2 Fast")
        XCTAssertEqual(StudioModelNaming.displayName(untitled), "LTX-2 Fast")
        XCTAssertEqual(StudioModelNaming.displayLabel(for: .createImage, model: "image-zimage-turbo-4bit", titles: titles), "Z-Image Turbo (4-bit)")
        XCTAssertEqual(
            ModelReadinessState.missingModel("image-zimage-turbo-4bit").message(titles: titles),
            "Z-Image Turbo (4-bit) isn't on this Mac. Download it once and it stays."
        )
        XCTAssertEqual(StudioModelNaming.displayName("image-zimage-turbo-4bit", titles: .none), "Z-Image Turbo 4-bit")
        XCTAssertEqual(StudioModelTitles(rows: [untitled]), .none, "rows without titles add nothing")
    }

    // MARK: - Helpers

    private static func sampleExtension(for slot: StudioAttachmentSlot) -> String {
        if slot.acceptedTypes.contains(where: { UTType.png.conforms(to: $0) }) { return "png" }
        if slot.acceptedTypes.contains(where: { UTType.wav.conforms(to: $0) }) { return "wav" }
        return "mp4"
    }

    private func row(_ id: String, category: String, status: String) -> StudioModelInventoryRow {
        StudioModelInventoryRow(id: id, category: category, status: status, size: "1 GB", usageTerms: nil)
    }
}
