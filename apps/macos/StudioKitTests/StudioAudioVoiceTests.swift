import Foundation
import MereRunContract
import StudioTestSupport
@testable import StudioKit
import XCTest

/// Audio ▸ Who Spoke, Enhance, Separate, Live, and Voice ▸ Voices on their task drafts: each
/// builds the argv its page built from a `CommandDraft`, the documents the pages read decode,
/// the live launch turns on what the session needs, and the Voices page's create and delete
/// run through the task runner.
@MainActor
final class StudioAudioVoiceTests: XCTestCase {
    func testFishRealtimeScopesRecordingAndMicrophoneControls() throws {
        var draft = try XCTUnwrap(StudioTaskDraft(task: .audioRealtime))
        XCTAssertEqual(draft.templateID, .speechRealtime)
        XCTAssertEqual(draft.model, "speech-fish-realtime1-mini-atd")
        let capability = MereRunCapabilityCatalog.speechRealtime
        XCTAssertNotNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        draft.form["--live"] = .flag(true)
        XCTAssertNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        XCTAssertTrue(draft.arguments(source: .contract).contains("--live"))
        draft.form["--input"] = .text("/tmp/conversation.wav")
        XCTAssertNotNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        draft.model = "speech-fish-realtime1-mini-thinker"
        draft.form["--system"] = .text("Keep answers short.")
        draft.form["--live"] = .flag(false)
        draft.form["--paced"] = .flag(true)
        XCTAssertNotNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        draft.form["--atd-model"] = .text("speech-fish-realtime1-mini-atd")
        XCTAssertNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        XCTAssertTrue(StudioTaskSchema.hiddenFlags(for: capability).contains("--resident"))
        let args = draft.arguments(source: .contract)
        XCTAssertTrue(args.contains("--paced"))
        XCTAssertFalse(args.contains("--live"))
        XCTAssertTrue(args.contains("Keep answers short."))
        XCTAssertTrue(args.contains("/tmp/conversation.wav"))
        XCTAssertEqual(draft.primaryInputPath, "/tmp/conversation.wav")
        draft.form["--input"] = .unset
        draft.form["--live"] = .flag(true)
        XCTAssertNotNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        draft.form["--paced"] = .flag(false)
        XCTAssertNil(StudioCommandChecks.message(for: capability, draft: draft.form))
        XCTAssertTrue(draft.arguments(source: .contract).contains("--live"))
    }

    func testRecordedVoiceRouteKeepsTheManifestPathAsOneArgument() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .speechRoute))
        var draft = StudioTaskDraft(templateID: .speechRoute)
        draft.setArgument(0, "/tmp/voice examples/conversation.json")
        XCTAssertEqual(draft.arguments(source: .contract), ["speech", "route", "/tmp/voice examples/conversation.json"])
        XCTAssertEqual(draft.primaryInputPath, "/tmp/voice examples/conversation.json")
        XCTAssertTrue(StudioTask.audioTranscribe.commandTemplates.contains { $0.id == template.id })
        let analyze = try XCTUnwrap(StudioTask.audioTranscribe.analyzeArchetype)
        XCTAssertEqual(analyze.inputKind(for: template.id), .file)
        XCTAssertEqual(analyze.views(for: template.id), [.json])
        XCTAssertTrue(analyze.nextActions(for: template.id).isEmpty)
    }

    // MARK: - Argv parity with the retired pages

    private func fixedOutput(_ path: String, in draft: inout StudioTaskDraft, flag: String) {
        draft.form[flag] = .text(path)
    }

    func testWhoSpokeTaskDraftBuildsTheVoicePagesArgv() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .speechDiarize))
        var legacy = template.defaultDraft()
        legacy.inputPath = "/tmp/standup.wav"
        legacy.outputPath = "/tmp/standup-speakers.json"
        var draft = StudioTaskDraft(templateID: .speechDiarize)
        draft.setArgument(0, "/tmp/standup.wav")
        fixedOutput("/tmp/standup-speakers.json", in: &draft, flag: "--output")
        XCTAssertEqual(draft.arguments(source: .contract), template.arguments(from: legacy, source: .contract))
        XCTAssertEqual(draft.primaryInputPath, "/tmp/standup.wav")

        // The Nemotron 3 switch and its input buffer, as the page's buttons set them.
        legacy.model = "speech-diarization-nemotron3"
        legacy.speechDiarizationLatency = "0.64"
        legacy.speechDiarizationFormat = "rttm"
        legacy.outputPath = "/tmp/standup-speakers.rttm"
        draft.model = "speech-diarization-nemotron3"
        draft.form["--latency"] = .text("0.64")
        draft.form["--format"] = .text("rttm")
        fixedOutput("/tmp/standup-speakers.rttm", in: &draft, flag: "--output")
        XCTAssertEqual(draft.arguments(source: .contract), template.arguments(from: legacy, source: .contract))
    }

    /// Sortformer, the default, always runs offline, so its page offers no input buffer; Nemotron 3
    /// streams, and its page offers the buffer as a chip beside the format.
    func testWhoSpokeOffersTheModelFormatAndInputBufferAsChips() throws {
        var draft = StudioTaskDraft(templateID: .speechDiarize)
        let chips = StudioTaskSchema.essentials(for: .audioWhoSpoke, draft: draft, source: .contract).map(\.flag)
        XCTAssertEqual(chips, ["--format"], "the model chip is drawn separately")
        let sections = StudioTaskSchema.sections(for: .audioWhoSpoke, draft: draft, source: .contract)
        XCTAssertEqual(Set(sections.flatMap(\.fields).map(\.flag)),
                       ["--model", "--format", "--threshold", "--min-duration", "--merge-gap"])
        XCTAssertEqual(StudioTaskSchema.advanced(for: .audioWhoSpoke, draft: draft, source: .contract).map(\.flag), ["--quiet"])
        draft.model = "speech-diarization-nemotron3"
        XCTAssertEqual(
            StudioTaskSchema.essentials(for: .audioWhoSpoke, draft: draft, source: .contract).map(\.flag),
            ["--format", "--latency"]
        )
        let slot = try XCTUnwrap(StudioTaskSchema.primarySlot(for: .speechDiarize))
        XCTAssertEqual(slot.storage, .argument(0))
        XCTAssertTrue(slot.acceptedTypes.contains(.audio))
    }

    /// The input buffer follows the runtime family the contract resolves, so a blank model reads
    /// as the Sortformer default: Sortformer runs offline, so a streaming buffer stays in the
    /// draft but leaves the command line, and Nemotron 3 sends it.
    func testDiarizeInputBufferFollowsTheModelFamily() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .speechDiarize))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/standup.wav"
        draft.speechDiarizationLatency = "1.04"
        for model in ["speech-diarization-sortformer-4spk-v2.1", ""] {
            draft.model = model
            XCTAssertNil(template.validationMessage(for: draft, source: .contract), model)
            XCTAssertFalse(template.arguments(from: draft, source: .contract).contains("--latency"), model)
        }
        draft.model = "speech-diarization-nemotron3"
        XCTAssertNil(template.validationMessage(for: draft, source: .contract))
        XCTAssertTrue(template.arguments(from: draft, source: .contract).contains("1.04"))
    }

    func testEnhanceTaskDraftBuildsTheAudioToolsPagesArgv() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .audioEnhance))
        var legacy = template.defaultDraft()
        legacy.inputPath = "/tmp/memo.wav"
        legacy.outputPath = "/tmp/memo-48k.wav"
        legacy.model = "audio-enhance-universr-audio"
        legacy.audioInputRate = 16_000
        legacy.audioODEMethod = "rk4"
        legacy.audioODESteps = 8
        legacy.audioGuidanceScale = 2
        legacy.audioChunkSeconds = 12
        legacy.audioDType = "float16"
        var draft = StudioTaskDraft(templateID: .audioEnhance)
        draft.setArgument(0, "/tmp/memo.wav")
        fixedOutput("/tmp/memo-48k.wav", in: &draft, flag: "--output")
        draft.model = "audio-enhance-universr-audio"
        draft.form["--input-rate"] = .integer(16_000)
        draft.form["--ode-method"] = .text("rk4")
        draft.form["--ode-steps"] = .integer(8)
        draft.form["--guidance-scale"] = .number(2)
        draft.form["--chunk-seconds"] = .integer(12)
        draft.form["--dtype"] = .text("float16")
        XCTAssertEqual(draft.arguments(source: .contract), template.arguments(from: legacy, source: .contract))
        XCTAssertEqual(StudioTaskSchema.essentials(for: .audioEnhance, draft: draft, source: .contract).map(\.flag), ["--dtype"])
    }

    func testAudioEditIsVoiceEditNotAnEnhanceVariant() {
        XCTAssertEqual(StudioTask.audioEnhance.variantTemplates.map(\.id), [.audioEnhance])
        XCTAssertNil(StudioTaskSchema.variantField(for: .audioEnhance))
        XCTAssertEqual(StudioTask.voiceEdit.variantTemplates.map(\.id), [.audioEdit])
        XCTAssertEqual(CommandTemplateID.audioEdit.studioDomain, .voice)
        XCTAssertEqual(StudioTask.voiceEdit.archetype, .generate)
        XCTAssertEqual(StudioTask.voiceEdit.generateArchetype?.primaryOutput, .audio)
    }

    /// Separating stems has one home, Music ▸ Separate; Audio ▸ Enhance hands off to it.
    func testSeparateLivesOnlyInMusic() {
        XCTAssertFalse(StudioDomain.audio.tasks.contains { $0.title == "Separate" })
        XCTAssertTrue(StudioTask.audioEnhance.analyzeArchetype?.siblingTasks.contains(.musicSeparate) == true)
    }

    func testSeparateTaskDraftBuildsTheAudioToolsPagesArgv() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .musicSeparate))
        var legacy = template.defaultDraft()
        legacy.inputPath = "/tmp/late-set.wav"
        legacy.outputPath = "/tmp/late-set-stems"
        legacy.model = "music-separate-bs-roformer-4stem"
        legacy.audioOverlap = 4
        legacy.audioDType = "float32"
        for task in [StudioTask.musicSeparate] {
            var draft = try XCTUnwrap(StudioTaskDraft(task: task))
            XCTAssertEqual(draft.templateID, .musicSeparate)
            draft.setArgument(0, "/tmp/late-set.wav")
            fixedOutput("/tmp/late-set-stems", in: &draft, flag: "--output-dir")
            draft.model = "music-separate-bs-roformer-4stem"
            draft.form["--overlap"] = .integer(4)
            draft.form["--dtype"] = .text("float32")
            XCTAssertEqual(draft.arguments(source: .contract), template.arguments(from: legacy, source: .contract), "\(task)")
            XCTAssertTrue(task.runs(.musicSeparate))
        }
    }

    func testSeparateRowsShowOnTheMusicPage() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .musicSeparate))
        var draft = template.defaultDraft()
        draft.inputPath = "/tmp/late-set.wav"
        let row = StudioLibraryItem(
            id: UUID(), mode: .music, prompt: "", inputURL: URL(fileURLWithPath: "/tmp/late-set.wav"),
            outputURL: URL(fileURLWithPath: "/tmp/late-set-stems"), createdAt: Date(), updatedAt: Date(),
            status: .completed, exitCode: 0, commandPreview: "mere.run music separate late-set.wav",
            outputText: nil, templateID: .musicSeparate, commandDraft: draft
        )
        for task in [StudioTask.musicSeparate] {
            XCTAssertEqual(StudioFeedCardBuilder.cards(items: [row], task: task) { _ in nil }.map(\.id), [row.id], "\(task)")
        }
        XCTAssertTrue(StudioFeedCardBuilder.cards(items: [row], task: .audioEnhance) { _ in nil }.isEmpty)
    }

    func testAudioToolsPageDraftsImportOnce() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .musicSeparate))
        var parked = template.defaultDraft()
        parked.inputPath = "/tmp/late-set.wav"
        parked.model = "music-separate-mel-roformer-denoise"
        let sessions = StudioTaskSessions()
        sessions.set(parked, for: StudioTask.musicSeparate.rawValue + ".AudioTools.separationDraft")
        let imported = try XCTUnwrap(sessions.taskDraft(for: .musicSeparate))
        XCTAssertEqual(imported.primaryInputPath, "/tmp/late-set.wav")
        XCTAssertEqual(imported.model, "music-separate-mel-roformer-denoise")
    }

    // MARK: - Documents

    func testRTTMTimelineReadsIntoTheDiarizationDocument() throws {
        let rttm = """
        SPEAKER standup 1 0.400 9.400 <NA> <NA> speaker_0 <NA> <NA>
        SPEAKER standup 1 10.300 13.800 <NA> <NA> speaker_1 <NA> <NA>
        SPEAKER standup 1 24.600 3.300 <NA> <NA> speaker_0 <NA> <NA>

        """
        let document = try XCTUnwrap(StudioDiarizationDocument.rttm(rttm))
        XCTAssertEqual(document.speakerCount, 2)
        XCTAssertEqual(document.segments.map(\.speakerIndex), [0, 1, 0])
        XCTAssertEqual(document.segments.map(\.endSeconds), [9.8, 24.1, 27.9])
        XCTAssertEqual(document.durationSeconds, 27.9)
        XCTAssertEqual(document.speakers.map(\.name), ["Speaker 1", "Speaker 2"])
        guard case .diarization(let decoded) = try XCTUnwrap(StudioAnalyzeDocument.decode(Data(rttm.utf8))) else {
            return XCTFail("An RTTM timeline decodes as the diarization document")
        }
        XCTAssertEqual(decoded, document)
        XCTAssertNil(StudioDiarizationDocument.rttm("[00:04.120 --> 00:07.400] and that is the whole idea."))

        // Labels without the CLI's numeric suffix are numbered by first appearance, never mixed
        // with suffix numbers, so two labels cannot share an index.
        let mixed = """
        SPEAKER call 1 0.000 1.000 <NA> <NA> alice <NA> <NA>
        SPEAKER call 1 1.000 1.000 <NA> <NA> speaker_0 <NA> <NA>
        SPEAKER call 1 2.000 1.000 <NA> <NA> alice <NA> <NA>
        """
        let named = try XCTUnwrap(StudioDiarizationDocument.rttm(mixed))
        XCTAssertEqual(named.segments.map(\.speakerIndex), [0, 1, 0])
        XCTAssertEqual(named.speakerCount, 2)
        XCTAssertEqual(StudioAnalyzeDocumentSource.preferredExtensions(for: .speechDiarize), ["rttm"])
    }

    func testSeparationManifestDecodesAndTheAnalyzeDocumentPicksIt() throws {
        let json = """
        {
          "chunk_size" : 352800,
          "chunks" : 3,
          "created_at" : "2026-09-24T14:02:11Z",
          "elapsed_seconds" : 21.5,
          "manifest_path" : "/tmp/late-set-stems/separation.json",
          "model" : {
            "compute_type" : "float16",
            "id" : "music-separate-bs-roformer-viperx-1297",
            "license" : "MIT",
            "repository" : "mere-run/roformer",
            "revision" : "abc",
            "weights_sha256" : "00"
          },
          "overlap" : 2,
          "schema_version" : 1,
          "source" : {
            "channels" : 2,
            "frames" : 529200,
            "path" : "/tmp/late-set.wav",
            "sample_rate" : 44100,
            "sha256" : "11"
          },
          "stems" : [
            { "name" : "vocals", "path" : "/tmp/late-set-stems/vocals.wav", "sha256" : "22" },
            { "name" : "instrumental", "path" : "/tmp/late-set-stems/instrumental.wav", "sha256" : "33" }
          ]
        }
        """
        let manifest = try XCTUnwrap(StudioSeparationManifest.decode(Data(json.utf8)))
        XCTAssertEqual(manifest.stems.map(\.title), ["Vocals", "Instrumental"])
        XCTAssertEqual(manifest.summary, "2 stems · 3 chunks")
        XCTAssertEqual(manifest.model.id, "music-separate-bs-roformer-viperx-1297")
        let document = try XCTUnwrap(StudioAnalyzeDocument.decode(Data(json.utf8)))
        XCTAssertEqual(document, .separation(manifest))
        XCTAssertEqual(document.modelID, manifest.model.id)
        XCTAssertEqual(document.summary(detectionCount: 0), "2 stems · 3 chunks")
        XCTAssertTrue(document.speechSegments.isEmpty)
    }

    func testDeFormerStemTitlesExpandAbbreviatedSlotNames() {
        let stems = [
            "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
            "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
        ].map { StudioSeparationManifest.Stem(name: $0, path: "/tmp/\($0).wav") }
        XCTAssertEqual(stems.map(\.title), [
            "Drums", "Bass", "Vocals", "Piano", "Acoustic Guitar", "Electric Guitar",
            "Wind", "Pitched Percussion", "Keys", "Sitar", "SFX", "Strings",
        ])
    }

    // MARK: - Live listen

    func testLiveListenLaunchTurnsOnTheStreamingSwitchesWithoutParkingThem() throws {
        XCTAssertEqual(StudioTask.audioLive.variantTemplates.map(\.id), [.speechListen, .speechDiarizeLive])
        var listen = StudioTaskDraft(templateID: .speechListen)
        listen.form["--device"] = .text("BuiltInMicrophoneDevice")
        listen.form["--language"] = .text("en")
        XCTAssertEqual(listen.arguments(source: .contract), ["speech", "listen", "--device", "BuiltInMicrophoneDevice", "--language", "en"])
        XCTAssertEqual(
            listen.liveListenLaunch().arguments(source: .contract),
            ["speech", "listen", "--device", "BuiltInMicrophoneDevice", "--language", "en", "--quiet", "--jsonl"]
        )
        XCTAssertFalse(listen.arguments(source: .contract).contains("--jsonl"), "the parked draft never carries the launch switches")

        var speakers = listen
        speakers.switchTemplate(to: .speechDiarizeLive)
        XCTAssertEqual(speakers.text("--device"), "BuiltInMicrophoneDevice", "the microphone carries across the switch")
        XCTAssertEqual(speakers.model, "", "the switch clears the model; the CLI's default is Nemotron 3")
        speakers.form["--latency"] = .text("0.64")
        XCTAssertEqual(
            speakers.liveListenLaunch().arguments(source: .contract),
            ["speech", "diarize-live", "--device", "BuiltInMicrophoneDevice", "--latency", "0.64", "--quiet"]
        )
        XCTAssertEqual(
            StudioTaskDraft(templateID: .speechDiarizeLive).liveListenLaunch().arguments(source: .contract),
            ["speech", "diarize-live", "--model", "speech-diarization-nemotron3", "--quiet"]
        )
        for field in StudioTaskSchema.fields(for: .audioLive, draft: listen, source: .contract) + StudioTaskSchema.fields(for: .audioLive, draft: speakers, source: .contract)
        where StudioTaskDraft.liveListenOwnedFlags.contains(field.flag) {
            XCTAssertTrue(["--device", "--list-devices", "--stdin", "--jsonl", "--quiet"].contains(field.flag))
        }
    }

    func testListenDeviceListKeepsUIDSeparateFromDisplayName() {
        let devices = StudioListenDevice.parseList(
            "* BuiltInDeviceUID\tMacBook Pro Microphone\n  USBDeviceUID\tStudio USB Mic\n"
        )
        XCTAssertEqual(devices, [
            .init(uid: "BuiltInDeviceUID", name: "MacBook Pro Microphone", isDefault: true),
            .init(uid: "USBDeviceUID", name: "Studio USB Mic", isDefault: false),
        ])
    }

    // MARK: - Voices

    func testVoiceProfileDraftsBuildTheVoicePagesArgv() throws {
        let template = try XCTUnwrap(CommandCatalog.template(id: .speechProfileCreate))
        var legacy = template.defaultDraft()
        legacy.prompt = "Narrator"
        legacy.inputPath = "/tmp/narrator.wav"
        legacy.secondaryText = "A calm reading of the opening paragraph."
        legacy.language = "en"
        var draft = StudioTaskDraft(templateID: .speechProfileCreate)
        draft.form["--name"] = .text("Narrator")
        let slot = try XCTUnwrap(StudioTaskSchema.primarySlot(for: .speechProfileCreate), "the reference audio is a well slot")
        XCTAssertEqual(slot.storage, .flag("--audio"))
        XCTAssertTrue(slot.isRequired)
        slot.attach([URL(fileURLWithPath: "/tmp/narrator.wav")], to: &draft)
        draft.form["--text"] = .text("A calm reading of the opening paragraph.")
        draft.form["--language"] = .text("en")
        XCTAssertEqual(draft.arguments(source: .contract), template.arguments(from: legacy, source: .contract))
        XCTAssertEqual(draft.primaryInputPath, "/tmp/narrator.wav")

        let id = UUID()
        XCTAssertEqual(StudioTaskDraft.deletingVoiceProfile(id).arguments(source: .contract), ["speech", "profile", "delete", "--id", id.uuidString])
        XCTAssertEqual(StudioTask.voiceVoices.variantTemplates.map(\.id), [.speechProfileCreate])
    }

    func testVoiceProfileRecordResolvesItsReference() throws {
        // As the CLI's `VoiceProfileStore` encodes it: a default `JSONEncoder`, so dates are
        // seconds since 2001, read back with the default decoder the page uses.
        let json = """
        [{"id":"6F9B2C1E-0D44-4C1B-9A7E-3B2C4D5E6F70","name":"Narrator","createdAt":800000000,"updatedAt":800000000,
          "transcript":"A calm reading.","language":"en","referenceAudioRelativePath":"6F9B2C1E/reference.wav","modelFingerprint":null}]
        """
        let record = try XCTUnwrap(JSONDecoder().decode([StudioVoiceProfileRecord].self, from: Data(json.utf8)).first)
        XCTAssertEqual(record.createdAt, Date(timeIntervalSinceReferenceDate: 800_000_000))
        XCTAssertEqual(record.referenceAudioURL, StudioVoiceProfileStore.voicesDirectory.appendingPathComponent("6F9B2C1E/reference.wav"))
        let absolute = StudioVoiceProfileRecord(
            id: record.id, name: record.name, createdAt: record.createdAt, updatedAt: record.updatedAt, transcript: record.transcript,
            language: nil, referenceAudioRelativePath: "/tmp/reference.wav", modelFingerprint: nil
        )
        XCTAssertEqual(absolute.referenceAudioURL, URL(fileURLWithPath: "/tmp/reference.wav"))
    }

    // MARK: - Runner

    @MainActor
    private struct Fixture {
        let root: URL
        let processRunner: RecordingProcessRunner
        let controller: MereRunController
        let library: StudioLibraryStore
        let runner: StudioTaskRunner

        func tearDown() {
            controller.terminateAllProcesses()
            StudioTestDefaults.restore()
            try? FileManager.default.removeItem(at: root)
        }
    }

    /// A controller over a recording process runner, with outputs rooted in a throwaway folder.
    private func makeFixture() throws -> Fixture {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("audio-voice-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        StudioTestDefaults.redirectOutputs(under: root)
        let processRunner = RecordingProcessRunner()
        let controller = MereRunController(
            secretStore: InMemorySecretStore(), processRunner: processRunner, resolvesCLIOnInit: false,
            taskSessions: StudioTaskSessions(url: root.appendingPathComponent("sessions.json"))
        )
        let library = StudioLibraryStore(libraryURL: root.appendingPathComponent("library.json"))
        library.observe(controller: controller)
        return Fixture(
            root: root, processRunner: processRunner, controller: controller, library: library,
            runner: StudioTaskRunner(controller: controller, library: library)
        )
    }

    func testHaruConversationLaunchesLiveUnlessAnAudioFileWasChosen() throws {
        let task = StudioTask.chatConversation
        XCTAssertEqual(task.archetype, .session)
        XCTAssertEqual(task.variantTemplates.map(\.id), [.speechConverse])
        var draft = try XCTUnwrap(StudioTaskDraft(task: task))
        XCTAssertTrue(StudioTaskRunner.launching(draft, source: .contract).arguments(source: .contract).contains("--live"))
        draft.form["--input"] = .text("/tmp/clip.wav")
        let fileArguments = StudioTaskRunner.launching(draft, source: .contract).arguments(source: .contract)
        XCTAssertTrue(fileArguments.contains("/tmp/clip.wav"))
        XCTAssertFalse(fileArguments.contains("--live"))

        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        fixture.controller.readinessByTask[task] = .ready
        _ = try fixture.runner.run(draft, task: task)
        let process = try XCTUnwrap(fixture.processRunner.processes.last)
        fixture.runner.stop(task: task)
        XCTAssertEqual(process.interruptCallCount, 0)
        XCTAssertEqual(process.terminateCallCount, 1)
    }

    func testHaruConversationStreamsAndSavesItsCompleteResultAfterInterrupt() async throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        let task = StudioTask.chatConversation
        fixture.controller.readinessByTask[task] = .ready
        var draft = try XCTUnwrap(StudioTaskDraft(task: task))
        draft.form["--system-prompt-file"] = .text("/tmp/character.txt")
        draft.form["--reference-audio"] = .text("/tmp/voice.wav")
        draft.form["--speak-first"] = .flag(true)
        let request = try fixture.runner.run(draft, task: task)
        let job = try XCTUnwrap(fixture.runner.currentJob(for: task))
        let start = try XCTUnwrap(fixture.processRunner.starts.last)
        XCTAssertEqual(job.request.configuration.environment[HaruConversationEvent.environmentKey], "1")
        XCTAssertEqual(job.request.configuration.environment[HaruConversationEvent.inputTranscriptionEnvironmentKey], "1")
        let arguments = job.request.configuration.arguments
        for value in ["--live", "--system-prompt-file", "/tmp/character.txt", "--reference-audio", "/tmp/voice.wav", "--speak-first"] {
            XCTAssertTrue(arguments.contains(value), "Missing \(value)")
        }
        XCTAssertThrowsError(try fixture.runner.run(draft, task: task))

        start.stdout(#"{"haruEvent":"capturing","spea"#)
        start.stdout(#"king":false,"text":""}"# + "\n" + #"{"haruEvent":"frame","speaking":true,"text":"Hello 🌊","startMs":1000}"# + "\n")
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(job.haruLiveOutput?.isCapturing, true)
        XCTAssertEqual(job.haruLiveOutput?.isSpeaking, true)
        XCTAssertEqual(job.haruLiveOutput?.transcript, "Hello 🌊")
        XCTAssertTrue(job.liveText.isEmpty)
        start.stdout(#"{"haruEvent":"inputPartial","speaking":false,"text":"Hi","startMs":400}"# + "\n")
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(job.haruLiveOutput?.partialInput?.text, "Hi")
        start.stdout(#"{"haruEvent":"inputPartial","speaking":false,"text":"Hi there","startMs":400}"# + "\n")
        start.stdout(#"{"haruEvent":"frame","speaking":false,"text":" again.","startMs":1300}"# + "\n")
        start.stdout(#"{"haruEvent":"inputCommit","speaking":false,"text":"Hi there.","startMs":400}"# + "\n")
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(job.haruLiveOutput?.isSpeaking, false)
        XCTAssertEqual(job.haruLiveOutput?.transcript, "Hello 🌊 again.")
        XCTAssertNil(job.haruLiveOutput?.partialInput)
        let segments = [
            HaruTranscriptSegment(speaker: .user, startMs: 400, text: "Hi there."),
            HaruTranscriptSegment(speaker: .haru, startMs: 1000, text: "Hello 🌊 again."),
        ]
        XCTAssertEqual(job.haruLiveOutput?.segments, segments)

        fixture.runner.stop(task: task)
        let process = try XCTUnwrap(fixture.processRunner.processes.last)
        XCTAssertEqual(process.interruptCallCount, 1)
        XCTAssertEqual(process.terminateCallCount, 0)

        let output = try XCTUnwrap(job.expectedOutput)
        try Data([1, 2, 3]).write(to: output)
        let transcript = String(repeating: "Long transcript. ", count: 2_500)
        let summary = HaruConversationSummary(
            output: output.path, frames: 700, sampleRate: 24_000, transcript: transcript, segments: segments
        )
        let encoded = try JSONEncoder().encode(summary)
        start.stdout(String(decoding: encoded, as: UTF8.self) + "\n")
        start.termination(0)
        let result = await fixture.controller.jobs.result(for: job.id)
        XCTAssertEqual(result?.outputURL, output)
        let row = try XCTUnwrap(fixture.library.items.first { $0.id == request.id })
        XCTAssertEqual(row.status, .completed)
        XCTAssertEqual(row.outputURL, output)
        let recorded = try XCTUnwrap(row.outputText)
        let saved = try JSONDecoder().decode(HaruConversationSummary.self, from: Data(recorded.utf8))
        XCTAssertEqual(saved.transcript, transcript)
        XCTAssertEqual(saved.segments, segments)
    }

    func testLiveListenSessionStopsWithInterruptThenCancel() async throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        let session = fixture.controller.liveListen
        session.stopGrace = .milliseconds(80)
        fixture.controller.checkReadiness(for: .audioLive, modelID: "")
        let request = try fixture.runner.run(StudioTaskDraft(templateID: .speechListen).liveListenLaunch(), task: .audioLive)
        session.begin(request, library: fixture.library)
        let process = try XCTUnwrap(fixture.processRunner.processes.last)
        XCTAssertTrue(session.isActive)

        session.stop()
        XCTAssertEqual(process.interruptCallCount, 1, "Stop sends SIGINT first, as Ctrl-C would")
        XCTAssertEqual(process.terminateCallCount, 0)
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertEqual(process.terminateCallCount, 1, "a session still running after the grace is terminated")

        // Library ▸ Stop on a Session task takes the same path.
        let second = try fixture.runner.run(StudioTaskDraft(templateID: .speechListen).liveListenLaunch(), task: .audioLive)
        let secondProcess = try XCTUnwrap(fixture.processRunner.processes.last)
        XCTAssertNotEqual(second.id, request.id)
        fixture.runner.stop(task: .audioLive)
        XCTAssertEqual(secondProcess.interruptCallCount, 1)
        XCTAssertEqual(secondProcess.terminateCallCount, 0)
    }

    func testLiveListenSessionAdoptsARunningJobAndFilesItsTranscript() async throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        fixture.controller.checkReadiness(for: .audioLive, modelID: "")
        // Started without the page (the Command view): the model does not know it yet.
        let request = try fixture.runner.run(StudioTaskDraft(templateID: .speechListen).liveListenLaunch(), task: .audioLive)
        let start = try XCTUnwrap(fixture.processRunner.starts.last)
        start.stdout(#"{"protocol":1,"type":"commit","utteranceId":"u1","revision":2,"text":"Good morning everyone."}"# + "\n")
        try await Task.sleep(for: .milliseconds(50))

        let session = fixture.controller.liveListen
        XCTAssertNil(session.requestID)
        session.adoptCurrentSession(runner: fixture.runner)
        XCTAssertEqual(session.requestID, request.id)
        XCTAssertEqual(session.transcript.committedText, "Good morning everyone.", "what the job printed before is replayed")
        session.adoptCurrentSession(runner: fixture.runner)
        XCTAssertEqual(session.transcript.committedText, "Good morning everyone.", "adopting the same session again is a no-op")

        // Events after adoption stream in; the session ends; its text becomes the row's artifact.
        start.stdout(#"{"protocol":1,"type":"commit","utteranceId":"u2","revision":1,"text":"Today we walk through the roadmap."}"# + "\n")
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(session.transcript.committedText, "Good morning everyone.\nToday we walk through the roadmap.")
        start.termination(0)
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertFalse(session.isActive)
        let url = try XCTUnwrap(session.transcriptURL)
        XCTAssertTrue(url.lastPathComponent.hasPrefix("live-transcript"))
        XCTAssertTrue(url.path.hasPrefix(fixture.root.path), "filed under the configured root: \(url.path)")
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "Good morning everyone.\nToday we walk through the roadmap.")
        let row = try XCTUnwrap(fixture.library.items.first { $0.id == request.id })
        XCTAssertEqual(row.status, .completed)
        XCTAssertEqual(row.outputURL, url)
        XCTAssertEqual(row.artifactURLs, [url])
        XCTAssertEqual(row.outputText, "Good morning everyone.\nToday we walk through the roadmap.", "the row reads like a transcript, not the event stream")
    }

    /// A session the Command view runs is the session the page shows: it launches with the
    /// switches the transcript reads (`--jsonl --quiet`), the preview says so, and a page that
    /// is up adopts it as it starts rather than offering Start on a microphone in use.
    func testACommandViewSessionStreamsIntoThePageThatIsUp() async throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        fixture.controller.checkReadiness(for: .audioLive, modelID: "")
        let session = fixture.controller.liveListen
        session.adoptCurrentSession(runner: fixture.runner)
        XCTAssertNil(session.requestID, "nothing to adopt while the page is up and idle")

        let draft = StudioTaskDraft(templateID: .speechListen)
        XCTAssertFalse(draft.arguments(source: .contract).contains("--jsonl"), "the draft keeps only settings")
        let preview = StudioTaskRunner.launchPreview(draft, source: .contract)
        XCTAssertTrue(preview.arguments(source: .contract).contains("--jsonl") && preview.arguments(source: .contract).contains("--quiet"), "Will run shows them")
        let request = try fixture.runner.run(draft, task: .audioLive)
        let start = try XCTUnwrap(fixture.processRunner.starts.last)
        XCTAssertTrue(start.configuration.arguments.contains("--jsonl"))
        XCTAssertTrue(start.configuration.arguments.contains("--quiet"))
        for _ in 0..<6 { await Task.yield() }
        XCTAssertEqual(session.requestID, request.id, "the page follows the session it did not start")

        start.stdout(#"{"protocol":1,"type":"commit","utteranceId":"u1","revision":1,"text":"Welcome back."}"# + "\n")
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(session.transcript.committedText, "Welcome back.")
        let speakers = try fixture.runner.run(StudioTaskDraft(templateID: .speechDiarizeLive), task: .audioLive)
        let speakersStart = try XCTUnwrap(fixture.processRunner.starts.last)
        XCTAssertTrue(speakersStart.configuration.arguments.contains("--quiet"))
        XCTAssertFalse(speakersStart.configuration.arguments.contains("--jsonl"), "speaker activity prints its own lines")
        XCTAssertNotEqual(speakers.id, request.id)
    }

    /// The menu's Stop (⌘.) stops Audio ▸ Live the way the page's Stop does: SIGINT first, so
    /// the CLI flushes its last events, and termination only after the grace.
    func testTheMenusStopInterruptsALiveSessionFirst() throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        fixture.controller.checkReadiness(for: .audioLive, modelID: "")
        let prompt = StudioPromptTaskController(controller: fixture.controller, library: fixture.library)
        _ = try prompt.runner.run(StudioTaskDraft(templateID: .speechListen), task: .audioLive)
        let process = try XCTUnwrap(fixture.processRunner.processes.last)

        prompt.stop(task: .audioLive)
        XCTAssertEqual(process.interruptCallCount, 1, "Ctrl-C, not an immediate termination")
        XCTAssertEqual(process.terminateCallCount, 0)
    }

    /// Stop on Vision ▸ Live while macOS still asks for the camera: no job exists yet, so the
    /// submitted row is cancelled, and the launch waiting on the answer no longer goes ahead.
    func testStoppingARunThatHasNotLaunchedCancelsIt() throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        let template = try XCTUnwrap(CommandCatalog.template(id: .visionTrackLive))
        let request = StudioRunRequest(mode: template.libraryMode, templateID: .visionTrackLive, template: template,
                                       draft: template.defaultDraft())
        fixture.library.start(request: request, commandPreview: "fixture", status: .running, source: .contract)
        fixture.controller.taskSessions.set(Optional(request.id), for: StudioTask.visionLive.rawValue + ".requestID")
        XCTAssertTrue(fixture.runner.isAwaitingLaunch(request.id), "the camera prompt's retry would launch it")

        fixture.runner.stop(task: .visionLive)

        XCTAssertEqual(fixture.library.items.first { $0.id == request.id }?.status, .cancelled)
        XCTAssertFalse(fixture.runner.isAwaitingLaunch(request.id), "so the retry does not")
        XCTAssertTrue(fixture.processRunner.starts.isEmpty)
    }

    func testVoiceCreateAndDeleteRunThroughTheTaskRunner() throws {
        let fixture = try makeFixture()
        defer { fixture.tearDown() }
        let root = fixture.root
        let controller = fixture.controller
        let library = fixture.library
        let runner = fixture.runner
        controller.checkReadiness(for: .voiceVoices, modelID: StudioTaskSchema.modelID(for: StudioTaskDraft(templateID: .speechProfileCreate), source: .contract))
        XCTAssertEqual(controller.readiness(for: .voiceVoices), .ready, "profile create runs no managed model")

        let reference = root.appendingPathComponent("narrator.wav")
        try Data([0x52, 0x49, 0x46, 0x46]).write(to: reference)
        var create = StudioTaskDraft(templateID: .speechProfileCreate)
        XCTAssertThrowsError(try runner.run(create, task: .voiceVoices), "the reference audio is required") { error in
            XCTAssertEqual((error as? StudioValidationError)?.message, "Reference audio (--audio) is required.")
        }
        create.form["--name"] = .text("Narrator")
        create.form["--audio"] = .text(reference.path)
        let created = try runner.run(create, task: .voiceVoices)
        XCTAssertEqual(created.mode, .speak, "profiles file under Voice like Speak's runs")
        XCTAssertEqual(
            created.execution?.arguments,
            ["speech", "profile", "create", "--name", "Narrator", "--audio", reference.path, "--language", "auto"],
            "the template's default language rides along, as the page's draft always sent it"
        )
        XCTAssertEqual(runner.currentJob(for: .voiceVoices)?.request.requestID, created.id)
        XCTAssertEqual(library.items.first?.templateID, .speechProfileCreate)
        runner.stop(task: .voiceVoices)

        let id = UUID()
        let deleted = try runner.run(.deletingVoiceProfile(id), task: .voiceVoices)
        XCTAssertEqual(deleted.execution?.arguments, ["speech", "profile", "delete", "--id", id.uuidString])
        XCTAssertEqual(deleted.mode, .speak)
        XCTAssertEqual(runner.currentJob(for: .voiceVoices)?.request.requestID, deleted.id)
    }
}
