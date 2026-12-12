@testable import StudioKit
import MereRunContract
import XCTest

final class StudioVideoDirectionTests: XCTestCase {
    private func draft(_ workflow: StudioVideoWorkflow) -> StudioDraft {
        var value = StudioDraft.baseline(for: .video)
        value.prompt = "A slow dolly through the courtyard"
        value.model = StudioDraft.fullVideoModel
        value.selectVideo(workflow, fullAvailable: true)
        return value
    }

    private func arguments(_ draft: StudioDraft) throws -> [String] {
        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: draft, source: .contract)
        let argv = request.template.arguments(from: request.draft, source: .contract)
        let capability = MereRunCapabilityCatalog.videoGenerate
        let invocation = MereRunCommandInvocation(capability: capability, arguments: Array(argv.dropFirst(capability.command.count)))
        let report = capability.resolutionReport(invocation)
        XCTAssertEqual(report.violations, [], "\(argv)")
        XCTAssertTrue(report.warnings.isEmpty, "\(report)")
        return argv
    }

    private func restored(_ argv: [String]) -> StudioDraft {
        let form = StudioConsoleCommand.seed(capability: MereRunCapabilityCatalog.videoGenerate, arguments: argv)
        var result = StudioDraft.baseline(for: .video)
        form.applyingChanges(from: StudioConsoleDraft(), to: &result, mode: .video, templateID: .videoGenerate)
        return result
    }

    func testGenerationAndRetakeDoNotOfferLegacyLTXEvenWhenInstalled() {
        let inventory = ["video-ltx-av", "video-ltx23-full-mlx", "video-ltx23-a2vid-mlx", "video-ltx23-av-mlx"].map {
            StudioModelInventoryRow(id: $0, category: "video", status: "installed", size: "1 GB", usageTerms: nil)
        }
        for scope in [StudioModelScope(mode: .video, source: .contract),
                      StudioModelScope(templateID: .videoRetake, source: .contract),
                      StudioModelScope(templateID: .videoSession, source: .contract)] {
            XCTAssertTrue(scope.choices(from: inventory).isEmpty, scope.defaultModelID)
            XCTAssertEqual(scope.selectingInstalledDefault(model: "", from: inventory), "")
        }
    }

    func testSwitchingWorkflowsParksInputsAndRestoresThem() throws {
        var value = draft(.endpoints)
        XCTAssertThrowsError(try arguments(value))
        value.inputPath = "start.png"
        value.endImagePath = "end.png"
        value.direction.recipe = .hq
        let endpoints = try arguments(value)
        XCTAssertTrue(endpoints.contains("--end-image"))
        XCTAssertTrue(endpoints.contains("hq"))
        XCTAssertEqual(restored(endpoints).videoWorkflow, .endpoints)
        value.selectVideo(.image, fullAvailable: true)
        let image = try arguments(value)
        XCTAssertTrue(image.contains("start.png"))
        XCTAssertFalse(image.contains("end.png"))
        value.selectVideo(.text, fullAvailable: true)
        value.direction.recipe = .dfr
        let text = try arguments(value)
        XCTAssertFalse(text.contains("--image"))
        XCTAssertTrue(text.contains("--dfr"))
        XCTAssertEqual(restored(text).direction.recipe, .dfr)
        let saved = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(value))
        XCTAssertEqual(saved.endImagePath, "end.png")
        XCTAssertEqual(saved.videoWorkflow, .text)
    }

    func testAudioSelectsFullAndAllowsOptionalAnchors() throws {
        var value = draft(.text)
        value.model = StudioDraft.distilledVideoModel
        value.selectVideo(.audio, fullAvailable: false)
        XCTAssertEqual(value.model, StudioDraft.fullVideoModel)
        XCTAssertThrowsError(try arguments(value))
        value.audioPath = "/tmp/voice track.wav"
        value.audioStartTime = 0.75
        value.inputPath = "start.png"
        let audio = try arguments(value)
        XCTAssertTrue(audio.contains(value.audioPath))
        XCTAssertTrue(audio.contains("0.75"))
        XCTAssertTrue(audio.contains("start.png"))
        XCTAssertTrue(audio.contains(LTXVideoOutputMode.audioVideo.rawValue))
        XCTAssertEqual(restored(audio).videoWorkflow, .audio)
        value.selectVideo(.image, fullAvailable: true)
        XCTAssertFalse(try arguments(value).contains("--audio"))
    }

    func testKeyframesUseTimedConditionsAndReplayInOrder() throws {
        var value = draft(.keyframes)
        value.useDuration = true
        value.durationSeconds = 4
        value.fps = 24
        value.direction.append(["first.png", "last.png"], lastFrame: value.videoLastFrame)
        value.direction.append(["mid shot.png"], lastFrame: value.videoLastFrame)
        value.direction.guides[2].strength = 0.65
        XCTAssertEqual(value.videoLastFrame, 96)
        let argv = try arguments(value)
        XCTAssertTrue(argv.contains("keyframe-interpolation"))
        XCTAssertEqual(argv.filter { $0.contains(".png") }, ["0:first.png:1", "48:mid shot.png:0.65", "96:last.png:1"])
        let replay = restored(argv)
        XCTAssertTrue(replay.useDuration)
        XCTAssertEqual(replay.videoWorkflow, .keyframes)
        XCTAssertEqual(try arguments(replay), argv)
        value.direction.guides[1].frame = 0
        XCTAssertThrowsError(try arguments(value))
        value.direction.guides[1].frame = 120
        XCTAssertThrowsError(try arguments(value))
        value.direction.distribute(lastFrame: 96)
        XCTAssertNil(value.videoDirectionIssue)
        value.model = StudioDraft.distilledVideoModel
        XCTAssertThrowsError(try arguments(value))
    }

    func testReferenceRetainsStyleAdaptersAndRoundTripsPaths() throws {
        var value = draft(.reference)
        value.direction.reference = "/tmp/dance = 2.mov"
        XCTAssertThrowsError(try arguments(value))
        value.direction.adapter = "/tmp/my adapter.safetensors"
        value.direction.referenceStrength = 0.8
        value.direction.adapterStrength = 1.1
        value.videoLoRAs = "style.safetensors=0.4"
        let argv = try arguments(value)
        XCTAssertTrue(argv.contains("/tmp/dance = 2.mov=0.8"))
        XCTAssertTrue(argv.contains("/tmp/my adapter.safetensors=1.1"))
        let replay = restored(argv)
        XCTAssertEqual(replay.videoDirection, value.videoDirection)
        XCTAssertEqual(replay.videoLoRAs, value.videoLoRAs)
        XCTAssertEqual(try arguments(replay), argv)
        value.selectVideo(.text, fullAvailable: true)
        let request = try StudioCommandAdapter.makeRequest(mode: .video, draft: value, source: .contract)
        XCTAssertEqual(request.draft.videoDirection?.reference, "")
        XCTAssertFalse(try arguments(value).contains("--video-conditioning"))
    }

    func testRetakeSelectsTracksAndRejectsEmptyRanges() {
        var edit = StudioTaskDraft(templateID: .videoRetake)
        edit.form["--source"] = .text("clip.mov")
        edit.form["--start-time"] = .number(1)
        edit.form["--end-time"] = .number(2.5)
        for choice in StudioRetakeTracks.allCases {
            edit.form.retakeTracks = choice
            XCTAssertNil(edit.form.retakeIssue)
            let args = edit.arguments(source: .contract)
            XCTAssertEqual(args.contains("--preserve-video"), choice == .audio)
            XCTAssertEqual(args.contains("--preserve-audio"), choice == .video)
        }
        edit.form["--end-time"] = .number(1)
        XCTAssertNotNil(edit.form.retakeIssue)
    }
}
