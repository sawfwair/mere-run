import Foundation
import MereRunCore
import XCTest
@testable import MereRunCLI

final class VisionSegmentCommandParsingTests: XCTestCase {
    private func writeMinimalSAM31Model(at root: URL) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try MereRunModelManifest.template(for: .visionSegmentSAM31, createdAt: Date(timeIntervalSince1970: 0)).write(to: root)

        let tokenizer = root.appendingPathComponent("tokenizer", isDirectory: true)
        try FileManager.default.createDirectory(at: tokenizer, withIntermediateDirectories: true)

        try Data("{}".utf8).write(to: root.appendingPathComponent("config.json"))
        try Data().write(to: root.appendingPathComponent("model.safetensors"))
        try Data("{}".utf8).write(to: tokenizer.appendingPathComponent("tokenizer.json"))
        try Data("{}".utf8).write(to: tokenizer.appendingPathComponent("tokenizer_config.json"))
    }

    override func tearDown() {
        MereRunModelPaths.setProcessModelsDirOverride(nil)
        super.tearDown()
    }

    func testVisionSegmentParsesDefaults() throws {
        let cmd = try VisionSegment.parse([
            "/tmp/image.png",
            "--prompt", "a cat",
        ])

        XCTAssertEqual(cmd.image, "/tmp/image.png")
        XCTAssertEqual(cmd.prompt, ["a cat"])
        XCTAssertNil(cmd.model)
        XCTAssertNil(cmd.output)
        XCTAssertNil(cmd.jsonOutput)
        XCTAssertFalse(cmd.showBoxes)
        XCTAssertFalse(cmd.preflight)
        XCTAssertFalse(cmd.json)
        XCTAssertFalse(cmd.quiet)
        XCTAssertEqual(cmd.threshold, 0.05, accuracy: 0.0001)
        XCTAssertEqual(cmd.resolution, 1008)
    }

    func testVisionSegmentParsesOverridesAndMultiplePrompts() throws {
        let cmd = try VisionSegment.parse([
            "/tmp/image.png",
            "--prompt", "a person", "a phone",
            "--box", "1,2,3,4,person",
            "--point", "5,6,positive,person",
            "--model", "/tmp/sam31",
            "--output", "/tmp/out",
            "--json-output", "/tmp/out-meta",
            "--mask-output-dir", "/tmp/masks",
            "--show-boxes",
            "--multimask",
            "--quiet",
            "--threshold", "0.45",
            "--resolution", "504",
        ])

        XCTAssertEqual(cmd.prompt, ["a person", "a phone"])
        XCTAssertEqual(cmd.box, ["1,2,3,4,person"])
        XCTAssertEqual(cmd.point, ["5,6,positive,person"])
        XCTAssertEqual(cmd.model, "/tmp/sam31")
        XCTAssertEqual(cmd.output, "/tmp/out")
        XCTAssertEqual(cmd.jsonOutput, "/tmp/out-meta")
        XCTAssertEqual(cmd.maskOutputDir, "/tmp/masks")
        XCTAssertTrue(cmd.showBoxes)
        XCTAssertTrue(cmd.multimask)
        XCTAssertTrue(cmd.quiet)
        XCTAssertEqual(cmd.threshold, 0.45, accuracy: 0.0001)
        XCTAssertEqual(cmd.resolution, 504)
    }

    func testVisionSegmentPreflightReportsRunnablePlan() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let modelRoot = temp.appendingPathComponent("sam31", isDirectory: true)
        try writeMinimalSAM31Model(at: modelRoot)
        let imageURL = try makeTempFile(name: "scene.png", in: temp)
        let outputURL = temp.appendingPathComponent("scene-segmented.png")
        let jsonURL = temp.appendingPathComponent("scene-segmented.json")
        let maskDir = temp.appendingPathComponent("masks", isDirectory: true)
        let cmd = try VisionSegment.parse([
            imageURL.path,
            "--prompt", "a damaged building", "debris",
            "--model", modelRoot.path,
            "--output", outputURL.path,
            "--json-output", jsonURL.path,
            "--mask-output-dir", maskDir.path,
            "--show-boxes",
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            imageURL: imageURL,
            outputImageURL: outputURL,
            outputJSONURL: jsonURL,
            maskOutputDirectoryURL: maskDir,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.command, ["vision", "segment"])
        XCTAssertTrue(envelope.result.image.exists)
        XCTAssertEqual(envelope.result.model.kind, "local_path")
        XCTAssertEqual(envelope.result.prompts.normalizedTextPrompts, ["damaged building", "debris"])
        XCTAssertEqual(envelope.result.outputs.annotatedImage.path, outputURL.path)
        XCTAssertEqual(envelope.result.outputs.segmentationJSON.path, jsonURL.path)
        XCTAssertEqual(envelope.result.outputs.maskDirectory?.path, maskDir.path)
        XCTAssertTrue(envelope.actions.contains { $0.id == "start-segmentation" && $0.enabled })
    }

    func testVisionSegmentParsesPromptSetFromTextBoxesAndPoints() throws {
        let cmd = try VisionSegment.parse([
            "/tmp/image.png",
            "--prompt", "a person",
            "--box", "10,20,30,40,person",
            "--point", "50,60,negative,person",
        ])

        let promptSet = try cmd.parsedPromptSet()
        XCTAssertEqual(promptSet.textPrompts, ["person"])
        XCTAssertEqual(promptSet.boxPrompts.first?.label, "person")
        XCTAssertEqual(promptSet.pointPrompts.first?.isPositive, false)
    }

    func testVisionSegmentNormalizesLeadingArticlesInTextPrompts() {
        XCTAssertEqual(
            VisionSegment.normalizedTextPrompts(["a person", "an apple", "the laptop", "phone"]),
            ["person", "apple", "laptop", "phone"]
        )
    }

    func testVisionTrackParsesDefaults() throws {
        let cmd = try VisionTrack.parse([
            "/tmp/video.mp4",
            "--prompt", "a dog",
        ])

        XCTAssertEqual(cmd.video, "/tmp/video.mp4")
        XCTAssertEqual(cmd.prompt, ["a dog"])
        XCTAssertEqual(cmd.initFrame, 0)
        XCTAssertNil(cmd.endFrame)
        XCTAssertEqual(cmd.threshold, 0.05, accuracy: 0.0001)
        XCTAssertFalse(cmd.showBoxes)
        XCTAssertFalse(cmd.preflight)
        XCTAssertFalse(cmd.json)
        XCTAssertFalse(cmd.quiet)
    }

    func testVisionTrackResolvesDefaultOutputPaths() {
        let videoURL = URL(fileURLWithPath: "/tmp/photo.mov")
        XCTAssertEqual(
            VisionTrack.resolveOutputURL(nil, inputVideoURL: videoURL).path,
            "/tmp/photo_tracked.mp4"
        )
        XCTAssertEqual(
            VisionTrack.resolveJSONOutputURL(nil, inputVideoURL: videoURL).path,
            "/tmp/photo_tracked.json"
        )
    }

    func testVisionTrackParsesPreflightJSONFlags() throws {
        let cmd = try VisionTrack.parse([
            "/tmp/video.mp4",
            "--prompt", "a dog",
            "--preflight",
            "--json",
            "--quiet",
        ])

        XCTAssertTrue(cmd.preflight)
        XCTAssertTrue(cmd.json)
        XCTAssertTrue(cmd.quiet)
    }

    func testVisionTrackPreflightReportsRunnablePlan() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let modelRoot = temp.appendingPathComponent("sam31", isDirectory: true)
        try writeMinimalSAM31Model(at: modelRoot)
        let videoURL = try makeTempFile(name: "clip.mp4", in: temp)
        let outputURL = temp.appendingPathComponent("clip-tracked.mp4")
        let jsonURL = temp.appendingPathComponent("clip-tracked.json")
        let maskDir = temp.appendingPathComponent("masks", isDirectory: true)

        let cmd = try VisionTrack.parse([
            videoURL.path,
            "--prompt", "a dog",
            "--box", "40,50,120,180,dog",
            "--model", modelRoot.path,
            "--output", outputURL.path,
            "--json-output", jsonURL.path,
            "--mask-output-dir", maskDir.path,
            "--init-frame", "12",
            "--end-frame", "24",
            "--show-boxes",
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            videoURL: videoURL,
            outputVideoURL: outputURL,
            outputJSONURL: jsonURL,
            maskOutputDirectoryURL: maskDir,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .ok)
        XCTAssertEqual(envelope.command, ["vision", "track"])
        XCTAssertEqual(envelope.mode, .preflight)
        XCTAssertEqual(envelope.result.model.kind, "local_path")
        XCTAssertTrue(envelope.result.model.installed)
        XCTAssertTrue(envelope.result.video.exists)
        XCTAssertEqual(envelope.result.prompts.normalizedTextPrompts, ["dog"])
        XCTAssertEqual(envelope.result.prompts.boxCount, 1)
        XCTAssertEqual(envelope.result.outputs.annotatedVideo.path, outputURL.path)
        XCTAssertEqual(envelope.result.outputs.trackingJSON.path, jsonURL.path)
        XCTAssertEqual(envelope.result.outputs.maskDirectory?.path, maskDir.path)
        XCTAssertEqual(envelope.result.plan.initFrame, 12)
        XCTAssertEqual(envelope.result.plan.endFrame, 24)
        XCTAssertTrue(envelope.result.plan.showBoxes)
        XCTAssertTrue(envelope.actions.contains { $0.id == "start-tracking" && $0.enabled })

        let encoded = try StructuredRunOutput.encode(envelope)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(VisionTrackPreflightEnvelope.self, from: Data(encoded.utf8))
        XCTAssertEqual(decoded, envelope)
    }

    func testVisionTrackPreflightBlocksMissingVideo() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let modelRoot = temp.appendingPathComponent("sam31", isDirectory: true)
        try writeMinimalSAM31Model(at: modelRoot)
        let videoURL = temp.appendingPathComponent("missing.mp4")
        let outputURL = VisionTrack.resolveOutputURL(nil, inputVideoURL: videoURL)
        let jsonURL = VisionTrack.resolveJSONOutputURL(nil, inputVideoURL: videoURL)
        let cmd = try VisionTrack.parse([
            videoURL.path,
            "--prompt", "a dog",
            "--model", modelRoot.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            videoURL: videoURL,
            outputVideoURL: outputURL,
            outputJSONURL: jsonURL,
            maskOutputDirectoryURL: nil,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "video_missing" })
        XCTAssertTrue(envelope.actions.contains { $0.id == "start-tracking" && !$0.enabled })
    }

    func testVisionTrackPreflightOwnsEmptyPromptValidation() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let modelRoot = temp.appendingPathComponent("sam31", isDirectory: true)
        try writeMinimalSAM31Model(at: modelRoot)
        let videoURL = try makeTempFile(name: "clip.mp4", in: temp)
        let outputURL = VisionTrack.resolveOutputURL(nil, inputVideoURL: videoURL)
        let jsonURL = VisionTrack.resolveJSONOutputURL(nil, inputVideoURL: videoURL)
        let cmd = try VisionTrack.parse([
            videoURL.path,
            "--model", modelRoot.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            videoURL: videoURL,
            outputVideoURL: outputURL,
            outputJSONURL: jsonURL,
            maskOutputDirectoryURL: nil,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "prompt_set_empty" })
    }

    func testVisionTrackPreflightReportsPromptParseFailures() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let modelRoot = temp.appendingPathComponent("sam31", isDirectory: true)
        try writeMinimalSAM31Model(at: modelRoot)
        let videoURL = try makeTempFile(name: "clip.mp4", in: temp)
        let outputURL = VisionTrack.resolveOutputURL(nil, inputVideoURL: videoURL)
        let jsonURL = VisionTrack.resolveJSONOutputURL(nil, inputVideoURL: videoURL)
        let cmd = try VisionTrack.parse([
            videoURL.path,
            "--box", "not,a,box",
            "--model", modelRoot.path,
            "--preflight",
            "--json",
        ])

        let envelope = cmd.makePreflightEnvelope(
            videoURL: videoURL,
            outputVideoURL: outputURL,
            outputJSONURL: jsonURL,
            maskOutputDirectoryURL: nil,
            fileManager: .default,
            now: { Date(timeIntervalSince1970: 0) }
        )

        XCTAssertEqual(envelope.status, .blocked)
        XCTAssertTrue(envelope.diagnostics.contains { $0.id == "prompt_parse_failed" })
    }

    func testVisionTrackLiveParsesDefaults() throws {
        let cmd = try VisionTrackLive.parse([
            "--output", "/tmp/live.mp4",
            "--prompt", "a person",
        ])

        XCTAssertEqual(cmd.output, "/tmp/live.mp4")
        XCTAssertEqual(cmd.prompt, ["a person"])
        XCTAssertEqual(cmd.camera, 0)
        XCTAssertEqual(cmd.durationSeconds, 10, accuracy: 0.0001)
        XCTAssertEqual(cmd.initFrame, 0)
        XCTAssertEqual(cmd.seedSearchFrames, 30)
        XCTAssertEqual(cmd.threshold, 0.05, accuracy: 0.0001)
        XCTAssertFalse(cmd.showBoxes)
    }

    func testVisionTrackLiveParsesSeedFrameOverrides() throws {
        let cmd = try VisionTrackLive.parse([
            "--output", "/tmp/live.mp4",
            "--prompt", "a person",
            "--init-frame", "12",
            "--seed-search-frames", "60",
        ])

        XCTAssertEqual(cmd.initFrame, 12)
        XCTAssertEqual(cmd.seedSearchFrames, 60)
    }

    func testLiveCaptureFileRemovesRecordingOnCompletion() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let recording = try makeTempFile(name: "capture.mov", in: root)

        let captureFile = LiveCaptureFile(url: recording)
        XCTAssertTrue(captureFile.remove())
        XCTAssertFalse(FileManager.default.fileExists(atPath: recording.path))
        XCTAssertFalse(captureFile.remove())
    }

    func testLiveCaptureFileRemovesRecordingOnSIGTERM() throws {
        try assertLiveCaptureFileRemovesRecording(on: SIGTERM, testName: "testLiveCaptureFileRemovesRecordingOnSIGTERM")
    }

    func testLiveCaptureFileRemovesRecordingOnSIGINT() throws {
        try assertLiveCaptureFileRemovesRecording(on: SIGINT, testName: "testLiveCaptureFileRemovesRecordingOnSIGINT")
    }

    /// Runs the named test in a child process that owns a capture file, then signals the child.
    private func assertLiveCaptureFileRemovesRecording(on signo: Int32, testName: String) throws {
        let environmentKey = "MERERUN_TEST_CAPTURE_TERMINATION_PATH"
        if let recordingPath = ProcessInfo.processInfo.environment[environmentKey] {
            let recording = URL(fileURLWithPath: recordingPath)
            try Data("capture".utf8).write(to: recording)
            let captureFile = LiveCaptureFile(url: recording)
            try Data().write(to: recording.deletingPathExtension().appendingPathExtension("ready"))
            withExtendedLifetime(captureFile) { DispatchSemaphore(value: 0).wait() }
            return
        }

        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let recording = root.appendingPathComponent("capture.mov")
        let ready = root.appendingPathComponent("capture.ready")
        let child = Process()
        child.executableURL = URL(fileURLWithPath: ProcessInfo.processInfo.arguments[0])
        #if os(Linux)
        child.arguments = ["MereRunCLITests.VisionSegmentCommandParsingTests/\(testName)"]
        #else
        child.arguments = [
            "-XCTest",
            "MereRunCLITests.VisionSegmentCommandParsingTests/\(testName)",
            Bundle(for: Self.self).bundleURL.path,
        ]
        #endif
        child.environment = ProcessInfo.processInfo.environment.merging([environmentKey: recording.path]) { _, value in value }
        try child.run()
        defer { if child.isRunning { kill(child.processIdentifier, SIGKILL); child.waitUntilExit() } }

        for _ in 0..<500 where !FileManager.default.fileExists(atPath: ready.path) && child.isRunning {
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: ready.path), "Child never created the capture")
        XCTAssertTrue(child.isRunning, "Child exited before the signal")
        guard child.isRunning else { return }
        kill(child.processIdentifier, signo)
        child.waitUntilExit()
        XCTAssertEqual(child.terminationReason, .exit)
        XCTAssertEqual(child.terminationStatus, 128 + signo)
        XCTAssertFalse(FileManager.default.fileExists(atPath: recording.path))
    }

    func testResolveModelRootUsesManagedDefault() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let modelsRoot = temp.appendingPathComponent("models", isDirectory: true)
        MereRunModelPaths.setProcessModelsDirOverride(modelsRoot)

        let modelRoot = modelsRoot.appendingPathComponent("vision-segment-sam31", isDirectory: true)
        try writeMinimalSAM31Model(at: modelRoot)

        let resolved = try VisionSegment.resolveModelRoot(nil)
        XCTAssertEqual(resolved.modelID, "vision-segment-sam31")
        XCTAssertTrue(resolved.isManaged)
        XCTAssertEqual(resolved.rootURL.standardizedFileURL, modelRoot.standardizedFileURL)
    }

    func testResolveModelRootAcceptsExplicitLocalPath() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let localRoot = temp.appendingPathComponent("local-sam31", isDirectory: true)
        try FileManager.default.createDirectory(at: localRoot, withIntermediateDirectories: true)

        let resolved = try VisionSegment.resolveModelRoot(localRoot.path)
        XCTAssertFalse(resolved.isManaged)
        XCTAssertEqual(resolved.rootURL.standardizedFileURL, localRoot.standardizedFileURL)
    }

    func testResolveModelRootMissingManagedDefaultMentionsPull() throws {
        let temp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: temp) }

        let emptyModelsRoot = temp.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyModelsRoot, withIntermediateDirectories: true)
        MereRunModelPaths.setProcessModelsDirOverride(emptyModelsRoot)

        XCTAssertThrowsError(try VisionSegment.resolveModelRoot(nil)) { error in
            let message = String(describing: error)
            XCTAssertTrue(message.contains("mere.run model pull vision-segment-sam31"))
        }
    }

    func testVisionSegmentResolvesDefaultOutputPaths() {
        let imageURL = URL(fileURLWithPath: "/tmp/photo.jpg")
        XCTAssertEqual(
            VisionSegment.resolveAnnotatedOutputURL(nil, inputImageURL: imageURL).path,
            "/tmp/photo_segmented.jpg"
        )
        XCTAssertEqual(
            VisionSegment.resolveJSONOutputURL(nil, inputImageURL: imageURL).path,
            "/tmp/photo_segmented.json"
        )
    }

    func testVisionSubcommandsIncludeSegment() {
        let visionNames = Set(Vision.configuration.subcommands.map { $0.configuration.commandName })
        XCTAssertEqual(visionNames, Set([
            "caption", "inspect", "embed", "segment", "face", "ground", "track", "track-live", "watch", "pose", "flow", "ocr",
            "depth", "depth-video", "geometry", "geometry-multiview", "image-to-3d", "image-to-3d-multiview",
            "image-to-3d-trellis2", "image-to-3d-idol", "image-to-3d-flito", "serve", "vectorize",
        ]))
    }

    private func makeTempDir() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mererun-cli-tests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func makeTempFile(name: String, in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent(name)
        try Data("fixture".utf8).write(to: url)
        return url
    }
}
