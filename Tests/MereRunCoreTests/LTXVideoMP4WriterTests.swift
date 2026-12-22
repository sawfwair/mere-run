import MLX
@testable import MereRunVideo
@testable import MediaIO
@testable import MereRunCore
@testable import MereRunLTXModel
import XCTest

final class LTXVideoMP4WriterTests: MereRunCoreTestCase {
    func testBGRAFrameConversionRunsPerFrameOnDevice() {
        let frames = MLXArray([
            UInt8(1), 2, 3,
            10, 20, 30,
            100, 110, 120,
            200, 210, 220,
        ]).reshaped(2, 1, 2, 3)

        let first = LTXVideoMP4Writer.bgraFrame(frames, at: 0)
        let second = LTXVideoMP4Writer.bgraFrame(frames, at: 1)
        MLX.eval(first, second)

        XCTAssertEqual(first.asArray(UInt8.self), [3, 2, 1, 255, 30, 20, 10, 255])
        XCTAssertEqual(second.asArray(UInt8.self), [120, 110, 100, 255, 220, 210, 200, 255])
    }

    func testPrepareAudioClampsStereoSamplesBeforeEncoding() throws {
        var raw = [Float](repeating: 0, count: 20)
        raw[0] = 2.0
        raw[1] = -2.0
        raw[10] = 0.5
        raw[11] = -0.5
        let audio = MLXArray(raw).reshaped(2, 10)

        let prepared = try LTXVideoMP4Writer.prepareAudio(audio)

        XCTAssertEqual(prepared.channels, 2)
        XCTAssertEqual(prepared.interleaved.count, 20)
        XCTAssertEqual(prepared.interleaved[0], 1.0, accuracy: 0.0001)
        XCTAssertEqual(prepared.interleaved[1], 0.5, accuracy: 0.0001)
        XCTAssertEqual(prepared.interleaved[2], -1.0, accuracy: 0.0001)
        XCTAssertEqual(prepared.interleaved[3], -0.5, accuracy: 0.0001)
    }

    func testPrepareAudioRejectsNonFiniteSamples() {
        let audio = MLXArray([Float.nan])

        XCTAssertThrowsError(try LTXVideoMP4Writer.prepareAudio(audio)) { error in
            guard case LTXVideoMP4Writer.WriterError.nonFiniteAudioSample = error else {
                return XCTFail("Expected nonFiniteAudioSample, got \(error)")
            }
        }
    }

    func testWriteMP4UsesExplicitAACBitrateWhenFFmpegIsAvailable() throws {
        guard isExecutableAvailable(MediaTool.ffmpegPath),
              isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("ffmpeg and ffprobe are not available")
        }

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ltx-writer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let width = 16
        let height = 16
        let fps = 24
        let frameCount = 48
        let frames = MLXArray([UInt8](repeating: 24, count: frameCount * height * width * 3))
            .reshaped(frameCount, height, width, 3)

        let sampleRate = 24_000
        var audio = [Float](repeating: 0, count: sampleRate * 2 * 2)
        for sample in 0..<(sampleRate * 2) {
            let phase = Float(sample) / Float(sampleRate)
            audio[sample] = sin(phase * 440.0 * 2.0 * .pi) * 0.25
            audio[(sampleRate * 2) + sample] = sin(phase * 660.0 * 2.0 * .pi) * 0.25
        }

        let outputURL = tempDir.appendingPathComponent("clip.mp4")
        try LTXVideoMP4Writer.writeMP4(
            frames: frames,
            fps: fps,
            to: outputURL,
            audioWaveform: MLXArray(audio).reshaped(2, sampleRate * 2),
            audioSampleRate: sampleRate
        )

        let bitRate = try ffprobeAudioBitRate(outputURL)
        XCTAssertGreaterThan(bitRate, 120_000)
    }

    func testWriteMP4SourceAudioTrackCorrelatesWithSelectedSegment() throws {
        guard isExecutableAvailable(MediaTool.ffmpegPath),
              isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("ffmpeg and ffprobe are not available")
        }

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ltx-source-audio-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let fps = 24
        let frames = MLXArray([UInt8](repeating: 32, count: fps * 16 * 16 * 3))
            .reshaped(fps, 16, 16, 3)
        let sampleRate = 16_000
        var left = [Float](repeating: 0, count: sampleRate)
        var interleaved = [Float](repeating: 0, count: sampleRate * 2)
        for sample in 0..<sampleRate {
            let time = Float(sample) / Float(sampleRate)
            left[sample] = sin(time * 440 * 2 * .pi) * 0.2
            interleaved[sample * 2] = left[sample]
            interleaved[sample * 2 + 1] = sin(time * 660 * 2 * .pi) * 0.1
        }

        let outputURL = tempDir.appendingPathComponent("source-audio.mp4")
        try LTXVideoMP4Writer.writeMP4(
            frames: frames,
            fps: fps,
            to: outputURL,
            sourceAudio: MediaAudioBuffer(
                samples: interleaved,
                sampleRate: sampleRate,
                channelCount: 2,
                isInterleaved: true
            )
        )

        XCTAssertTrue(MediaVideoIO.hasAudioTrack(outputURL))
        let decoded = try MediaAudioIO.decode(outputURL, targetSampleRate: sampleRate, channels: 2)
        let decodedLeft = stride(from: 0, to: decoded.samples.count, by: 2).map { decoded.samples[$0] }
        XCTAssertGreaterThan(maxCorrelation(left, decodedLeft, maximumLag: 2_048), 0.95)
    }

    func testPictureRetakeCopiesWholeSoundtrackAndChangesThePicture() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.mp4")
        let output = directory.appending(path: "retake.mp4")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        // Same cadence and audio length as #745, with a picture edit from 1s to 3s.
        let frames = 97
        let pixels = 32 * 32 * 3
        let original = MLXArray([UInt8](repeating: 0, count: frames * pixels)).reshaped(frames, 32, 32, 3)
        let samples = (0..<(frames * 2_000)).map { 0.25 * sin(Float($0) * 0.08) }
        try LTXVideoMP4Writer.writeMP4(
            frames: original, fps: 24, to: source,
            audioWaveform: MLXArray(samples + samples.reversed()).reshaped(2, samples.count),
            audioSampleRate: 48_000
        )
        var edited = [UInt8](repeating: 0, count: frames * pixels)
        edited.replaceSubrange((24 * pixels)..<(72 * pixels), with: repeatElement(255, count: 48 * pixels))
        let result = LTXUnifiedVideoGenerationResult(
            frames: MLXArray(edited).reshaped(frames, 32, 32, 3),
            videoLatents: MLXArray(0), playbackFPS: 24
        )
        try await LTXVideoMP4Writer.writeRetake(result, copyingAudioFrom: source, hdrColorSpace: nil, to: output)

        let before = try MediaAudioIO.decode(source, targetSampleRate: 48_000, channels: 2)
        let after = try MediaAudioIO.decode(output, targetSampleRate: 48_000, channels: 2)
        XCTAssertGreaterThan(before.samples.count, 3 * 48_000 * 2)
        XCTAssertTrue(before == after, "Decoded samples must match before, during and after the retake")
        let picture = try MediaVideoIO.extractFrames(from: output, into: directory.appending(path: "frames"))
        XCTAssertEqual(picture.frameURLs.count, frames)
        let first = try XCTUnwrap(picture.frameURLs.first)
        let middle = try XCTUnwrap(picture.frameURLs.dropFirst(48).first)
        let last = try XCTUnwrap(picture.frameURLs.last)
        XCTAssertLessThan(try MediaImageIO.decode(first).rgba8[0], 16)
        XCTAssertGreaterThan(try MediaImageIO.decode(middle).rgba8[0], 240)
        XCTAssertLessThan(try MediaImageIO.decode(last).rgba8[0], 16)
        if isExecutableAvailable(MediaTool.ffprobePath) {
            try assertIdenticalAudioPackets(source, output)
        }
    }

    func testHDRRetakeCopiesAudioAndKeepsTheNamedEXRSequence() async throws {
        guard isExecutableAvailable(MediaTool.ffmpegPath), isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("The HLG writer requires ffmpeg and this test uses ffprobe")
        }
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.mp4")
        let output = directory.appending(path: "master.mp4")
        _ = try FFmpegProcess.run(tool: MediaTool.ffmpegPath, arguments: [
            "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=24",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "0.375", "-c:v", "libx264", "-c:a", "aac", source.path,
        ])
        let rgb = MLX.full([9, 64, 64, 3], values: Float(0.5))
        let result = LTXUnifiedVideoGenerationResult(
            frames: rgb, hdrOutput: LTXHDROutputFrames(working: rgb, exr: rgb, hlg: rgb),
            videoLatents: MLXArray(0), playbackFPS: 24
        )
        try await LTXVideoMP4Writer.writeRetake(result, copyingAudioFrom: source, hdrColorSpace: .srgbLinear, to: output)
        try assertIdenticalAudioPackets(source, output)
        XCTAssertEqual(try MediaHDRImageIO.exrFrameURLs(in: directory.appending(path: "master_exr")).count, 9)
        XCTAssertEqual(try ffprobeVideoFrameCount(output), 9)
        let transfer = try runTool(MediaTool.ffprobePath, arguments: [
            "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
            "-of", "csv=p=0", output.path,
        ])
        XCTAssertEqual(transfer.trimmingCharacters(in: .whitespacesAndNewlines), "arib-std-b67")
    }

    func testRetakePreservesDelayedShortAudioAtFractionalFPS() async throws {
        guard isExecutableAvailable(MediaTool.ffmpegPath), isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("ffmpeg and ffprobe are required to build and inspect the delayed fixture")
        }
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "delayed.mp4")
        let output = directory.appending(path: "retake.mp4")
        // Both tracks start late. Rebasing the source to zero or rounding the
        // audio offset to the video clock shifts the first audio packet.
        _ = try FFmpegProcess.run(tool: MediaTool.ffmpegPath, arguments: [
            "-v", "error", "-itsoffset", "0.041708", "-f", "lavfi", "-i", "color=s=64x64:r=24000/1001:duration=1.04",
            "-itsoffset", "0.125", "-f", "lavfi", "-i", "sine=sample_rate=44100:duration=0.75",
            "-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac", "-movie_timescale", "44100", source.path,
        ])
        let result = LTXUnifiedVideoGenerationResult(
            frames: MLX.full([25, 64, 64, 3], values: UInt8(123)),
            videoLatents: MLXArray(0), playbackFPS: 24_000.0 / 1_001.0
        )
        func checkMovie(_ url: URL) throws {
            try assertIdenticalAudioPackets(source, url)
            XCTAssertEqual(try ffprobeVideoFrameCount(url), 25)
            let rate = try runTool(MediaTool.ffprobePath, arguments: [
                "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                "-of", "csv=p=0", url.path,
            ])
            XCTAssertEqual(rate.trimmingCharacters(in: .whitespacesAndNewlines), "24000/1001")
        }
        try await LTXVideoMP4Writer.writeRetake(result, copyingAudioFrom: source, hdrColorSpace: nil, to: output)
        try checkMovie(output)
        #if canImport(AVFoundation)
        // Exercise the fallback used on Macs without FFmpeg, even when it is installed.
        let silent = directory.appending(path: "video.mp4")
        let native = directory.appending(path: "native.mp4")
        try AppleMediaVideoIO.writeMP4(
            bgra32FrameAt: { _ in [UInt8](repeating: 123, count: 64 * 64 * 4) },
            width: 64, height: 64, frameCount: 25, fps: result.playbackFPS, to: silent, forPassthrough: true
        )
        try await AppleMediaVideoIO.muxCopyingAudio(videoURL: silent, audioURL: source, outputURL: native)
        try checkMovie(native)
        #endif
    }

    func testRetakeWithoutSourceAudioDoesNotReplaceExistingOutput() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "silent.mp4")
        let output = directory.appending(path: "existing.mp4")
        let frames = MLX.full([9, 64, 64, 3], values: UInt8(0))
        try LTXVideoMP4Writer.writeMP4(frames: frames, fps: 24, to: source)
        let previous = Data("existing output".utf8)
        try previous.write(to: output)
        do {
            try await MediaVideoIO.muxCopyingAudio(videoURL: source, audioURL: source, outputURL: output)
            XCTFail("Expected an error for a source with no audio")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("source audio track"))
        }
        XCTAssertEqual(try Data(contentsOf: output), previous)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted(), [
            "existing.mp4", "silent.mp4",
        ])
    }

    private func assertIdenticalAudioPackets(_ source: URL, _ output: URL) throws {
        func packets(_ url: URL) throws -> Data {
            try FFmpegProcess.run(tool: MediaTool.ffprobePath, arguments: [
                "-v", "error", "-select_streams", "a:0", "-show_data_hash", "sha256",
                "-show_entries", "stream=codec_name,sample_rate,channels,time_base,start_pts,duration_ts"
                    + ":packet=pts,dts,duration,data_hash:packet_side_data=skip_samples,discard_padding",
                "-of", "compact", url.path,
            ]).stdout
        }
        let reference = try packets(source)
        XCTAssertTrue(String(decoding: reference, as: UTF8.self).contains("data_hash=SHA256:"))
        XCTAssertEqual(try packets(output), reference, "The muxer must preserve packet data and timestamps")
    }

    func testWriteMP4PreservesOddFrameCountWhenFFprobeIsAvailable() throws {
        guard isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("ffprobe is not available")
        }

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ltx-writer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let width = 16
        let height = 16
        let fps = 8
        let frameCount = 9
        var bytes = [UInt8]()
        bytes.reserveCapacity(frameCount * width * height * 3)
        for frame in 0..<frameCount {
            bytes.append(contentsOf: [UInt8](repeating: UInt8(frame * 20), count: width * height * 3))
        }
        let frames = MLXArray(bytes).reshaped(frameCount, height, width, 3)

        let outputURL = tempDir.appendingPathComponent("odd-frames.mp4")
        try LTXVideoMP4Writer.writeMP4(frames: frames, fps: fps, to: outputURL)

        XCTAssertEqual(try ffprobeVideoFrameCount(outputURL), frameCount)
    }

    func testFFmpegFrameProviderStreamsInOrderWhenAvailable() throws {
        guard isExecutableAvailable(MediaTool.ffmpegPath),
              isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("ffmpeg and ffprobe are not available")
        }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ltx-streaming-writer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let width = 16
        let height = 16
        let frameCount = 5
        var requestedFrames: [Int] = []
        let outputURL = tempDir.appendingPathComponent("streamed.mp4")
        try FFmpegMediaIO.writeMP4(
            bgra32FrameAt: { frameIndex in
                requestedFrames.append(frameIndex)
                return Array(repeating: [UInt8(0), 0, 255, 255], count: width * height).flatMap { $0 }
            },
            width: width,
            height: height,
            frameCount: frameCount,
            fps: 8,
            to: outputURL
        )

        XCTAssertEqual(requestedFrames, Array(0..<frameCount))
        XCTAssertEqual(try ffprobeVideoFrameCount(outputURL), frameCount)
        try assertBT709Red(outputURL)
    }

    #if canImport(AVFoundation) && canImport(CoreGraphics)
    func testAppleMediaFrameProviderStreamsInOrder() throws {
        guard isExecutableAvailable(MediaTool.ffprobePath) else {
            throw XCTSkip("ffprobe is not available")
        }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ltx-apple-streaming-writer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let width = 16
        let height = 16
        let frameCount = 5
        var requestedFrames: [Int] = []
        let outputURL = tempDir.appendingPathComponent("streamed.mp4")
        try AppleMediaVideoIO.writeMP4(
            bgra32FrameAt: { frameIndex in
                requestedFrames.append(frameIndex)
                return Array(repeating: [UInt8(0), 0, 255, 255], count: width * height).flatMap { $0 }
            },
            width: width,
            height: height,
            frameCount: frameCount,
            fps: 8,
            to: outputURL
        )

        XCTAssertEqual(requestedFrames, Array(0..<frameCount))
        XCTAssertEqual(try ffprobeVideoFrameCount(outputURL), frameCount)
        try assertBT709Red(outputURL)
    }
    #endif

    private func assertBT709Red(_ url: URL) throws {
        let matrix = try runTool(MediaTool.ffprobePath, arguments: [
            "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space",
            "-of", "default=noprint_wrappers=1:nokey=1", url.path,
        ])
        XCTAssertEqual(matrix.trimmingCharacters(in: .whitespacesAndNewlines), "bt709")
        guard isExecutableAvailable(MediaTool.ffmpegPath) else { return }
        // Saturated red yields studio-range luma 63 for BT.709 and 81 for BT.601.
        // Checking the decoded Y plane catches a writer that only changed the tag.
        let output = try runTool(MediaTool.ffmpegPath, arguments: [
            "-v", "error", "-i", url.path, "-frames:v", "1",
            "-vf", "signalstats,metadata=mode=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-",
        ])
        let line = try XCTUnwrap(output.split(separator: "\n").first { $0.hasPrefix("lavfi.signalstats.YAVG=") })
        let luma = try XCTUnwrap(Double(line.dropFirst("lavfi.signalstats.YAVG=".count)))
        XCTAssertEqual(luma, 63, accuracy: 3)
    }

    private func ffprobeAudioBitRate(_ url: URL) throws -> Int {
        let result = try runTool(
            MediaTool.ffprobePath,
            arguments: [
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=bit_rate",
                "-of", "default=noprint_wrappers=1:nokey=1",
                url.path,
            ]
        )
        guard let bitRate = Int(result.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return 0
        }
        return bitRate
    }

    private func maxCorrelation(_ lhs: [Float], _ rhs: [Float], maximumLag: Int) -> Float {
        var maximum: Double = -1
        for lag in (-maximumLag)...maximumLag {
            let lhsStart = max(0, -lag)
            let rhsStart = max(0, lag)
            let count = min(lhs.count - lhsStart, rhs.count - rhsStart)
            guard count > 1_024 else { continue }
            var dot: Double = 0
            var lhsEnergy: Double = 0
            var rhsEnergy: Double = 0
            for offset in stride(from: 0, to: count, by: 8) {
                let left = Double(lhs[lhsStart + offset])
                let right = Double(rhs[rhsStart + offset])
                dot += left * right
                lhsEnergy += left * left
                rhsEnergy += right * right
            }
            let denominator = sqrt(lhsEnergy * rhsEnergy)
            if denominator > 0 {
                maximum = max(maximum, dot / denominator)
            }
        }
        return Float(maximum)
    }

    private func ffprobeVideoFrameCount(_ url: URL) throws -> Int {
        let result = try runTool(
            MediaTool.ffprobePath,
            arguments: [
                "-v", "error",
                "-count_frames",
                "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames",
                "-of", "default=noprint_wrappers=1:nokey=1",
                url.path,
            ]
        )
        guard let frameCount = Int(result.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return 0
        }
        return frameCount
    }

    private func runTool(_ tool: String, arguments: [String]) throws -> String {
        let process = Process()
        if tool.contains("/") {
            process.executableURL = URL(fileURLWithPath: tool)
            process.arguments = arguments
        } else {
            process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            process.arguments = [tool] + arguments
        }
        let stdout = Pipe()
        process.standardOutput = stdout
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        let data = stdout.fileHandleForReading.readDataToEndOfFile()
        return String(decoding: data, as: UTF8.self)
    }

    private func isExecutableAvailable(_ tool: String) -> Bool {
        if tool.contains("/") {
            return FileManager.default.isExecutableFile(atPath: tool)
        }
        let pathEntries = ProcessInfo.processInfo.environment["PATH"]?.split(separator: ":") ?? []
        return pathEntries.contains { entry in
            let candidate = URL(fileURLWithPath: String(entry), isDirectory: true)
                .appendingPathComponent(tool)
            return FileManager.default.isExecutableFile(atPath: candidate.path)
        }
    }
}
