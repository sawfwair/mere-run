import Foundation
import MereRunCore

#if os(macOS) && arch(arm64)
import AudioCodecs
import AVFoundation
import Darwin
import os
#endif

extension MagentaRT3 {
    public enum Input: Sendable {
        case file(URL)
        case live
    }

    public struct Result: Codable, Sendable {
        public let sampleRate: Int
        public let channels: Int
        public let samplesPerChannel: Int
        public let outputPath: String?
        public let liveTiming: LiveTiming?
    }

    public struct LiveTiming: Codable, Sendable {
        public let frames: Int
        public let frameDeadlineMisses: Int
        public let frameP95Milliseconds: Double?
        public let captureDeliveryP95Milliseconds: Double?
        public let captureToInferenceP95Milliseconds: Double?
        public let captureToPlayoutCompletionP95Milliseconds: Double?
        public let playoutMisses: Int?
        public let roundTripMilliseconds: Double?
        public let measuredLoopback: Bool
    }

    public struct LiveSteering: Sendable {
        let controls: @Sendable () -> Controls
        let shouldFinish: @Sendable () -> Bool
        let onStart: @Sendable () -> Void

        public init(
            controls: @escaping @Sendable () -> Controls,
            shouldFinish: @escaping @Sendable () -> Bool,
            onStart: @escaping @Sendable () -> Void = {}
        ) {
            self.controls = controls
            self.shouldFinish = shouldFinish
            self.onStart = onStart
        }
    }

    public static func accompany(
        _ input: Input, resources: MagentaRT3Resources, style: Style? = nil, controls: Controls = Controls(),
        duration: Double? = nil, output: URL? = nil, play: Bool = false, calibrate: Bool = false,
        liveSteering: LiveSteering? = nil
    ) async throws -> Result {
        #if os(macOS) && arch(arm64)
        try controls.validate()
        let maxSamples = (Int(UInt32.max) - 36) / (channels * MemoryLayout<Float>.size)
        let limit: Int
        if let duration {
            let samples = duration * Double(sampleRate)
            guard samples.isFinite, samples >= 1, samples <= Double(maxSamples) else {
                throw Failure.invalid("Duration must be positive and fit in one WAV file.")
            }
            limit = Int(samples.rounded(.down))
        } else {
            if case .live = input {
                throw Failure.invalid("Live accompaniment requires a duration.")
            }
            limit = maxSamples
        }
        if case .live = input, !play, output == nil {
            throw Failure.invalid("Enable playback or specify a WAV output.")
        }
        if calibrate {
            guard case .live = input, play else { throw Failure.invalid("Timing calibration requires live playback.") }
        }
        if case .file(let url) = input,
           output?.standardizedFileURL.resolvingSymlinksInPath() == url.standardizedFileURL.resolvingSymlinksInPath() {
            throw Failure.invalid("Input and output must be different files.")
        }
        if case .live = input {
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .authorized: break
            case .notDetermined:
                guard await AVCaptureDevice.requestAccess(for: .audio) else {
                    throw Failure.invalid("Allow microphone access for mere.run in macOS Privacy & Security.")
                }
            default: throw Failure.invalid("Allow microphone access for mere.run in macOS Privacy & Security.")
            }
        }
        let cancellation = MagentaRT3Cancellation()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                // MLX uses thread-local compile caches and streams. Keep the
                // complete session on one worker, including model destruction.
                Thread.detachNewThread {
                    continuation.resume(with: Swift.Result {
                        try runSession(
                            input, resources: resources, style: style, controls: controls,
                            limit: limit, output: output, play: play, calibrate: calibrate,
                            liveSteering: liveSteering, cancellation: cancellation
                        )
                    })
                }
            }
        } onCancel: {
            cancellation.cancel()
        }
        #else
        throw Failure.unavailable
        #endif
    }

    #if os(macOS) && arch(arm64)
    private static func runSession(
        _ input: Input, resources: MagentaRT3Resources, style: Style?, controls: Controls,
        limit: Int, output: URL?, play: Bool, calibrate: Bool,
        liveSteering: LiveSteering?, cancellation: MagentaRT3Cancellation
    ) throws -> Result {
        try cancellation.check()
        let file: MagentaRT3AudioFile?
        switch input {
        case .file(let url):
            file = try MagentaRT3AudioFile(url: url, rate: Double(sampleRate), channels: UInt32(channels))
        case .live: file = nil
        }
        let engine = try autoreleasepool { try MagentaRT3Engine(resources: resources) }
        if let style { try autoreleasepool { try engine.setStyle(style) } }
        try cancellation.check()

        let audio = file == nil || play ? try MagentaRT3LiveAudio(capture: file == nil, play: play) : nil
        defer { audio?.stop() }
        if calibrate { try audio?.calibrate(cancellation: cancellation) }
        let capture = try output.map { try MagentaRT3Capture(output: $0) }
        liveSteering?.onStart()
        var readCount = 0
        var writtenCount = 0
        // Keep the valid length of the previous input frame for the encoder's
        // one-frame delay and trim the WAV to the original sample count.
        var previousCount = 0
        var liveInput: MagentaRT3LiveAudio.InputFrame?
        var liveFrameMilliseconds: [Double] = []
        var captureDeliveryMilliseconds: [Double] = []
        var captureToInferenceMilliseconds: [Double] = []

        func process(_ samples: [Float], keep: Int, flushing: Bool = false) throws {
            try cancellation.check()
            var frame = samples
            let frameSize = frameSamples * channels
            if frame.count < frameSize {
                frame.append(contentsOf: repeatElement(0, count: frameSize - frame.count))
            }
            let frameControls = liveSteering?.controls() ?? controls
            try frameControls.validate()
            let started = !flushing && liveInput != nil ? MagentaRT3LiveAudio.now : nil
            guard let rendered = try autoreleasepool(invoking: { try engine.process(frame, controls: frameControls) }) else { return }
            if let started {
                liveFrameMilliseconds.append((MagentaRT3LiveAudio.now - started) * 1_000)
                if let liveInput, let captured = liveInput.deviceCapturedThrough {
                    captureDeliveryMilliseconds.append((liveInput.deliveredAt - captured) * 1_000)
                    captureToInferenceMilliseconds.append((started - captured) * 1_000)
                }
            }
            let outputSamples = keep == frameSamples ? rendered : Array(rendered.prefix(keep * channels))
            if play {
                try audio?.enqueue(
                    outputSamples, capturedThrough: liveInput?.capturedThrough,
                    deviceCapturedThrough: flushing ? nil : liveInput?.deviceCapturedThrough, cancellation: cancellation
                )
            }
            try capture?.writer.append(samples: outputSamples)
            writtenCount += keep
        }

        while readCount < limit, liveSteering?.shouldFinish() != true {
            try cancellation.check()
            let frames = min(frameSamples, limit - readCount)
            let samples: [Float]
            if let file {
                samples = try file.read(maxFrames: frames)
            } else if let audio {
                let frame = try audio.next(frames: frames, cancellation: cancellation)
                samples = frame.samples
                liveInput = frame
            } else {
                preconditionFailure("MRT3 session has no input")
            }
            guard !samples.isEmpty else { break }
            try process(samples, keep: previousCount)
            previousCount = samples.count / channels
            readCount += previousCount
        }
        if readCount == limit, limit == (Int(UInt32.max) - 36) / (channels * MemoryLayout<Float>.size),
           let file, try !file.read(maxFrames: 1).isEmpty {
            throw Failure.invalid("The input exceeds one WAV file. Specify --duration to render a shorter segment.")
        }
        guard previousCount > 0 else { throw Failure.invalid("The input contains no audio.") }
        try process([], keep: previousCount, flushing: true)
        if play { try audio?.drain(cancellation: cancellation) }
        try capture?.publish()

        let deadline = MagentaRT3PlaybackTiming.frameSeconds * 1_000
        let liveTiming = file == nil ? LiveTiming(
            frames: liveFrameMilliseconds.count, frameDeadlineMisses: liveFrameMilliseconds.filter { $0 > deadline }.count,
            frameP95Milliseconds: MagentaRT3PlaybackTiming.p95(liveFrameMilliseconds),
            captureDeliveryP95Milliseconds: MagentaRT3PlaybackTiming.p95(captureDeliveryMilliseconds),
            captureToInferenceP95Milliseconds: MagentaRT3PlaybackTiming.p95(captureToInferenceMilliseconds),
            captureToPlayoutCompletionP95Milliseconds: audio?.playoutCompletionP95(),
            playoutMisses: play ? audio?.playoutMisses : nil,
            roundTripMilliseconds: audio?.roundTrip.map { $0 * 1_000 }, measuredLoopback: calibrate
        ) : nil
        return Result(
            sampleRate: sampleRate, channels: channels, samplesPerChannel: writtenCount,
            outputPath: output?.path, liveTiming: liveTiming
        )
    }
    #endif
}

#if os(macOS) && arch(arm64)
final class MagentaRT3Cancellation: Sendable {
    private let cancelled = OSAllocatedUnfairLock(initialState: false)

    func cancel() {
        cancelled.withLock { $0 = true }
    }

    func check() throws {
        if cancelled.withLock({ $0 }) { throw CancellationError() }
    }
}

private final class MagentaRT3Capture {
    let writer: StreamingWAVWriter
    private let temporary: URL
    private let output: URL

    init(output: URL) throws {
        self.output = output
        let directory = output.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appendingPathComponent(".mrt3-\(UUID().uuidString).wav")
        do {
            writer = try StreamingWAVWriter(outputURL: temporary, sampleRate: MagentaRT3.sampleRate, channels: MagentaRT3.channels)
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
        self.temporary = temporary
    }

    deinit {
        try? writer.close()
        try? FileManager.default.removeItem(at: temporary)
    }

    func publish() throws {
        try writer.close()
        if rename(temporary.path, output.path) != 0 {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: output.path])
        }
    }
}
#endif
