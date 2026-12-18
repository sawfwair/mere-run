import ArgumentParser
import AudioFishRealtimeModel
import Foundation
import MediaIO

extension SpeechRealtime {
    struct RecordingRequest: Decodable {
        let input: String
    }

    private struct Status: Encodable {
        let event: String
        var cachedBanks: Int?
        var detection: FishDetectionStats?
        var error: String?
    }

    private struct Answer: Encodable {
        let event = "reply"
        let reply: FishReply
        let segmentEnd: Double?
        let committedSeconds: Double?
    }

    func runSession(root: URL, component: FishComponent, pcm: [Float]?) async throws {
        if component == .atd {
            let detector = try FishTurnDetector(root: root)
            try await requests(cachedBanks: nil) { samples in
                defer { detector.reset() }
                try detect(samples, detector: detector) { try emit($0) }
                return nil
            }
            return
        }
        let worker: FishTurnWorker?
        if let atdModel {
            worker = try await FishTurnWorker.load(root: directory(atdModel))
        } else {
            worker = nil
        }
        let thinker = try await FishThinker(root: root, expertCache: expertCache.map(url), turnWorker: worker)
        if resident {
            try await requests(cachedBanks: thinker.cachedBanks) { samples in
                defer { thinker.reset() }
                if let worker {
                    return try await answer(.recording(samples, paced: paced), worker: worker, thinker: thinker)
                }
                try respond(samples, thinker: thinker, segment: nil)
                return nil
            }
        } else if let worker, let pcm {
            let stats = try await answer(.recording(pcm, paced: true), worker: worker, thinker: thinker)
            CLIStderr.write("ATD processed \(stats.frames) frames, \(stats.lateFrames) over 320 ms late.\n")
        } else if let worker {
            #if os(macOS)
            try await converse(worker: worker, thinker: thinker)
            #endif
        }
    }

    /// A terminal record delimits each request, including failed or empty recordings.
    private func requests(cachedBanks: Int?, run: ([Float]) async throws -> FishDetectionStats?) async throws {
        try emit(Status(event: "ready", cachedBanks: cachedBanks))
        while let line = readLine() {
            try Task.checkCancellation()
            do {
                let request = try JSONDecoder().decode(RecordingRequest.self, from: Data(line.utf8))
                let audio = try MediaAudioIO.decode(url(request.input), targetSampleRate: 16000, channels: 1)
                guard !audio.samples.isEmpty else { throw ValidationError("Empty recording.") }
                let stats = try await run(audio.samples)
                try emit(Status(event: "done", detection: stats))
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                try emit(Status(event: "error", error: error.localizedDescription))
            }
        }
    }

    private func respond(_ samples: [Float], thinker: FishThinker, segment: FishSegment?) throws {
        let reply = try thinker.reply(to: samples, system: system, maxTokens: maxTokens ?? 1024,
                                      temperature: temperature ?? 0.6)
        if resident {
            try emit(Answer(reply: reply, segmentEnd: segment?.endSeconds, committedSeconds: segment?.committedSeconds))
        } else {
            try emit(reply)
        }
    }

    private func answer(_ source: FishTurnWorker.Source, worker: FishTurnWorker,
                        thinker: FishThinker) async throws -> FishDetectionStats {
        typealias Queue = AsyncThrowingStream<FishSegment, Error>
        let queue = Queue.makeStream(bufferingPolicy: live ? .bufferingOldest(4) : .unbounded)
        async let stats = worker.detect(source, start: .now, into: queue.continuation)
        for try await segment in queue.stream {
            try Task.checkCancellation()
            try respond(segment.samples, thinker: thinker, segment: segment)
        }
        return try await stats
    }

    #if os(macOS)
    private func converse(worker: FishTurnWorker, thinker: FishThinker) async throws {
        guard await MicrophoneCapture.requestPermission() else {
            throw ValidationError("Enable microphone access in System Settings > Privacy & Security > Microphone.")
        }
        let capture = try MicrophoneCapture(deviceUID: nil, bufferingPolicy: .bufferingOldest(128))
        let stop = InterruptSignal()
        try capture.start()
        let interrupt = Task {
            let interrupted = await stop.wait()
            if interrupted { capture.stop() }
            return interrupted
        }
        defer { capture.stop(); interrupt.cancel() }
        CLIStderr.write("Listening for questions. Press Ctrl-C to stop.\n")
        _ = try await answer(.microphone(capture.samples), worker: worker, thinker: thinker)
        interrupt.cancel()
        guard await interrupt.value else { throw ValidationError("Microphone stopped or inference fell behind.") }
    }
    #endif
}
