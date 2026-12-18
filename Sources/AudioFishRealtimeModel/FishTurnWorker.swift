import Foundation
import MLX

package struct FishDetectionStats: Encodable, Sendable {
    package var frames = 0
    package var lateFrames = 0
    package var commits = 0
}

package struct FishSegment: Sendable {
    package let samples: [Float]
    package let endSeconds: Double
    package let committedSeconds: Double
}

/// Only advance by the stride. The extra 240 samples are the next window's prefix.
struct FishSegmentBuffer {
    private var samples = [Float]()
    private var start = 0
    private var cursor = 0

    mutating func append(_ block: [Float]) { samples += block }

    var window: [Float]? {
        guard samples.count - cursor >= FishTurnDetector.window else { return nil }
        return Array(samples[cursor..<(cursor + FishTurnDetector.window)])
    }

    mutating func advance(commit: Bool) -> [Float]? {
        cursor += FishTurnDetector.stride
        guard commit else { return nil }
        defer { start = cursor }
        return Array(samples[start..<cursor])
    }

    mutating func compact() {
        guard start > 0 else { return }
        samples.removeFirst(start)
        cursor -= start
        start = 0
    }

    var pendingCount: Int { cursor - start }
}

/// The detector, its KV cache and its pair of MLX streams stay on one lane.
/// Only value types cross to the independent sequential Thinker decoder.
package actor FishTurnWorker {
    #if os(macOS)
    // Synchronous token generation may occupy the cooperative executor for
    // seconds. Give microphone and replay wakeups their own serial executor.
    private nonisolated let queue = DispatchSerialQueue(label: "mere.run.fish.atd", qos: .userInitiated)
    package nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }
    #endif

    private let detector: FishTurnDetector
    private let streams: MLX.Stream.Context
    private let frame = NSLock()
    private var active = false

    /// Let an in-flight frame finish before Thinker submits more MLX work.
    /// The detector never holds this lock while waiting for audio or yielding a turn.
    nonisolated func waitForFrame() {
        frame.withLock {}
    }

    #if os(macOS)
    // This runs only on the dedicated dispatch queue. Keep the timer off
    // the cooperative pool that is running synchronous text generation.
    private func waitForAudio(until ready: ContinuousClock.Instant) {
        let remaining = (ready - ContinuousClock.now).components
        let seconds = Double(remaining.seconds) + Double(remaining.attoseconds) / 1e18
        if seconds > 0 { Thread.sleep(forTimeInterval: seconds) }
    }
    #endif

    private init(root: URL, streams: MLX.Stream.Context) throws {
        self.streams = streams
        detector = try FishTurnDetector(root: root, realtime: true)
    }

    package static func load(root: URL) async throws -> FishTurnWorker {
        let streams = MLX.Stream.Context()
        return try await MLX.Stream.withDefaultStream(streams) {
            try FishTurnWorker(root: root, streams: streams)
        }
    }

    package enum Source: Sendable {
        case recording([Float], paced: Bool)
        case microphone(AsyncStream<[Float]>)
    }

    package func detect(_ source: Source, start: ContinuousClock.Instant,
                        into output: AsyncThrowingStream<FishSegment, Error>.Continuation) async throws -> FishDetectionStats {
        do {
            guard !active else { throw FishError("Detector is already processing a recording.") }
            active = true
            defer { active = false }
            let stats = try await MLX.Stream.withDefaultStream(streams) {
                try await scan(source, start: start, into: output)
            }
            output.finish()
            return stats
        } catch {
            output.finish(throwing: error)
            throw error
        }
    }

    private func scan(_ source: Source, start: ContinuousClock.Instant,
                      into output: AsyncThrowingStream<FishSegment, Error>.Continuation) async throws -> FishDetectionStats {
        defer { detector.reset() }
        var buffer = FishSegmentBuffer()
        var stats = FishDetectionStats()
        let blocks: AsyncStream<[Float]>
        let paced: Bool
        let prioritizeFrames: Bool
        switch source {
        case let .recording(samples, replay):
            blocks = AsyncStream { continuation in
                continuation.yield(samples)
                continuation.finish()
            }
            paced = replay
            prioritizeFrames = replay
        case let .microphone(input):
            blocks = input
            paced = false
            prioritizeFrames = true
        }
        for await block in blocks {
            buffer.append(block)
            while let window = buffer.window {
                try Task.checkCancellation()
                let ready = start + .milliseconds(320 * (stats.frames + 1) + 15)
                if paced {
                    #if os(macOS)
                    waitForAudio(until: ready)
                    #else
                    try await Task.sleep(until: ready, clock: .continuous)
                    #endif
                    try Task.checkCancellation()
                }
                let event: FishTurn
                if prioritizeFrames {
                    event = try frame.withLock { try detector.step(window, playing: false) }
                } else {
                    event = try detector.step(window, playing: false)
                }
                let finished = ContinuousClock.now
                stats.frames += 1
                if paced, finished > ready + .milliseconds(320) { stats.lateFrames += 1 }
                _ = try FishThinker.padding(for: buffer.pendingCount + FishTurnDetector.stride)
                if let pcm = buffer.advance(commit: event.committed) {
                    let elapsed = (finished - start).components
                    let segment = FishSegment(samples: pcm, endSeconds: event.t_end_s,
                                              committedSeconds: Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18)
                    switch output.yield(segment) {
                    case .enqueued: stats.commits += 1
                    case .terminated: throw CancellationError()
                    default: throw FishError("Thinker fell behind the live turn queue.")
                    }
                }
            }
            buffer.compact()
        }
        try Task.checkCancellation()
        if case .recording = source, stats.commits == 0 {
            throw FishError("ATD detected no committed turns.")
        }
        return stats
    }
}
