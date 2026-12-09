import Foundation
import Synchronization

/// One audio callback writes the queue and the inference worker reads it.
final class MagentaRT3InputQueue: @unchecked Sendable {
    struct Chunk {
        let samples: [Float]
        let capturedThrough: UInt64
        let deviceCapturedThrough: UInt64?
        let deliveredAt: UInt64
    }

    private struct Sample {
        var left: Float = 0
        var right: Float = 0
        var capturedThrough: UInt64 = 0
        var deviceCapturedThrough: UInt64 = 0
        var deliveredAt: UInt64 = 0
    }

    private static let accepting = 1
    private static let writing = 2

    private let storage: UnsafeMutableBufferPointer<Sample>
    private let ticksPerSample: Double
    private let readPosition = Atomic(0)
    private let writePosition = Atomic(0)
    private let state = Atomic(MagentaRT3InputQueue.accepting)
    private let overflow = Atomic(false)

    init(capacity: Int, ticksPerSample: Double) {
        storage = .allocate(capacity: capacity)
        storage.initialize(repeating: Sample())
        self.ticksPerSample = ticksPerSample
    }

    deinit {
        storage.deinitialize()
        storage.deallocate()
    }

    var availableFrames: Int { writePosition.load(ordering: .acquiring) - readPosition.load(ordering: .relaxed) }
    var overflowed: Bool { overflow.load(ordering: .acquiring) }

    func write(left: UnsafePointer<Float>, right: UnsafePointer<Float>, frames: Int, firstDeviceSample: UInt64?, deliveredAt: UInt64) {
        let started = state.compareExchange(
            expected: Self.accepting, desired: Self.accepting | Self.writing, ordering: .acquiring
        )
        guard started.exchanged else { return }
        defer { _ = state.bitwiseAnd(~Self.writing, ordering: .releasing) }

        let start = writePosition.load(ordering: .relaxed)
        guard frames <= storage.count - (start - readPosition.load(ordering: .acquiring)) else {
            overflow.store(true, ordering: .releasing)
            return
        }
        let firstDeliveredSample = deliveredAt - UInt64(Double(frames) * ticksPerSample)
        for frame in 0..<frames {
            let elapsed = UInt64(Double(frame + 1) * ticksPerSample)
            storage[(start + frame) % storage.count] = Sample(
                left: left[frame], right: right[frame], capturedThrough: firstDeliveredSample + elapsed,
                deviceCapturedThrough: firstDeviceSample.map { $0 + elapsed } ?? 0, deliveredAt: deliveredAt
            )
        }
        writePosition.store(start + frames, ordering: .releasing)
    }

    func read(frames: Int) -> Chunk {
        let start = readPosition.load(ordering: .relaxed)
        let last = storage[(start + frames - 1) % storage.count]
        var samples: [Float] = []
        samples.reserveCapacity(frames * 2)
        for frame in 0..<frames {
            let sample = storage[(start + frame) % storage.count]
            samples.append(sample.left)
            samples.append(sample.right)
        }
        readPosition.store(start + frames, ordering: .releasing)
        return Chunk(
            samples: samples, capturedThrough: last.capturedThrough,
            deviceCapturedThrough: last.deviceCapturedThrough == 0 ? nil : last.deviceCapturedThrough,
            deliveredAt: last.deliveredAt
        )
    }

    func reset(accepting: Bool) {
        // Let any in-flight callback finish before clearing the queue. New callbacks skip it.
        _ = state.bitwiseAnd(~Self.accepting, ordering: .acquiringAndReleasing)
        while state.load(ordering: .acquiring) & Self.writing != 0 { Thread.sleep(forTimeInterval: 0.0001) }
        readPosition.store(writePosition.load(ordering: .acquiring), ordering: .releasing)
        overflow.store(false, ordering: .releasing)
        if accepting { state.store(Self.accepting, ordering: .releasing) }
    }
}
