import XCTest
@testable import MereRunMusic

final class MagentaRT3InputQueueTests: XCTestCase {
    func testKeepsStereoAndFrameEndTimestampsAcrossWraparound() {
        let queue = MagentaRT3InputQueue(capacity: 4, ticksPerSample: 10)
        write([1, 2, 3], to: queue, firstSample: 100, deliveredAt: 150)
        XCTAssertEqual(queue.availableFrames, 3)
        let first = queue.read(frames: 2)
        XCTAssertEqual(first.samples, [1, -1, 2, -2])
        XCTAssertEqual(first.capturedThrough, 140)
        XCTAssertEqual(first.deviceCapturedThrough, 120)
        XCTAssertEqual(first.deliveredAt, 150)

        write([4, 5, 6], to: queue, firstSample: 130, deliveredAt: 190)
        XCTAssertEqual(queue.availableFrames, 4)
        let remaining = queue.read(frames: 4)
        XCTAssertEqual(remaining.samples, [3, -3, 4, -4, 5, -5, 6, -6])
        XCTAssertEqual(remaining.capturedThrough, 190)
        XCTAssertEqual(remaining.deviceCapturedThrough, 160)
        XCTAssertEqual(queue.availableFrames, 0)
    }

    func testOverflowAndResetDoNotOverwritePendingFrames() {
        let queue = MagentaRT3InputQueue(capacity: 2, ticksPerSample: 10)
        write([1, 2], to: queue, deliveredAt: 100)
        write([3], to: queue, deliveredAt: 110)
        XCTAssertTrue(queue.overflowed)
        let first = queue.read(frames: 1)
        XCTAssertEqual(first.samples, [1, -1])
        XCTAssertNil(first.deviceCapturedThrough)

        queue.reset(accepting: false)
        write([4], to: queue, deliveredAt: 120)
        XCTAssertEqual(queue.availableFrames, 0)
        XCTAssertFalse(queue.overflowed)

        queue.reset(accepting: true)
        write([5], to: queue, deliveredAt: 130)
        XCTAssertEqual(queue.read(frames: 1).samples, [5, -5])
    }

    private func write(
        _ left: [Float], to queue: MagentaRT3InputQueue, firstSample: UInt64? = nil, deliveredAt: UInt64
    ) {
        left.withUnsafeBufferPointer { left in
            left.map { -$0 }.withUnsafeBufferPointer { right in
                queue.write(left: left.baseAddress!, right: right.baseAddress!, frames: left.count,
                            firstDeviceSample: firstSample, deliveredAt: deliveredAt)
            }
        }
    }
}
