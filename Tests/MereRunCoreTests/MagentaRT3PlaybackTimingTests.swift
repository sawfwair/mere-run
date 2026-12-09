import XCTest
@testable import MereRunMusic

final class MagentaRT3PlaybackTimingTests: XCTestCase {
    func testPrimingThresholdAndShortTakeDrain() {
        XCTAssertFalse(MagentaRT3PlaybackTiming.canStart(queuedFrames: 5_760, finishing: false))
        XCTAssertTrue(MagentaRT3PlaybackTiming.canStart(queuedFrames: 6_144, finishing: false))
        XCTAssertTrue(MagentaRT3PlaybackTiming.canStart(queuedFrames: 1, finishing: true))
        XCTAssertFalse(MagentaRT3PlaybackTiming.canStart(queuedFrames: 0, finishing: true))
    }

    func testRoundTripIsDeductedFromTheModelLead() {
        let timing = MagentaRT3PlaybackTiming(roundTrip: 0.035)
        XCTAssertEqual(timing.startTime(capturedThrough: 8), 8.165, accuracy: 0.000_001)
        let slowDevice = MagentaRT3PlaybackTiming(roundTrip: 0.240)
        XCTAssertEqual(slowDevice.startTime(capturedThrough: 8), 8)
    }

    func testCalibrationFindsTheFirstStrongArrivalAndRejectsSilence() {
        let pulse = MagentaRT3CalibrationSignal.pulse
        let firstArrival = 1_187
        var samples = [Float](repeating: 0, count: 4_000)
        for (index, value) in pulse.enumerated() {
            samples[firstArrival + index] = value * 0.2
            samples[2_609 + index] = value * 0.07
        }
        XCTAssertEqual(MagentaRT3CalibrationSignal.detect(in: samples), firstArrival)
        XCTAssertNil(MagentaRT3CalibrationSignal.detect(in: [Float](repeating: 0, count: 1_000)))
    }
}
