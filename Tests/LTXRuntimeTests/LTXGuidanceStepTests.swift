import MLX
import MereRunMLXTestSupport
@testable import MereRunLTXModel
import XCTest

final class LTXGuidanceStepTests: MLXTestCase {
    func testPositivePrefixStopsBeforeEitherModalityChanges() throws {
        let perturbation = LTXAudioToVideoPerturbation.spatioTemporal(videoBlocks: [28, 32], audioBlocks: [14])
        let step = LTXGuidanceStep(perturbation: perturbation)
        let video = MLXArray(1)
        let audio = MLXArray(2)
        let other = MLXArray(3)
        XCTAssertEqual(step.split, 14)
        XCTAssertNil(step.resume(for: perturbation, videoContext: video, audioContext: audio))
        step.capture(videoContext: video, audioContext: audio, hidden: (video, audio))
        step.capture(videoContext: other, audioContext: audio, hidden: (other, audio))
        let result = try XCTUnwrap(step.resume(for: perturbation, videoContext: video, audioContext: audio))
        XCTAssertEqual(result.index, 14)
        XCTAssertTrue(result.hidden.video === video)
        XCTAssertTrue(result.hidden.audio === audio)
        XCTAssertNil(step.resume(for: .none, videoContext: video, audioContext: audio))
        XCTAssertNil(step.resume(for: .isolatedModalities, videoContext: video, audioContext: audio))
        XCTAssertNil(step.resume(for: perturbation, videoContext: other, audioContext: audio))
        XCTAssertNil(step.resume(for: perturbation, videoContext: video, audioContext: other))
        XCTAssertNil(LTXGuidanceStep(perturbation: perturbation)
            .resume(for: perturbation, videoContext: video, audioContext: audio))
    }

    func testNoPrefixWhenFirstBlockDiffersOrGuidanceIsDisabled() {
        XCTAssertNil(LTXGuidanceStep(perturbation: .none).split)
        XCTAssertNil(LTXGuidanceStep(perturbation: .spatioTemporal(blocks: [0, 28])).split)
        XCTAssertNil(LTXGuidanceStep(perturbation: .isolatedModalities).split)
        XCTAssertEqual(LTXGuidanceStep(perturbation: .spatioTemporal(blocks: [28])).split, 28)
    }

    func testUniformTimestepRequiresEveryTokenToMatch() {
        let steps = MLX.full([1, 6144], values: MLXArray(Float(0.99)))
        XCTAssertTrue(LTXGuidanceStep.isUniform(steps))
        XCTAssertFalse(LTXGuidanceStep.isUniform(steps.reshaped(2, 3072)))
        XCTAssertFalse(LTXGuidanceStep.isUniform(steps[0..., 0..<32]))
        let last = MLX.full([1, 1], values: MLXArray(Float(0.99).nextDown))
        let masked = MLX.concatenated([steps[0..., 0..<6143], last], axis: 1)
        XCTAssertFalse(LTXGuidanceStep.isUniform(masked))
    }
}
