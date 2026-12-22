import MLX
import XCTest
@testable import MereRunCore
@testable import MereRunVideo
@testable import MereRunLTXModel

final class LTXSamplerSupportTests: MereRunCoreTestCase {
    func testStandaloneLTX25HasIndependentAncestralStreamsForBothStages() throws {
        func streams(
            seed: Int = 10, ltx25: Bool = true, full: Bool = false, hdr: Bool = false,
            retake: Bool = false, dubIt: Bool = false, references: Bool = false
        ) -> LTX25AncestralSeeds? {
            LTX25AncestralSeeds(
                seed: seed, isLTX25: ltx25, isFullTwoStage: full, usesHDRICLoRA: hdr,
                usesRetake: retake, usesDubIt: dubIt, hasReferenceVideos: references
            )
        }

        let seeds = try XCTUnwrap(streams())
        XCTAssertEqual(seeds.coarse, 10_010)
        XCTAssertEqual(seeds.detail, 20_010)
        XCTAssertEqual(streams(seed: .max)?.detail, Int.max &+ 20_000)
        XCTAssertNil(streams(ltx25: false))
        XCTAssertNil(streams(full: true))
        XCTAssertNil(streams(hdr: true))
        XCTAssertNil(streams(retake: true))
        XCTAssertNil(streams(dubIt: true))
        XCTAssertNil(streams(references: true))
    }

    func testAncestralRefinementPreservesSignalAndReinjectsNoise() {
        let output = ltxAncestralEulerStep(
            sample: MLXArray([Float(1), 0, 0]), denoised: MLXArray([Float(0), 1, 0]),
            sigma: 0.909375, nextSigma: 0.725, noise: MLXArray([Float(0), 0, 1])
        ).asArray(Float.self)
        // Project the three independent basis vectors through the rectified-flow step.
        let sigma = 0.909375
        let next = 0.725
        let down = next * next / sigma
        let alpha = (1 - next) / (1 - down)
        XCTAssertEqual(output[0], Float(alpha * down / sigma), accuracy: 1e-6)
        XCTAssertEqual(output[1], Float(alpha * (1 - down / sigma)), accuracy: 1e-6)
        XCTAssertEqual(output[2], Float(sqrt(next * next - pow(alpha * down, 2))), accuracy: 1e-6)
    }

    func testMaskedTimestepsPreserveFractionalScheduleBeforeEmbedding() {
        let mask = MLXArray([Float(0), 0.5, 1]).reshaped(1, 3, 1).asType(.bfloat16)
        let times = ltx25Timesteps(mask: mask, sigma: 0.99375)
        XCTAssertEqual(times.dtype, .float32)
        XCTAssertEqual((times * 1000).asArray(Float.self), [0, 496.875, 993.75])
    }

    func testCompiledRunnerCannotBypassRuntimeLoRAContributions() {
        let plain = LTXUnifiedAVGenerationOptions(
            prompt: "harbor", width: 1536, height: 1024, numFrames: 25, seed: 10,
            transformerExecution: .compiled
        )
        XCTAssertEqual(plain.resolvedExecution(reusableFull: false), .compiled)
        XCTAssertEqual(plain.resolvedExecution(reusableFull: true), .eager)
        let dfr = LTXUnifiedAVGenerationOptions(
            prompt: "harbor", width: 1536, height: 1024, numFrames: 25, seed: 10,
            dfr: LTX25DFROptions(), transformerExecution: .compiled
        )
        XCTAssertEqual(dfr.resolvedExecution(reusableFull: false), .eager)
    }

    func testDFRConditioningRateSnapsWithoutChangingPlaybackRate() {
        XCTAssertEqual(LTX25DFRLayout.conditioningFPS(23.976), 23.976)
        XCTAssertEqual(LTX25DFRLayout.conditioningFPS(30), 30)
        XCTAssertEqual(LTX25DFRLayout.conditioningFPS(48), 60)
        XCTAssertEqual(LTX25DFRLayout.conditioningFPS(96), 60)
    }
}
