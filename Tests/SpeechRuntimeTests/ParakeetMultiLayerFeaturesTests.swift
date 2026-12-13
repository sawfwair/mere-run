import Foundation
import MereRunMLXTestSupport
import MLX
import MLXRandom
import XCTest
@testable import AudioParakeetModel

final class ParakeetMultiLayerFeaturesTests: MLXTestCase {
    func testMelFrameStatsPoolingMatchesWindowMeanMaxAndStd() {
        // Two 4-frame windows of 2 features: window 0 = [1, 2, 3, 4], window 1 = [10, 10] padded to [10, 10, 10, 10].
        let mel = MLXArray([
            Float(1), 2,
            2, 4,
            3, 6,
            4, 8,
            10, -2,
            10, -2
        ], [6, 2])

        let pooled = ParakeetMelFrameStats.pool(mel, frameCount: 2, subsamplingFactor: 4, eps: 1e-6)
        MLX.eval(pooled)
        XCTAssertEqual(pooled.shape, [1, 2, 6])

        let values = pooled.asArray(Float.self)
        // Window 0: col0 mean=2.5, max=4, var=1.25 -> std=sqrt(1.25); col1 mean=5, max=8, var=5 -> std=sqrt(5)
        XCTAssertEqual(values[0], 2.5, accuracy: 1e-5)
        XCTAssertEqual(values[1], 5.0, accuracy: 1e-5)
        XCTAssertEqual(values[2], 4.0, accuracy: 1e-5)
        XCTAssertEqual(values[3], 8.0, accuracy: 1e-5)
        XCTAssertEqual(values[4], sqrtf(1.25), accuracy: 1e-5)
        XCTAssertEqual(values[5], sqrtf(5.0), accuracy: 1e-5)

        // Window 1 (padded by repeating last frame): col0 constant 10, col1 constant -2 -> std = sqrt(eps) = 1e-3
        XCTAssertEqual(values[6], 10.0, accuracy: 1e-5)
        XCTAssertEqual(values[7], -2.0, accuracy: 1e-5)
        XCTAssertEqual(values[8], 10.0, accuracy: 1e-5)
        XCTAssertEqual(values[9], -2.0, accuracy: 1e-5)
        XCTAssertEqual(values[10], 1e-3, accuracy: 1e-5)
        XCTAssertEqual(values[11], 1e-3, accuracy: 1e-5)
    }

    func testEncodeMultiLayerMatchesStandardEncoderAndValidatesTapBounds() throws {
        MLXRandom.seed(41)
        let config = makeMiniParakeetConfig(layers: 4, featIn: 8, modelDim: 16, subsamplingFactor: 4)
        let model = ParakeetTDTModel(config: config, includeMLXEncoder: true)
        let mel = MLXRandom.normal([1, 20, 8])

        let standard = try model.encode(mel)
        let multi = try model.encodeMultiLayer(mel, tapLayers: [1, 3, 4])
        MLX.eval(standard.features, multi.finalFeatures, multi.stackedTaps, multi.melFrameStats)

        XCTAssertEqual(multi.lengths, standard.lengths)
        XCTAssertEqual(multi.tapLayers, [1, 3, 4])
        XCTAssertEqual(multi.stackedTaps.shape, [3, 1, standard.features.dim(1), 16])
        XCTAssertEqual(multi.melFrameStats.shape, [1, standard.features.dim(1), 24])

        let finalDiff = MLX.max(MLX.abs(multi.finalFeatures - standard.features)).item(Float.self)
        XCTAssertLessThan(finalDiff, 1e-5)
        let lastTapDiff = MLX.max(MLX.abs(multi.stackedTaps[2] - standard.features.asType(.float32))).item(Float.self)
        XCTAssertLessThan(lastTapDiff, 1e-5)

        let earlyStop = try model.encodeMultiLayer(mel, tapLayers: [1, 3], stopAtMaxTap: true)
        MLX.eval(earlyStop.stackedTaps, earlyStop.melFrameStats)
        XCTAssertEqual(earlyStop.stackedTaps.shape, [2, 1, standard.features.dim(1), 16])
        let earlyTapDiff = MLX.max(MLX.abs(earlyStop.stackedTaps - multi.stackedTaps[0..<2])).item(Float.self)
        XCTAssertLessThan(earlyTapDiff, 1e-5)

        XCTAssertThrowsError(try model.encodeMultiLayer(mel, tapLayers: [0, 4])) { error in
            guard case ParakeetError.invalidEncoderTapLayer(layer: 0, totalLayers: 4) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertThrowsError(try model.encodeMultiLayer(mel, tapLayers: [1, 5])) { error in
            guard case ParakeetError.invalidEncoderTapLayer(layer: 5, totalLayers: 4) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }

    private func makeMiniParakeetConfig(
        layers: Int,
        featIn: Int,
        modelDim: Int,
        subsamplingFactor: Int
    ) -> ParakeetModelConfig {
        let preprocessor = ParakeetPreprocessorConfig(
            sampleRate: 16_000,
            normalize: "per_feature",
            windowSize: 0.025,
            windowStride: 0.01,
            window: "hann",
            features: featIn,
            nFFT: 512,
            dither: 0,
            padTo: 0,
            padValue: 0,
            preemph: 0.97
        )
        let encoder = ParakeetEncoderConfig(
            featIn: featIn,
            layers: layers,
            modelDim: modelDim,
            heads: 2,
            ffExpansionFactor: 2,
            subsamplingFactor: subsamplingFactor,
            selfAttentionModel: "rel_pos",
            subsampling: "dw_striding",
            convKernelSize: 3,
            subsamplingConvChannels: 8,
            posEmbMaxLen: 64,
            causalDownsampling: false,
            useBias: true,
            xScaling: false,
            subsamplingConvChunkingFactor: 1
        )
        let decoder = ParakeetRNNTDecoderConfig(
            blankAsPad: true,
            vocabSize: 4,
            prednet: ParakeetPredictNetConfig(predHidden: 8, predRnnLayers: 1, rnnHiddenSize: nil)
        )
        let joint = ParakeetJointConfig(
            numClasses: 4,
            vocabulary: ["a", "b", "c", "d"],
            jointnet: ParakeetJointNetConfig(jointHidden: 8, activation: "relu", encoderHidden: modelDim, predHidden: 8),
            numExtraOutputs: 2
        )
        return ParakeetModelConfig(
            packaging: .completeMLX,
            variant: .tdt,
            target: "test",
            preprocessor: preprocessor,
            encoder: encoder,
            rnntDecoder: decoder,
            ctcDecoder: nil,
            joint: joint,
            tdtDurations: [0, 1],
            maxSymbols: 4,
            quantizationBits: nil,
            quantizationGroupSize: nil,
            supportedLanguageCodes: ["en"]
        )
    }
}
