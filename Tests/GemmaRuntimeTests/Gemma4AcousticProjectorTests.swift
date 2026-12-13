import Foundation
import MereRunMLXTestSupport
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import MereRunGemmaModel

final class Gemma4AcousticProjectorTests: MLXTestCase {
    func testProjectorConfigsCodableRoundTripAndValidation() throws {
        let gatedConfig = Gemma4GatedAcousticSubPixelConfig()
        let gatedData = try JSONEncoder().encode(gatedConfig)
        let decodedGated = try JSONDecoder().decode(Gemma4GatedAcousticSubPixelConfig.self, from: gatedData)
        XCTAssertEqual(decodedGated, gatedConfig)
        try decodedGated.validate()

        let prefixConfig = Gemma4AcousticPrefixProjectorConfig()
        let prefixData = try JSONEncoder().encode(prefixConfig)
        let decodedPrefix = try JSONDecoder().decode(Gemma4AcousticPrefixProjectorConfig.self, from: prefixData)
        XCTAssertEqual(decodedPrefix, prefixConfig)
        try decodedPrefix.validate()

        let invalidHeads = Gemma4AcousticPrefixProjectorConfig(hiddenDim: 30, numHeads: 8)
        XCTAssertThrowsError(try invalidHeads.validate())

        let mismatchedGated = Gemma4GatedAcousticSubPixelConfig(
            base: Gemma4SubPixelProjectorConfig(outputDim: 64),
            residual: Gemma4AcousticCueResidualConfig(outputDim: 32)
        )
        XCTAssertThrowsError(try mismatchedGated.validate())
    }

    func testGatedSubPixelStepZeroMatchesBaseAndRoundTripsSafetensors() throws {
        MLXRandom.seed(71)
        let config = Gemma4GatedAcousticSubPixelConfig(
            base: Gemma4SubPixelProjectorConfig(
                encoderDim: 16,
                melStatsDim: 12,
                acousticDim: 8,
                subPixelDim: 16,
                hiddenDim: 24,
                outputDim: 32,
                numTaps: 4,
                useMultiLayer: true
            ),
            residual: Gemma4AcousticCueResidualConfig(
                melStatsDim: 12,
                encoderDim: 16,
                midDim: 8,
                outputDim: 32
            )
        )
        let projector = try Gemma4GatedAcousticSubPixelProjector(config: config)
        let melStats = MLXRandom.normal([1, 7, 12])
        let taps = MLXRandom.normal([4, 1, 7, 16])

        let baseOut = projector.base(melStats: melStats, layerTaps: taps)
        let gatedOut = projector(melStats: melStats, layerTaps: taps)
        let trimmedOut = projector(melStats: melStats, layerTaps: taps, targetLength: 11)
        let paddedOut = projector(melStats: melStats, layerTaps: taps, targetLength: 17)
        MLX.eval(baseOut, gatedOut, trimmedOut, paddedOut)

        XCTAssertEqual(gatedOut.shape, [1, 14, 32])
        XCTAssertEqual(trimmedOut.shape, [1, 11, 32])
        XCTAssertEqual(paddedOut.shape, [1, 17, 32])
        // Zero-initialized residual out_proj guarantees exact step-0 parity with Stage-2 base.
        XCTAssertEqual(MLX.max(MLX.abs(gatedOut - baseOut)).item(Float.self), 0, accuracy: 1e-6)

        // Verify exact 30-tensor safetensors round-trip with strict `.all` verification.
        let flat = Dictionary(uniqueKeysWithValues: projector.parameters().flattened())
        XCTAssertEqual(flat.count, 30)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("gated-subpixel-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try MLX.save(arrays: flat, url: url)

        let reloaded = try Gemma4AcousticProjectorLoader.loadGatedSubPixel(weightsURL: url, config: config)
        let reloadedOut = reloaded(melStats: melStats, layerTaps: taps)
        MLX.eval(reloadedOut)
        XCTAssertLessThan(MLX.max(MLX.abs(reloadedOut - gatedOut)).item(Float.self), 1e-6)
    }

    func testAcousticPrefixProjectorHandlesVariableLengthsAndStrictReload() throws {
        MLXRandom.seed(73)
        let multiConfig = Gemma4AcousticPrefixProjectorConfig(
            melStatsDim: 12,
            encoderDim: 16,
            hiddenDim: 24,
            outputDim: 32,
            numQueries: 8,
            numHeads: 4,
            useMultiLayer: true
        )
        let multiProjector = try Gemma4AcousticPrefixProjector(config: multiConfig)
        let shortOut = multiProjector(
            melStats: MLXRandom.normal([1, 5, 12]),
            layerTaps: MLXRandom.normal([4, 1, 5, 16])
        )
        let longMel = MLXRandom.normal([1, 23, 12])
        let longTaps = MLXRandom.normal([4, 1, 23, 16])
        let longOut = multiProjector(melStats: longMel, layerTaps: longTaps)
        MLX.eval(shortOut, longOut)

        XCTAssertEqual(shortOut.shape, [1, 8, 32])
        XCTAssertEqual(longOut.shape, [1, 8, 32])

        let flatMulti = Dictionary(uniqueKeysWithValues: multiProjector.parameters().flattened())
        XCTAssertEqual(flatMulti.count, 21)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("acoustic-prefix-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try MLX.save(arrays: flatMulti, url: url)

        let reloaded = try Gemma4AcousticProjectorLoader.loadAcousticPrefix(weightsURL: url, config: multiConfig)
        let reloadedOut = reloaded(melStats: longMel, layerTaps: longTaps)
        MLX.eval(reloadedOut)
        XCTAssertLessThan(MLX.max(MLX.abs(reloadedOut - longOut)).item(Float.self), 1e-6)

        // L24-only ablation uses 19 tensors and fails strict loading against multi-layer weights.
        let l24Config = Gemma4AcousticPrefixProjectorConfig(
            melStatsDim: 12,
            encoderDim: 16,
            hiddenDim: 24,
            outputDim: 32,
            numQueries: 8,
            numHeads: 4,
            useMultiLayer: false
        )
        let l24Projector = try Gemma4AcousticPrefixProjector(config: l24Config)
        XCTAssertEqual(l24Projector.parameters().flattened().count, 19)
        XCTAssertThrowsError(
            try Gemma4AcousticProjectorLoader.loadAcousticPrefix(weightsURL: url, config: l24Config)
        )
    }

    func testAudioEmbeddingMergerAndGemma4TextCausalLMForwardAudioSoftTokens() throws {
        MLXRandom.seed(79)
        let audioTokenId = 29
        let inputIds = MLXArray([Int32(2), 5, Int32(audioTokenId), Int32(audioTokenId), Int32(audioTokenId), 7], [1, 6])
        let textEmbeddings = MLXArray.zeros([1, 6, 32], dtype: .float32) + 1.0
        let audioSoftTokens = MLXArray.zeros([1, 3, 32], dtype: .float32) + 5.0

        let merged = try Gemma4AudioEmbeddingMerger.merge(
            textEmbeddings: textEmbeddings,
            audioSoftTokens: audioSoftTokens,
            inputIds: inputIds,
            audioTokenId: audioTokenId
        )
        let maskedPLE = Gemma4AudioEmbeddingMerger.maskPerLayerTokenIds(inputIds, audioTokenId: audioTokenId)
        MLX.eval(merged, maskedPLE)

        XCTAssertEqual(merged[0, 0, 0].item(Float.self), 1.0, accuracy: 1e-6)
        XCTAssertEqual(merged[0, 2, 0].item(Float.self), 5.0, accuracy: 1e-6)
        XCTAssertEqual(merged[0, 4, 0].item(Float.self), 5.0, accuracy: 1e-6)
        XCTAssertEqual(merged[0, 5, 0].item(Float.self), 1.0, accuracy: 1e-6)
        XCTAssertEqual(maskedPLE.asArray(Int32.self), [2, 5, 0, 0, 0, 7])

        // Mismatched audio soft-token count must throw loudly.
        XCTAssertThrowsError(try Gemma4AudioEmbeddingMerger.merge(
            textEmbeddings: textEmbeddings,
            audioSoftTokens: MLXArray.zeros([1, 2, 32], dtype: .float32),
            inputIds: inputIds,
            audioTokenId: audioTokenId
        ))

        // Verify end-to-end forwardAudioSoftTokens on both MoE-style (PLE=0) and E4B-style (PLE>0) Gemma 4 decoders.
        for pleDim in [0, 8] {
            let configJSON = """
                {
                  "model_type": "gemma4_text", "hidden_size": 32,
                  "num_hidden_layers": 1, "intermediate_size": 32,
                  "num_attention_heads": 2, "num_key_value_heads": 1,
                  "head_dim": 16, "max_position_embeddings": 64,
                  "rms_norm_eps": 0.000001, "vocab_size": 32,
                  "hidden_size_per_layer_input": \(pleDim)
                }
                """
            let textConfig = try JSONDecoder().decode(Gemma4TextConfig.self, from: Data(configJSON.utf8))
            let model = Gemma4TextCausalLM(config: textConfig)
            let cache = model.makeAttentionCache()
            let mmTypes = MLXArray([Int32(0), 0, 3, 3, 3, 0], [1, 6])
            let logits = try model.forwardAudioSoftTokens(
                inputIds: inputIds,
                audioSoftTokens: audioSoftTokens,
                audioTokenId: audioTokenId,
                mmTokenTypeIds: mmTypes,
                cache: cache,
                lastLogitsOnly: true
            )
            MLX.eval(logits)
            XCTAssertEqual(logits.shape, [1, 1, 32])
            XCTAssertEqual(cache[0].offset, 6)
        }
    }

    /// Optional real-checkpoint numerical parity test against Python MLX reference outputs
    /// when `MERERUN_PROJECTOR_PARITY_DIR` is provided in the environment.
    func testOptionalPythonMLXCheckpointNumericalParity() throws {
        guard let dirPath = ProcessInfo.processInfo.environment["MERERUN_PROJECTOR_PARITY_DIR"],
              !dirPath.isEmpty else {
            throw XCTSkip("Set MERERUN_PROJECTOR_PARITY_DIR to run cross-runtime Python/Swift parity check.")
        }
        let dir = URL(fileURLWithPath: dirPath)
        let ref = try MLX.loadArrays(url: dir.appendingPathComponent("parity_fixture.safetensors"))
        let mel = try XCTUnwrap(ref["mel"])
        let taps = try XCTUnwrap(ref["taps"])
        let expectedGated = try XCTUnwrap(ref["expected_gated"])
        let expectedPrefix = try XCTUnwrap(ref["expected_prefix"])

        let tolerance: Float = Device.defaultDevice().deviceType == .gpu ? 1e-4 : 1e-2

        let gated = try Gemma4AcousticProjectorLoader.loadGatedSubPixel(
            weightsURL: dir.appendingPathComponent("gated_subpixel-ep3.safetensors")
        )
        let actualGated = gated(melStats: mel, layerTaps: taps)
        MLX.eval(actualGated)
        XCTAssertEqual(actualGated.shape, expectedGated.shape)
        let gatedMaxDiff = MLX.max(MLX.abs(actualGated - expectedGated)).item(Float.self)
        XCTAssertLessThan(gatedMaxDiff, tolerance, "GatedSubPixel Swift vs Python max diff = \(gatedMaxDiff)")

        let prefix = try Gemma4AcousticProjectorLoader.loadAcousticPrefix(
            weightsURL: dir.appendingPathComponent("multilayer_prefix_26b-ep3.safetensors")
        )
        let actualPrefix = prefix(melStats: mel, layerTaps: taps)
        MLX.eval(actualPrefix)
        XCTAssertEqual(actualPrefix.shape, expectedPrefix.shape)
        let prefixMaxDiff = MLX.max(MLX.abs(actualPrefix - expectedPrefix)).item(Float.self)
        XCTAssertLessThan(prefixMaxDiff, tolerance, "AcousticPrefix Swift vs Python max diff = \(prefixMaxDiff)")
    }
}
