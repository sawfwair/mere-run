import Foundation
import MereRunGemmaModel
@testable import MereRunTensor
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import MereRunCore

final class MuseGlimmerPackedTests: MereRunCoreTestCase {
    private typealias Resources = MuseGlimmerResources
    private static let quantization = #"{"group_size":256,"bits":4,"quant_method":"fractional_q4","format":"packed"}"#
    private static var targetJSON: String {
        MuseGlimmerTests.configJSON.replacingOccurrences(
            of: #""quantization":{"group_size":64,"bits":4,"mode":"affine"}"#,
            with: "\"quantization_config\":\(quantization)"
        )
    }
    private static var assistantJSON: String {
        MuseGlimmerTests.dflash2ConfigJSON
            .replacingOccurrences(of: #""block_size":4"#, with: #""block_size":16"#)
            .replacingOccurrences(of: #""final_logit_softcapping":20,"#, with: "")
            .replacingOccurrences(of: #""output_multiplier":0.19611613513818404,"#, with: "")
            .replacingOccurrences(of: #""eos_token_id":2,"#, with: "\"eos_token_id\":[2,3],\"quantization_config\":\(quantization),")
    }

    func testManagedModelsPinBothOfficialSnapshotsAndLeaveLegacyPairIntact() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: Resources.glimmer15ModelId))
        let assistant = try XCTUnwrap(ManagedModelCatalog.spec(for: Resources.glimmer15AssistantId))
        XCTAssertEqual(spec.upstreamRepoId, "meta-models/Muse-Glimmer-1.5-30B-INT4")
        XCTAssertEqual(assistant.upstreamRepoId, spec.upstreamRepoId.map { $0 + "-assistant" })
        XCTAssertEqual(spec.companionModelIDs, [assistant.id])
        XCTAssertEqual(spec.defaultRuntimeServingEngine, .textChatMuseGlimmer)
        XCTAssertEqual(spec.apiProfile?.contextWindow, 1_048_576)
        XCTAssertEqual(spec.apiProfile?.maximumOutputTokens, 16_384)
        XCTAssertEqual(ManagedModelCatalog.spec(for: Resources.modelId)?.apiProfile?.contextWindow, 131_072)
        XCTAssertEqual(ManagedModelCatalog.spec(for: Resources.modelId)?.apiProfile?.maximumOutputTokens, 4_096)
        XCTAssertEqual(assistant.validationKind, .museGlimmerAssistant)
        for model in [spec, assistant] {
            XCTAssertFalse(model.runtimeAutoDownloadAllowed)
            XCTAssertEqual(model.upstreamRevision?.count, 40)
            XCTAssertEqual(model.usageRestriction?.terms.first?.sourceRevision, model.upstreamRevision)
        }
        XCTAssertEqual(ManagedModelCatalog.spec(for: Resources.modelId)?.companionModelIDs, [Resources.dflash2ModelId])
    }

    func testDFlashUsesRawHeadAndRejectsMixingVersions() async throws {
        let decoder = JSONDecoder()
        let target = try decoder.decode(MuseGlimmerConfig.self, from: Data(Self.targetJSON.utf8))
        let assistant = try decoder.decode(MuseGlimmerAssistantConfig.self, from: Data(Self.assistantJSON.utf8))
        XCTAssertTrue(assistant.isPackedDFlash2)
        XCTAssertEqual(assistant.blockSize, 16)
        XCTAssertEqual(MuseGlimmerDFlashPolicy.speculativeTokens(for: assistant, environment: [:]), 7)
        XCTAssertEqual(MuseGlimmerDFlashPolicy.minimumAcceptanceRate(packed: true, environment: [:]), 0)
        XCTAssertEqual(MuseGlimmerDFlashPolicy.speculativeTokens(
            for: assistant, environment: ["MERERUN_MUSE_GLIMMER_DFLASH_TOKENS": "5"]
        ), 5)
        XCTAssertEqual(MuseGlimmerDFlashPolicy.speculativeTokens(
            for: assistant, environment: ["MERERUN_MUSE_GLIMMER_DFLASH_TOKENS": "16"]
        ), 15)
        XCTAssertEqual(assistant.eosTokenId, 2)
        XCTAssertEqual(assistant.dflash2?.outputMultiplier, 1)
        XCTAssertEqual(assistant.dflash2?.finalLogitSoftcapping, 0)
        let generator = MuseGlimmerGenerator(modelID: Resources.glimmer15ModelId)
        try await generator.validateAssistantCompatibility(assistant, target: target)
        let old = try decoder.decode(MuseGlimmerAssistantConfig.self, from: Data(MuseGlimmerTests.dflash2ConfigJSON.utf8))
        XCTAssertEqual(MuseGlimmerDFlashPolicy.speculativeTokens(for: old, environment: [:]), 3)
        let legacy = try decoder.decode(MuseGlimmerConfig.self, from: Data(MuseGlimmerTests.configJSON.utf8))
        for (draft, base) in [(assistant, legacy), (old, target)] {
            do {
                try await generator.validateAssistantCompatibility(draft, target: base)
                XCTFail("Accepted an incompatible draft")
            } catch MuseGlimmerError.unsupportedConfiguration { }
        }
    }

    func testExplicitContextCanUseThePackedModelsPositionRange() throws {
        let decoder = JSONDecoder()
        func extended(_ json: String) throws -> MuseGlimmerConfig {
            let text = json.replacingOccurrences(of: #""max_position_embeddings":64"#, with: #""max_position_embeddings":1048576"#)
            return try decoder.decode(MuseGlimmerConfig.self, from: Data(text.utf8))
        }
        let packed = try extended(Self.targetJSON)
        let legacy = try extended(MuseGlimmerTests.configJSON)
        let standard = try decoder.decode(MuseGlimmerGenerationConfig.self, from: Data("{}".utf8))
        let limited = try decoder.decode(MuseGlimmerGenerationConfig.self, from: Data(#"{"max_length":65536}"#.utf8))
        XCTAssertEqual(standard.tokenizerLimit(for: packed), 1_048_576)
        XCTAssertEqual(standard.tokenizerLimit(for: legacy), 131_072)
        XCTAssertEqual(limited.tokenizerLimit(for: packed), 65_536)
        XCTAssertEqual(limited.tokenizerLimit(for: try decoder.decode(MuseGlimmerConfig.self, from: Data(Self.targetJSON.utf8))), 64)
    }

    func testPackedConfigRejectsDifferentGridOrFormat() throws {
        let decoder = JSONDecoder()
        for (from, to) in [("256", "64"), ("4,", "8,"), ("packed", "unpacked"), ("fractional_q4", "affine")] {
            let json = Self.quantization.replacingOccurrences(of: from, with: to)
            XCTAssertThrowsError(try decoder.decode(MuseGlimmerQuantizationConfig.self, from: Data(json.utf8)))
        }
    }

    func testPackedGainAndGateMatchExplicitArithmeticAcrossBlockSizes() throws {
        let eps: Float = 1e-5
        let norm = MuseGlimmerCenteredRMSNorm(dimensions: 256, eps: eps)
        let weight = MLXRandom.normal([256], key: MLXRandom.key(7)).asType(.bfloat16)
        try norm.update(parameters: ModuleParameters.unflattened([("weight", weight)]), verify: .noUnusedKeys)
        norm.configureFusedNormalization(false, roundGain: true)
        let gain = (1 + weight).asType(.float32)
        for rows in [1, 8, 15, 16, 63] {
            let x = MLXRandom.normal([1, rows, 256], key: MLXRandom.key(8)).asType(.bfloat16)
            let up = MLXRandom.normal(x.shape, key: MLXRandom.key(9)).asType(.bfloat16)
            let promoted = x.asType(.float32)
            let variance = (promoted * promoted).mean(axis: -1, keepDims: true)
            let normalized = (promoted * MLX.rsqrt(variance + MLXArray(eps)) * gain).asType(.bfloat16)
            let gated = (MLXNN.silu(promoted) * up.asType(.float32)).asType(.bfloat16)
            XCTAssertEqual((norm(x) .!= normalized).sum().item(Int.self), 0)
            XCTAssertEqual((MuseGlimmerPackedMath.swiGLU(x, up) .!= gated).sum().item(Int.self), 0)
        }
    }

    func testActivationRoundsTiesToEvenAndZeroRowsRemainFinite() {
        let values = MLXArray([Float(127), -2.5, 3.5, -127, 0, 0, 0, 0], [2, 4])
        let quantized = FractionalQ4.activation(values)
        XCTAssertEqual(quantized.codes.asArray(Float.self), [127, -2, 4, -127, 0, 0, 0, 0])
        XCTAssertEqual(quantized.step.asArray(Float.self), [1, 0x1p-24])
    }

    func testPackedProjectionQuantizesPerRowAndKeepsTheWeightOnlyPathDistinct() {
        // Three nonzero entries in group 0, all other codes at their zero point.
        let codes = [UInt8(0x98), 0x98, 0x89] + Array(repeating: UInt8(0x88), count: 125)
        let packed = MLXArray(Array(repeating: codes, count: 64).flatMap { $0 }, [64, 128])
        let scale = MLXArray.ones([64, 1], dtype: .float16)
        let offset = scale * -8
        let values = [Float(127), 2.5, -3, 3.5, -1.5] + Array(repeating: Float(0), count: 251)
        let input = MLXArray(values + values.map { $0 / 4 } + Array(repeating: Float(0), count: 256),
                             [3, 256]).asType(.bfloat16)
        for accelerate in [false, true] {
            let layer = FractionalQ4Linear(packed: packed, scale: scale, offset: offset, accelerate: accelerate)
            let quantized = FractionalQ4Input(input, for: layer)(layer)
            XCTAssertEqual(quantized[0..., 63].asType(.float32).asArray(Float.self), [4, 1, 0])
            XCTAssertEqual(layer(input)[0..., 63].asType(.float32).asArray(Float.self), [4.5, 1.125, 0])
        }
    }

    func testGlobalCacheEncodesZeroConstantAndSignedGroups() {
        let values = Array(repeating: Float(0), count: 32) + (0..<32).map { Float($0 % 16) - 7.5 }
            + Array(repeating: Float(-2), count: 32)
        let packed = FractionalQ4Cache.pack(MLXArray(values, [1, 1, 3, 32]).asType(.bfloat16))
        XCTAssertEqual(packed.shape, [1, 1, 3, 5])
        XCTAssertEqual(packed.dtype, .uint32)
        let words = packed.asArray(UInt32.self)
        XCTAssertEqual(words[4] & 0xFFFF, 1)
        XCTAssertEqual(words[5], 0x7654_3210)
        XCTAssertEqual(words[6], 0xFEDC_BA98)
        XCTAssertEqual(FractionalQ4Cache.unpack(packed).asType(.float32).asArray(Float.self), values)
    }

    func testPackedGlobalCacheForkCommitsOnlyAcceptedRowsAcrossHeadStrides() throws {
        let values = (0..<5632).map { (index: Int) -> Float in
            let value = (index * 13 + index / 97) % 127
            return Float(value - 54) / 16
        }
        let source = MLXArray(values, [2, 2, 11, 128]).asType(.bfloat16)
        let packed = FractionalQ4Cache.pack(source)
        XCTAssertEqual(packed.shape, [2, 2, 11, 20])
        let base = Gemma4FullKVCache()
        let first = packed[0..., 0..., 0..<3, 0...]
        base.append(keys: first, values: first)
        let fork = base.fork()
        let rest = packed[0..., 0..., 3..., 0...]
        fork.append(keys: rest, values: rest)
        let partial = MuseGlimmerDFlashDecoder.commitCandidatePrefix(base: [base], candidate: [fork], tokenCount: 5)[0]
        XCTAssertEqual(base.offset, 3)
        XCTAssertEqual(fork.offset, 11)
        XCTAssertEqual(partial.offset, 8)
        let state = try XCTUnwrap(partial.currentState())
        XCTAssertEqual(state.0.asArray(UInt32.self), packed[0..., 0..., 0..<8, 0...].asArray(UInt32.self))
        let x = source[0..., 0..., 0..<8, 0...].asType(.float32).reshaped(-1, 32)
        let lo = x.min(axis: -1, keepDims: true)
        let delta = x.max(axis: -1, keepDims: true) - lo
        let scale = (delta / 15).asType(.float16).asType(.float32)
        let offset = (lo / scale).asType(.float16).asType(.float32)
        let codes = clip((x / scale - offset).round(), min: 0, max: 15)
        let reference = ((codes + offset) * scale).asType(.bfloat16).asType(.float32)
        let result = FractionalQ4Cache.unpack(state.1)
        XCTAssertEqual(result.shape, [2, 2, 8, 128])
        XCTAssertEqual(abs(result.asType(.float32).reshaped(-1, 32) - reference).max().item(Float.self), 0)
    }

    #if os(macOS)
    func testPackedAttentionMatchesSerialAtTileAndWindowBoundaries() throws {
        guard M5GlimmerAttention.isSupported else {
            throw XCTSkip("Requires the M5 matrix path on the GPU")
        }
        for (count, length, window) in [(37, 15, nil), (643, 8, nil), (2051, 8, 2048), (2064, 16, 2048)] {
            let queries = (MLXRandom.normal([1, 32, length, 128], key: MLXRandom.key(7)) * 3).asType(.bfloat16)
            let keys = MLXRandom.normal([1, 2, count, 128], key: MLXRandom.key(8)).asType(.bfloat16)
            let values = MLXRandom.normal([1, 2, count, 128], key: MLXRandom.key(9)).asType(.bfloat16)
            let block = try XCTUnwrap(M5GlimmerAttention.verify(queries: queries, keys: keys, values: values, window: window))
            let rows = try (0..<length).map { index in
                let end = count - length + index + 1
                let start = max(0, end - (window ?? count))
                return try XCTUnwrap(M5GlimmerAttention.verify(
                    queries: queries[0..., 0..., index..<(index + 1), 0...],
                    keys: keys[0..., 0..., start..<end, 0...],
                    values: values[0..., 0..., start..<end, 0...], window: window
                ))
            }
            XCTAssertTrue((block .== concatenated(rows, axis: 2)).all().item(Bool.self), "keys=\(count)")
            // Independent FP32 GQA oracle with an explicit causal mask.
            let query = MLXArray(Int32(count - length)..<Int32(count)).reshaped(length, 1)
            let key = MLXArray(Int32(0)..<Int32(count)).reshaped(1, count)
            let mask = (key .<= query) .&& (key .> query - Int32(window ?? count))
            let grouped = queries.asType(.float32).reshaped(1, 2, -1, 128)
            let weights = matmul(grouped, keys.asType(.float32).transposed(0, 1, 3, 2)) / sqrt(Float(128))
            let included = tiled(mask.reshaped(1, 1, length, count), repetitions: [1, 1, 16, 1])
            let probabilities = softmax(MLX.where(included, weights, MLXArray(-Float.infinity)), axis: -1, precise: true)
            let reference = matmul(probabilities, values.asType(.float32)).reshaped(queries.shape)
            let error = square(reference - block.asType(.float32)).sum() / square(reference).sum()
            XCTAssertLessThan(sqrt(error.item(Float.self)), 0.005, "keys=\(count)")
        }
    }
    #endif

    func testSharedWindowMaskRetainsExactlyOneWindowAndDraftBlock() throws {
        let target = MuseGlimmerWindowMask(queries: 3, window: 4, causal: true)
        let draft = MuseGlimmerWindowMask(queries: 3, window: 4, causal: false)
        let sliding = try XCTUnwrap(target.mode(keys: 7, sliding: true).mask)
        XCTAssertTrue(sliding === target.mode(keys: 7, sliding: true).mask)
        XCTAssertEqual(sliding.asType(.int32).asArray(Int32.self), [
            0, 1, 1, 1, 1, 0, 0,
            0, 0, 1, 1, 1, 1, 0,
            0, 0, 0, 1, 1, 1, 1,
        ])
        let block = try XCTUnwrap(draft.mode(keys: 7, sliding: true).mask)
        XCTAssertEqual(block.asType(.int32).asArray(Int32.self), [
            0, 1, 1, 1, 1, 1, 1,
            0, 0, 1, 1, 1, 1, 1,
            0, 0, 0, 1, 1, 1, 1,
        ])
        XCTAssertEqual(target.mode(keys: 7, sliding: false).mode, "causal")
        XCTAssertEqual(target.mode(keys: 4, sliding: true).mode, "causal")
        XCTAssertNil(draft.mode(keys: 4, sliding: true).mask)
    }

    func testByteStreamPreservesCodeAndSplitUnicodeScalars() {
        let text = " to=user<|message|>京都 🌸\n    let p = .init()  !  ..."
        let bytes = Array(text.utf8)
        for width in 1...8 {
            var stream = MuseGlimmerByteStream()
            var output = ""
            for start in stride(from: 0, to: bytes.count, by: width) {
                output += stream.append(Array(bytes[start..<min(start + width, bytes.count)]))
                XCTAssertFalse(output.contains("\u{FFFD}"))
            }
            XCTAssertEqual(output, text)
            XCTAssertEqual(stream.text, text)
            XCTAssertEqual(stream.append([], final: true), "")
        }
        var partial = MuseGlimmerByteStream()
        XCTAssertEqual(partial.append([0x61, 0xF0, 0x9F]), "a")
        XCTAssertEqual(partial.append([], final: true), "\u{FFFD}")
    }

    func testWeightGridAndNibbleOrderArePreserved() {
        let packed = MLXArray(Array(repeating: UInt8(0xE1), count: 256), [2, 128])
        let scales = MLXArray([Float(0.5), 0.25], [2, 1]).asType(.float16)
        let offsets = MLXArray([Float(-2.25), -7.5], [2, 1]).asType(.float16)
        let embedding = FractionalQ4Embedding(packed: packed, scale: scales, offset: offsets)
        let words = embedding(MLXArray([Int32(1), 0])).asType(.float32).asArray(Float.self)
        XCTAssertEqual(Array(words.prefix(2)), [-1.625, 1.625])
        XCTAssertEqual(Array(words.suffix(2)), [-0.625, 5.875])
    }

    func testVisionRestoresAffineInt4AndSignedInt8UsingSeparateGroupGrids() throws {
        let affine = "model.vision_tower.layers.0.attn.q_proj"
        let signed = "model.vision_tower.layers.0.attn.v_proj"
        let scales = MLXArray([Float(0.5), 0.125], [1, 2]).asType(.float16)
        var tensors = [
            affine + ".weight_packed": MLXArray(Array(repeating: UInt8(0xE1), count: 32), [1, 32]),
            affine + ".weight_min": MLXArray([Float(-4), -2], [1, 2]).asType(.float16),
            signed + ".weight": MLXArray(Array(Int8(-32)..<32), [1, 64]),
        ]
        let q = try MuseGlimmerPackedWeights.vision(path: affine, shape: [1, 64], scale: scales, pending: &tensors)
        let v = try MuseGlimmerPackedWeights.vision(path: signed, shape: [1, 64], scale: scales, pending: &tensors)
        XCTAssertTrue(tensors.isEmpty)
        XCTAssertEqual(q.dtype, .bfloat16)
        XCTAssertEqual(v.dtype, .bfloat16)
        let query = q.asType(.float32).asArray(Float.self)
        let value = v.asType(.float32).asArray(Float.self)
        XCTAssertEqual(Array(query[30...33]), [-3.5, 3, -1.875, -0.25])
        XCTAssertEqual(Array(value[30...33]), [-1, -0.5, 0, 0.125])
        tensors[signed + ".weight"] = MLXArray.ones([1, 64], dtype: .uint8)
        XCTAssertThrowsError(try MuseGlimmerPackedWeights.vision(
            path: signed, shape: [1, 64], scale: scales, pending: &tensors
        ))
    }

    func testPackedProjectionsMatchIndependentReferenceOnPartialAndFullTiles() {
        checkProjections(n: 96, sizes: [1, 8, 16, 19])
        checkProjections(n: 1_088, sizes: [8, 31, 32, 33])
    }

    private func checkProjections(n: Int, sizes: [Int]) {
        let k = 512
        let codes = (0..<(k * n / 2)).map { UInt8(truncatingIfNeeded: $0 * 37 + $0 / 13) }
        let packed = MLXArray(codes, [n, k / 2])
        let scales = (0..<(n * 2)).map { Float($0 % 3 + 1) / 128 }
        let offsets = (0..<(n * 2)).map { Float($0 % 5) - 9.25 }
        let projection = FractionalQ4Linear(packed: packed, scale: MLXArray(scales, [n, 2]).asType(.float16),
                                           offset: MLXArray(offsets, [n, 2]).asType(.float16))
        for rows in sizes {
            let values = (0..<(rows * k)).map { Float(($0 * 47) % 255 - 127) / 16 }
            let input = MLXArray(values, [1, rows, k]).asType(.bfloat16)
            for quantize in [false, true] {
                let output = FractionalQ4Input(input, for: projection, quantize: quantize)(projection)
                XCTAssertEqual(output.shape, [1, rows, n])
                let result = output.asType(.float32).asArray(Float.self)
                for row in 0..<rows {
                    for column in [0, 1, 31, 32, 63, n - 1] {
                        var expected: Float = 0
                        for i in 0..<k {
                            let byte = codes[(column * k + i) / 2]
                            let code = i.isMultiple(of: 2) ? byte & 15 : byte >> 4
                            let g = column * 2 + i / 256
                            expected += values[row * k + i] * (Float(code) + offsets[g]) * scales[g]
                        }
                        XCTAssertEqual(result[row * n + column], expected, accuracy: max(0.001, abs(expected) / 250))
                    }
                }
            }
        }
    }

    func testCompactSamplingMatchesReferenceWithTiesAndNucleusFiltering() throws {
        let values = (0..<256).map { Float(($0 * 89) % 47) / 5 }
        let logits = MLXArray(values, [1, 2, 128]).asType(.bfloat16)
        for topP: Float in [0.95, 1] {
            let config = GenerationConfig(temperature: 0.8, topK: 12, topP: topP, minP: 0.15, repetitionPenalty: 1)
            let distribution = try XCTUnwrap(SpeculativeTopK(logits: logits, config: config))
            XCTAssertFalse(distribution.overflow.item(Bool.self))
            for i in 0..<2 {
                let expected = samplingProbabilities(logits: logits[0, i, 0...], config: config, previousTokens: [])
                let full = MLXArray.zeros([128])
                full[distribution.ids[i]] = distribution.probabilities[i]
                XCTAssertLessThan(abs(expected - full).max().item(Float.self), 1e-6)
            }
        }
    }

    func testCompactSamplingFallsBackForWideTiesOrHistoryDependentScores() throws {
        let logits = MLXArray.zeros([1, 2, 128], dtype: .bfloat16)
        var config = GenerationConfig(temperature: 1, topK: 4, topP: 1, repetitionPenalty: 1)
        let block = try XCTUnwrap(SpeculativeTopK(logits: logits, config: config))
        XCTAssertTrue(block.overflow.item(Bool.self))
        config.frequencyPenalty = 0.5
        XCTAssertNil(SpeculativeTopK(logits: logits, config: config))
    }

    func testSparseVerificationReturnsCorrectResidualAndBonusToken() throws {
        let logits = MLXArray([Float(2), 3, 1, 0,  4, 1, 2, 3,  1, 0, 2, 4], [1, 3, 4])
        let config = GenerationConfig(temperature: 1, topK: 1, topP: 1, repetitionPenalty: 1)
        let block = try XCTUnwrap(SpeculativeTopK(logits: logits, config: config))
        let result = try XCTUnwrap(block.verify(
            tokens: MLXArray([Int32(1), 2]),
            candidates: MLXArray([Int32(1), 2, 2, 1], [1, 2, 2]),
            draft: MLXArray([Float(1), 0, 0.5, 0.5], [1, 2, 2])
        ))
        XCTAssertEqual(result.acceptance, [1, 0])
        XCTAssertEqual(result.replacements, [1, 0, 3])
    }

    private final class Head: Module {
        @ModuleInfo(key: "lm_head") var head: Linear
        override init() {
            _head.wrappedValue = Linear(256, 2, bias: false)
            super.init()
        }
    }

    func testPackedLoaderJoinsShardsAndChecksInstallation() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let resources = Resources(rootURL: root)
        try Data(Self.targetJSON.utf8).write(to: resources.configURL)
        for file in [resources.generationConfigURL, resources.processorConfigURL, resources.chatTemplateURL,
                     resources.tokenizerURL, resources.tokenizerConfigURL] { try Data().write(to: file) }
        let first = root.appending(path: "a.safetensors"), last = root.appending(path: "b.safetensors")
        let index = HFSafetensorsIndex(metadata: nil, weightMap: [
            "lm_head.weight_offset": first.lastPathComponent,
            "lm_head.weight_packed": last.lastPathComponent,
            "lm_head.weight_scale": last.lastPathComponent,
        ])
        try JSONEncoder().encode(index).write(to: resources.modelIndexURL)
        try MLX.save(arrays: ["lm_head.weight_offset": MLXArray.zeros([2, 1], dtype: .float16)], url: first)
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: Resources.glimmer15ModelId))
        XCTAssertEqual(spec.missingPaths(in: root), [last])
        try MLX.save(arrays: ["lm_head.weight_packed": MLXArray.ones([2, 128], dtype: .uint8),
                              "lm_head.weight_scale": MLXArray.ones([2, 1], dtype: .float16)], url: last)
        XCTAssertEqual(spec.missingPaths(in: root), [])
        let model = Head()
        try MuseGlimmerPackedWeights.load(indexURL: resources.modelIndexURL, into: model)
        XCTAssertTrue(model.head is FractionalQ4Linear)
        XCTAssertEqual(model.head(MLXArray.ones([1, 256])).asArray(Float.self), [128, 128])
        for invalid in [MLXArray.zeros([2, 2], dtype: .float16), MLXArray.zeros([2, 1], dtype: .float32)] {
            try MLX.save(arrays: ["lm_head.weight_offset": invalid], url: first)
            XCTAssertThrowsError(try MuseGlimmerPackedWeights.load(indexURL: resources.modelIndexURL, into: Head()))
        }
        let escaped = HFSafetensorsIndex(metadata: nil, weightMap: ["lm_head.weight_scale": "../b.safetensors"])
        try JSONEncoder().encode(escaped).write(to: resources.modelIndexURL)
        XCTAssertThrowsError(try MuseGlimmerPackedWeights.load(indexURL: resources.modelIndexURL, into: Head()))
        XCTAssertEqual(spec.missingPaths(in: root), [resources.modelIndexURL])
    }
}
