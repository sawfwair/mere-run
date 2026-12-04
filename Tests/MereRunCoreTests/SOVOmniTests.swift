import AudioCodecs
import Foundation
import MediaIO
import MLX
import XCTest
@testable import MereRunCore

final class SOVOmniTests: MereRunCoreTestCase {
    func testMixedCatalogPinsSawfwairArtifactAndValidatesItsFormat() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: SOVOmniResources.mixedRepository))
        XCTAssertEqual(spec.id, SOVOmniResources.mixedModelID)
        XCTAssertEqual(spec.hubFallback?.repoId, SOVOmniResources.mixedRepository)
        XCTAssertEqual(spec.hubFallback?.revision, SOVOmniResources.mixedRevision)
        XCTAssertEqual(spec.estimatedDownloadBytes, 21_852_638_069)

        let root = FileManager.default.temporaryDirectory.resolvingSymlinksInPath().appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let shard = "model-00001-of-00001.safetensors"
        let index = root.appending(path: "model.safetensors.index.json")
        let conversion = root.appending(path: "MERERUN_CONVERSION.json")
        for file in SOVOmniResources.metadataFiles + [shard] {
            try Data().write(to: root.appending(path: file))
        }
        let dense = HFSafetensorsIndex(metadata: nil, weightMap: ["language_model.model.embed_tokens.weight": shard])
        try JSONEncoder().encode(dense).write(to: index)
        XCTAssertEqual(spec.missingPaths(in: root), [conversion])
        try Data(#"{"recipe":"mixed"}"#.utf8).write(to: conversion)
        XCTAssertEqual(spec.missingPaths(in: root), [index])

        let packed = HFSafetensorsIndex(metadata: nil, weightMap: [
            "language_model.model.embed_tokens.weight": shard,
            "language_model.model.embed_tokens.scales": shard,
        ])
        try JSONEncoder().encode(packed).write(to: index)
        XCTAssertEqual(spec.missingPaths(in: root), [])
        XCTAssertEqual(SOVOmniResources.modelID(at: root), SOVOmniResources.mixedModelID)
    }

    func testLoadsPackedDecoderLayersAcrossShards() throws {
        let configData = Data("""
        {
          "model_type":"ultravox","audio_token_index":17,"hidden_size":8,"stack_factor":2,
          "projector_act":"swiglu","projector_ln_mid":true,"num_projector_layers":0,
          "audio_config":{"d_model":8,"encoder_layers":1,"encoder_attention_heads":2,
                          "encoder_ffn_dim":16,"num_mel_bins":4,"max_source_positions":4},
          "text_config":{"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,
                         "intermediate_size":64,"num_attention_heads":1,"num_key_value_heads":1,
                         "head_dim":64,"max_position_embeddings":128,"rms_norm_eps":0.000001,"vocab_size":64}
        }
        """.utf8)
        let config = try JSONDecoder().decode(SOVOmniConfig.self, from: configData)
        let text = try JSONDecoder().decode(Gemma4Config.self, from: configData).textConfig
        let checkpoint = SOVOmniCheckpoint(config: config, text: text)
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        try writePackedFixture(checkpoint, root: root)
        try checkpoint.load(root: root, progress: nil)

        let params = Dictionary(uniqueKeysWithValues: checkpoint.parameters().flattened())
        XCTAssertEqual(params["language_model.language_model.layers.0.mlp.up_proj.weight"]?.shape, [64, 8])
        XCTAssertEqual(params["language_model.language_model.layers.1.mlp.up_proj.weight"]?.shape, [64, 12])
        XCTAssertEqual(params["language_model.language_model.embed_tokens.weight"]?.shape, [64, 16])
        let tokens = MLXArray([1, 2] as [Int32], [1, 2])
        let logits = checkpoint.decoder.prefillStep(inputIds: tokens, cache: nil)
        XCTAssertEqual(logits.shape, [1, 1, 64])
        XCTAssertTrue(logits.asArray(Float.self).allSatisfy(\.isFinite))
    }

    private func writePackedFixture(_ checkpoint: SOVOmniCheckpoint, root: URL) throws {
        var shards = [[String: MLXArray](), [String: MLXArray]()]
        for (runtimeKey, shape) in checkpoint.checkpointParameterShapes {
            let key = runtimeKey.replacingOccurrences(of: "language_model.language_model.", with: "language_model.model.")
            let shard = key.contains(".layers.1.") ? 1 : 0
            let weight = MLXArray.ones(shape, dtype: .bfloat16)
            if key.hasPrefix("language_model."), key.hasSuffix("_proj.weight") || key.hasSuffix(".embed_tokens.weight") {
                let width = key.hasSuffix(".embed_tokens.weight") ? 8 : [4, 6][shard]
                let packed = quantized(weight, groupSize: 64, bits: width)
                let module = String(key.dropLast(".weight".count))
                shards[shard][key] = packed.wq
                shards[shard][module + ".scales"] = packed.scales
                shards[shard][module + ".biases"] = try XCTUnwrap(packed.biases)
            } else {
                let convolution = key.hasPrefix("audio_tower.conv") && key.hasSuffix(".weight")
                shards[shard][key] = convolution ? weight.transposed(0, 2, 1) : weight
            }
        }
        var index: [String: String] = [:]
        for (number, arrays) in shards.enumerated() {
            let name = "model-\(number).safetensors"
            try MLX.save(arrays: arrays, url: root.appending(path: name))
            for key in arrays.keys { index[key] = name }
        }
        let data = try JSONEncoder().encode(HFSafetensorsIndex(metadata: nil, weightMap: index))
        try data.write(to: root.appending(path: "model.safetensors.index.json"))
    }

    func testReleasedIndexAndChatTemplate() async throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_SOV_OMNI_METADATA_ROOT"] else {
            throw XCTSkip("Set MERERUN_SOV_OMNI_METADATA_ROOT to a pinned SOV-Omni snapshot or metadata-only directory.")
        }
        let root = URL(fileURLWithPath: path)
        let decoder = JSONDecoder()
        let raw = try Data(contentsOf: root.appending(path: "config.json"))
        let config = try decoder.decode(SOVOmniConfig.self, from: raw)
        let text = try decoder.decode(Gemma4Config.self, from: raw).textConfig
        try config.validate(text: text, root: root)
        let index = try decoder.decode(HFSafetensorsIndex.self, from: Data(
            contentsOf: root.appending(path: "model.safetensors.index.json")
        ))
        let runtime = SOVOmniCheckpoint(config: config, text: text)
        try SOVOmniCheckpoint.validateIndex(index, expected: runtime.checkpointParameterShapes)
        let template = try await Gemma4TokenizerAndTemplate.load(from: root, useCheckpointTemplate: true)
        let tokens = try template.encodeForGeneration(
            messages: [.init(role: .user, content: "Answer the question.", audioUrl: "clip.wav")],
            includeThinking: false, maxLength: 32_768, renderAudio: true
        )
        XCTAssertEqual(tokens.count(where: { $0 == config.audioTokenIndex }), 1)
    }

    func testAudioSlotsRoundPerWhisperWindowAndPreserveClipOrder() throws {
        XCTAssertEqual(SOVOmniAudio.tokenCount(samples: 1, stackFactor: 8), 1)
        XCTAssertEqual(SOVOmniAudio.tokenCount(samples: 2560, stackFactor: 8), 1)
        XCTAssertEqual(SOVOmniAudio.tokenCount(samples: 2561, stackFactor: 8), 2)
        XCTAssertEqual(SOVOmniAudio.tokenCount(samples: 480_001, stackFactor: 8), 189)

        let tokens = [2, 8, 4, 8, 5]
        XCTAssertEqual(try SOVOmniPrompt.expand(tokens, marker: 8, counts: [2, 3], context: 9),
                       [2, 8, 8, 4, 8, 8, 8, 5])
        XCTAssertThrowsError(try SOVOmniPrompt.expand(tokens, marker: 8, counts: [2, 3], context: 8))
        XCTAssertThrowsError(try SOVOmniPrompt.expand(tokens, marker: 8, counts: [2], context: 9))
    }

    func testAudioMergeReplacesOnlyMarkerRowsWithoutRescaling() {
        let text = MLXArray([1, 2, 3, 4, 5, 6, 7, 8] as [Float], [1, 4, 2])
        let audio = MLXArray([20, 30, 40, 50, 60, 70] as [Float], [1, 3, 2])
        let input = MLXArray([1, 8, 5, 8] as [Int32], [1, 4])
        let result = Gemma4Generator.mergeSOVOmniEmbeddings(text: text, audio: audio, input: input,
                                                           rows: [0, 1, 0, 2], marker: 8)
        XCTAssertEqual(result.asArray(Float.self), [1, 2, 40, 50, 5, 6, 60, 70])
    }

    func testShortMelFastPathMatchesPaddingTheWholeWhisperWindow() {
        let samples = (0..<1817).map { sin(Float($0) * 0.08) }
        let frontend = MelSpectrogram()
        let prepared = SOVOmniAudio.melFeatures(samples[...], frontend: frontend)
        let padded = samples + Array(repeating: 0, count: SOVOmniAudio.windowSamples - samples.count)
        let reference = frontend.extract(from: padded)
        XCTAssertEqual(prepared.shape, reference.shape)
        XCTAssertEqual(abs(prepared - reference).max().item(Float.self), 0, accuracy: 0.000001)
    }

    func testInlineAudioUsesTheSharedLocalDecoder() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try MediaAudioIO.writeFloatWAV(samples: Array(repeating: 0.5, count: 320), sampleRate: 16_000, channels: 1, to: url)
        let audio = try SOVOmniAudio(reference: "data:audio/wav;base64," + Data(contentsOf: url).base64EncodedString(),
                                    context: 4, stackFactor: 8)
        XCTAssertEqual(audio.samples, Array(repeating: 0.5, count: 320))
        XCTAssertThrowsError(try SOVOmniAudio(reference: "data:audio/wav;base64,*", context: 4, stackFactor: 8))
    }
}
