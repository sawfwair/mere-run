import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import MereRunCore
@testable import MereRunQwenModel
@testable import MereRunTextUtilities

final class Clef2Tests: MereRunCoreTestCase {
    private var fixture: URL { Bundle.module.resourceURL!.appending(path: "Fixtures/Clef2") }

    func testPinnedCheckpointAndCatalog() throws {
        let config = try ClefResources(root: fixture).configuration()
        XCTAssertEqual(config.backbone.textConfig.modelType, "qwen4_moe_text")
        XCTAssertEqual(config.head.hiddenSize, 2048)
        XCTAssertEqual(config.head.width, 1024)
        XCTAssertEqual(config.processor.image_processor.size.shortest_edge, 65_536)
        XCTAssertEqual(config.processor.video_processor.size.longest_edge, 25_165_824)
        let missing = Set(ClefCatalog.validate(root: fixture).map(\.lastPathComponent))
        XCTAssertEqual(missing, ["tiktoken.model", "tokenizer_config.json", "joint_head.safetensors", "model.safetensors.index.json"])
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: "Cloudflare/clef-2"))
        XCTAssertEqual(spec, ManagedModelCatalog.spec(for: "text-decide-clef-2"))
        XCTAssertEqual(spec.validationKind, .clef)
        XCTAssertEqual(spec.upstreamRevision, "0fe0dd34811ce7402715d7f37ea48ae3147394df")
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        XCTAssertEqual(spec.apiAvailability, .cliOnly)
        let patterns = try XCTUnwrap(spec.hubFallback?.patterns)
        XCTAssertTrue(patterns.contains("tiktoken.model"))
        XCTAssertFalse(patterns.contains("tokenizer.json"))
        XCTAssertFalse(patterns.contains { $0.hasSuffix(".py") })
        let manifest = MereRunModelManifest.template(for: .clef2)
        XCTAssertEqual(manifest.engine, .clef)
        XCTAssertEqual(manifest.precision, .bf16)
        XCTAssertEqual(manifest.supports, [.textDecision])
    }

    func testManagedQ4Release() throws {
        let spec = try XCTUnwrap(ManagedModelCatalog.spec(for: "Sawfwair/Clef-2-MLX-4bit"))
        XCTAssertEqual(spec, ManagedModelCatalog.spec(for: "text-decide-clef-2-4bit"))
        XCTAssertEqual(spec.id, Clef2Catalog.q4ModelID)
        XCTAssertEqual(spec.validationKind, .clef)
        XCTAssertEqual(spec.upstreamRevision, "312bb8182df9efa7ced73aee5f56ac8881a34ef6")
        XCTAssertEqual(spec.estimatedDownloadBytes, 39_700_565_750)
        XCTAssertEqual(spec.apiAvailability, .cliOnly)
        XCTAssertFalse(spec.runtimeAutoDownloadAllowed)
        let hub = try XCTUnwrap(spec.hubFallback)
        XCTAssertEqual(hub.repoId, Clef2Catalog.q4Repository)
        XCTAssertEqual(hub.revision, spec.upstreamRevision)
        XCTAssertTrue(Set(Clef2Catalog.required + ["model-*.safetensors", "LICENSE", "conversion-manifest.json",
                                                   "qualification.json"]).isSubset(of: hub.patterns))
        XCTAssertFalse(hub.patterns.contains { $0.hasSuffix(".py") })
        let manifest = MereRunModelManifest.template(for: .clef2Q4)
        XCTAssertEqual(manifest.id, spec.id)
        XCTAssertEqual(manifest.engine, .clef)
        XCTAssertEqual(manifest.precision, .int4)
        XCTAssertEqual(manifest.supports, [.textDecision])
        XCTAssertEqual(manifest.upstreamRepoId, hub.repoId)
    }

    func testManagedPrecisionWhenCheckpointsProvided() throws {
        let env = ProcessInfo.processInfo.environment
        guard let original = env["MERERUN_CLEF2_BF16_ROOT"], let packed = env["MERERUN_CLEF2_Q4_ROOT"] else {
            throw XCTSkip("Set MERERUN_CLEF2_BF16_ROOT and MERERUN_CLEF2_Q4_ROOT for managed checkpoint validation.")
        }
        let bf16 = try XCTUnwrap(ManagedModelCatalog.spec(for: Clef2Catalog.modelID))
        let q4 = try XCTUnwrap(ManagedModelCatalog.spec(for: Clef2Catalog.q4ModelID))
        let store = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: store) }
        let resolver = ModelResolver(locations: ModelLocationSnapshot(primaryRoot: store))
        for (path, correct, other) in [(original, bf16, q4), (packed, q4, bf16)] {
            let root = URL(fileURLWithPath: path)
            XCTAssertTrue(correct.missingPaths(in: root).isEmpty)
            XCTAssertEqual(other.missingPaths(in: root).map(\.lastPathComponent), ["config.json"])
            let install = store.appending(path: correct.id, directoryHint: .isDirectory)
            let manifest = try ManagedModelResolver.materializeManagedInstallRoot(
                for: correct, snapshotURL: root, modelDir: install, fileManager: .default
            )
            XCTAssertEqual(manifest?.id, correct.id)
            let resolution = try resolver.resolve(try XCTUnwrap(correct.modelID))
            XCTAssertEqual(resolution.rootURL.path, install.path)
        }
    }

    func testOriginalTokenizerAndWeightFreePreflightWhenProvided() throws {
        guard let directory = ProcessInfo.processInfo.environment["MERERUN_CLEF2_ROOT"] else {
            throw XCTSkip("Set MERERUN_CLEF2_ROOT to the pinned tokenizer and configuration directory.")
        }
        struct Reference: Decodable {
            struct Field: Decodable {
                let question_span: [Int]
                let option_spans: [[Int]]
            }
            let ids: [Int]
            let fields: [Field]
        }
        let root = URL(fileURLWithPath: directory)
        let tokenizer = try Clef2Tokenizer(root: root)
        XCTAssertEqual(tokenizer.encode("a\u{301} café Ａ你好! 👩🏽‍🚀\r\n<|im_end|>123"),
                       [64, 52033, 50203, 60708, 94, 109266, 0, 59720, 102, 9008, 237, 121, 373, 235, 9008, 248, 222, 317, 248046, 16, 17, 18])
        let expected = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: fixture.appending(path: "sequence.json")))
        let input = fixture.deletingLastPathComponent().appending(path: "Clef/request.json")
        let request = try ClefDecisionRequest.decode(Data(contentsOf: input))
        let sequence = try ClefTokenizer(encode: tokenizer.encode).sequence(request, modelID: Clef2Catalog.modelID)
        XCTAssertEqual(sequence.ids, expected.ids)
        let operation = try ClefDecisionOperation(root: root, modelID: Clef2Catalog.modelID)
        let plan = try operation.prepare(request)
        XCTAssertEqual(plan.inputTokens, expected.ids.count)
        XCTAssertEqual(plan.questions.map(\.questionSpan), expected.fields.map(\.question_span))
        XCTAssertEqual(plan.questions.map(\.optionSpans), expected.fields.map(\.option_spans))
        let media = input.deletingLastPathComponent().appending(path: "media")
        let image = media.appending(path: "image-0-source.png").path
        let frames = (0..<4).map { media.appending(path: "video-\($0)-source.png").path }
        let json = try ClefJSON.parse(Data(contentsOf: input))
        guard case .object(let fields) = json else { return XCTFail("Expected request object") }
        let withImage = try ClefDecisionRequest(json: .object(fields + [.init(key: "images", value: .array([.string(image)]))]))
        let video = ClefJSON.array([.array(frames.map(ClefJSON.string))])
        let withVideo = try ClefDecisionRequest(json: .object(fields + [.init(key: "videos", value: video)]))
        XCTAssertEqual(try operation.prepare(withImage).inputTokens, 398)
        XCTAssertEqual(try operation.prepare(withVideo).inputTokens, 356)
    }

    func testOriginalExpertAndConvolutionLayout() {
        let prefix = "model.language_model.layers.0."
        let weights = MLXArray(0..<Int32(24)).reshaped(2, 4, 3).asType(.bfloat16)
        let split = Clef2Catalog.mapWeight(prefix + "mlp.experts.gate_up_proj", weights)
        XCTAssertEqual(split.map(\.0), ["model.layers.0.mlp.switch_mlp.gate_proj.weight", "model.layers.0.mlp.switch_mlp.up_proj.weight"])
        XCTAssertEqual(split.first?.1.asArray(Float.self), [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17])
        XCTAssertEqual(split.last?.1.asArray(Float.self), [6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23])
        let conv = Clef2Catalog.mapWeight(prefix + "linear_attn.conv1d.weight", weights.reshaped(8, 1, 3))
        XCTAssertEqual(conv.first?.1.shape, [8, 3, 1])
        XCTAssertTrue(Clef2Catalog.mapWeight(prefix + "ple.ple_embedding.ngram_embedding.shard_0.weight", weights).isEmpty)
        XCTAssertTrue(Clef2Catalog.mapWeight("mtp.norm.weight", weights).isEmpty)
    }

    func testQuantizationScope() throws {
        let original = try String(contentsOf: fixture.appending(path: "config.json"), encoding: .utf8)
        func check(_ scope: String, _ bits: Int, _ size: Int) throws {
            let policy = #"{"mode":"affine","bits":\#(bits),"group_size":\#(size),"scope":"\#(scope)"}"#
            let data = Data((#"{ "quantization": "# + policy + "," + original.dropFirst()).utf8)
            let config = try JSONDecoder().decode(Q35Config.self, from: data)
            try Clef2Catalog.validate(config, data: data)
        }
        let scope = "clef2_experts_and_ngrams"
        try check(scope, 4, 32)
        XCTAssertThrowsError(try check("all", 4, 32))
        XCTAssertThrowsError(try check(scope, 4, 64))
        XCTAssertThrowsError(try check(scope, 8, 32))
    }

    private func tinyConfig(quantized: Bool) throws -> Q35Config {
        let size = quantized ? 32 : 8
        let policy = quantized ? #""quantization":{"mode":"affine","bits":4,"group_size":32,"scope":"clef2_experts_and_ngrams"},"# : ""
        let json = #"""
        {\#(policy)"model_type":"qwen4_moe","text_config":{
          "model_type":"qwen4_moe_text","hidden_size":\#(size),"num_hidden_layers":2,
          "intermediate_size":\#(size),"num_experts":4,"num_experts_per_tok":2,
          "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
          "layer_types":["linear_attention","full_attention"],"linear_num_value_heads":1,
          "linear_num_key_heads":1,"linear_key_head_dim":4,"linear_value_head_dim":4,
          "linear_conv_kernel_dim":4,"max_position_embeddings":4096,
          "rms_norm_eps":0.000001,"attention_bias":false,"attention_dropout":0,
          "output_gate_type":"sigmoid","hc_count":4,"hc_lowrank":4,
          "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":4,
          "indexer_budget":2048,"indexer_compress_ratio":4,"ple_layer_ids":[1],
          "ple_embed_dim":128,"ple_conv_kernel_size":4,"ngram_size":3,
          "heads_per_ngram":2,"ngram_vocab_size_base":5,"split_ngram_parts":2,
          "vocab_size":32,"eos_token_id":31,
          "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.5}
        }}
        """#
        return try JSONDecoder().decode(Q35Config.self, from: Data(json.utf8))
    }

    func testOriginalQwen4OffsetsPreserveGroupNormalizationAndFloatScale() throws {
        let model = Q35Model(config: try tinyConfig(quantized: false))
        model.useTransformersQwen4Norms()
        let group = try XCTUnwrap(model.model.hyperConnectionMixer).norm
        let values = MLXArray((0..<32).map { Float(1 + $0 / 8) }).asType(.bfloat16)
        let groupWeight = MLXArray(Array(repeating: Float(0.25), count: 32)).asType(.bfloat16)
        try group.update(parameters: ModuleParameters.unflattened([("weight", groupWeight)]), verify: .all)
        let normalized = group(values)
        XCTAssertEqual(normalized.dtype, .bfloat16)
        XCTAssertEqual(normalized.asArray(Float.self), Array(repeating: 1.25, count: 32))
        let query = model.model.layers[1].selfAttention.qNorm
        let queryWeight = MLXArray(Array(repeating: Float(0.001), count: 4)).asType(.bfloat16)
        try query.update(parameters: ModuleParameters.unflattened([("weight", queryWeight)]), verify: .all)
        XCTAssertEqual(query.resolvedWeight().dtype, .float32)
        XCTAssertEqual(query.resolvedWeight()[0].item(Float.self), 1.001, accuracy: 0.00001)
    }

    func testTinyQuantizedExpertAndDiskRows() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = Q35Model(config: try tinyConfig(quantized: true))
        _ = try writeTinyCheckpoint(model: model, root: root)
        try Clef2Catalog.loadWeights(into: model, root: root)
        let ids = MLXArray([Int32(0), 1, 2, 3]).reshaped(1, 4)
        let hidden = model.decisionHiddenStates(ids, cache: nil)[0]
        XCTAssertEqual(hidden.shape, [4, 32])
        XCTAssertTrue(hidden.asArray(Float.self).allSatisfy(\.isFinite))
    }

    func testTinyShardedBackboneAndJointHead() throws {
        let config = try tinyConfig(quantized: false)
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        MLXRandom.seed(42)
        let model = Q35Model(config: config)
        let index = try writeTinyCheckpoint(model: model, root: root)
        try Clef2Catalog.loadWeights(into: model, root: root)
        let ids = MLXArray((0..<36).map { Int32($0 % 31) }).reshaped(1, 36)
        let full = model.decisionHiddenStates(ids, cache: nil)[0]
        let hidden = try ClefQwenDecisionOperation.hiddenStates(model, helper: Q35Generator(), ids: ids, embeddings: nil, positions: nil)
        XCTAssertEqual(hidden.shape, [36, 8])
        XCTAssertLessThan((hidden - full).abs().max().item(Float.self), 0.02)
        let base = fixture.deletingLastPathComponent().appending(path: "Clef")
        let headConfig = try JSONDecoder().decode(ClefHeadConfiguration.self, from: Data(contentsOf: base.appending(path: "joint_head_config.json")))
        let head = try ClefJointHead(configuration: headConfig)
        try head.load(MLX.loadArrays(url: base.appending(path: "head.safetensors")))
        let field = ClefHeadField(type: 1, questionSpan: 1..<4, optionSpans: [5..<8, 31..<35])
        let lexical = field.optionSpans.map { model.decisionLexicalEmbeddings(ids[0, $0]) }
        let logits = try head(hidden: hidden, fields: [field], lexical: [lexical])
        XCTAssertEqual(logits[0].shape, [2])
        XCTAssertTrue(logits[0].asArray(Float.self).allSatisfy(\.isFinite))
        var missing = index.weightMap
        missing.removeValue(forKey: "lm_head.weight")
        try JSONEncoder().encode(HFSafetensorsIndex(metadata: nil, weightMap: missing))
            .write(to: root.appending(path: "model.safetensors.index.json"))
        XCTAssertThrowsError(try Clef2Catalog.loadWeights(into: model, root: root))
    }

    private func writeTinyCheckpoint(model: Q35Model, root: URL) throws -> HFSafetensorsIndex {
        var tensors: [String: MLXArray] = [:]
        let expected = Clef2Catalog.expectedParameters(model)
        for (name, tensor) in model.hybridCheckpointParameters() where expected.contains(name) {
            let key = name.hasPrefix("model.") ? "model.language_model." + name.dropFirst(6) : name
            if key.contains(".switch_mlp.") { continue }
            let value = key.hasSuffix(".conv1d.weight") ? tensor.transposed(0, 2, 1) : tensor
            tensors[key] = value.asType(.bfloat16)
        }
        var table: [String: MLXArray] = [:]
        func pack(_ value: MLXArray, _ prefix: String) throws -> [String: MLXArray] {
            let (weight, scales, biases) = MLX.quantized(value, groupSize: 32, bits: 4)
            return [prefix + ".weight": weight, prefix + ".scales": scales, prefix + ".biases": try XCTUnwrap(biases)]
        }
        for index in 0..<2 {
            if model.config.quantization != nil {
                for projection in ["gate", "up", "down"] {
                    let prefix = "model.language_model.layers.\(index).mlp.switch_mlp.\(projection)_proj"
                    tensors.merge(try pack(MLXRandom.normal([4, 32, 32]).asType(.bfloat16), prefix)) { _, new in new }
                }
                let row = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_\(index)"
                table.merge(try pack(MLXRandom.normal([18, 32]).asType(.bfloat16), row)) { _, new in new }
                continue
            }
            let prefix = "model.language_model.layers.\(index).mlp.experts"
            tensors["\(prefix).gate_up_proj"] = MLXArray.ones([4, 16, 8], dtype: .bfloat16) * 0.01
            tensors["\(prefix).down_proj"] = MLXArray.ones([4, 8, 8], dtype: .bfloat16) * 0.02
            let key = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_\(index).weight"
            table[key] = MLXArray.ones([18, 32], dtype: .bfloat16) * 0.1
        }
        var map: [String: String] = [:]
        for (name, shard) in [("model-1.safetensors", tensors), ("model-2.safetensors", table)] {
            try MLX.save(arrays: shard, url: root.appending(path: name))
            for key in shard.keys { map[key] = name }
        }
        let index = HFSafetensorsIndex(metadata: nil, weightMap: map)
        try JSONEncoder().encode(index).write(to: root.appending(path: "model.safetensors.index.json"))
        return index
    }
}
