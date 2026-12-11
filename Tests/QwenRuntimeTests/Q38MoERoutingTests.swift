import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
import MereRunKVCache
import MereRunTensor
import MereRunMLXTestSupport
@testable import MereRunQwenModel

final class Q38MoERoutingTests: MLXTestCase {
    func testBF16GatherMatchesSelectedExpertsForSortedAndRepeatedRoutes() {
        MLXRandom.seed(78)
        let weights = (MLXRandom.normal([4, 128, 512]) * 0.01).asType(.bfloat16)
        let inputs = MLXRandom.normal([128, 1, 512]).asType(.bfloat16)
        for sorted in [false, true] {
            let routes = MLXArray((0..<128).map { Int32(sorted ? $0 / 32 : $0 % 4) })
            let reference = MLX.matmul(inputs, weights.take(routes, axis: 0).swappedAxes(-1, -2))
            let actual = q35DenseExpertMM(inputs, weight: weights, indices: routes, sortedIndices: sorted)
            XCTAssertEqual(actual.dtype, .bfloat16)
            XCTAssertEqual(actual.shape, reference.shape)
            XCTAssertLessThan((actual - reference).abs().max().item(Float.self), 0.01)
        }
    }

    func testQwen4KeepsSeparateExpertWeightsDuringPreparation() throws {
        let experts = Q35SwitchGLU(config: try routingConfig(modelType: "qwen4_moe", topK: 2))
        let sourceElements = experts.sourceGateUpElementCount

        XCTAssertGreaterThan(sourceElements, 0)
        XCTAssertFalse(experts.prepareFusedGateUpAndReleaseSources())
        XCTAssertFalse(experts.hasPreparedFusedGateUp)
        XCTAssertEqual(experts.sourceGateUpElementCount, sourceElements)

        let input = MLXArray.ones([1, 1, 64])
        let indices = MLXArray([Int32(0), 1]).reshaped(1, 1, 2)
        let output = experts(input, indices: indices)
        XCTAssertEqual(output.shape, [1, 1, 2, 64])
        XCTAssertTrue(MLX.isFinite(output).all().item(Bool.self))
    }

    func testAffineNAXScopeSurvivesGraphExport() throws {
        let input = MLXArray.ones([8, 64])
        let weights = MLX.quantized(MLXArray.ones([32, 64]), groupSize: 64, bits: 4)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("mlxfn")
        defer { try? FileManager.default.removeItem(at: url) }

        func project(_ input: MLXArray) -> MLXArray {
            MLX.quantizedMM(
                input, weights.wq, scales: weights.scales, biases: weights.biases, groupSize: 64, bits: 4
            )
        }

        try MLX.exportFunction(to: url) { arrays in
            let scoped = MLXFast.withAffineNAXOnGeneration17(true) { project(arrays[0]) }
            return [scoped, project(arrays[0])]
        }(input)
        let imported = try MLX.importFunction(from: url)
        let outputs = try imported(input)
        XCTAssertEqual(outputs.count, 2)
        XCTAssertTrue(MLX.graphDescription([outputs[0]]).contains("QuantizedMatmulAffineNAX17 "))
        XCTAssertTrue(MLX.graphDescription([outputs[1]]).contains("QuantizedMatmul "))
    }

    func testExpertSelectionRetainsFP32ProbabilitiesUntilAfterNormalization() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("BF16 expert routing parity requires MERERUN_TEST_MLX_DEVICE=gpu.")
        }
        for topK in [1, 10] {
            try qualifyExpertSelection(topK: topK)
        }
    }

    func testQwen4ProjectsSelectsAndCombinesExpertsInFP32() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("BF16 expert routing parity requires MERERUN_TEST_MLX_DEVICE=gpu.")
        }
        let topK = 2
        let config = try routingConfig(modelType: "qwen4_moe", topK: topK)
        MLXRandom.seed(113)
        let feedForward = Q35FeedForward(config: config)
        feedForward.update(parameters: feedForward.parameters().mapValues { $0.asType(.bfloat16) })
        let offsets = MLXArray((0..<512).map { -Float($0) / 524_288 }).asType(.bfloat16)
        let gateWeight = MLX.concatenated([
            MLXArray.ones([512, 1], dtype: .bfloat16), offsets.reshaped(512, 1),
            MLXArray.zeros([512, 62], dtype: .bfloat16),
        ], axis: 1)
        feedForward.update(modules: ModuleChildren.unflattened([
            ("gate", Linear(weight: gateWeight, bias: nil)),
        ]))
        let input = MLXArray([Float(1), 1] + [Float](repeating: 0, count: 62))
            .reshaped(1, 1, 64).asType(.bfloat16)
        let gate = try XCTUnwrap(feedForward.gate)
        let experts = try XCTUnwrap(feedForward.switchMLP)
        let shared = try XCTUnwrap(feedForward.sharedExpert)
        let sharedGate = try XCTUnwrap(feedForward.sharedExpertGate)
        let rounded = gate(input)
        XCTAssertEqual((rounded.max() - rounded.min()).item(Float.self), 0)

        let logits = gate(input.asType(.float32))
        let indices = MLX.argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, 0..<topK]
        XCTAssertEqual(Set(indices.asArray(Int32.self)), [0, 1])
        let scores = MLX.softmax(MLX.takeAlong(logits, indices, axis: -1), axis: -1)
        let routed = (experts(input, indices: indices) * scores.expandedDimensions(axis: -1))
            .sum(axis: -2).asType(input.dtype)
        let expected = routed + MLX.sigmoid(sharedGate(input)) * shared(input)
        XCTAssertEqual((feedForward(input) - expected).abs().max().item(Float.self), 0)
    }

    private func routingConfig(modelType: String, topK: Int) throws -> Q35Config {
        try JSONDecoder().decode(Q35Config.self, from: Data(#"""
        {"model_type":"\#(modelType)","text_config":{
          "model_type":"\#(modelType)_text","hidden_size":64,"intermediate_size":64,
          "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
          "layer_types":["linear_attention"],"num_experts":512,"num_experts_per_tok":\#(topK),
          "moe_intermediate_size":64,"shared_expert_intermediate_size":64,"norm_topk_prob":true,
          "linear_num_value_heads":1,"linear_num_key_heads":1,
          "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
          "max_position_embeddings":262144,"vocab_size":32,"rms_norm_eps":0.000001,
          "attention_bias":false,"attention_dropout":0,
          "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
        """#.utf8))
    }

    private func qualifyExpertSelection(topK: Int) throws {
        let config = try routingConfig(modelType: "qwen4_exp", topK: topK)
        MLXRandom.seed(113)
        let feedForward = Q35FeedForward(config: config)
        feedForward.update(parameters: feedForward.parameters().mapValues { $0.asType(.bfloat16) })
        // Distinct BF16 logits become identical if softmax probabilities are
        // rounded before top-k. The best experts are deliberately first, not
        // at the tail selected from an all-equal sorted array.
        let logits = MLXArray((0..<512).map { Float(max(10 - $0, 0)) * 0.00005 }).asType(.bfloat16)
        let gateWeight = MLX.concatenated([
            logits.reshaped(512, 1), MLXArray.zeros([512, 63], dtype: .bfloat16),
        ], axis: 1)
        feedForward.update(modules: ModuleChildren.unflattened([
            ("gate", Linear(weight: gateWeight, bias: nil)),
        ]))
        let input = MLXArray([Float(1)] + [Float](repeating: 0, count: 63))
            .reshaped(1, 1, 64).asType(.bfloat16)
        let gate = try XCTUnwrap(feedForward.gate)
        let experts = try XCTUnwrap(feedForward.switchMLP)
        let shared = try XCTUnwrap(feedForward.sharedExpert)
        let sharedGate = try XCTUnwrap(feedForward.sharedExpertGate)
        let routerLogits = gate(input)
        let rounded = MLX.softmax(routerLogits, axis: -1, precise: true)
        XCTAssertEqual((rounded.max() - rounded.min()).item(Float.self), 0)

        let probabilities = MLX.softmax(routerLogits.asType(.float32), axis: -1, precise: true)
        let indices = MLX.argPartition(probabilities, kth: -topK, axis: -1)[.ellipsis, (-topK)...].asType(.int32)
        XCTAssertEqual(Set(indices.asArray(Int32.self)), Set((0..<topK).map(Int32.init)))
        let selected = MLX.takeAlong(probabilities, indices, axis: -1)
        let scores = (selected / selected.sum(axis: -1, keepDims: true)).asType(routerLogits.dtype)
        let expected = (experts(input, indices: indices) * scores.expandedDimensions(axis: -1)).sum(axis: -2)
            + MLX.sigmoid(sharedGate(input)) * shared(input)
        let actual = feedForward(input)
        XCTAssertEqual(
            (actual.asType(.float32) - expected.asType(.float32)).abs().max().item(Float.self), 0,
            "Flash-Next must select and normalize experts in FP32 before restoring the model dtype"
        )
    }
}
