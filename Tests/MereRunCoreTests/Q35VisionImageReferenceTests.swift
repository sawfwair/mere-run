import Foundation
import MediaIO
import MLX
import MLXNN
import XCTest
@testable import MereRunCore
@testable import MereRunTextEncoder

final class Q35VisionImageReferenceTests: MereRunCoreTestCase {
    func testFlattenedQwen4VisionProjectionAddsBiasBeforeRounding() throws {
        let patch = QwenVisionPatchEmbed(
            patchSize: 1, temporalPatchSize: 1, inChannels: 3, embedDim: 2, bias: true
        )
        let halfStep: Float = 0.00390625
        let weights = MLXArray([1, halfStep, 0, 1, halfStep, 0], [2, 1, 1, 1, 3]).asType(.bfloat16)
        let bias = MLXArray([halfStep, halfStep]).asType(.bfloat16)
        try patch.update(parameters: ModuleParameters.unflattened([
            ("proj.weight", weights), ("proj.bias", bias),
        ]), verify: [.all])

        let input = MLXArray([Float(1), 1, 0], [1, 3]).asType(.bfloat16)
        let kernel = weights.reshaped(2, 3).transposed(1, 0)
        let expected = MLX.addMM(bias, input, kernel)
        patch.fuseProjectionBias = true
        XCTAssertEqual((patch(input) - expected).abs().max().item(Float.self), 0)
    }

    func testReleasedQwen4VisionMatchesMLXLMRotaryFrequencies() throws {
        #if os(macOS)
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("Qwen4 vision frequency parity requires MERERUN_TEST_MLX_DEVICE=gpu.")
        }
        #else
        throw XCTSkip("Qwen4 vision frequency parity requires Metal.")
        #endif
        let config = try JSONDecoder().decode(Q35Config.self, from: Data(#"""
        {"model_type":"qwen4_moe","text_config":{
          "model_type":"qwen4_moe_text","hidden_size":8,"intermediate_size":8,
          "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
          "layer_types":["linear_attention"],"linear_num_value_heads":1,"linear_num_key_heads":1,
          "linear_key_head_dim":4,"linear_value_head_dim":4,"linear_conv_kernel_dim":2,
          "max_position_embeddings":131072,"vocab_size":32,"rms_norm_eps":0.000001,
          "attention_bias":false,"attention_dropout":0,
          "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.5}},
          "vision_config":{"depth":0,"hidden_size":72,"intermediate_size":8,"num_heads":1,
          "in_channels":3,"out_hidden_size":8,"patch_size":1,"spatial_merge_size":2,
          "temporal_patch_size":1,"num_position_embeddings":16,"hidden_act":"gelu_pytorch_tanh"}}
        """#.utf8))
        let wrapper = Q35VisionTower(config: config)
        let children = Dictionary(uniqueKeysWithValues: wrapper.children().flattened())
        let tower = try XCTUnwrap(children["visionTower"] as? QwenVisionTower)
        let output = try tower(
            patchInputs: MLXArray.zeros([1, 16, 3]),
            grid: [QwenVisionGrid(temporal: 1, height: 4, width: 4)]
        )

        // FP32 inverse frequencies from MLX-LM with vision head width 72 and theta 10,000.
        let referenceBits: [UInt32] = [
            0x3f800000, 0x3f1977cd, 0x3eb800d6, 0x3e5c9d36, 0x3e044133, 0x3d9e91b6,
            0x3d3e1e95, 0x3ce3f280, 0x3c88a69b, 0x3c23d70b, 0x3bc4705f, 0x3b6b8631,
            0x3b0d3169, 0x3aa94939, 0x3a4af7f3, 0x39f35a5d, 0x3991e2e1, 0x392ee9bf,
        ]
        let inverse = MLXArray(referenceBits.map(Float.init(bitPattern:)))
        let rows = MLXArray([Float(0), 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3])
        let columns = MLXArray([Float(0), 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3])
        let expected = MLX.concatenated([
            rows.expandedDimensions(axis: 1) * inverse,
            columns.expandedDimensions(axis: 1) * inverse,
        ], axis: 1)
        XCTAssertEqual((output.rotaryCos - expected).abs().max().item(Float.self), 0)
    }

    func testDataImageReferenceDecodesForAPIRequests() async throws {
        let expected = try MediaImage(width: 2, height: 2, rgba8: [
            255, 0, 0, 255, 0, 255, 0, 255,
            0, 0, 255, 255, 255, 255, 255, 255
        ])
        let png = try MediaImageIO.pngData(from: expected)
        let reference = "data:image/png;base64,\(png.base64EncodedString())"

        let decoded = try await Q35Generator().loadImage(from: reference)

        XCTAssertEqual(decoded, expected)
    }

    func testMalformedDataImageReferenceFailsWithoutTreatingItAsAFilePath() async {
        do {
            _ = try await Q35Generator().loadImage(from: "data:image/png;base64,not-base64!")
            XCTFail("Expected the invalid data URL to be rejected")
        } catch {
            XCTAssertTrue(String(describing: error).contains("Invalid base64 Qwen-family image data URL"))
        }
    }
}
