import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
import MereRunKVCache
import MereRunTensor
import MereRunMLXTestSupport
@testable import MereRunQwenModel

final class Q38GDNPrecisionTests: MLXTestCase {
    func testReleasedQwen4UsesScaledEpsilonInCheckpointDtype() throws {
        let config = try JSONDecoder().decode(Q35Config.self, from: Data(#"""
        {"model_type":"qwen4_moe","text_config":{
          "model_type":"qwen4_moe_text","hidden_size":64,"intermediate_size":64,
          "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
          "layer_types":["linear_attention"],"linear_num_value_heads":1,"linear_num_key_heads":1,
          "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,
          "max_position_embeddings":128,"vocab_size":32,"rms_norm_eps":0.000001,
          "attention_bias":false,"attention_dropout":0,
          "rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.25}}}
        """#.utf8))
        MLXRandom.seed(314)
        let layer = Q35LinearAttention(config: config)
        layer.update(parameters: layer.parameters().mapValues { $0.asType(.bfloat16) })
        let input = MLXArray((0..<192).map { Float($0 % 23 - 11) / 11 }, [1, 3, 64]).asType(.bfloat16)
        let qkv = layer.inProjQKV(input)
        let prep = q35GDNPreworkOps(
            qkv: qkv, convState: MLXArray.zeros([1, 3, 96], dtype: .bfloat16), convWeight: layer.conv1d.weight,
            numKeyHeads: 1, numValueHeads: 1, keyHeadDim: 32, valueHeadDim: 32, rmsNormEpsilon: 1e-6 / 32
        )
        XCTAssertEqual(prep.q.dtype, .bfloat16)
        XCTAssertEqual(prep.k.dtype, .bfloat16)
        let (updated, _) = q35GatedDeltaUpdate(
            q: prep.q, k: prep.k, v: prep.v, a: layer.inProjA(input), b: layer.inProjB(input),
            aLog: layer.aLog, dtBias: layer.dtBias, state: nil, numKeyHeads: 1, numValueHeads: 1,
            valueHeadDim: 32, preserveDecayProjectionDType: true
        )
        let gate = layer.inProjZ(input).reshaped(1, 3, 1, 32)
        let expected = layer.outProj(layer.norm(updated.asType(.bfloat16), gate: gate).reshaped(1, 3, 32))
        XCTAssertEqual((layer(input, cache: nil) - expected).abs().max().item(Float.self), 0)
    }

    func testQwen4DecayRoundsTheProjectedStepBeforeFloat32Exponentiation() {
        let activation = MLXArray([Float(0.417), -0.833, 1.093, -0.217], [1, 2, 2]).asType(.bfloat16)
        let bias = MLXArray([Float(-0.053), 0.023]).asType(.bfloat16)
        let aLog = MLXArray([Float(0.71), -0.22]).asType(.bfloat16)
        let delta = MLXNN.softplus(activation + bias)
        let expected = MLX.exp(-MLX.exp(aLog.asType(.float32)) * delta.asType(.float32))
        let actual = q35ComputeG(aLog: aLog, a: activation, dtBias: bias, preserveProjectionDType: true)
        let legacy = q35ComputeG(aLog: aLog, a: activation, dtBias: bias, preserveProjectionDType: false)
        XCTAssertEqual(actual.dtype, .float32)
        XCTAssertLessThan((actual - expected).abs().max().item(Float.self), 1e-6)
        XCTAssertGreaterThan((legacy - expected).abs().max().item(Float.self), 1e-4)
    }

    func testFlashNextPreworkRetainsReferenceFloat32Normalization() {
        let heads = 2
        let dimension = 32
        let channels = heads * dimension * 3
        let qkv = MLXArray((0..<(3 * channels)).map { Float($0 % 43 - 21) / 31 }, [1, 3, channels])
            .asType(.bfloat16)
        let state = MLXArray.zeros([1, 3, channels], dtype: .bfloat16)
        let weight = MLXArray((0..<(channels * 4)).map { Float($0 % 7 - 3) / 13 }, [channels, 4, 1])
            .asType(.bfloat16)
        let actual = q35GDNPreworkOps(
            qkv: qkv, convState: state, convWeight: weight,
            numKeyHeads: heads, numValueHeads: heads,
            keyHeadDim: dimension, valueHeadDim: dimension,
            normalizeInFloat32: true
        )
        let convolved = MLXNN.silu(MLX.conv1d(
            MLX.concatenated([state, qkv], axis: 1), weight, groups: channels
        )).asType(.float32)
        let rawQ = convolved[.ellipsis, 0..<(heads * dimension)].reshaped(1, 3, heads, dimension)
        let rawK = convolved[.ellipsis, (heads * dimension)..<(heads * dimension * 2)]
            .reshaped(1, 3, heads, dimension)
        // The reference normalizes the FP32 convolution outputs using the
        // squared SUM plus epsilon, then scales Q. Neither intermediate is BF16.
        let expectedQ = rawQ * MLX.rsqrt(MLX.square(rawQ).sum(axis: -1, keepDims: true) + 1e-6)
            / Float(dimension).squareRoot()
        let expectedK = rawK * MLX.rsqrt(MLX.square(rawK).sum(axis: -1, keepDims: true) + 1e-6)
        XCTAssertEqual(actual.q.dtype, .float32)
        XCTAssertEqual(actual.k.dtype, .float32)
        XCTAssertEqual(actual.v.dtype, .float32)
        XCTAssertEqual(actual.convState.dtype, .bfloat16)
        XCTAssertLessThan((actual.q - expectedQ).abs().max().item(Float.self), 1e-7)
        XCTAssertLessThan((actual.k - expectedK).abs().max().item(Float.self), 1e-7)

        let legacy = q35GDNPreworkOps(
            qkv: qkv, convState: state, convWeight: weight,
            numKeyHeads: heads, numValueHeads: heads,
            keyHeadDim: dimension, valueHeadDim: dimension
        )
        XCTAssertEqual(legacy.q.dtype, .bfloat16, "Other Qwen architectures keep their existing path")
        XCTAssertGreaterThan((legacy.k.asType(.float32) - expectedK).abs().max().item(Float.self), 1e-4)
    }
}
