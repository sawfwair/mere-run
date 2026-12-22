@testable import MereRun3D
import MereRunCore
import MLX
import XCTest

final class FLiToSamplerTests: MereRunCoreTestCase {
    func testSpatialDINOUsesCenteredVariancePerToken() {
        let delta: Float = 1 / 256
        let values: [Float] = [1024 - delta, 1024 + delta, 1024 + delta, 1024 - delta, 1, 1, 1, 1]
        let output = FLiToConditioner.spatialNorm(MLXArray(values, [1, 2, 4]))
        let unit = delta / sqrt(delta * delta + 1e-5)
        let expected: [Float] = [-unit, unit, unit, -unit, 0, 0, 0, 0]
        XCTAssertEqual(output.shape, [1, 2, 4])
        for (a, b) in zip(output.asArray(Float.self), expected) {
            XCTAssertEqual(a, b, accuracy: 1e-6)
        }
    }

    /// CLS, one register and one patch from the reference spatial DINOv2
    /// with two selected blocks and 2 × 2 kernels. The extra four channels
    /// come from the learned paddings or the learned RGBA convolution.
    func testDINOAndLearnedImageFeaturesMatchReference() throws {
        let config = DINOv2Configuration(
            hiddenSize: 4, layerCount: 2, headCount: 2, intermediateSize: 8,
            patchSize: 2, positionGridSize: 2, positionInterpolationOffset: 0
        )
        var dino = [String: MLXArray]()
        var patch = [String: MLXArray]()
        for (key, shape) in [
            ("embeddings.cls_token", [1, 1, 4]), ("embeddings.position_embeddings", [1, 5, 4]),
            ("embeddings.register_tokens", [1, 4, 4]), ("embeddings.patch_embeddings.projection.weight", [4, 3, 2, 2]),
            ("embeddings.patch_embeddings.projection.bias", [4]),
        ] { dino[key] = values(key, shape) }
        for i in 0..<2 {
            let root = "encoder.layer.\(i)"
            for (name, shape) in [
                ("norm1", [4]), ("norm2", [4]), ("attention.attention.query", [4, 4]),
                ("attention.attention.key", [4, 4]), ("attention.attention.value", [4, 4]),
                ("attention.output.dense", [4, 4]), ("mlp.fc1", [8, 4]), ("mlp.fc2", [4, 8])
            ] {
                let key = "\(root).\(name)"
                dino["\(key).weight"] = values("\(key).weight", shape)
                dino["\(key).bias"] = values("\(key).bias", [shape[0]])
            }
            for n in 1...2 {
                let key = "\(root).layer_scale\(n).lambda1"
                dino[key] = values(key, [4])
            }
        }
        for (key, shape) in [
            ("learnable_model.weight", [4, 4, 2, 2]), ("learnable_model.bias", [4]), ("learnable_paddings", [5, 4])
        ] { patch[key] = values(key, shape) }
        let encoder = FLiToConditioner(dino: FLiToWeights(dino), patch: FLiToWeights(patch))
        let pixels = MLXArray((0..<64).map { Float($0) / 64 }, [1, 4, 4, 4])
        let output = try encoder.encode(premultipliedRGBA: pixels, configuration: config, selected: [0, 1])
        XCTAssertEqual(output.shape, [9, 12])
        let samples: [(Int, [Float])] = [
            (0, [1.3202771, -1.2589729, -0.5938378, 0.3236156, 1.5337657, -1.1825297, -0.5447375, 0.4024191,
                 0.2265625, -0.203125, -0.15625, -0.09375]),
            (2, [-1.5436196, -0.3506233, 0.3852169, 1.2920564, -1.2684942, -0.2877614, 0.4351932, 1.3380321,
                 -0.0078125, 0.1484375, -0.140625, 0.046875]),
            (6, [-0.7497919, -1.3951665, 1.1269510, 0.6881688, -0.3519372, -1.2710080, 1.1916088, 0.7611751,
                 0.3030398, -0.0935726, 0.0785423, 0.3114532]),
        ]
        for (row, expected) in samples {
            for (a, b) in zip(output[row].asArray(Float.self), expected) {
                XCTAssertEqual(a, b, accuracy: 0.00003, "token \(row)")
            }
        }
    }

    // Numerical fixtures from Apple's MLX DiT and full-self DiT with one
    // block, two heads, three shape tokens and deterministic FP32 parameters.
    // All time features and all 96 mean-flow timestep tokens are retained.
    func testMeanFlowAndFlowMatchingMatchReferenceEulerOutputs() throws {
        let results: [(FLiToVariant, [Float])] = [
            (.oneStep, [-0.16634934, 0.54552925, -0.15600938, 0.6050564, -0.42743465, 1.3958179]),
            (.fourStepMF, [-0.1434781, 0.52072626, -0.13757733, 0.60385644, -0.37831256, 1.3999622]),
            (.fourStepDMD, [-0.6539421, 0.70738053, -0.5314359, 0.8531538, -0.2732423, 0.96768135]),
        ]
        try checkSamplers(results, dtype: .float32, accuracy: 0.00002)
    }

    func testHalfPrecisionRMSScalesBeforeRounding() throws {
        let weights = FLiToWeights([
            "norm.scale": MLXArray([Float(0.9), 0.7, 1.3, 1.6]).asType(.float16)
        ])
        let x = MLXArray([Float(1), 2, 3, 4], [1, 4]).asType(.float16)
        let output = try weights.rms(x, "norm")
        XCTAssertEqual(output.dtype, .float16)
        // Rounding before applying the scale gives 2.337890625 instead.
        XCTAssertEqual(output.asType(.float32).asArray(Float.self), [0.32861328125, 0.51123046875, 1.423828125, 2.3359375])
    }

    func testHalfPrecisionTransformersKeepTheEulerStateInFloat32() throws {
        // Same reference networks with the demo's FP16 parameter and input
        // casts. The noise, velocity integration and final scaling stay FP32.
        try checkSamplers([
            (.oneStep, [-0.16637963, 0.5456301, -0.1559791, 0.6047172, -0.42749843, 1.3957609]),
            (.fourStepMF, [-0.14350599, 0.5208095, -0.13769023, 0.6038128, -0.37835965, 1.4003834]),
            (.fourStepDMD, [-0.65394115, 0.7071421, -0.5314453, 0.8535569, -0.27329358, 0.9674271])
        ], dtype: .float16, accuracy: 0.002)
    }

    private func checkSamplers(
        _ results: [(FLiToVariant, [Float])], dtype: DType, accuracy: Float
    ) throws {
        for (variant, expected) in results {
            let sampler = FLiToSampler(
                variant: variant, weights: fixture(variant, dtype: dtype),
                architecture: .init(width: 8, heads: 2, depth: 1, intermediate: 256)
            )
            let actual = try sampler.sample(condition: values("condition", [2, 4]), noise: values("noise", [3, 2]))
            XCTAssertEqual(actual.shape, [3, 2])
            XCTAssertEqual(actual.dtype, .float32)
            for (a, b) in zip(actual.asArray(Float.self), expected) {
                XCTAssertEqual(a, b, accuracy: accuracy, variant.rawValue)
            }
        }
    }

    func testMissingOrWrongProjectionIsRejectedBeforeMatmul() {
        let weights = FLiToWeights(["proj.weight": MLXArray.zeros([4, 2])])
        XCTAssertThrowsError(try weights.linear(MLXArray.ones([1, 3]), "proj", 4)) { error in
            XCTAssertEqual(error as? FLiToError, .invalidTensor(name: "proj.weight", expected: [4, 3], actual: [4, 2]))
        }
        XCTAssertThrowsError(try weights.linear(MLXArray.ones([1, 2]), "proj", 4)) { error in
            XCTAssertEqual(error as? FLiToError, .invalidTensor(name: "proj.bias", expected: [4], actual: nil))
        }
    }

    private func values(_ name: String, _ shape: [Int]) -> MLXArray {
        let seed = name.utf8.reduce(0) { $0 + Int($1) }
        let scale = name.hasSuffix(".scale") || (name.hasSuffix(".weight") && shape.count == 1)
        let elements: [Float] = (0..<shape.reduce(1, *)).map { i in
            let bucket = (i * i + 3 * i + seed * 7) % 59
            return (scale ? 1 : 0) + Float(bucket - 29) / 128
        }
        return MLXArray(elements, shape)
    }

    private func fixture(_ variant: FLiToVariant, dtype: DType) -> FLiToWeights {
        var parameters = [String: [Int]]()
        func linear(_ name: String, _ input: Int, _ output: Int, bias: Bool = true) {
            parameters["\(name).weight"] = [output, input]
            if bias { parameters["\(name).bias"] = [output] }
        }
        func norm(_ name: String) {
            parameters["\(name).weight"] = [8]
            parameters["\(name).bias"] = [8]
        }
        func attention(_ name: String, cross: Bool) {
            if cross {
                norm("\(name).layernorm_q")
                norm("\(name).layernorm_kv")
                linear("\(name).linear_q", 8, 8)
                linear("\(name).linear_kv", 8, 16)
            } else {
                linear("\(name).linear_qkv", 8, 24)
            }
            linear("\(name).linear_out", 8, 8)
            parameters["\(name).rmsnorm_q.scale"] = [8]
            parameters["\(name).rmsnorm_k.scale"] = [8]
        }
        parameters["pos_mtx"] = [3, 8]
        linear("z_proj", 2, 8)
        linear("cond_embedder.y_proj.fc1", 4, 8)
        linear("cond_embedder.y_proj.fc2", 8, 8)
        let block = variant == .fourStepDMD ? "blocks.0" : "shared_blocks.0"
        attention("\(block).attn", cross: false)
        linear("\(block).mlp.w1", 8, 256, bias: false)
        linear("\(block).mlp.w2", 256, 8)
        linear("\(block).mlp.w3", 8, 256, bias: false)
        if variant == .fourStepDMD {
            norm("z_proj_ln")
            linear("pos_proj", 8, 8)
            parameters["t_embedder.freq_bands"] = [32]
            linear("t_proj.0", 64, 8)
            linear("t_proj.2", 8, 8)
            linear("t0_proj.1", 8, 48)
            parameters["\(block).scale_shift_table"] = [6, 8]
            attention("\(block).cross_attn", cross: true)
            linear("final_layer.adaLN_modulation.0", 8, 8)
            linear("final_layer.adaLN_modulation.2", 8, 16)
            linear("final_layer.linear", 8, 2)
        } else {
            parameters["cond_pos_mtx"] = [96, 8]
            for key in ["time_start", "time_end", "time_delta"] {
                let root = "time_embedder_dict.\(key)"
                parameters["\(root).freqs"] = [128]
                linear("\(root).mlp.0", 256, 8)
                linear("\(root).mlp.2", 8, 8)
            }
            for key in ["norm1.scale", "norm2.scale", "attn_scale", "mlp_scale"] {
                parameters["\(block).\(key)"] = [8]
            }
            parameters["modality_final_layers.0.norm.scale"] = [8]
            linear("modality_final_layers.0.linear", 8, 2)
        }
        return FLiToWeights(Dictionary(uniqueKeysWithValues: parameters.map {
            ($0.key, values($0.key, $0.value).asType(dtype))
        }))
    }
}
