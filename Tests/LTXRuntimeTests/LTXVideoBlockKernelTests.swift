import MLX
import MLXNN
import MLXRandom
import MereRunMLXTestSupport
@testable import MereRunLTXModel
import XCTest

final class LTXVideoBlockKernelTests: MLXTestCase {
    func testActivationMatchesEveryFiniteBF16Input() {
        // Include both signs and signed zero, excluding infinity and NaN.
        let indices = MLX.concatenated([MLX.arange(0x7F80), MLX.arange(0x7F80) + MLXArray(0x8000)])
        let x = indices.asType(.uint16).view(dtype: .bfloat16).reshaped(2, -1).transposed()
        let reference = geluApproximate(x)
        let accelerated = LTXVideoBlockKernels().activate(x)
        XCTAssertTrue(MLX.all(reference.view(dtype: .uint16) .== accelerated.view(dtype: .uint16)).item(Bool.self))
    }

    func testBF16VideoNormalizationMatchesFloat32Reference() throws {
        guard Device.defaultDevice().deviceType == .gpu else { throw XCTSkip("Requires Metal") }
        MLXRandom.seed(712)
        let kernels = LTXVideoBlockKernels()
        for scale: Float in [0.02, 1, 111] {
            let x = (MLXRandom.normal([1, 128, 4096]) * MLXArray(scale)).asType(.bfloat16)
            XCTAssertTrue(MLX.all(kernels.normalize(x) .== rmsNormNoWeight(x)).item(Bool.self))
        }
    }

    func testSplitRotationMatchesEagerForVideoAndCrossAttention() throws {
        guard Device.defaultDevice().deviceType == .gpu else { throw XCTSkip("Requires Metal") }
        MLXRandom.seed(14)
        let kernels = LTXVideoBlockKernels()
        for dimension in [64, 128] {
            let x = MLXRandom.normal([1, 1025, 32, dimension]).asType(.bfloat16).transposed(0, 2, 1, 3)
            let angle = MLXRandom.normal([1, 1025, 32, dimension / 2]).transposed(0, 2, 1, 3)
            let rope = (cos: MLX.cos(angle), sin: MLX.sin(angle))
            let reference = applySplitRoPEHeads(x, cosFreq: rope.cos, sinFreq: rope.sin)
            let cast = kernels.frequencies(rope)
            let rotated = applySplitRoPEHeads(x, cosFreq: cast.cos, sinFreq: cast.sin, kernels: kernels)
            XCTAssertTrue(MLX.all(rotated .== reference).item(Bool.self))
        }
    }
}
