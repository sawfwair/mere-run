import MereRunMLXTestSupport
import MLX
import MLXNN
import XCTest
@testable import MereRunQwenModel

final class Qwen4ResidualPrecisionTests: MLXTestCase {
    func testGroupedNormalizationRoundsBeforeApplyingTheLearnedScale() {
        let input = MLXArray([Float(0.03125), 0.5, -0.25, 0.125, 0.1875, -0.0625, 0.5625, -0.75], [1, 1, 8])
            .asType(.bfloat16)
        let scale = MLXArray([Float(0.734), 1.18, 1.62, 0.42, 1.22, 0.765, 1.48, 0.925]).asType(.bfloat16)
        let epsilon: Float = 1e-6
        let released = Q35RMSNorm(dimensions: 8, eps: epsilon, groupSize: 4, zeroCenteredWeight: false,
                                  scaleAfterGroupNormalization: true)
        let experimental = Q35RMSNorm(dimensions: 8, eps: epsilon, groupSize: 4, zeroCenteredWeight: false)
        let parameters = ModuleParameters.unflattened([("weight", scale)])
        released.update(parameters: parameters)
        experimental.update(parameters: parameters)

        let groups = input.asType(.float32).reshaped(2, 4)
        let unweighted = groups * MLX.rsqrt(MLX.square(groups).mean(axis: -1, keepDims: true) + epsilon)
        let expected = unweighted.asType(.bfloat16).reshaped(input.shape) * scale
        XCTAssertEqual((released(input) - expected).abs().max().item(Float.self), 0)
        XCTAssertGreaterThan((experimental(input) - expected).abs().max().item(Float.self), 0)
    }
}
