import AudioSOVTranscribeModel
import MLX
import MLXNN
import MereRunMLXTestSupport
import XCTest

final class SOVOmniProjectorTests: MLXTestCase {
    func testProjectorUsesSecondHalfAsGateAndZeroPadsTheLastStack() throws {
        let model = SOVOmniProjector(audioWidth: 1, hiddenWidth: 4, outputWidth: 2, stackFactor: 2)
        let projection = MLXArray([1, 0, 0, 1, -2, 0, 0, -3] as [Float], [4, 2])
        try model.update(parameters: ModuleParameters.unflattened([
            ("linear_1.weight", projection),
            ("linear_2.weight", MLXArray([1, 0, 0, 1] as [Float], [2, 2])),
            ("ln_pre.weight", MLXArray.ones([2])),
            ("ln_mid.weight", MLXArray.ones([2])),
        ]), verify: .all)
        let actual = model(MLXArray([1, 2, 3] as [Float], [1, 3, 1]))
        XCTAssertEqual(actual.shape, [1, 2, 2])
        let values = actual.asArray(Float.self)
        XCTAssertEqual(values[0], -1.2129216, accuracy: 0.001)
        XCTAssertEqual(values[1], -0.7271356, accuracy: 0.001)
        XCTAssertEqual(values[2], -1.4141852, accuracy: 0.001)
        XCTAssertEqual(values[3], 0, accuracy: 0.00001)
    }
}
