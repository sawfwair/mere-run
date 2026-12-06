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
