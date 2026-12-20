import Foundation
@testable import MereRun3D
import MLX
import XCTest

final class FLiToDecoderTests: MereRunCoreTestCase {
    func testDenseVoxelOrderAndSparseXYZCenters() throws {
        let centers = FLiToDecoder.voxelCenters()
        XCTAssertEqual(centers.shape, [4_096, 3])
        XCTAssertEqual(centers[0].asArray(Float.self), [-0.9375, -0.9375, -0.9375])
        XCTAssertEqual(centers[1].asArray(Float.self), [-0.9375, -0.9375, -0.8125])
        XCTAssertEqual(centers[256].asArray(Float.self), [-0.8125, -0.9375, -0.9375])
        var scores = [Float](repeating: -1, count: 64 * 64 * 64)
        scores[(63 * 64 + 7) * 64 + 1] = 0
        scores[(2 * 64 + 8) * 64 + 9] = 1
        let cells = try FLiToDecoder.occupiedCells(logits: MLXArray(scores, [64, 64, 64]))
        XCTAssertEqual(cells, [.init(x: 1, y: 7, z: 63), .init(x: 9, y: 8, z: 2)])
        XCTAssertEqual(cells[0].center, [-0.953125, -0.765625, 0.984375])
        scores[0] = .nan
        XCTAssertThrowsError(try FLiToDecoder.occupiedCells(logits: MLXArray(scores, [64, 64, 64])))
        XCTAssertThrowsError(try FLiToDecoder.occupiedCells(logits: -MLXArray.ones([64, 64, 64])))
    }

    func testPositionFeaturesKeepCoordinateOrderAndAngularFrequencies() {
        let coords = MLXArray([Float(1), 2, 3]).reshaped(1, 3)
        let features = FLiToWeights.positionFeatures(coords, bands: MLXArray([Float.pi, .pi / 2]))
        let expected: [Float] = [1, 2, 3, 0, 1, 0, 0, 0, -1, -1, 0, 1, -1, -1, 0]
        XCTAssertEqual(features.shape, [1, expected.count])
        for (value, target) in zip(features.asArray(Float.self), expected) {
            XCTAssertEqual(value, target, accuracy: 1e-6)
        }
    }

    func testShiftedWindowsIgnorePaddingAndRestoreNonContiguousQueryOrder() {
        let cells = [7, 12, 1, 8, 4, 3, 9, 63, 2].map { FLiToCell(x: $0, y: 9, z: 15) }
        let inputs = cells.flatMap { [Float($0.x), Float(-$0.x)] }
        let values = MLXArray(inputs, [cells.count, 2])
        let scores = MLXArray.zeros(values.shape)
        for shifted in [false, true] {
            let groups = FLiToWindows(cells: cells, shifted: shifted)
            let output = groups.attend(scores, scores, values, heads: 2).asArray(Float.self)
            for (i, cell) in cells.enumerated() {
                let shift: Float = shifted ? 0.125 : 0
                let window = floor((cell.center[0] + shift) / 0.25)
                let members = cells.filter { floor(($0.center[0] + shift) / 0.25) == window }
                let expected = members.reduce(0) { $0 + Float($1.x) } / Float(members.count)
                XCTAssertEqual(output[2 * i], expected, accuracy: 1e-5)
                XCTAssertEqual(output[2 * i + 1], -expected, accuracy: 1e-5)
            }
        }
    }

    func testBatchedAttentionMatchesIndependentMaskedGroupsAtMetalHeadSize() {
        // Two uneven windows in the same length bucket, plus a singleton.
        let cells = (0..<23).map { i in
            FLiToCell(x: i % 8, y: i / 8, z: i < 13 ? 0 : i < 22 ? 8 : 16)
        }
        let rows = MLXArray((0..<(23 * 64)).map { sin(Float($0) * 0.017) }, [23, 64])
        let windows = FLiToWindows(cells: cells, shifted: false)
        let batched = windows.attend(rows, rows, rows, heads: 1)
        let expected = MLX.concatenated([0..<13, 13..<22, 22..<23].map { range in
            let x = rows[range]
            return FLiToWeights.sdpa(x, x, x, heads: 1)
        }, axis: 0)
        XCTAssertLessThan(MLX.max(abs(batched - expected)).item(Float.self), 1e-5)
    }
}
