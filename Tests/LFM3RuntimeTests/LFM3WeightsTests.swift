import MereRunMLXTestSupport
@testable import MereRunLFM3Model
import MLX
import XCTest

final class LFM3WeightsTests: MLXTestCase {
    func testQ4PreservesBothNibblesAndSignedScale() {
        let bytes = [UInt8(0), 0xbc] + (0..<16).map { UInt8($0 | ((15 - $0) << 4)) }
        let linear = LFM3Linear.unpack(blocks: MLXArray(bytes, [1, 18]), input: 32)
        XCTAssertEqual(linear.weight.asArray(UInt32.self), [0x76543210, 0xfedcba98, 0x89abcdef, 0x01234567])
        XCTAssertEqual(linear.scales.item(Float.self), -1)
        XCTAssertEqual((-8 * linear.scales).item(Float.self), 8)
    }

    func testQ6EmbeddingPlanesAndSignedSubgroupScales() {
        let bytes = [UInt8](repeating: 0xa3, count: 128) + [UInt8](repeating: 0xe4, count: 64)
            + (0..<16).map { UInt8(bitPattern: Int8($0 - 8)) } + [0, 0x38]
        let values = LFM3GGUF.embeddingBlocks(MLXArray(bytes, [1, 210])).asArray(Float.self)
        XCTAssertEqual(values.count, 256)
        for i in values.indices {
            let code = [-29, -13, 10, 26][(i / 32) % 4]
            XCTAssertEqual(values[i], Float(code * (i / 16 - 8)) * 0.5, "index \(i)")
        }
    }

    func testTruncatedGGUFIsRejectedBeforeTensorLoading() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try Data([71, 71, 85, 70, 3, 0, 0, 0]).write(to: url)
        XCTAssertThrowsError(try LFM3GGUF(url: url, kind: .target, variant: .text))
    }
}
