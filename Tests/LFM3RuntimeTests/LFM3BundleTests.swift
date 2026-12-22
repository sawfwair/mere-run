import Crypto
import Foundation
@testable import MereRunLFM3Model
import XCTest

final class LFM3BundleTests: XCTestCase {
    func testResizeClampsAreaAndPreservesPatchGroups() throws {
        let tiny = try LFM3ImageGrid(width: 1, height: 1)
        XCTAssertEqual([tiny.width, tiny.height, tiny.tokens], [256, 256, 64])
        let wide = try LFM3ImageGrid(width: 640, height: 320)
        XCTAssertEqual([wide.width, wide.height, wide.tokens], [640, 320, 200])
        let huge = try LFM3ImageGrid(width: 8192, height: 8192)
        XCTAssertEqual([huge.width, huge.height, huge.tokens], [4096, 4096, 16384])
        XCTAssertThrowsError(try LFM3ImageGrid(width: 0, height: 13))
        XCTAssertThrowsError(try LFM3ImageGrid(width: 201, height: 1))
    }

    func testShortlistIncludesSpecialTokensAndOptionalFrequencyRanking() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "token_freq_mix.npy")
        let fallback = try LFM3Vocabulary(variant: .text, directory: root)
        XCTAssertEqual(fallback.ranking, .bpe)
        let text = fallback.ids
        let vision = try LFM3Vocabulary(variant: .vision, directory: root).ids
        XCTAssertEqual(text.count, 49_152)
        XCTAssertEqual(vision.count, 98_304)
        XCTAssertEqual(text.suffix(140), ArraySlice(124_893...125_032))
        XCTAssertEqual(vision.suffix(138), ArraySlice(124_893...125_030))
        XCTAssertFalse(text.contains(117_323))
        let layout = "{'descr': '<f8', 'fortran_order': False, 'shape': (125033,), }"
        let header = Data([0x93]) + Data("NUMPY".utf8) + Data([1, 0, 118, 0])
            + Data((layout.padding(toLength: 117, withPad: " ", startingAt: 0) + "\n").utf8)
        var frequencies = Array(repeating: Double(0), count: 125_033)
        frequencies[117_323] = 1
        try (header + frequencies.withUnsafeBytes { Data($0) }).write(to: file)
        let bundled = try LFM3Vocabulary(variant: .text, directory: root)
        XCTAssertEqual(bundled.ranking, .frequency)
        let ranked = bundled.ids
        XCTAssertEqual(ranked.count, text.count)
        XCTAssertEqual(Set(ranked).subtracting(text), [117_323])
        XCTAssertEqual(Set(text).subtracting(ranked), [49_011])
        let external = root.appending(path: "override.npy")
        XCTAssertThrowsError(try LFM3Vocabulary(variant: .text, directory: root, frequencyTable: external))
        try FileManager.default.copyItem(at: file, to: external)
        frequencies[3] = .nan
        try (header + frequencies.withUnsafeBytes { Data($0) }).write(to: file)
        XCTAssertThrowsError(try LFM3Vocabulary(variant: .text, directory: root))
        let override = try LFM3Vocabulary(variant: .text, directory: root, frequencyTable: external)
        XCTAssertEqual(override.ranking, .frequency)
        XCTAssertEqual(override.ids, ranked)
        let rankedVision = try LFM3Vocabulary(variant: .vision, directory: root, frequencyTable: external)
        XCTAssertEqual(rankedVision.ids.count, vision.count)
        XCTAssertEqual(Set(rankedVision.ids).subtracting(vision), [117_323])
        XCTAssertEqual(rankedVision.ids.suffix(138), vision.suffix(138))
        try header.write(to: file)
        XCTAssertThrowsError(try LFM3Vocabulary(variant: .text, directory: root))
    }

    func testLiquidFrequencyShortlistsMatchReference() throws {
        guard let path = ProcessInfo.processInfo.environment["MERERUN_TEST_LFM3_FREQUENCY_TABLE"] else {
            throw XCTSkip("Set MERERUN_TEST_LFM3_FREQUENCY_TABLE to Liquid's token_freq_mix.npy")
        }
        let table = URL(fileURLWithPath: path)
        // lfm.py draft_vocab, serialized as sorted little-endian UInt32 IDs.
        let expected: [(LFM3Variant, String)] = [
            (.text, "996420732d7b1fb11b20ae2981349be27a2e02aca4631773a41884a2b6e4a6f2"),
            (.vision, "bcb0d1b4901e276e182b4a1fad9053daea49622b86cb1b8c1051e82d2737567e")
        ]
        for (variant, digest) in expected {
            let vocabulary = try LFM3Vocabulary(variant: variant, directory: table.deletingLastPathComponent(), frequencyTable: table)
            let bytes = vocabulary.ids.map { UInt32($0).littleEndian }.withUnsafeBytes { Data($0) }
            XCTAssertEqual(SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined(), digest)
        }
    }

    func testDraftAndTargetMustMatchTheVariant() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MERERUN_TEST_LFM3_ROOT"] else { throw XCTSkip("Provide a text checkpoint") }
        let root = URL(fileURLWithPath: path)
        let draft = root.appending(path: "dflash2/\(LFM3Variant.text.draftFile)")
        let target = root.appending(path: "target/\(LFM3Variant.text.targetFile)")
        XCTAssertThrowsError(try LFM3GGUF(url: draft, kind: .draft, variant: .vision))
        XCTAssertThrowsError(try LFM3GGUF(url: target, kind: .target, variant: .vision))
        XCTAssertThrowsError(try LFM3GGUF(url: draft, kind: .target, variant: .text))
        XCTAssertThrowsError(try LFM3GGUF(url: target, kind: .draft, variant: .text))
    }
}
