@testable import MediaIO
@testable import MereRun3D
import XCTest
#if canImport(Vision)
import ImageIO
import UniformTypeIdentifiers
#endif

final class FLiToPreprocessorTests: XCTestCase {
    #if canImport(Vision)
    func testPhoneImageOrientationIsAppliedBeforeSelectingTheForeground() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).tiff")
        defer { try? FileManager.default.removeItem(at: url) }
        let source = try MediaImage(width: 3, height: 2, rgba8: [
            255, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 255,
            0, 0, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255,
        ])
        let file = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.tiff.identifier as CFString, 1, nil))
        let orientation = [kCGImagePropertyOrientation: CGImagePropertyOrientation.right.rawValue]
        CGImageDestinationAddImage(file, try AppleMediaImageIO.cgImage(from: source), orientation as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(file))
        let upright = try MediaImageIO.decodeOriented(url)
        XCTAssertEqual(upright.width, 2)
        XCTAssertEqual(upright.height, 3)
        XCTAssertEqual(Array(upright.rgba8.prefix(8)), [0, 0, 255, 255, 255, 0, 0, 255])
        XCTAssertEqual(Array(upright.rgba8.suffix(8)), [255, 255, 255, 255, 0, 255, 0, 255])
    }
    #endif

    func testTinyMasksIncludeTheCenterAndPositiveEdgesOfTheCrop() throws {
        for width in 2...8 {
            for x in (width / 2)..<width {
                var bytes = [UInt8](repeating: 0, count: width * width * 4)
                bytes[(x * width + x) * 4 + 3] = 255
                let image = try MediaImage(width: width, height: width, rgba8: bytes)
                let box = try FLiToPreprocessor.crop(image, alreadyFramed: false)
                XCTAssertTrue((box.x..<(box.x + box.side)).contains(x))
                XCTAssertTrue((box.y..<(box.y + box.side)).contains(x))
            }
        }
    }

    func testCropKeepsOpticalAxisAndCanPadBeyondTheSource() throws {
        var bytes = [UInt8](repeating: 0, count: 16 * 10 * 4)
        bytes[(5 * 16 + 5) * 4 + 3] = 255
        bytes[(5 * 16 + 12) * 4 + 3] = 205
        bytes[3] = 204
        var image = try MediaImage(width: 16, height: 10, rgba8: bytes)
        XCTAssertEqual(try FLiToPreprocessor.crop(image, alreadyFramed: false), .init(x: 3, y: 0, side: 10))
        image.rgba8[3] = 205
        XCTAssertEqual(try FLiToPreprocessor.crop(image, alreadyFramed: false), .init(x: -2, y: -5, side: 20))
        XCTAssertEqual(try FLiToPreprocessor.crop(image, alreadyFramed: true), .init(x: 0, y: -3, side: 16))
    }

    func testResamplingUsesAlphaWeightedCoverageAndStraightPreview() throws {
        let image = try MediaImage(width: 2, height: 2, rgba8: [
            255, 0, 0, 255, 0, 0, 255, 0,
            0, 255, 0, 128, 0, 0, 255, 0,
        ])
        let down = try FLiToPreprocessor.resize(image, crop: .init(x: 0, y: 0, side: 2), framing: .alpha, size: 1)
        XCTAssertEqual(down.premultipliedRGBA[0], 0.25, accuracy: 1e-6)
        XCTAssertEqual(down.premultipliedRGBA[1], 32 / Float(255), accuracy: 1e-6)
        XCTAssertEqual(down.premultipliedRGBA[2], 0)
        XCTAssertEqual(down.premultipliedRGBA[3], 383 / Float(1_020), accuracy: 1e-6)
        XCTAssertEqual(down.preview.rgba8, [170, 85, 0, 96])
        let up = try FLiToPreprocessor.resize(image, crop: .init(x: 0, y: 0, side: 2), framing: .alpha, size: 3)
        let center = Array(up.preview.rgba8[16..<20])
        XCTAssertEqual(center, down.preview.rgba8)
        XCTAssertEqual(Array(up.preview.rgba8[8..<12]), [0, 0, 0, 0])
    }

    func testOpaquePhotoAndProvidedMasksTakeDistinctPaths() throws {
        let source = try MediaImage(width: 4, height: 2, rgba8: [UInt8](repeating: 255, count: 32))
        var masked = source
        masked.rgba8[3] = 0
        let opaque = try FLiToPreprocessor.prepare(source, alreadyFramed: false) { _ in masked }
        XCTAssertEqual(opaque.framing, .vision)
        let alpha = try FLiToPreprocessor.prepare(masked, alreadyFramed: false) { _ in
            XCTFail("A supplied mask must skip Vision")
            return nil
        }
        XCTAssertEqual(alpha.framing, .alpha)
        XCTAssertEqual(alpha.preview, opaque.preview)
        let supplied = try FLiToPreprocessor.prepare(source, alreadyFramed: true) { _ in
            XCTFail("Explicit framing must skip Vision")
            return nil
        }
        XCTAssertEqual(supplied.framing, .supplied)
        XCTAssertEqual(supplied.preview.width, 518)
        XCTAssertEqual(supplied.preview.height, 518)
        XCTAssertEqual(supplied.preview.rgba8[3], 0)
        XCTAssertEqual(supplied.preview.rgba8[259 * 518 * 4 + 3], 255)
        XCTAssertThrowsError(try FLiToPreprocessor.prepare(source, alreadyFramed: false) { _ in nil })
    }

    func testNoVisibleObjectFailsInBothFramingModes() throws {
        let image = try MediaImage(width: 2, height: 2, rgba8: [UInt8](repeating: 0, count: 16))
        for framed in [true, false] {
            XCTAssertThrowsError(try FLiToPreprocessor.prepare(image, alreadyFramed: framed))
        }
    }
}
