@testable import StudioUI
import AppKit
import XCTest

@MainActor
final class StudioLayerCanvasTests: XCTestCase {
    func testLayerHitTestingFollowsAlphaAndTheMovedFrame() throws {
        let layer = try makeRaster { x, y in
            x == 1 && y == 0 ? [255, 0, 0, 255] : [0, 0, 0, 0]
        }
        let frame = CGRect(x: 100, y: -30, width: 40, height: 40)

        XCTAssertTrue(layer.isVisible(at: CGPoint(x: 115, y: -25), in: frame))
        XCTAssertFalse(layer.isVisible(at: CGPoint(x: 115, y: 5), in: frame))
        XCTAssertFalse(layer.isVisible(at: CGPoint(x: 15, y: 5), in: frame))
    }

    func testPNGExportUsesEditedPositionsClipsToCanvasAndPreservesAlpha() throws {
        let back = try makeRaster { x, y in
            x == 1 && y == 1 ? [0, 0, 255, 255] : [0, 0, 0, 0]
        }
        let front = try makeRaster { x, y in
            if x == 0 && y < 2 { return [255, 0, 0, 128] }
            return x == 3 && y == 0 ? [0, 255, 0, 255] : [0, 0, 0, 0]
        }
        let composition = StudioLayerComposition(pixels: CGSize(width: 4, height: 4), layers: [
            .init(id: URL(fileURLWithPath: "/back.png"), name: "Back", raster: back, offset: .zero),
            .init(id: URL(fileURLWithPath: "/front.png"), name: "Front", raster: front, offset: .init(x: 1, y: 1)),
            .init(id: URL(fileURLWithPath: "/off-canvas.png"), name: "Outside", raster: front, offset: .init(x: -4, y: -1)),
        ])

        let png = try NSBitmapImageRep(data: composition.pngData())
        let image = try XCTUnwrap(png)
        XCTAssertEqual(image.pixelsWide, 4)
        XCTAssertEqual(image.pixelsHigh, 4)
        let overlap = try XCTUnwrap(image.colorAt(x: 1, y: 1))
        XCTAssertEqual(overlap.redComponent, 0.5, accuracy: 0.02)
        XCTAssertEqual(overlap.blueComponent, 0.5, accuracy: 0.02)
        XCTAssertEqual(overlap.alphaComponent, 1)
        let translucent = try XCTUnwrap(image.colorAt(x: 1, y: 2))
        XCTAssertEqual(translucent.redComponent, 1, accuracy: 0.02)
        XCTAssertEqual(translucent.alphaComponent, 0.5, accuracy: 0.02)
        XCTAssertEqual(image.colorAt(x: 0, y: 0)?.alphaComponent, 0)
        XCTAssertEqual(image.colorAt(x: 3, y: 1)?.alphaComponent, 0)
    }

    func testPSDExportPreservesPixelLayersAndWritesVisibleMergedPreview() throws {
        let back = try makeRaster { x, y in
            x == 0 && y == 0 ? [0, 0, 255, 255] : [0, 0, 0, 0]
        }
        let front = try makeRaster { x, y in
            if x == 1 && y == 0 { return [255, 0, 0, 128] }
            return x == 3 && y == 0 ? [255, 200, 0, 255] : [0, 0, 0, 0]
        }
        let hidden = try makeRaster { _, _ in [0, 255, 0, 255] }
        let composition = StudioLayerComposition(pixels: CGSize(width: 4, height: 4), layers: [
            .init(id: URL(fileURLWithPath: "/back.png"), name: "Back", raster: back, offset: .zero),
            .init(id: URL(fileURLWithPath: "/front.png"), name: "Front", raster: front, offset: .init(x: 1, y: 1)),
            .init(id: URL(fileURLWithPath: "/hidden.png"), name: "Hidden", raster: hidden,
                  offset: .init(x: -1, y: -2), isVisible: false),
            .init(id: URL(fileURLWithPath: "/outside.png"), name: "Outside", raster: front, offset: .init(x: -6, y: -5)),
        ])
        let psd = try StudioLayerExportFormat.psd.data(for: composition)
        XCTAssertEqual(String(decoding: psd.prefix(4), as: UTF8.self), "8BPS")
        XCTAssertEqual(StudioLayerExportFormat.psd.contentType.preferredFilenameExtension, "psd")

        func word(at offset: Int) -> Int {
            psd[offset..<(offset + 4)].reduce(0) { ($0 << 8) | Int($1) }
        }
        let layerInfo = 34 + word(at: 30) + 4
        XCTAssertEqual(psd[(layerInfo + 4)..<(layerInfo + 6)], Data([0xFF, 0xFC]))
        var record = layerInfo + 6
        for (name, left, top, flag) in [("Back", 0, 0, 0), ("Front", 1, 1, 0), ("Hidden", -1, -2, 2), ("Outside", -6, -5, 0)] {
            XCTAssertEqual(Int(Int32(bitPattern: UInt32(word(at: record)))), top)
            XCTAssertEqual(Int(Int32(bitPattern: UInt32(word(at: record + 4)))), left)
            XCTAssertEqual(psd[record + 52], UInt8(flag))
            let nameStart = record + 66
            let nameLength = Int(psd[nameStart])
            XCTAssertEqual(String(decoding: psd[(nameStart + 1)...(nameStart + nameLength)], as: UTF8.self), name)
            record += 58 + word(at: record + 54)
        }
        let merged = Array(psd.suffix(64))
        XCTAssertEqual([merged[6], merged[22], merged[38], merged[54]], [255, 127, 127, 128])
        XCTAssertEqual(merged[48], 255)
        XCTAssertEqual(merged[52], 0)
    }

    private func makeRaster(_ pixelAt: (Int, Int) -> [UInt]) throws -> StudioLayerRaster {
        let bitmap = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: 4, pixelsHigh: 4, bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bitmapFormat: .alphaNonpremultiplied, bytesPerRow: 0, bitsPerPixel: 0
        ))
        for y in 0..<4 {
            for x in 0..<4 {
                var pixel = pixelAt(x, y)
                bitmap.setPixel(&pixel, atX: x, y: y)
            }
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
        defer { try? FileManager.default.removeItem(at: url) }
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: url)
        return try XCTUnwrap(StudioLayerRaster(url))
    }
}
