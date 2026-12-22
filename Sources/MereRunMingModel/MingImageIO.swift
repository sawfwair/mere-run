#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

public enum MingImageIO {
    public struct RGBA: Sendable {
        public let pixels: [UInt8]       // interleaved RGBA8, straight alpha, tightly packed
        public let width: Int
        public let height: Int
    }

    static func straightRGBA(at url: URL) throws -> RGBA {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw MingError.config("Cannot read image at \(url.path).")
        }
        return try straightRGBA(image)
    }

    /// Any CGImage → straight RGBA8 in the image's OWN RGB space (no colour conversion, as Pillow). Gray and
    /// indexed sources expand to RGB; a premultiplied source is un-premultiplied by vImage.
    static func straightRGBA(_ cg: CGImage) throws -> RGBA {
        let own = cg.colorSpace
        let space: CGColorSpace
        if let own, own.model == .rgb { space = own }
        else if let own, own.model == .indexed, let base = own.baseColorSpace, base.model == .rgb { space = base }
        else { space = CGColorSpace(name: CGColorSpace.sRGB)! }
        guard let format = vImage_CGImageFormat(bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: space,
                                                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                                renderingIntent: .defaultIntent)
        else { throw MingError.config("Cannot decode input as RGBA.") }
        let buffer = try vImage_Buffer(cgImage: cg, format: format)
        defer { buffer.free() }
        let (w, h) = (Int(buffer.width), Int(buffer.height))
        var out = [UInt8](repeating: 0, count: w * h * 4)
        let base = buffer.data.assumingMemoryBound(to: UInt8.self)
        out.withUnsafeMutableBytes { dst in
            for y in 0..<h {
                memcpy(dst.baseAddress! + y * w * 4, base + y * buffer.rowBytes, w * 4)
            }
        }
        return RGBA(pixels: out, width: w, height: h)
    }

    /// Straight-alpha RGBA8 → PNG (the canonical serialized artifact, C3).
    public static func encodePNG(rgba: [UInt8], width: Int, height: Int) throws -> Data {
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw MingError.config("Cannot encode RGBA PNG.") }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)
        else { throw MingError.config("Cannot encode RGBA PNG.") }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw MingError.config("Cannot encode RGBA PNG.") }
        return out as Data
    }

}
#endif
