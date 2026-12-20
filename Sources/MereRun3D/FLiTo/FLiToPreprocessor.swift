import Foundation
import MediaIO

public enum FLiToFraming: String, Sendable, Codable {
    case alpha
    case vision
    case supplied
}

struct FLiToInput {
    let framing: FLiToFraming
    let preview: MediaImage
    let premultipliedRGBA: [Float]
}

enum FLiToPreprocessor {
    static let resolution = 518

    struct Crop: Equatable {
        let x: Int
        let y: Int
        let side: Int
    }

    static func prepare(
        _ source: MediaImage, alreadyFramed: Bool,
        foreground: (MediaImage) throws -> MediaImage? = MediaImageIO.maskingForeground
    ) throws -> FLiToInput {
        let image: MediaImage
        let framing: FLiToFraming
        if alreadyFramed {
            image = source
            framing = .supplied
        } else if stride(from: 3, to: source.rgba8.count, by: 4).contains(where: { source.rgba8[$0] < 255 }) {
            image = source
            framing = .alpha
        } else {
            guard let masked = try foreground(source) else {
                throw FLiToError.invalidInput(
                    "No foreground detected. Supply a transparent object image or use --already-framed."
                )
            }
            image = masked
            framing = .vision
        }
        let box = try crop(image, alreadyFramed: alreadyFramed)
        return try resize(image, crop: box, framing: framing, size: resolution)
    }

    static func crop(_ image: MediaImage, alreadyFramed: Bool) throws -> Crop {
        let width = image.width
        let height = image.height
        if alreadyFramed {
            let side = max(width, height)
            return Crop(x: (width - side) / 2, y: (height - side) / 2, side: side)
        }
        // Keep the optical axis fixed. Twice the farthest foreground pixel's
        // distance from the center gives the square's extent before padding.
        var extent = -1
        for y in 0..<height {
            for x in 0..<width where image.rgba8[(y * width + x) * 4 + 3] > 204 {
                extent = max(extent, abs(2 * x - width), abs(2 * y - height))
            }
        }
        guard extent >= 0 else {
            throw FLiToError.invalidInput("No object with alpha above 80% was found. Check the input mask.")
        }
        // For tiny masks the usual 80% fill can round away all the padding.
        // Keep the outermost pixel inside the half-open crop on both axes.
        let side = max(extent + 2, extent * 5 / 4)
        return Crop(x: (width - side) / 2, y: (height - side) / 2, side: side)
    }

    /// Area sampling in premultiplied color prevents invisible pixels from
    /// bleeding into the subject. Coverage outside the source is transparent.
    /// Compute the two axes separately without allocating the padded square.
    static func resize(_ image: MediaImage, crop: Crop, framing: FLiToFraming, size: Int) throws -> FLiToInput {
        let columns = coverage(origin: crop.x, side: crop.side, limit: image.width, size: size)
        let rows = coverage(origin: crop.y, side: crop.side, limit: image.height, size: size)
        var pixels = [Float]()
        var preview = [UInt8]()
        pixels.reserveCapacity(size * size * 4)
        preview.reserveCapacity(size * size * 4)
        var visible = false
        for row in rows {
            try Task.checkCancellation()
            for column in columns {
                var pixel = SIMD4<Float>.zero
                for (y, wy) in row {
                    for (x, wx) in column {
                        let i = (y * image.width + x) * 4
                        let rgba = SIMD4<Float>(
                            Float(image.rgba8[i]), Float(image.rgba8[i + 1]), Float(image.rgba8[i + 2]), 255
                        )
                        pixel += rgba * (wx * wy * Float(image.rgba8[i + 3]) / (255 * 255))
                    }
                }
                let alpha = min(pixel.w, 1)
                if alpha >= 1 / Float(255) { visible = true }
                for channel in 0..<3 {
                    let value = alpha >= 1 / Float(255) ? min(pixel[channel], alpha) : 0
                    pixels.append(value)
                    preview.append(alpha > 0 ? UInt8(clamping: Int((255 * value / alpha).rounded())) : 0)
                }
                pixels.append(alpha)
                preview.append(UInt8((255 * alpha).rounded()))
            }
        }
        guard visible else { throw FLiToError.invalidInput("The framed image is fully transparent.") }
        return try FLiToInput(
            framing: framing, preview: MediaImage(width: size, height: size, rgba8: preview),
            premultipliedRGBA: pixels
        )
    }

    private static func coverage(origin: Int, side: Int, limit: Int, size: Int) -> [[(Int, Float)]] {
        (0..<size).map { index in
            let lower = index * side
            let upper = lower + side
            let range = (lower / size)...((upper - 1) / size)
            return range.compactMap { source in
                let pixel = source + origin
                guard (0..<limit).contains(pixel) else { return nil }
                let overlap = min(upper, (source + 1) * size) - max(lower, source * size)
                return (pixel, Float(overlap) / Float(side))
            }
        }
    }
}
