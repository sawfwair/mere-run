#if !os(iOS)
import Foundation
import MediaIO
import MereRunUnlimitedSVGModel
import MLX
#if canImport(ImageIO)
import ImageIO
#endif

enum UnlimitedSVGImage {
    static func prepare(_ url: URL) throws -> MLXArray {
        let decoded = try MediaImageIO.decodeWithPillowJPEG(url)
        let flattened = try opaqueImage(decoded, orientation: orientation(of: url))
        return try UnlimitedOCRImage.letterbox(flattened, size: UnlimitedSVGCheckpoint.imageSize)
    }

    private static func orientation(of url: URL) -> Int {
        #if canImport(ImageIO)
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil),
           let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let orientation = properties[kCGImagePropertyOrientation] as? Int {
            return orientation
        }
        #endif
        return 1
    }

    static func opaqueImage(_ image: MediaImage, orientation: Int) throws -> MediaImage {
        let w = image.width
        let h = image.height
        // Map output pixels to the decoded raster using the EXIF orientation.
        let start: Int
        let stepX: Int
        let stepY: Int
        switch orientation {
        case 2: (start, stepX, stepY) = (w - 1, -1, w)
        case 3: (start, stepX, stepY) = (w * h - 1, -1, -w)
        case 4: (start, stepX, stepY) = ((h - 1) * w, 1, -w)
        case 5: (start, stepX, stepY) = (0, w, 1)
        case 6: (start, stepX, stepY) = ((h - 1) * w, -w, 1)
        case 7: (start, stepX, stepY) = (w * h - 1, -w, -1)
        case 8: (start, stepX, stepY) = (w - 1, w, -1)
        default: (start, stepX, stepY) = (0, 1, w)
        }
        let transposed = (5...8).contains(orientation)
        let width = transposed ? h : w
        let height = transposed ? w : h
        var rgba = [UInt8](repeating: 255, count: image.rgba8.count)
        for y in 0..<height {
            for x in 0..<width {
                let source = (start + x * stepX + y * stepY) * 4
                let target = (y * width + x) * 4
                let alpha = Int(image.rgba8[source + 3])
                for channel in 0..<3 {
                    let value = Int(image.rgba8[source + channel])
                    rgba[target + channel] = UInt8((value * alpha + 255 * (255 - alpha) + 127) / 255)
                }
            }
        }
        return try MediaImage(width: width, height: height, rgba8: rgba)
    }
}
#endif
