import Foundation
#if canImport(Vision)
import CoreVideo
import ImageIO
import Vision
#endif

extension MediaImageIO {
    /// Decode upright for object conditioning. Preserve the original straight
    /// RGBA bytes whenever the container requests no orientation transform.
    package static func decodeOriented(_ url: URL) throws -> MediaImage {
        #if canImport(Vision)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let fields = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let orientation = fields[kCGImagePropertyOrientation] as? Int, orientation != 1 else {
            return try decode(url)
        }
        let dimensions = try size(of: url)
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(dimensions.width, dimensions.height),
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            throw MediaIOError.imageDecodeFailed(url)
        }
        return try AppleMediaImageIO.mediaImage(from: cgImage)
        #else
        return try decode(url)
        #endif
    }

    /// Attach the on-device foreground instance mask as straight alpha. The
    /// source RGB is never composited against a matte or converted through YUV.
    package static func maskingForeground(_ image: MediaImage) throws -> MediaImage? {
        #if canImport(Vision)
        let source = try AppleMediaImageIO.cgImage(from: image)
        let handler = VNImageRequestHandler(cgImage: source, options: [:])
        let request = VNGenerateForegroundInstanceMaskRequest()
        try handler.perform([request])
        guard let observation = request.results?.first, !observation.allInstances.isEmpty else { return nil }
        let mask = try observation.generateScaledMaskForImage(forInstances: observation.allInstances, from: handler)
        guard CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent32Float,
              CVPixelBufferGetWidth(mask) == image.width, CVPixelBufferGetHeight(mask) == image.height,
              CVPixelBufferLockBaseAddress(mask, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(mask) else { return nil }
        let stride = CVPixelBufferGetBytesPerRow(mask)
        var result = image
        for y in 0..<image.height {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: Float.self)
            for x in 0..<image.width {
                result.rgba8[(y * image.width + x) * 4 + 3] = UInt8((min(1, max(0, row[x])) * 255).rounded())
            }
        }
        return result
        #else
        return nil
        #endif
    }
}
