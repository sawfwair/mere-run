#if canImport(AVFoundation) && canImport(CoreGraphics)
import AVFoundation
import CoreGraphics
import Foundation

/// Streams individual images from the video timeline without writing intermediate files.
package final class AppleVideoSecondFrames {
    private let generator: AVAssetImageGenerator
    private let start: CMTime
    package let count: Int

    package init(url: URL) async throws {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw MediaIOError.videoOperationFailed("Video track missing in asset: \(url.path)")
        }
        let range = try await track.load(.timeRange)
        let duration = range.duration.seconds
        guard duration.isFinite, duration > 0, duration < Double(Int32.max) else {
            throw MediaIOError.videoOperationFailed("Video duration is out of range.")
        }
        start = range.start
        count = Int(duration.rounded(.up))
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        self.generator = generator
    }

    package func frame(at second: Int) async throws -> MediaImage {
        let time = start + CMTime(value: Int64(second), timescale: 1)
        let (image, _) = try await generator.image(at: time)
        return try AppleMediaImageIO.mediaImage(from: image)
    }
}
#endif
