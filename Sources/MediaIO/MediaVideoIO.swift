import Foundation
#if os(Linux)
import Glibc
#endif

public enum MediaVideoSamplingStrategy: Sendable {
    case fullTimeline
    /// Sample at the requested rate, then uniformly subsample that sequence if capped.
    case frameRate
    /// Decode the first frame at or after each target timestamp, including variable-rate sources.
    case timestampFirstAtOrAfter
}

enum MediaVideoSamplingIndices {
    static func frameRate(sourceCount: Int, sourceFPS: Double, duration: Double,
                          targetFPS: Double, maximumFrames: Int) -> [Int] {
        let sampledCount = max(1, Int(duration * targetFPS))
        let count = min(sampledCount, maximumFrames)
        return (0..<count).map { index in
            let sample = sampledCount <= maximumFrames ? index
                : Int(Double(index) * Double(sampledCount - 1) / Double(max(count - 1, 1)))
            return min(sourceCount - 1, Int(Double(sample) * sourceFPS / targetFPS))
        }
    }
}

struct ResolvedMediaVideoFrameRate: Sendable, Equatable {
    let framesPerSecond: Double
    let frameDurationValue: Int64
    let timeScale: Int32
}

enum MediaVideoFrameRateResolver {
    static let minimumFramesPerSecond = 1.0

    /// Resolves metadata and caller-supplied frame rates before any integer
    /// conversion. Non-positive metadata may use an explicit positive fallback;
    /// non-finite values are always rejected instead of being silently hidden.
    static func resolve(
        _ candidateFPS: Double,
        fallbackFPS: Double? = nil
    ) throws -> ResolvedMediaVideoFrameRate {
        guard candidateFPS.isFinite else {
            throw MediaIOError.invalidVideoFrameRate(candidateFPS)
        }

        let selectedFPS: Double
        if candidateFPS > 0 {
            selectedFPS = candidateFPS
        } else if let fallbackFPS {
            guard fallbackFPS.isFinite, fallbackFPS > 0 else {
                throw MediaIOError.invalidVideoFrameRate(fallbackFPS)
            }
            selectedFPS = fallbackFPS
        } else {
            throw MediaIOError.invalidVideoFrameRate(candidateFPS)
        }

        let framesPerSecond = max(minimumFramesPerSecond, selectedFPS)
        let roundedFPS = framesPerSecond.rounded()
        guard roundedFPS >= 1,
              roundedFPS <= Double(Int32.max) else {
            throw MediaIOError.invalidVideoFrameRate(framesPerSecond)
        }

        let frameDurationValue: Int64
        let timeScale: Int32
        if abs(framesPerSecond - roundedFPS) < 1e-9 || framesPerSecond > 1_000_000 {
            frameDurationValue = 1
            timeScale = Int32(roundedFPS)
        } else if let ntscBase = [24, 30, 60, 120].first(where: {
            abs(framesPerSecond - Double($0) * 1_000 / 1_001) < 0.001
        }) {
            frameDurationValue = 1_001
            timeScale = Int32(ntscBase * 1_000)
        } else {
            let precision: Int32 = 1_000_000
            frameDurationValue = max(1, Int64((Double(precision) / framesPerSecond).rounded()))
            timeScale = precision
        }

        return ResolvedMediaVideoFrameRate(
            framesPerSecond: framesPerSecond,
            frameDurationValue: frameDurationValue,
            timeScale: timeScale
        )
    }
}

public struct MediaVideoDecodeLimits: Sendable, Equatable {
    public let maximumPixelCountPerFrame: Int
    public let maximumAggregatePixelCount: Int

    public init(
        maximumPixelCountPerFrame: Int,
        maximumAggregatePixelCount: Int
    ) {
        self.maximumPixelCountPerFrame = maximumPixelCountPerFrame
        self.maximumAggregatePixelCount = maximumAggregatePixelCount
    }
}

public enum MediaVideoIO {
    public typealias BGRAFrameProvider = (_ frameIndex: Int) throws -> [UInt8]

    public static func writeMP4(
        rgb24: [UInt8],
        width: Int,
        height: Int,
        frameCount: Int,
        fps: Int,
        to outputURL: URL
    ) throws {
        #if canImport(AVFoundation)
        do {
            try FFmpegMediaIO.writeMP4(
                rgb24: rgb24,
                width: width,
                height: height,
                frameCount: frameCount,
                fps: fps,
                to: outputURL
            )
            return
        } catch MediaIOError.missingTool where ProcessInfo.processInfo.environment["MERERUN_FFMPEG"] == nil {
            // Fall back to the native writer on macOS machines without ffmpeg.
        }
        try AppleMediaVideoIO.writeMP4(
            rgb24: rgb24,
            width: width,
            height: height,
            frameCount: frameCount,
            fps: fps,
            to: outputURL
        )
        #else
        try FFmpegMediaIO.writeMP4(
            rgb24: rgb24,
            width: width,
            height: height,
            frameCount: frameCount,
            fps: fps,
            to: outputURL
        )
        #endif
    }

    /// Writes an MP4 from one BGRA frame at a time. The provider is called in
    /// ascending frame order and may reuse its backing storage after it
    /// returns. This keeps long generated videos out of one monolithic host
    /// buffer and lets producers overlap the next device transfer with encode.
    public static func writeMP4(
        bgra32FrameAt frameProvider: BGRAFrameProvider,
        width: Int,
        height: Int,
        frameCount: Int,
        fps: Int,
        to outputURL: URL
    ) throws {
        try writeMP4(
            bgra32FrameAt: frameProvider,
            width: width,
            height: height,
            frameCount: frameCount,
            fps: Double(fps),
            to: outputURL
        )
    }

    /// Double-precision variant used by model pipelines whose temporal RoPE
    /// and audio duration depend on fractional container rates such as 23.976.
    public static func writeMP4(
        bgra32FrameAt frameProvider: BGRAFrameProvider,
        width: Int,
        height: Int,
        frameCount: Int,
        fps: Double,
        to outputURL: URL
    ) throws {
        try writeMP4(
            bgra32FrameAt: frameProvider, width: width, height: height,
            frameCount: frameCount, fps: fps, to: outputURL, forPassthrough: false
        )
    }

    package static func writeMP4(
        bgra32FrameAt frameProvider: BGRAFrameProvider,
        width: Int,
        height: Int,
        frameCount: Int,
        fps: Double,
        to outputURL: URL,
        forPassthrough: Bool
    ) throws {
        #if canImport(AVFoundation)
        do {
            try FFmpegMediaIO.writeMP4(
                bgra32FrameAt: frameProvider,
                width: width,
                height: height,
                frameCount: frameCount,
                fps: fps,
                to: outputURL
            )
            return
        } catch MediaIOError.missingTool where ProcessInfo.processInfo.environment["MERERUN_FFMPEG"] == nil {
            // Preserve the existing backend policy: use native AVFoundation
            // only when ffmpeg was not explicitly configured and is absent.
        }
        try AppleMediaVideoIO.writeMP4(
            bgra32FrameAt: frameProvider,
            width: width,
            height: height,
            frameCount: frameCount,
            fps: fps,
            to: outputURL,
            forPassthrough: forPassthrough
        )
        #else
        try FFmpegMediaIO.writeMP4(
            bgra32FrameAt: frameProvider,
            width: width,
            height: height,
            frameCount: frameCount,
            fps: fps,
            to: outputURL
        )
        #endif
    }

    public static func mux(
        videoURL: URL,
        audioURL: URL,
        outputURL: URL,
        audioBitRate: Int? = nil
    ) throws {
        #if canImport(AVFoundation)
        if let audioBitRate {
            do {
                try FFmpegMediaIO.mux(
                    videoURL: videoURL,
                    audioURL: audioURL,
                    outputURL: outputURL,
                    audioBitRate: audioBitRate
                )
                return
            } catch MediaIOError.missingTool where ProcessInfo.processInfo.environment["MERERUN_FFMPEG"] == nil {
                // Fall back to the native muxer on macOS machines without ffmpeg.
            }
        }
        try AppleMediaVideoIO.mux(videoURL: videoURL, audioURL: audioURL, outputURL: outputURL)
        #else
        try FFmpegMediaIO.mux(
            videoURL: videoURL,
            audioURL: audioURL,
            outputURL: outputURL,
            audioBitRate: audioBitRate
        )
        #endif
    }

    /// Combine the rendered picture with the original first audio track. Never
    /// encode, pad, or trim that track, even when its duration differs from the video.
    package static func muxCopyingAudio(videoURL: URL, audioURL: URL, outputURL: URL) async throws {
        let directory = outputURL.deletingLastPathComponent()
        let files = FileManager.default
        try files.createDirectory(at: directory, withIntermediateDirectories: true)
        // Publish only a completed movie. The output can also be the input file.
        let staged = directory.appendingPathComponent(".mererun-mux-\(UUID().uuidString)")
            .appendingPathExtension(outputURL.pathExtension)
        defer { try? files.removeItem(at: staged) }
        do {
            #if os(macOS)
            // Match writeMP4's backend selection, including explicit tool overrides.
            do {
                try FFmpegMediaIO.muxCopyingAudio(videoURL: videoURL, audioURL: audioURL, outputURL: staged)
            } catch MediaIOError.missingTool where ProcessInfo.processInfo.environment["MERERUN_FFMPEG"] == nil
                && ProcessInfo.processInfo.environment["MERERUN_FFPROBE"] == nil {
                try await AppleMediaVideoIO.muxCopyingAudio(videoURL: videoURL, audioURL: audioURL, outputURL: staged)
            }
            #elseif canImport(AVFoundation)
            try await AppleMediaVideoIO.muxCopyingAudio(videoURL: videoURL, audioURL: audioURL, outputURL: staged)
            #else
            try FFmpegMediaIO.muxCopyingAudio(videoURL: videoURL, audioURL: audioURL, outputURL: staged)
            #endif
        } catch let error as CancellationError {
            throw error
        } catch {
            let reason = if case MediaIOError.videoOperationFailed(let details) = error {
                details
            } else {
                error.localizedDescription
            }
            throw MediaIOError.videoOperationFailed(
                "Could not copy the source audio track unchanged to \(outputURL.lastPathComponent). \(reason)"
            )
        }
        try Task.checkCancellation()
        guard rename(staged.path, outputURL.path) == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
    }

    public static func extractFrames(
        from videoURL: URL,
        into outputDirectoryURL: URL,
        endFrame: Int? = nil,
        decodeLimits: MediaVideoDecodeLimits? = nil,
        validateDecodedSequence: ((Int, Int, Int) throws -> Void)? = nil
    ) throws -> VideoFrameSequence {
        #if canImport(AVFoundation) && canImport(CoreGraphics)
        try AppleMediaVideoIO.extractFrames(
            from: videoURL,
            into: outputDirectoryURL,
            endFrame: endFrame,
            validateDecodedSequence: validateDecodedSequence
        )
        #else
        try FFmpegMediaIO.extractFrames(
            from: videoURL,
            into: outputDirectoryURL,
            endFrame: endFrame,
            decodeLimits: decodeLimits,
            validateDecodedSequence: validateDecodedSequence
        )
        #endif
    }

    /// Samples frames across the full source timeline. This is intentionally
    /// distinct from `extractFrames(endFrame:)`, which decodes a contiguous
    /// prefix and is unsuitable for long-form understanding models.
    public static func sampleFrames(
        from videoURL: URL,
        into outputDirectoryURL: URL,
        framesPerSecond: Double,
        maximumFrames: Int,
        strategy: MediaVideoSamplingStrategy = .fullTimeline
    ) throws -> VideoFrameSequence {
        guard framesPerSecond.isFinite,
              framesPerSecond > 0,
              maximumFrames > 0 else {
            throw MediaIOError.videoOperationFailed(
                "Video sampling requires a positive finite rate and frame limit."
            )
        }
        #if canImport(AVFoundation) && canImport(CoreGraphics)
        return try AppleMediaVideoIO.sampleFrames(
            from: videoURL,
            into: outputDirectoryURL,
            framesPerSecond: framesPerSecond,
            maximumFrames: maximumFrames,
            strategy: strategy
        )
        #else
        return try FFmpegMediaIO.sampleFrames(
            from: videoURL,
            into: outputDirectoryURL,
            framesPerSecond: framesPerSecond,
            maximumFrames: maximumFrames,
            strategy: strategy
        )
        #endif
    }

    public static func writeVideo(frameURLs: [URL], fps: Double, to outputURL: URL) throws {
        #if canImport(AVFoundation) && canImport(CoreGraphics)
        try AppleMediaVideoIO.writeVideo(frameURLs: frameURLs, fps: fps, to: outputURL)
        #else
        try FFmpegMediaIO.writeVideo(frameURLs: frameURLs, fps: fps, to: outputURL)
        #endif
    }

    /// Writes a categorical color video without 4:2:0 chroma subsampling.
    /// SCAIL-2 masks use RGB channels as discrete labels, so ordinary H.264
    /// output is not an acceptable interchange format for these artifacts.
    public static func writePaletteVideo(frameURLs: [URL], fps: Double, to outputURL: URL) throws {
        #if canImport(AVFoundation) && canImport(CoreGraphics)
        try AppleMediaVideoIO.writePaletteVideo(frameURLs: frameURLs, fps: fps, to: outputURL)
        #else
        try FFmpegMediaIO.writePaletteVideo(frameURLs: frameURLs, fps: fps, to: outputURL)
        #endif
    }

    public static func hasAudioTrack(_ url: URL) -> Bool {
        #if canImport(AVFoundation)
        AppleMediaVideoIO.hasAudioTrack(url)
        #else
        FFmpegMediaIO.hasAudioTrack(url)
        #endif
    }
}
