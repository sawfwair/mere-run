import ArgumentParser
import Foundation
#if canImport(AVFoundation)
import AVFoundation

final class ACEMusicPlayback: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let pending = DispatchGroup()
    private let format: AVAudioFormat

    init() throws {
        guard let stereo = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 2, interleaved: false) else {
            throw ValidationError("Could not prepare stereo playback.")
        }
        format = stereo
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        try engine.start()
        player.play()
    }

    deinit { player.stop(); engine.stop() }

    func append(_ samples: [Float]) throws {
        let count = samples.count / 2
        guard count > 0 else { return }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let channels = buffer.floatChannelData else {
            throw ValidationError("Could not allocate a playback buffer.")
        }
        buffer.frameLength = AVAudioFrameCount(count)
        for index in 0..<count {
            channels[0][index] = samples[2 * index]
            channels[1][index] = samples[2 * index + 1]
        }
        pending.enter()
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [pending] _ in pending.leave() }
    }

    func drain() async {
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                pending.notify(queue: .global()) { continuation.resume() }
            }
        } onCancel: { player.stop() }
    }
}
#else
final class ACEMusicPlayback: Sendable {
    init() throws { throw ValidationError("Live playback requires AVFoundation.") }
    func append(_ samples: [Float]) throws {}
    func drain() async {}
}
#endif
