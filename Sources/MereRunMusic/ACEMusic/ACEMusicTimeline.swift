import MLX

struct ACEMusicTimeline {
    private(set) var latents = MLXArray.zeros([0, ACEMusicDecoder.latentChannels])
    private(set) var samples: [Float] = []
    private(set) var emitted = 0
    static let samplesPerFrame = ACEMusicDecoder.samplesPerFrame * 2

    mutating func seed(latent: MLXArray, pcm: [Float], frames: Int) {
        latents = latent
        samples = Array(pcm.prefix(frames * Self.samplesPerFrame))
    }

    mutating func accept(frames: Range<Int>, latent: MLXArray, pcm: [Float]) {
        ACEMusicGeneration.merge(pcm, into: &samples, start: frames.lowerBound * Self.samplesPerFrame)
        latents = concatenated([latents[0..<frames.lowerBound, 0...], latent], axis: 0)
        eval(latents)
    }

    mutating func emit(through frame: Int, onAudio: ([Float]) throws -> Void) rethrows {
        let end = min(frame * Self.samplesPerFrame, samples.count)
        guard end > emitted else { return }
        try onAudio(Array(samples[emitted..<end]))
        emitted = end
    }

    mutating func retainRetakeAudio(_ original: [Float], cut: Int) {
        let boundary = cut * Self.samplesPerFrame
        let end = min(samples.count, original.count)
        guard boundary < end else { return }
        for index in 0..<boundary { samples[index] = original[index] }
        let fade = (end - boundary) / 2
        for index in boundary..<end {
            let weight = fade > 1 ? Float((index - boundary) / 2) / Float(fade - 1) : 0
            samples[index] = (1 - weight) * original[index] + weight * samples[index]
        }
    }
}
