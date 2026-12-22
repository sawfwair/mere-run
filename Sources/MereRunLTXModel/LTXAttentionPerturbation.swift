import Foundation
import MLX
import MLXFast
import MLXNN

/// Lifetime is one evaluation of the denoiser at one sigma, including its
/// guidance branches. A Res2s midpoint or a new step always gets a new instance.
package final class LTXGuidanceStep {
    typealias Hidden = (video: MLXArray, audio: MLXArray)
    typealias Modulation = (adaln: MLXArray, embedded: MLXArray, cross: MLXArray)

    let perturbation: LTXAudioToVideoPerturbation
    let split: Int?
    private var prefix: (videoContext: MLXArray, audioContext: MLXArray, hidden: Hidden)?
    var modulation: Modulation?

    static func isUniform(_ timesteps: MLXArray) -> Bool {
        timesteps.ndim == 2 && timesteps.dim(0) == 1 && timesteps.dim(1) >= 1_024
            && MLX.all(timesteps .== timesteps[0..., 0..<1]).item(Bool.self)
    }

    package init(perturbation: LTXAudioToVideoPerturbation) {
        self.perturbation = perturbation
        // Both streams affect each other. Stop at the earliest differing block in either stream.
        let first = perturbation.skippedVideoSelfAttentionBlocks
            .union(perturbation.skippedAudioSelfAttentionBlocks).filter { $0 >= 0 }.min()
        if perturbation.skipsAudioToVideoCrossAttention || perturbation.skipsVideoToAudioCrossAttention {
            split = nil
        } else {
            split = first == 0 ? nil : first
        }
    }

    func capture(videoContext: MLXArray, audioContext: MLXArray, hidden: Hidden) {
        // The positive pass precedes the unconditional pass, which also has no perturbation.
        if prefix == nil { prefix = (videoContext, audioContext, hidden) }
    }

    func resume(
        for branch: LTXAudioToVideoPerturbation, videoContext: MLXArray, audioContext: MLXArray
    ) -> (index: Int, hidden: Hidden)? {
        guard let split, branch == perturbation, let prefix,
              prefix.videoContext === videoContext, prefix.audioContext === audioContext else { return nil }
        return (split, prefix.hidden)
    }
}

package struct LTXAudioToVideoPerturbation: Sendable, Hashable {
    package var skippedVideoSelfAttentionBlocks: Set<Int> = []
    package var skippedAudioSelfAttentionBlocks: Set<Int> = []
    package var skipsAudioToVideoCrossAttention = false
    package var skipsVideoToAudioCrossAttention = false

    package static let none = LTXAudioToVideoPerturbation()

    package static func spatioTemporal(blocks: Set<Int>) -> Self {
        Self(skippedVideoSelfAttentionBlocks: blocks)
    }

    package static func spatioTemporal(videoBlocks: Set<Int>, audioBlocks: Set<Int>) -> Self {
        Self(
            skippedVideoSelfAttentionBlocks: videoBlocks,
            skippedAudioSelfAttentionBlocks: audioBlocks
        )
    }

    package static let isolatedModalities = LTXAudioToVideoPerturbation(
        skipsAudioToVideoCrossAttention: true,
        skipsVideoToAudioCrossAttention: true
    )
}
