import AudioCodecs
import MereRunCore
import Foundation
import MediaIO
import MLX
import MLXFast
import MLXNN

func predictFrozenLTX25AudioVideoDenoised(
    videoState: LTX25VideoTokenState,
    flatAudio: MLXArray,
    videoTimesteps: MLXArray,
    audioTimesteps: MLXArray,
    videoSigma: MLXArray,
    audioSigma: MLXArray,
    videoContext: MLXArray,
    audioContext: MLXArray,
    videoRope: LTXRope,
    audioRope: LTXRope,
    videoCrossRope: LTXRope,
    audioCrossRope: LTXRope,
    transformer: any LTXUnifiedAVTransformerRuntime,
    perturbation: LTXAudioToVideoPerturbation,
    guidanceStep: LTXGuidanceStep? = nil
) -> MLXArray {
    let output = transformer.forward(
        videoLatent: videoState.latent,
        videoKeyframesMask: videoState.keyframesMask,
        videoAttentionMask: videoState.attentionMask,
        audioLatent: flatAudio,
        timestep: videoSigma,
        videoTimesteps: videoTimesteps,
        audioTimesteps: audioTimesteps,
        videoContext: videoContext,
        audioContext: audioContext,
        videoRope: videoRope,
        audioRope: audioRope,
        videoCrossRope: videoCrossRope,
        audioCrossRope: audioCrossRope,
        audioSigma: audioSigma,
        perturbation: perturbation,
        guidanceStep: guidanceStep
    )
    let denoised = (
        videoState.latent.asType(.float32)
            - videoTimesteps.expandedDimensions(axis: 2).asType(.float32)
                * output.videoVelocity.asType(.float32)
    ).asType(videoState.latent.dtype)
    MLX.eval(denoised)
    return denoised
}

func denoiseFrozenLTX25AudioVideoTokenLoop(
    videoState: LTX25VideoTokenState,
    audioLatents: MLXArray,
    videoRope: LTXRope,
    audioRope: LTXRope,
    videoCrossRope: LTXRope,
    audioCrossRope: LTXRope,
    positiveVideoContext: MLXArray,
    negativeVideoContext: MLXArray?,
    audioContext: MLXArray,
    transformer: any LTXUnifiedAVTransformerRuntime,
    sigmas: [Float],
    guidance: LTXAudioToVideoGuidance?,
    temporalNoiseSeed: Int? = nil
) -> LTX25VideoTokenState {
    let noise = temporalNoiseSeed.map { MLXRandom.RandomState(seed: UInt64(bitPattern: Int64($0))) }
    var current = videoState
    let dtype = current.latent.dtype
    let audioBatch = audioLatents.dim(0)
    let audioChannels = audioLatents.dim(1)
    let audioFrames = audioLatents.dim(2)
    let audioMelBins = audioLatents.dim(3)
    let flatAudio = audioLatents
        .transposed(0, 2, 1, 3)
        .reshaped(audioBatch, audioFrames, audioChannels * audioMelBins)
    let audioTimesteps = MLX.zeros([audioBatch, audioFrames], dtype: dtype)
    let audioSigma = MLX.zeros([audioBatch], dtype: dtype)

    for index in 0..<(max(0, sigmas.count - 1)) {
        LTXGenerationProgress.denoising(step: index, of: sigmas.count - 1)
        let sigma = sigmas[index]
        let nextSigma = sigmas[index + 1]
        let videoTimesteps = ltx25Timesteps(mask: current.denoiseMask, sigma: sigma)
        let videoSigma = MLX.full(
            [current.targetShape.batch],
            values: MLXArray(sigma)
        )

        let guidanceStep = guidance.map {
            LTXGuidanceStep(perturbation: $0.spatioTemporalScale == 0
                ? .none : .spatioTemporal(blocks: $0.spatioTemporalBlocks))
        }
        func predict(
            context: MLXArray,
            perturbation: LTXAudioToVideoPerturbation
        ) -> MLXArray {
            predictFrozenLTX25AudioVideoDenoised(
                videoState: current,
                flatAudio: flatAudio,
                videoTimesteps: videoTimesteps,
                audioTimesteps: audioTimesteps,
                videoSigma: videoSigma,
                audioSigma: audioSigma,
                videoContext: context,
                audioContext: audioContext,
                videoRope: videoRope,
                audioRope: audioRope,
                videoCrossRope: videoCrossRope,
                audioCrossRope: audioCrossRope,
                transformer: transformer,
                perturbation: perturbation,
                guidanceStep: guidanceStep
            )
        }

        let conditioned = predict(context: positiveVideoContext, perturbation: .none)
        var denoised = conditioned
        if let guidance {
            let negativeText: MLXArray
            if guidance.classifierFreeScale == 1 {
                negativeText = conditioned
            } else if let negativeVideoContext {
                negativeText = predict(context: negativeVideoContext, perturbation: .none)
            } else {
                preconditionFailure("A negative video context is required for classifier-free guidance.")
            }
            let perturbed = guidance.spatioTemporalScale == 0
                ? conditioned
                : predict(
                    context: positiveVideoContext,
                    perturbation: .spatioTemporal(blocks: guidance.spatioTemporalBlocks)
                )
            let isolated = guidance.audioToVideoScale == 1
                ? conditioned
                : predict(context: positiveVideoContext, perturbation: .isolatedModalities)
            denoised = guidance.combine(
                conditioned: conditioned,
                negativeText: negativeText,
                perturbed: perturbed,
                isolatedAudio: isolated
            )
        }
        denoised = current.conditioned(denoised)
        if let noise, nextSigma > 0 {
            let next = ltxAncestralEulerStep(
                sample: current.latent, denoised: denoised, sigma: sigma, nextSigma: nextSigma,
                noise: MLXRandom.normal(current.latent.shape, key: noise).asType(dtype), eta: 0.5
            )
            current.latent = current.conditioned(next)
        } else if nextSigma > 0 {
            current.latent = ltxEulerStep(
                sample: current.latent, denoised: denoised, sigma: sigma, nextSigma: nextSigma
            )
        } else {
            current.latent = denoised
        }
        MLX.eval(current.latent)
    }
    return current
}
