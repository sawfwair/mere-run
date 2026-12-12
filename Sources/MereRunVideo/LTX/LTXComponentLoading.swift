import AudioCodecs
import MereRunCore
import Foundation
import MediaIO
import MLX
import MLXFast
import MLXNN

func loadLTXVideoDecoder(
    weightsURL: URL,
    dtype: DType,
    sourceLayout: LTXTensorWeightLayout,
    architecture: LTXVideoVAEArchitecture = .ltx23Split
) throws -> LTXVideoDecoder {
    let decoder = LTXVideoDecoder(timestepConditioning: false, architecture: architecture)
    // Upsampling and image conditioning use these statistics even with DiffVAE output.
    let statistics = try loadLTXVideoLatentStatistics(weightsURL: weightsURL)
    if let mean = statistics.mean { decoder.latentsMean = mean }
    if let std = statistics.std { decoder.latentsStd = std }

    try SafetensorsStreamingLoader.applyWeightsStreaming(
        url: weightsURL,
        to: decoder,
        dtype: dtype,
        verify: .none,
        include: { key in
            key.hasPrefix("decoder.")
                || key.hasPrefix("vae.decoder.")
                || key.hasPrefix("vae_decoder.")
        },
        mapper: { key, value in
            mapLTXDecoderWeight(key: key, value: value, dtype: dtype, sourceLayout: sourceLayout)
        },
        batchSize: 24
    )
    return decoder
}

func loadLTXVideoLatentStatistics(weightsURL: URL) throws -> (mean: MLXArray?, std: MLXArray?) {
    let means = [
        "latents_mean", "vae.per_channel_statistics.mean-of-means",
        "vae_decoder.per_channel_statistics.mean-of-means", "vae_decoder.per_channel_statistics.mean",
        "per_channel_statistics.mean-of-means",
        "vae_encoder.per_channel_statistics.mean-of-means", "vae_encoder.per_channel_statistics._mean_of_means",
    ]
    let deviations = [
        "latents_std", "vae.per_channel_statistics.std-of-means",
        "vae_decoder.per_channel_statistics.std-of-means", "vae_decoder.per_channel_statistics.std",
        "per_channel_statistics.std-of-means",
        "vae_encoder.per_channel_statistics.std-of-means", "vae_encoder.per_channel_statistics._std_of_means",
    ]
    let stats = try SafetensorsStreamingLoader.loadArrays(
        url: weightsURL,
        where: { means.contains($0) || deviations.contains($0) },
        dtype: .float32
    )
    return (means.lazy.compactMap { stats[$0] }.first, deviations.lazy.compactMap { stats[$0] }.first)
}

func loadLTXVideoUpsampler(
    weightsURL: URL,
    dtype: DType,
    sourceLayout: LTXTensorWeightLayout
) throws -> LTXLatentUpsampler {
    let upsampler = LTXLatentUpsampler(inChannels: 128, midChannels: 1_024, numBlocksPerStage: 4)
    try SafetensorsStreamingLoader.applyWeightsStreaming(
        url: weightsURL,
        to: upsampler,
        dtype: dtype,
        verify: .none,
        include: { _ in true },
        mapper: { key, value in
            mapLTXUpsamplerWeight(key: key, value: value, dtype: dtype, sourceLayout: sourceLayout)
        },
        batchSize: 24
    )
    return upsampler
}

func loadLTXTemporalVideoUpsampler(
    weightsURL: URL,
    dtype: DType,
    sourceLayout: LTXTensorWeightLayout
) throws -> LTXTemporalLatentUpsampler {
    let upsampler = LTXTemporalLatentUpsampler(inChannels: 128, midChannels: 512, numBlocksPerStage: 4)
    try SafetensorsStreamingLoader.applyWeightsStreaming(
        url: weightsURL,
        to: upsampler,
        dtype: dtype,
        verify: .none,
        include: { _ in true },
        mapper: { key, value in
            mapLTXUpsamplerWeight(key: key, value: value, dtype: dtype, sourceLayout: sourceLayout)
        },
        batchSize: 24
    )
    return upsampler
}

func loadLTXAudioDecoder(
    weightsURL: URL,
    sourceLayout: LTXTensorWeightLayout
) throws -> LTXAudioDecoder {
    let decoder = LTXAudioDecoder()
    try SafetensorsStreamingLoader.applyWeightsStreaming(
        url: weightsURL,
        to: decoder,
        dtype: .float32,
        verify: .none,
        include: { key in
            key.hasPrefix("audio_vae.decoder.")
                || key.hasPrefix("audio_vae.per_channel_statistics.")
        },
        mapper: { key, value in
            mapAudioVaeDecoderWeight(
                key: key,
                value: value,
                dtype: .float32,
                sourceLayout: sourceLayout
            )
        },
        batchSize: 24
    )
    return decoder
}

func loadLTXVocoder(
    weightsURL: URL,
    sourceLayout: LTXVocoderWeightLayout,
    configurationRoot: URL,
    usesPackedConfiguration: Bool
) throws -> LTXAudioVocoderBase {
    let metadata = try SafetensorsStreamingLoader.metadata(url: weightsURL)
    let flavor = detectLTXVocoderFlavor(keys: metadata.keys)
    let vocoder: LTXAudioVocoderBase
    switch flavor {
    case .legacy:
        vocoder = LTXVocoder()
    case .bandwidthExtension:
        let config = usesPackedConfiguration
            ? try loadLTXPackedBWEVocoderConfig(weightsURL: weightsURL)
            : try loadLTXBWEVocoderConfig(modelRoot: configurationRoot)
        guard let config else {
            throw LTXUnifiedAVGeneratorError.bweVocoderConfigMissing(configurationRoot)
        }
        vocoder = LTXVocoderWithBWE(config: config)
    }
    try SafetensorsStreamingLoader.applyWeightsStreaming(
        url: weightsURL,
        to: vocoder,
        dtype: .float32,
        verify: .none,
        include: { $0.hasPrefix("vocoder.") },
        mapper: { key, value in
            mapVocoderWeight(
                key: key,
                value: value,
                dtype: .float32,
                sourceLayout: sourceLayout,
                targetFlavor: flavor
            )
        },
        batchSize: 24
    )
    return vocoder
}
