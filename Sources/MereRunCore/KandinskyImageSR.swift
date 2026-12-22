import Foundation
import MediaIO
import MereRunImageModels
import MereRunTensor
import MLX
import MLXNN

package enum KandinskyImageSRResources {
    package static let repository = "kandinskylab/Kandinsky-ImageSR-2.0"
    package static let revision = "124c46dec91d01085e2f13cb791bb8ca04ff5722"
    private static let transformerConfig = "transformer/config.json"
    private static let transformerWeights = "transformer/diffusion_pytorch_model.safetensors"
    private static let vaeConfig = "vae/config.json"
    private static let vaeWeights = "vae/diffusion_pytorch_model.safetensors"
    private static let index = "model_index.json"
    static let files = [index, transformerConfig, transformerWeights, vaeConfig, vaeWeights]

    private struct PipelineConfiguration: Decodable {
        let tileSize: Int
        let overlap: Double
        let upscaleFactors: [Int]
        let scaleFactor: [Double]
    }

    package static func run(
        image: MediaImage,
        root: URL,
        scale: Int,
        creativity: Int,
        progress: (_ completed: Int, _ total: Int) -> Void
    ) throws -> MediaImage {
        let options = try KandinskyImageSROptions(scale: scale, creativity: creativity)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let pipeline = try decoder.decode(PipelineConfiguration.self, from: Data(contentsOf: root.appending(path: index)))

        let configuration = try JSONDecoder().decode(
            KandinskyImageSRConfiguration.self, from: Data(contentsOf: root.appending(path: transformerConfig))
        )
        let vae = try loadVAE(root: root, latentChannels: configuration.inVisualDim)
        guard pipeline.tileSize == configuration.bakedLatentSize * vae.configuration.vaeScaleFactor,
              pipeline.tileSize.isMultiple(of: scale), (0..<1).contains(pipeline.overlap),
              pipeline.upscaleFactors.contains(scale), pipeline.scaleFactor == [1, 1, 1] else {
            throw KandinskyImageSRError.configuration("tile geometry or positional scales do not match the baked model.")
        }
        let timestepIndex = try configuration.timestepIndex(for: options.timestep)
        let arrays = try MLX.loadArrays(url: root.appending(path: transformerWeights))
        let transformer = try KandinskyImageSRTransformer(configuration: configuration, arrays: arrays)
        // Finish lazy CPU safetensors reads before starting GPU inference.
        eval(Array(arrays.values))
        let model = KandinskyImageSRPipeline(
            transformer: transformer, vae: vae, tileSide: pipeline.tileSize, overlap: pipeline.overlap
        )
        let pixels = MLXArray(MediaImageIO.rgbCHWFloat(image, normalizedToMinusOneToOne: false))
            .reshaped(1, 3, image.height, image.width)
        let rgb = try model.upscale(pixels: pixels, options: options, timestepIndex: timestepIndex, progress: progress)
        return try MediaImageIO.imageFromRGBHWC(rgb, width: image.width * scale, height: image.height * scale)
    }

    private static func loadVAE(root: URL, latentChannels: Int) throws -> AutoencoderKL {
        let config = try JSONDecoder().decode(
            Flux1VAEConfiguration.self, from: Data(contentsOf: root.appending(path: vaeConfig))
        )
        guard config.inChannels == 3, config.outChannels == 3, config.latentChannels == latentChannels,
              config.blockOutChannels == [128, 256, 512, 512], config.layersPerBlock == 2,
              config.normNumGroups == 32, config.scalingFactor.isFinite, config.scalingFactor > 0 else {
            throw KandinskyImageSRError.configuration("expected the bundled FLUX.1 RGB VAE.")
        }
        let vaeConfiguration = VAEConfig(
            latentChannels: config.latentChannels,
            scalingFactor: config.scalingFactor,
            shiftFactor: 0,
            blockOutChannels: config.blockOutChannels,
            attentionNormEps: 1e-6
        )
        let vae = AutoencoderKL(configuration: vaeConfiguration, attentionQueryChunkSize: 512)
        try HFSafetensorsWeightsLoader.applyWeights(
            url: root.appending(path: vaeWeights), to: vae, dtype: .bfloat16, verify: [.all]
        ) { key, value in
            let mapped = value.ndim == 4 ? HFSafetensorsWeightsLoader.convWeightOIHWToOHWI(value) : value
            return [(key, mapped)]
        }
        eval(vae)
        return vae
    }
}
