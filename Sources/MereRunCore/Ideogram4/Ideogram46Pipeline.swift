import Foundation
import MediaIO
import MLX
import MLXRandom

enum Ideogram46Error: LocalizedError {
    case invalidOutputSize
    case invalidReferenceSize(URL, width: Int, height: Int)
    case referenceTokenLimit(Int)
    case promptTokenLimit(Int, maximum: Int)
    case unsupportedOptions

    var errorDescription: String? {
        switch self {
        case .invalidOutputSize:
            return Ideogram46Resources.outputSizeDescription
        case .invalidReferenceSize(let url, let width, let height):
            return "Invalid reference size for \(url.lastPathComponent) after resizing to \(width)x\(height). "
                + Ideogram46Resources.outputSizeDescription
        case .referenceTokenLimit(let count):
            return "Ideogram 4.6 Dev references need \(count) tokens. The combined limit is 20,480."
        case .promptTokenLimit(let count, let max):
            return "The formatted Ideogram 4.6 Dev prompt uses \(count) tokens. The configured limit is \(max)."
        case .unsupportedOptions:
            return "Ideogram 4.6 Dev uses 12 steps and CFG 1 and accepts plain or structured positive prompts."
        }
    }
}

struct Ideogram46Inputs {
    struct Reference {
        let image: MediaImage
        let width: Int
        let height: Int
    }

    let references: [Reference]
    let output: Ideogram46Grid

    init(request: GenerationRequest) throws {
        guard Ideogram46Resources.supportsOutput(width: request.width, height: request.height) else {
            throw Ideogram46Error.invalidOutputSize
        }
        guard request.steps == 12, request.guidanceScale == 1, request.sigmaShift == nil,
              request.sigmas == nil, request.loras.isEmpty else {
            throw Ideogram46Error.unsupportedOptions
        }
        output = .init(height: request.height / 16, width: request.width / 16)

        var count = 0
        var decoded: [Reference] = []
        let urls = request.inputImage.map { [$0] } ?? []
        for url in urls + request.referenceImages {
            try Task.checkCancellation()
            let image = try MediaImageIO.decode(url)
            let scale = min(1, sqrt(Double(Ideogram46Resources.maxPixels) / (Double(image.width) * Double(image.height))))
            let width = max(32, Int(Double(image.width) * scale) / 32 * 32)
            let height = max(32, Int(Double(image.height) * scale) / 32 * 32)
            guard Ideogram46Resources.supportsOutput(width: width, height: height) else {
                throw Ideogram46Error.invalidReferenceSize(url, width: width, height: height)
            }
            count += (width / 32) * (height / 32)
            guard count <= 20_480 else { throw Ideogram46Error.referenceTokenLimit(count) }
            decoded.append(.init(image: image, width: width, height: height))
        }
        references = decoded
    }
}

final class Ideogram46Pipeline {
    typealias Progress = (@Sendable (GenerationProgress) -> Void)?

    private let transformer: Ideogram4Transformer
    private let textEncoder: QwenEncoder
    private let tokenizer: QwenTokenizer
    private let vae: AutoencoderKL

    init(resources: Ideogram46Resources, progress: Progress) throws {
        let missing = resources.missingFiles()
        guard missing.isEmpty else { throw Ideogram4GeneratorError.missingModelFiles(missing) }
        progress?(.init(stage: .loadingTransformer, stepIndex: 0, totalSteps: 1))
        transformer = try Ideogram46Weights.transformer(resources: resources)
        progress?(.init(stage: .loadingTransformer, stepIndex: 1, totalSteps: 1))
        try Task.checkCancellation()
        progress?(.init(stage: .loadingEncoder, stepIndex: 0, totalSteps: 1))
        tokenizer = try QwenTokenizer.load(from: resources.root.appending(path: "tokenizer"), maxLengthOverride: 2_048)
        textEncoder = try Ideogram46Weights.textEncoder(resources: resources)
        progress?(.init(stage: .loadingEncoder, stepIndex: 1, totalSteps: 1))
        try Task.checkCancellation()
        progress?(.init(stage: .loadingVAE, stepIndex: 0, totalSteps: 1))
        vae = try Ideogram46Weights.vae(resources: resources)
        progress?(.init(stage: .loadingVAE, stepIndex: 1, totalSteps: 1))
    }

    func generate(_ request: GenerationRequest, inputs: Ideogram46Inputs, progress: Progress) throws -> GenerationResult {
        progress?(.init(stage: .encodingText, stepIndex: 0, totalSteps: 1))
        let prompt = Self.formattedPrompt(request.prompt, editing: !inputs.references.isEmpty)
        let ids = tokenizer.encodeRawChatText(prompt)
        let maxLength = min(request.maxSequenceLength, 2_048)
        guard ids.count <= maxLength else { throw Ideogram46Error.promptTokenLimit(ids.count, maximum: maxLength) }
        let features = Ideogram4TextFeatures.encode(
            inputIds: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), attentionMask: nil, using: textEncoder
        ).asType(.bfloat16)
        eval(features)
        progress?(.init(stage: .encodingText, stepIndex: 1, totalSteps: 1))

        let references = try encodeReferences(inputs.references, progress: progress)
        let conditioning = transformer.prepareConditioning(textFeatures: features, references: references, output: inputs.output)
        let seed = ImageGenerationSeed.resolve(request.seed, prompt: request.prompt, backend: .ideogram4)
        var latents = MLXRandom.normal(
            [1, inputs.output.count, transformer.configuration.inChannels], key: MLXRandom.key(seed)
        )
        let times = Ideogram4Scheduler.distilledTimesteps(width: request.width, height: request.height)
        let steps = times.count - 1
        for step in 0..<steps {
            try Task.checkCancellation()
            progress?(.init(stage: .denoising, stepIndex: step, totalSteps: steps))
            let velocity = transformer.velocity(
                latents: latents.asType(.bfloat16), timestep: MLXArray([times[step]]), conditioning: conditioning
            )
            latents = latents + velocity * (times[step + 1] - times[step])
            eval(latents)
        }
        progress?(.init(stage: .denoising, stepIndex: steps, totalSteps: steps))

        try Task.checkCancellation()
        progress?(.init(stage: .decoding, stepIndex: 0, totalSteps: 1))
        let image = decode(latents, grid: inputs.output)
        eval(image)
        progress?(.init(stage: .decoding, stepIndex: 1, totalSteps: 1))
        progress?(.init(stage: .saving, stepIndex: 0, totalSteps: 1))
        try FileManager.default.createDirectory(at: request.outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try QwenImageIO.saveImage(array: image, to: request.outputURL)
        progress?(.init(stage: .saving, stepIndex: 1, totalSteps: 1))
        return GenerationResult(outputURL: request.outputURL, seed: seed)
    }

    static func formattedPrompt(_ prompt: String, editing: Bool) -> String {
        "<|im_start|>user\n\(prompt)<|im_end|>\n" + (editing ? "" : "<|im_start|>assistant\n")
    }

    private func encodeReferences(_ inputs: [Ideogram46Inputs.Reference], progress: Progress) throws -> [Ideogram46Reference] {
        try inputs.enumerated().map { index, input in
            try Task.checkCancellation()
            progress?(.init(stage: .encodingReferenceImages, stepIndex: index, totalSteps: inputs.count))
            let resized = try MediaImageIO.resized(input.image, width: input.width, height: input.height)
            let pixels = try QwenImageIO.array(from: resized)
            let moments = vae.encode(QwenImageIO.normalizeForEncoder(pixels).asType(.bfloat16))
            let reference = Ideogram46Reference(mean: moments[0..., 0..<Ideogram4SampleBuilder.latentChannels, 0..., 0...])
            eval(reference.tokens)
            progress?(.init(stage: .encodingReferenceImages, stepIndex: index + 1, totalSteps: inputs.count))
            return reference
        }
    }

    private func decode(_ latents: MLXArray, grid: Ideogram46Grid) -> MLXArray {
        let patch = Ideogram4SampleBuilder.latentPatchSize
        let channels = Ideogram4SampleBuilder.latentChannels
        let z = latents * Ideogram4LatentNorm.scaleTensor(dtype: .float32) + Ideogram4LatentNorm.shiftTensor(dtype: .float32)
        let unpacked = z.reshaped(1, grid.height, grid.width, patch, patch, channels)
            .transposed(0, 5, 1, 3, 2, 4)
            .reshaped(1, channels, grid.height * patch, grid.width * patch)
        let decoded = vae.decodeUnscaledLatents(unpacked.asType(.bfloat16)).asType(.float32)
        return MLX.clip(QwenImageIO.denormalizeFromDecoder(decoded), min: 0, max: 1)
    }
}
