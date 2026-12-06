import Foundation
import MediaIO
import MLX

struct MedGemma2Checkpoint {
    private struct Towers: Decodable {
        let vision: EmbeddingGemma2VisionConfig
        let audio: EmbeddingGemma2AudioConfig?

        enum CodingKeys: String, CodingKey {
            case vision = "vision_config"
            case audio = "audio_config"
        }
    }

    struct Attachment {
        let tokenID: Int
        let embeddings: MLXArray
    }

    private let processor: EmbeddingGemma2ProcessorConfig
    private let vision: EmbeddingGemma2VisionModel
    private let audio: EmbeddingGemma2AudioModel?

    init(textModel: Gemma4TextCausalLM, config: Gemma4Config, configData: Data, resources: Gemma4Resources) throws {
        let decoder = JSONDecoder()
        let towers = try decoder.decode(Towers.self, from: configData)
        guard config.imageTokenId != nil, config.boiTokenId != nil, config.eoiTokenId != nil else {
            throw Gemma4Error.unsupportedConfiguration("The MedGemma checkpoint is missing image token IDs.")
        }
        processor = try decoder.decode(
            EmbeddingGemma2ProcessorConfig.self,
            from: Data(contentsOf: resources.processorConfigURL)
        )
        try processor.imageProcessor.validate(tower: towers.vision)
        try processor.videoProcessor.validate(tower: towers.vision)
        if towers.audio != nil {
            try processor.featureExtractor.validate()
        }
        let arrays = try HFSafetensorsWeightsLoader.loadShardedArrays(indexURL: resources.modelIndexURL)
        let textHiddenSize = config.textConfig.hiddenSize
        vision = try EmbeddingGemma2VisionModel(towerConfig: towers.vision, textHiddenSize: textHiddenSize,
            tensors: arrays.filter { $0.key.hasPrefix("vision_tower.") || $0.key.hasPrefix("embed_vision.") })
        audio = try towers.audio.map { audioConfig in
            try EmbeddingGemma2AudioModel(config: audioConfig, textHiddenSize: textHiddenSize,
                tensors: Self.audioTensors(from: arrays))
        }

        if config.textConfig.enableMoEBlock {
            try textModel.preparePackedExpertWeights(groupSize: 64,
                layerBits: Array(repeating: 4, count: config.textConfig.numHiddenLayers), fuseGateUp: false)
        }
        let prefix = "language_model.model."
        let textWeights = Dictionary(uniqueKeysWithValues: arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix(prefix) else { return nil }
            return ("language_model." + key.dropFirst(prefix.count), value)
        })
        try HFSafetensorsWeightsLoader.applyQuantizedWeightsFromArrays(
            textWeights, to: textModel, groupSize: 64, bits: 4, applySVDResiduals: false
        )
    }

    func expand(
        prompt: [Int], messages: [ChatMessage], config: Gemma4Config, tokenizer: Gemma4TokenizerAndTemplate
    ) throws -> (tokens: [Int], attachments: [Attachment]) {
        var tokens = prompt
        var attachments: [Attachment] = []
        let images = messages.compactMap(\.imageUrl)
        if !images.isEmpty, let tokenID = config.imageTokenId, let start = config.boiTokenId, let end = config.eoiTokenId {
            let features = try images.map { reference in
                try visionFeatures(Gemma4UnifiedImageProcessor.decodeImage(reference), config: processor.imageProcessor)
            }
            tokens = try Self.expand(tokens, marker: tokenID, start: start, end: end, counts: features.map { $0.dim(0) })
            attachments.append(Attachment(tokenID: tokenID, embeddings: concatenated(features, axis: 0)))
        }

        let audioFiles = messages.compactMap(\.audioUrl)
        if !audioFiles.isEmpty {
            guard let audio, let tokenID = config.audioTokenId, let start = config.boaTokenId, let end = config.eoaTokenId else {
                throw Gemma4Error.unsupportedConfiguration("Audio inputs require MedGemma 2 E4B.")
            }
            let features = try audioFiles.map { reference in
                let url = try Self.mediaFileURL(reference, modality: "audio")
                let input = try EmbeddingGemma2MediaProcessor.audio(url, config: processor.featureExtractor)
                return try audio(features: input.features, validFrames: input.validFrames)
            }
            tokens = try Self.expand(tokens, marker: tokenID, start: start, end: end, counts: features.map { $0.dim(0) })
            attachments.append(Attachment(tokenID: tokenID, embeddings: concatenated(features, axis: 0)))
        }
        let videos = messages.compactMap(\.videoUrl)
        if !videos.isEmpty, let tokenID = config.videoTokenId, let start = config.boiTokenId, let end = config.eoiTokenId {
            let frames = try videos.map(videoFrames)
            let replacements = frames.map { video in
                video.enumerated().flatMap { index, frame in
                    let timestamp = String(format: "%02d:%02d", frame.seconds / 60, frame.seconds % 60)
                    let prefix = tokenizer.encodeRaw(index == 0 ? timestamp + " " : " " + timestamp + " ")
                    return prefix + [start] + Array(repeating: tokenID, count: frame.features.dim(0)) + [end]
                }
            }
            tokens = try Self.replace(tokens, marker: tokenID, with: replacements)
            let features = frames.flatMap { $0.map(\.features) }
            attachments.append(Attachment(tokenID: tokenID, embeddings: concatenated(features, axis: 0)))
        }
        return (tokens, attachments)
    }

    static func expand(_ tokens: [Int], marker: Int, start: Int, end: Int, counts: [Int]) throws -> [Int] {
        try replace(tokens, marker: marker, with: counts.map { [start] + Array(repeating: marker, count: $0) + [end] })
    }

    private static func replace(_ tokens: [Int], marker: Int, with replacements: [[Int]]) throws -> [Int] {
        guard tokens.count(where: { $0 == marker }) == replacements.count else {
            throw Gemma4Error.unsupportedConfiguration("The number of MedGemma media placeholders must match the supplied attachments.")
        }
        var sections = replacements.makeIterator()
        return tokens.flatMap { $0 == marker ? sections.next()! : [$0] }
    }

    private func visionFeatures(_ source: MediaImage, config: EmbeddingGemma2ProcessorConfig.Vision) throws -> MLXArray {
        try Task.checkCancellation()
        let input = try EmbeddingGemma2MediaProcessor.image(source, config: config, padToBudget: false)
        let features = try vision(pixels: input.pixels, positions: input.positions)
        MLX.eval(features)
        return features
    }

    private func videoFrames(_ reference: String) throws -> [(seconds: Int, features: MLXArray)] {
        let url = try Self.mediaFileURL(reference, modality: "video")
        let directory = FileManager.default.temporaryDirectory.appending(path: "mere-run-medgemma-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let videoConfig = processor.videoProcessor
        let frameLimit = videoConfig.numFrames ?? 32
        let frames = try MediaVideoIO.sampleFrames(
            from: url, into: directory, framesPerSecond: Double(frameLimit), maximumFrames: frameLimit
        )
        guard let indices = frames.sourceFrameIndices, indices.count == frames.frameURLs.count, !indices.isEmpty else {
            throw Gemma4Error.unsupportedConfiguration("MedGemma could not sample video frames with timestamps.")
        }
        return try zip(frames.frameURLs, indices).map { url, index in
            let features = try visionFeatures(MediaImageIO.decode(url), config: videoConfig)
            return (Int(Double(index) / frames.fps), features)
        }
    }

    private static func audioTensors(from arrays: [String: MLXArray]) -> [String: MLXArray] {
        let audio = arrays.filter { $0.key.hasPrefix("audio_tower.") || $0.key.hasPrefix("embed_audio.") }
        return Dictionary(uniqueKeysWithValues: audio.map { key, value in
            // The MLX export stores convolution kernels with the channel axis last.
            if key.hasPrefix("audio_tower.subsample_conv_projection."), key.hasSuffix(".conv.weight") {
                return (key, value.transposed(0, 3, 1, 2))
            }
            if key.hasSuffix(".depthwise_conv1d.weight") {
                return (key, value.transposed(0, 2, 1))
            }
            return (key, value)
        })
    }

    private static func mediaFileURL(_ reference: String, modality: String) throws -> URL {
        if let url = URL(string: reference), let scheme = url.scheme {
            guard scheme == "file" else {
                throw Gemma4Error.unsupportedConfiguration("MedGemma \(modality) inputs require a local file.")
            }
            return url
        }
        return URL(fileURLWithPath: reference).standardizedFileURL
    }
}
