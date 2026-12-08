import Foundation

package enum CohereASRResources {
    package static let fullID = ManagedModelID.cohereTranscribe2.rawValue
    package static let nanoID = ManagedModelID.cohereTranscribe2Nano.rawValue
    package static let fullRepo = "CohereLabs/cohere-transcribe-2.0"
    package static let nanoRepo = "CohereLabs/cohere-transcribe-2.0-nano"
    static let files = [
        "config.json", "processor_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"
    ]

    package static func managedModelID(for value: String) -> String? {
        switch value.lowercased() {
        case fullID, fullRepo.lowercased(): fullID
        case nanoID, nanoRepo.lowercased(): nanoID
        default: nil
        }
    }

    package static func localModelID(at root: URL) -> String? {
        struct Identity: Decodable {
            struct Encoder: Decodable { let numHiddenLayers: Int }
            let modelType: String
            let encoderConfig: Encoder
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let data = try? Data(contentsOf: root.appendingPathComponent("config.json")),
              let identity = try? decoder.decode(Identity.self, from: data),
              identity.modelType == "cohere_asr_v2" else { return nil }
        return identity.encoderConfig.numHiddenLayers == 24 ? nanoID : fullID
    }
}
