import Foundation

public struct Ideogram4TransformerConfiguration: Decodable, Sendable, Hashable {
    public var adalnDim: Int
    public var attentionHeadDim: Int
    public var inChannels: Int
    public var intermediateSize: Int
    public var llmFeaturesDim: Int
    public var mropeSection: [Int]
    public var normEps: Float
    public var numAttentionHeads: Int
    public var numLayers: Int
    public var ropeTheta: Float

    public var embeddingDim: Int {
        numAttentionHeads * attentionHeadDim
    }

    public init(
        adalnDim: Int,
        attentionHeadDim: Int,
        inChannels: Int,
        intermediateSize: Int,
        llmFeaturesDim: Int,
        mropeSection: [Int],
        normEps: Float,
        numAttentionHeads: Int,
        numLayers: Int,
        ropeTheta: Float
    ) {
        self.adalnDim = adalnDim
        self.attentionHeadDim = attentionHeadDim
        self.inChannels = inChannels
        self.intermediateSize = intermediateSize
        self.llmFeaturesDim = llmFeaturesDim
        self.mropeSection = mropeSection
        self.normEps = normEps
        self.numAttentionHeads = numAttentionHeads
        self.numLayers = numLayers
        self.ropeTheta = ropeTheta
    }

    private enum CodingKeys: String, CodingKey {
        case adalnDim = "adaln_dim"
        case attentionHeadDim = "attention_head_dim"
        case inChannels = "in_channels"
        case intermediateSize = "intermediate_size"
        case llmFeaturesDim = "llm_features_dim"
        case mropeSection = "mrope_section"
        case normEps = "norm_eps"
        case numAttentionHeads = "num_attention_heads"
        case numLayers = "num_layers"
        case ropeTheta = "rope_theta"
    }

    public static func load(from directoryURL: URL) throws -> Ideogram4TransformerConfiguration {
        let data = try Data(contentsOf: directoryURL.appending(path: "config.json"))
        return try JSONDecoder().decode(Ideogram4TransformerConfiguration.self, from: data)
    }
}
