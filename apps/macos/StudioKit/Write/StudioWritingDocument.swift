import Foundation

/// How each continuation in a batch decides to stop; the raw values are the server's `mere_stop_mode`.
package enum StudioWritingStopMode: String, Codable, CaseIterable, Identifiable, Sendable {
    /// End on a sentence or paragraph boundary near the token budget.
    case natural
    /// Pause early where the model is unsure of the next word.
    case fork
    /// Run to the token budget.
    case exact

    package var id: String { rawValue }

    package var title: String {
        switch self {
        case .natural: return "Natural"
        case .fork: return "Fork"
        case .exact: return "Exact"
        }
    }

    package var help: String {
        switch self {
        case .natural: return "Finish on a sentence or paragraph boundary near the length."
        case .fork: return "Stop early where the model is unsure what comes next."
        case .exact: return "Run every branch to the full length."
        }
    }
}

/// The settings one press of Generate uses.
package struct StudioWritingSampling: Codable, Equatable, Sendable {
    package static let branchRange = 1...8
    package static let tokenRange = 8...512
    /// Loop passes Inkling 2 Mini Base was trained with.
    package static let trainedPasses = 3

    package var branches = 4
    package var maxTokens = 64
    package var temperature = 1.0
    package var topP = 1.0
    package var minP = 0.0
    package var stopMode = StudioWritingStopMode.natural
    /// Entropy, in nats, above which the fork stop mode pauses.
    package var forkEntropy = 2.5
    /// Passes through the looped core for generated tokens; nil runs the trained three.
    package var loopPasses: Int?
    /// Record what each earlier loop pass would have chosen, for the loop inspector.
    package var recordsPasses = false

    package init() {}
}

/// A token the model ranked, with its log probability.
package struct StudioWritingAlternative: Codable, Equatable, Hashable, Sendable {
    package var tokenID: Int
    package var text: String
    package var logprob: Double

    package init(tokenID: Int, text: String, logprob: Double) {
        self.tokenID = tokenID
        self.text = text
        self.logprob = logprob
    }

    package var probability: Double { exp(logprob) }
}

/// What one earlier loop pass thought of a token.
package struct StudioWritingPassView: Codable, Equatable, Sendable {
    package var pass: Int
    /// The chosen token's log probability under this pass.
    package var logprob: Double
    package var entropy: Double
    package var alternatives: [StudioWritingAlternative]

    package init(pass: Int, logprob: Double, entropy: Double, alternatives: [StudioWritingAlternative]) {
        self.pass = pass
        self.logprob = logprob
        self.entropy = entropy
        self.alternatives = alternatives
    }

    /// The token this pass ranked first.
    package var favorite: StudioWritingAlternative? { alternatives.first }
}

/// One generated token and what the model knew when it chose it.
package struct StudioWritingToken: Codable, Equatable, Sendable {
    package var tokenID: Int
    /// The text this token completes; empty when it ends inside a multibyte character.
    package var text: String
    package var logprob: Double?
    package var entropy: Double?
    /// The model's most likely tokens at this position, most likely first.
    package var alternatives: [StudioWritingAlternative]
    /// Earlier loop passes, first pass first.
    package var passes: [StudioWritingPassView]?

    package init(tokenID: Int, text: String, logprob: Double? = nil, entropy: Double? = nil,
                 alternatives: [StudioWritingAlternative] = [], passes: [StudioWritingPassView]? = nil) {
        self.tokenID = tokenID
        self.text = text
        self.logprob = logprob
        self.entropy = entropy
        self.alternatives = alternatives
        self.passes = passes
    }

    package var probability: Double? { logprob.map(exp) }

    /// Whether an earlier pass preferred a different token than the one chosen.
    package var loopChangedChoice: Bool {
        guard let first = passes?.first?.favorite else { return false }
        return first.tokenID != tokenID
    }
}

package enum StudioWritingOrigin: String, Codable, Sendable {
    case user
    case model
}

/// A passage in the tree: the writer's text or one continuation the model wrote.
package struct StudioWritingNode: Codable, Identifiable, Equatable, Sendable {
    package let id: UUID
    package var parentID: UUID?
    package var text: String
    package var origin: StudioWritingOrigin
    /// The model's tokens, for model passages whose distributions were recorded.
    package var tokens: [StudioWritingToken]?
    package var finishReason: String?
    package var bookmarked: Bool
    package var createdAt: Date

    package init(id: UUID = UUID(), parentID: UUID?, text: String, origin: StudioWritingOrigin,
                 tokens: [StudioWritingToken]? = nil, finishReason: String? = nil, bookmarked: Bool = false,
                 createdAt: Date = Date()) {
        self.id = id
        self.parentID = parentID
        self.text = text
        self.origin = origin
        self.tokens = tokens
        self.finishReason = finishReason
        self.bookmarked = bookmarked
        self.createdAt = createdAt
    }
}

/// A branching draft. The root holds the opening text; every other passage continues its parent.
package struct StudioWritingDocument: Codable, Identifiable, Equatable, Sendable {
    package static let formatVersion = 1
    package static let defaultModelID = "vision-chat-inkling-2-mini-base"

    package let id: UUID
    package var title: String
    package var modelID: String
    package let rootID: UUID
    package internal(set) var nodes: [UUID: StudioWritingNode]
    /// The end of the path shown in the draft.
    package var currentID: UUID
    /// The branch last selected under each passage, so returning to a passage restores it.
    package var selectedChildIDs: [UUID: UUID]
    package var sampling: StudioWritingSampling
    package var createdAt: Date
    package var modifiedAt: Date

    package init(id: UUID = UUID(), title: String = "Untitled", modelID: String = Self.defaultModelID,
                 opening: String = "", now: Date = Date()) {
        let root = StudioWritingNode(parentID: nil, text: opening, origin: .user, createdAt: now)
        self.id = id
        self.title = title
        self.modelID = modelID
        self.rootID = root.id
        self.nodes = [root.id: root]
        self.currentID = root.id
        self.selectedChildIDs = [:]
        self.sampling = StudioWritingSampling()
        self.createdAt = now
        self.modifiedAt = now
    }

    package subscript(id: UUID) -> StudioWritingNode? {
        get { nodes[id] }
        set { nodes[id] = newValue }
    }

    package var root: StudioWritingNode { nodes[rootID]! }

    package var nodeCount: Int { nodes.count }

    package var allNodes: Dictionary<UUID, StudioWritingNode>.Values { nodes.values }

    mutating func removeNode(_ id: UUID) {
        nodes[id] = nil
        selectedChildIDs[id] = nil
    }

    // MARK: Coding

    private enum CodingKeys: String, CodingKey {
        case version, id, title, modelID, rootID, nodes, currentID, selectedChildIDs, sampling, createdAt, modifiedAt
    }

    package init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decode(Int.self, forKey: .version)
        guard version <= Self.formatVersion else {
            throw DecodingError.dataCorruptedError(forKey: .version, in: container,
                                                   debugDescription: "written by a newer Studio (format \(version))")
        }
        id = try container.decode(UUID.self, forKey: .id)
        title = try container.decode(String.self, forKey: .title)
        modelID = try container.decode(String.self, forKey: .modelID)
        rootID = try container.decode(UUID.self, forKey: .rootID)
        let list = try container.decode([StudioWritingNode].self, forKey: .nodes)
        nodes = Dictionary(uniqueKeysWithValues: list.map { ($0.id, $0) })
        currentID = try container.decode(UUID.self, forKey: .currentID)
        let selections = try container.decode([String: UUID].self, forKey: .selectedChildIDs)
        selectedChildIDs = Dictionary(uniqueKeysWithValues: selections.compactMap { key, value in UUID(uuidString: key).map { ($0, value) } })
        sampling = try container.decode(StudioWritingSampling.self, forKey: .sampling)
        createdAt = try container.decode(Date.self, forKey: .createdAt)
        modifiedAt = try container.decode(Date.self, forKey: .modifiedAt)
        guard nodes[rootID] != nil, nodes[currentID] != nil else {
            throw DecodingError.dataCorruptedError(forKey: .nodes, in: container, debugDescription: "missing root or current passage")
        }
    }

    package func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(Self.formatVersion, forKey: .version)
        try container.encode(id, forKey: .id)
        try container.encode(title, forKey: .title)
        try container.encode(modelID, forKey: .modelID)
        try container.encode(rootID, forKey: .rootID)
        try container.encode(nodes.values.sorted { ($0.createdAt, $0.id.uuidString) < ($1.createdAt, $1.id.uuidString) }, forKey: .nodes)
        try container.encode(currentID, forKey: .currentID)
        try container.encode(Dictionary(uniqueKeysWithValues: selectedChildIDs.map { ($0.key.uuidString, $0.value) }),
                             forKey: .selectedChildIDs)
        try container.encode(sampling, forKey: .sampling)
        try container.encode(createdAt, forKey: .createdAt)
        try container.encode(modifiedAt, forKey: .modifiedAt)
    }
}
