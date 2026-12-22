public struct CohereASROptions: Codable, Sendable, Hashable {
    public enum Mode: String, Codable, Sendable, Hashable {
        case verbatim
        case clean
    }

    public let mode: Mode
    public let wordTimestamps: Bool

    public init(mode: Mode = .verbatim, wordTimestamps: Bool = true) {
        self.mode = mode
        self.wordTimestamps = wordTimestamps
    }
}
