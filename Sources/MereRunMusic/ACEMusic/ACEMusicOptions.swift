import Foundation

public struct ACEMusicSampling: Codable, Equatable, Sendable {
    public var temperature: Float
    public var topK: Int
    public var topP: Float
    public var repetitionPenalty: Float
    public var repetitionWindow: Int

    public init(temperature: Float, topK: Int, topP: Float, repetitionPenalty: Float = 1, repetitionWindow: Int = 0) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
        self.repetitionWindow = repetitionWindow
    }

    public static let plan = Self(temperature: 1, topK: 30, topP: 0.9)
    public static let score = Self(temperature: 0.7, topK: 30, topP: 0.9, repetitionPenalty: 1.005, repetitionWindow: 100)
    public static let music = Self(temperature: 1, topK: 100, topP: 0.95, repetitionPenalty: 1.2, repetitionWindow: 50)

    func validate() throws {
        guard (0.05...2).contains(temperature), (1...1000).contains(topK), (0.01...1).contains(topP),
              (1...2).contains(repetitionPenalty), (0...100).contains(repetitionWindow) else {
            throw ACEMusicError.invalidRequest("Invalid language-model sampling settings.")
        }
    }
}

public struct ACEMusicOptions: Codable, Equatable, Sendable {
    public enum Solver: String, CaseIterable, Codable, Sendable {
        case ab3, euler, euler50

        public var defaultSteps: Int {
            switch self {
            case .ab3: return 15
            case .euler: return 16
            case .euler50: return 50
            }
        }
    }

    public var writeScore = false
    public var score: String?
    public var planSampling = ACEMusicSampling.plan
    public var scoreSampling = ACEMusicSampling.score
    public var musicSampling = ACEMusicSampling.music
    public var solver: Solver = .ab3
    public var steps: Int?
    public var guidance: Float = 1
    public var redoFrames = 16
    public var draftTokens = 0
    public var draftTextTokens = 0

    public init() {}

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        writeScore = try container.decodeIfPresent(Bool.self, forKey: .writeScore) ?? false
        score = try container.decodeIfPresent(String.self, forKey: .score)
        planSampling = try container.decodeIfPresent(ACEMusicSampling.self, forKey: .planSampling) ?? .plan
        scoreSampling = try container.decodeIfPresent(ACEMusicSampling.self, forKey: .scoreSampling) ?? .score
        musicSampling = try container.decodeIfPresent(ACEMusicSampling.self, forKey: .musicSampling) ?? .music
        solver = try container.decodeIfPresent(Solver.self, forKey: .solver) ?? .ab3
        steps = try container.decodeIfPresent(Int.self, forKey: .steps)
        guidance = try container.decodeIfPresent(Float.self, forKey: .guidance) ?? 1
        redoFrames = try container.decodeIfPresent(Int.self, forKey: .redoFrames) ?? 16
        draftTokens = try container.decodeIfPresent(Int.self, forKey: .draftTokens) ?? 0
        draftTextTokens = try container.decodeIfPresent(Int.self, forKey: .draftTextTokens) ?? 0
    }

    var usesScore: Bool { writeScore || score != nil }

    public func validate() throws {
        try planSampling.validate()
        try scoreSampling.validate()
        try musicSampling.validate()
        guard (1...100).contains(steps ?? solver.defaultSteps), (1...20).contains(guidance),
              [12, 16, 32].contains(redoFrames), (0...8).contains(draftTokens), (0...8).contains(draftTextTokens) else {
            throw ACEMusicError.invalidRequest("Require 1–100 diffusion steps, guidance 1–20, redo frames 12, 16 or 32, and at most 8 draft tokens.")
        }
        if let score { _ = try ACEMusicScore.validate(score) }
    }
}

enum ACEMusicScore {
    static func validate(_ text: String) throws -> String {
        guard text.utf8.count <= 128 * 1024, !text.contains("<abc>"), !text.contains("</abc>"),
              let complete = completedPrefix(text) else {
            throw ACEMusicError.invalidRequest("An ABC score needs a key header and at least one complete measure.")
        }
        return complete
    }

    static func completedPrefix(_ text: String) -> String? {
        guard let key = text.range(of: #"(?m)^K:[^\n]*\n"#, options: .regularExpression) else { return nil }
        let body = text[key.upperBound...]
        // Quoted chords, inline fields and comments can contain bar characters.
        let pattern = #"(?m)^\s*(?:%|[A-Za-z]:)[^\n]*|"[^"\n]*"|\[[A-Za-z]:[^\]\n]*\]|%[^\n]*|\|(?:\||\]|:)?|:\|"#
        guard let expression = try? NSRegularExpression(pattern: pattern) else { return nil }
        let string = String(body)
        let bars = expression.matches(in: string, range: NSRange(string.startIndex..., in: string))
        let last = bars.reversed().compactMap { match -> Range<String.Index>? in
            guard let range = Range(match.range, in: string),
                  string[range].first == "|" || string[range].first == ":" else { return nil }
            return range
        }.first
        guard let last else { return nil }
        return (String(text[..<key.upperBound]) + string[..<last.upperBound]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func metadata(_ score: String) -> [String: String] {
        var fields: [String: String] = [:]
        for line in score.split(separator: "\n") {
            let value = line.dropFirst(2).trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("K:"), let key = value.range(of: #"^[A-G][#b]?(minor|min|m|major|maj)?$"#, options: .regularExpression) {
                let keyName = value[key].prefix { $0.isUppercase || $0 == "#" || $0 == "b" }
                let minor = ["m", "min", "minor"].contains(String(value.dropFirst(keyName.count)))
                fields["keyscale"] = keyName.replacingOccurrences(of: "b", with: "♭") + (minor ? " minor" : " major")
            } else if line.hasPrefix("M:"), let numerator = value.split(separator: "/").first, Int(numerator) != nil {
                fields["timesignature"] = String(numerator)
            } else if line.hasPrefix("Q:") {
                let terms = value.split(separator: "=").map { $0.trimmingCharacters(in: .whitespaces) }
                if terms.count == 2 {
                    let fraction = terms[0].split(separator: "/").compactMap { Double($0) }
                    if fraction.count == 2, fraction[1] > 0, let bpm = Double(terms[1]), bpm.isFinite, bpm > 0 {
                        fields["bpm"] = String((4 * bpm * fraction[0] / fraction[1] * 10).rounded() / 10)
                    }
                }
            }
        }
        return fields
    }
}
