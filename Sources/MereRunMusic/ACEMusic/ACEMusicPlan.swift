import Foundation
#if canImport(NaturalLanguage)
import NaturalLanguage
#endif

public struct ACEMusicRequest: Codable, Equatable, Sendable {
    public let caption: String
    public let lyrics: String
    public let duration: Double?
    public let seed: UInt64
    public let options: ACEMusicOptions

    public init(
        caption: String, lyrics: String = "", duration: Double? = nil, seed: UInt64 = 0,
        options: ACEMusicOptions = .init()
    ) throws {
        let caption = caption.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !caption.isEmpty else { throw ACEMusicError.invalidRequest("A caption is required.") }
        if let duration, !duration.isFinite || !(0.08...600).contains(duration) {
            throw ACEMusicError.invalidRequest("Duration must be between 0.08 and 600 seconds.")
        }
        self.caption = caption
        self.lyrics = lyrics
        self.duration = duration
        self.seed = seed
        var resolved = options
        if let score = options.score { resolved.score = try ACEMusicScore.validate(score) }
        try resolved.validate()
        self.options = resolved
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            caption: container.decode(String.self, forKey: .caption),
            lyrics: container.decodeIfPresent(String.self, forKey: .lyrics) ?? "",
            duration: container.decodeIfPresent(Double.self, forKey: .duration),
            seed: container.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0,
            options: container.decodeIfPresent(ACEMusicOptions.self, forKey: .options) ?? .init()
        )
    }

    var chat: String { chat(usesScore: options.usesScore) }

    func chat(usesScore: Bool) -> String {
        let normalized = lyrics.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
        let lines = normalized.components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
        let lyric = ACEMusicPlan.words(in: lyrics).isEmpty ? "[Instrumental]" : lines.joined(separator: "\n")
        let user = "# Caption\n\(caption)\n\n# Lyric\n\(lyric)\n"
        return "<|im_start|>system\n# Instruction\n\(ACEMusicPlan.instruction)<|im_end|>\n"
            + "<|im_start|>user\n\(String(user.unicodeScalars.prefix(4096)))\n\n# Reference\nnone\n"
            + "use_abc: \(usesScore)<|im_end|>\n<|im_start|>assistant\n"
    }
}

struct ACEMusicPlan {
    static let instruction = "Generate audio semantic tokens based on the given conditions:"
    let text: String
    let duration: Double
    let request: ACEMusicRequest
    private let fields: [String: String]

    init?(generated: String, request: ACEMusicRequest) {
        guard let close = generated.range(of: "</think>") else { return nil }
        let body = generated[..<close.lowerBound].replacingOccurrences(of: "<think>", with: "")
        var values: [String: String] = [:]
        var current: String?
        for line in body.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.first?.isWhitespace == true, let current {
                values[current, default: ""] += " " + line.trimmingCharacters(in: .whitespaces)
                continue
            }
            let pair = line.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            current = nil
            guard pair.count == 2 else { continue }
            let key = String(pair[0])
            let value = pair[1].trimmingCharacters(in: .whitespaces)
            if value == ">" || value == "|" || value == ">-" || value == "|-" {
                current = key
                values[key] = ""
            } else {
                values[key] = value.trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            }
        }
        guard let durationText = values["duration"], let predicted = Double(durationText), predicted.isFinite else { return nil }
        let duration = request.duration ?? min(600, max(30, predicted))
        var lines = generated[..<close.upperBound].components(separatedBy: "\n")
        if let line = lines.firstIndex(where: { $0.hasPrefix("duration:") }), duration != predicted {
            let seconds = duration == duration.rounded() ? String(Int(duration)) : String(duration)
            lines[line] = "duration: \(seconds)"
        }
        if let score = request.options.score {
            for (key, value) in ACEMusicScore.metadata(score).sorted(by: { $0.key < $1.key }) {
                if let index = lines.firstIndex(where: { $0.hasPrefix(key + ":") }) {
                    lines[index] = "\(key): \(value)"
                } else {
                    let last = lines.removeLast()
                    lines.append(contentsOf: ["\(key): \(value)", last])
                }
                values[key] = value
            }
        }
        self.text = lines.joined(separator: "\n")
        self.duration = duration
        self.request = request
        self.fields = values
    }

    static func words(in lyrics: String) -> String {
        lyrics.replacingOccurrences(of: #"\[[^\]]*\]"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func field(_ name: String) -> String? {
        guard let value = fields[name]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !["", "-1", "none", "null", "n/a"].contains(value.lowercased()) else { return nil }
        return value
    }

    func rendererPrompts() -> (caption: String, lyrics: String) {
        let caption = field("caption") ?? request.caption
        let meter = field("timesignature")?.replacingOccurrences(of: "time signature", with: "")
            .trimmingCharacters(in: .whitespaces)
        let prompt = """
            # Instruction
            \(Self.instruction)

            # Caption
            \(caption)

            # Metas
            - bpm: \(field("bpm") ?? "N/A")
            - timesignature: \(meter ?? "N/A")
            - keyscale: \(field("keyscale") ?? "N/A")
            - duration: \(Int(ceil(duration))) seconds
            <|endoftext|>

            """
        return (prompt, "# Languages\n\(vocalLanguage())\n\n# Lyric\n\(request.lyrics)<|endoftext|>\n")
    }

    private func vocalLanguage() -> String {
        let words = Self.words(in: request.lyrics)
        guard !words.isEmpty else { return "zxx" }
        if let language = field("language")?.split(separator: ",").first,
           !["unknown", "und", "zxx"].contains(language.trimmingCharacters(in: .whitespaces)) {
            return language.trimmingCharacters(in: .whitespaces)
        }
        #if canImport(NaturalLanguage)
        return NLLanguageRecognizer.dominantLanguage(for: words)?.rawValue ?? "en"
        #else
        return "en"
        #endif
    }
}
