import Foundation

/// What the draft tints each generated word by.
package enum StudioWritingHighlight: String, CaseIterable, Identifiable, Codable, Sendable {
    case none
    /// How likely the model thought each word was.
    case odds
    /// Where an earlier loop pass would have chosen a different word.
    case loops

    package var id: String { rawValue }

    package var title: String {
        switch self {
        case .none: return "Plain"
        case .odds: return "Odds"
        case .loops: return "Loops"
        }
    }
}

/// One run of text in the draft: a passage of the writer's, one generated token, or the
/// preview of the selected branch after the path.
package struct StudioWritingSegment: Equatable, Sendable {
    package enum Kind: Equatable, Sendable {
        case writing
        case token(index: Int)
        case preview
    }

    package let nodeID: UUID
    package let kind: Kind
    package let text: String
    /// How strongly to tint the run, 0 through 1; zero leaves it plain.
    package let emphasis: Double
}

package enum StudioWritingDraftLayout {
    /// The probability at and above which a generated word is not tinted for odds.
    package static let likelyProbability = 0.7

    /// The path from the root to the current passage, then the selected branch's text as a preview.
    package static func segments(_ document: StudioWritingDocument, highlight: StudioWritingHighlight,
                                 preview: StudioWritingNode?) -> [StudioWritingSegment] {
        var segments: [StudioWritingSegment] = []
        for node in document.currentPath {
            segments += self.segments(for: node, highlight: highlight)
        }
        if let preview, !preview.text.isEmpty {
            segments.append(StudioWritingSegment(nodeID: preview.id, kind: .preview, text: preview.text, emphasis: 0))
        }
        return segments
    }

    package static func segments(for node: StudioWritingNode, highlight: StudioWritingHighlight) -> [StudioWritingSegment] {
        guard node.origin == .model, let tokens = node.tokens, tokens.map(\.text).joined() == node.text else {
            return node.text.isEmpty ? [] : [StudioWritingSegment(nodeID: node.id, kind: .writing, text: node.text, emphasis: 0)]
        }
        return tokens.enumerated().compactMap { index, token in
            guard !token.text.isEmpty else { return nil }
            return StudioWritingSegment(nodeID: node.id, kind: .token(index: index), text: token.text,
                                        emphasis: emphasis(token, highlight: highlight))
        }
    }

    /// Unlikely words and words the loop changed stand out; likely words stay plain.
    package static func emphasis(_ token: StudioWritingToken, highlight: StudioWritingHighlight) -> Double {
        switch highlight {
        case .none:
            return 0
        case .odds:
            guard let probability = token.probability else { return 0 }
            // Words the model gave 70% or more stay plain; rarer words tint more strongly.
            return min(max((Self.likelyProbability - probability) / Self.likelyProbability, 0), 1)
        case .loops:
            guard let first = token.passes?.first else { return 0 }
            if token.loopChangedChoice { return 1 }
            // A choice the first pass already made but held less firmly than the final pass.
            guard let final = token.logprob else { return 0 }
            return min(max(exp(final) - exp(first.logprob), 0), 1) * 0.6
        }
    }
}

/// A one-line label for a passage in the tray and the map.
package enum StudioWritingLabel {
    package static func excerpt(_ text: String, limit: Int = 80) -> String {
        let flattened = text.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespaces)
        guard flattened.count > limit else { return flattened }
        return String(flattened.prefix(limit - 1)).trimmingCharacters(in: .whitespaces) + "\u{2026}"
    }

    /// The mean probability of a model passage's tokens, as a percentage, or nil without logprobs.
    package static func confidence(_ node: StudioWritingNode) -> Int? {
        let values = (node.tokens ?? []).compactMap(\.probability)
        guard !values.isEmpty else { return nil }
        return Int((values.reduce(0, +) / Double(values.count) * 100).rounded())
    }
}
