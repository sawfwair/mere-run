import Foundation

struct PackingListCheck {
    struct Edit: Encodable {
        let source: String
        let excluded: [String]
        let after: String
    }

    private let sentence: NSRegularExpression
    private let quotation: NSRegularExpression
    private let remove: NSRegularExpression
    private let recap: NSRegularExpression
    private let conditions: NSRegularExpression
    private let reported: NSRegularExpression
    private let item: NSRegularExpression
    private let footwear: NSRegularExpression
    private let removed: NSRegularExpression
    private let heading: NSRegularExpression
    private let otherHeading: NSRegularExpression
    private let bullet: NSRegularExpression

    init(quotation: NSRegularExpression) throws {
        sentence = try NSRegularExpression(pattern: PackingListPatterns.sentence)
        self.quotation = quotation
        remove = try NSRegularExpression(pattern: PackingListPatterns.remove, options: .caseInsensitive)
        recap = try NSRegularExpression(pattern: PackingListPatterns.recap, options: .caseInsensitive)
        conditions = try NSRegularExpression(pattern: PackingListPatterns.conditions, options: .caseInsensitive)
        reported = try NSRegularExpression(pattern: PackingListPatterns.reported, options: .caseInsensitive)
        item = try NSRegularExpression(pattern: PackingListPatterns.item, options: .caseInsensitive)
        footwear = try NSRegularExpression(pattern: PackingListPatterns.footwearReference, options: .caseInsensitive)
        removed = try NSRegularExpression(pattern: PackingListPatterns.removed, options: .caseInsensitive)
        heading = try NSRegularExpression(pattern: PackingListPatterns.heading, options: .caseInsensitive)
        otherHeading = try NSRegularExpression(pattern: PackingListPatterns.otherHeading)
        bullet = try NSRegularExpression(pattern: PackingListPatterns.bullet)
    }

    func verifiedRemoval(in latest: String) -> String? {
        guard !quotation.containsMatch(in: latest) else { return nil }
        let clauses = sentence.split(latest.trimmingCharacters(in: .whitespacesAndNewlines))
        let commands = clauses.indices.filter { remove.entireMatch(in: clauses[$0]) != nil }
        guard commands.count == 1, let command = commands.first else { return nil }
        let following = clauses.dropFirst(command + 1)
        let previous = command > 0 ? clauses[command - 1] : ""
        guard let final = following.last, recap.containsMatch(in: final), !reported.containsMatch(in: previous),
              !following.contains(where: { conditions.containsMatch(in: $0) || footwear.containsMatch(in: $0) }) else { return nil }
        return clauses[command]
    }

    func removingFootwear(from draft: String, latest: String) -> Edit? {
        guard let source = verifiedRemoval(in: latest) else { return nil }
        let lines = draft.components(separatedBy: "\n")
        let plain = lines.map { $0.hasSuffix("\r") ? String($0.dropLast()) : $0 }
        let sections = plain.indices.filter { heading.entireMatch(in: plain[$0]) != nil }
        guard sections.count == 1, let start = sections.first else { return nil }
        let end = plain.indices.dropFirst(start + 1).first { otherHeading.entireMatch(in: plain[$0]) != nil } ?? lines.count
        var excluded = Set<Int>()
        var retained = 0
        var confirmations = 0
        for (index, text) in plain.enumerated() {
            if text.isEmpty { continue }
            if removed.entireMatch(in: text) != nil {
                confirmations += 1
                continue
            }
            if start < index, index < end, let entry = bullet.entireMatch(in: text),
               let textRange = Range(entry.range(withName: "text"), in: text) {
                let payload = text[textRange].trimmingCharacters(in: .whitespacesAndNewlines)
                if item.entireMatch(in: payload) != nil {
                    excluded.insert(index)
                    continue
                }
                retained += 1
            }
            if footwear.containsMatch(in: text) { return nil }
        }
        guard !excluded.isEmpty, retained > 0, confirmations == 1 else { return nil }
        return Edit(source: source, excluded: excluded.sorted().map { plain[$0] },
                    after: lines.enumerated().filter { !excluded.contains($0.offset) }.map(\.element).joined(separator: "\n"))
    }
}

private extension NSRegularExpression {
    func containsMatch(in text: String) -> Bool {
        firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    func entireMatch(in text: String) -> NSTextCheckingResult? {
        let range = NSRange(text.startIndex..., in: text)
        guard let match = firstMatch(in: text, range: range), match.range == range else { return nil }
        return match
    }

    func split(_ text: String) -> [String] {
        let value = text as NSString
        let endings = matches(in: text, range: NSRange(location: 0, length: value.length))
        var parts: [String] = []
        var start = 0
        for ending in endings {
            parts.append(value.substring(with: NSRange(location: start, length: ending.range.location - start)))
            start = NSMaxRange(ending.range)
        }
        parts.append(value.substring(from: start))
        return parts
    }
}
