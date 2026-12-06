import Foundation

struct VoiceQuantityCorrections {
    private let orderStatement: NSRegularExpression
    private let orderRecap: NSRegularExpression
    private let orderConflict: NSRegularExpression
    private let hypotheticalOrder: NSRegularExpression
    private let quantityStatement: NSRegularExpression
    private let quantityAssignment: NSRegularExpression
    private let quantityAmbiguity: NSRegularExpression
    private let quotation: NSRegularExpression
    private let sentences: NSRegularExpression
    private let numberMention: NSRegularExpression
    private let lastWordAnd: NSRegularExpression

    init(quotation: NSRegularExpression) throws {
        self.quotation = quotation
        orderStatement = try Self.pattern(VoiceQuantityPatterns.orderStatement)
        orderRecap = try Self.pattern(VoiceQuantityPatterns.orderRecap)
        orderConflict = try Self.pattern(VoiceQuantityPatterns.orderConflict)
        hypotheticalOrder = try Self.pattern(VoiceQuantityPatterns.hypotheticalOrder)
        quantityStatement = try Self.pattern(VoiceQuantityPatterns.quantityStatement)
        quantityAssignment = try Self.pattern(VoiceQuantityPatterns.quantityAssignment)
        quantityAmbiguity = try Self.pattern(VoiceQuantityPatterns.quantityAmbiguity)
        sentences = try Self.pattern(VoiceQuantityPatterns.sentences)
        numberMention = try Self.pattern(#"\b"# + VoiceQuantityPatterns.number + #"\b"#)
        lastWordAnd = try Self.pattern(#"\band$"#)
    }

    func repairingOrder(_ draft: String, with latest: String) -> String? {
        guard !Self.contains(quotation, latest), let instruction = Self.unique(orderStatement, in: latest) else { return nil }
        let buy = Self.capture(instruction, "oldSkip", from: latest).lowercased()
        let skip = Self.capture(instruction, "oldBuy", from: latest).lowercased()
        let buyWords = Set(buy.split(separator: " ").map(String.init))
        let skipWords = Set(skip.split(separator: " ").map(String.init))
        guard buyWords.isDisjoint(with: skipWords), buyWords.union(skipWords).isDisjoint(with: VoiceQuantityPatterns.orderPronouns),
              let range = Range(instruction.range, in: latest) else { return nil }
        let before = String(latest[..<range.lowerBound])
        let after = Self.trim(String(latest[range.upperBound...]))
        guard let last = Self.split(before, at: sentences).last, !Self.contains(hypotheticalOrder, last),
              Self.entire(orderRecap, after), !Self.contains(orderConflict, after),
              let buyWord = try? Self.pattern(Self.term(buy)), let skipWord = try? Self.pattern(Self.term(skip)),
              !Self.contains(buyWord, after), !Self.contains(skipWord, after),
              Self.unique(buyWord, in: draft) != nil, Self.unique(skipWord, in: draft) != nil else { return nil }
        return replaceStaleOrder(draft, buy: buy, skip: skip)
    }

    private func replaceStaleOrder(_ draft: String, buy: String, skip: String) -> String? {
        let buyPattern = "(?:double|increase) (?:the )?" + Self.escaped(skip) + #"(?: order)?(?=[.?!])"#
        let skipPattern = "(?:keep (?:the )?" + Self.escaped(buy) + " order as is|the " + Self.escaped(buy)
            + #" order remains unchanged(?: as you confirmed stock is sufficient)?)(?=[.?!])"#
        guard let pendingBuy = try? Self.pattern(buyPattern), let pendingSkip = try? Self.pattern(skipPattern),
              let formerBuy = Self.unique(pendingBuy, in: draft), let formerSkip = Self.unique(pendingSkip, in: draft),
              let buyRange = Range(formerBuy.range, in: draft), let skipRange = Range(formerSkip.range, in: draft) else { return nil }
        let buyLead = Self.trim(String(draft[..<buyRange.lowerBound]))
        guard buyLead.hasSuffix("*") || buyLead.hasSuffix("-") || Self.contains(lastWordAnd, buyLead) else { return nil }
        let skipLead = Self.trim(String(draft[..<skipRange.lowerBound]))
        if let last = skipLead.last, !".:*-".contains(last) { return nil }
        let replacements = [
            (formerBuy.range, Self.matchingCase("order more \(buy)", of: draft[buyRange])),
            (formerSkip.range, Self.matchingCase("no additional \(skip) is needed", of: draft[skipRange])),
        ]
        let result = NSMutableString(string: draft)
        for (range, replacement) in replacements.sorted(by: { $0.0.location > $1.0.location }) {
            result.replaceCharacters(in: range, with: replacement)
        }
        return String(result)
    }

    func repairingRelativeQuantity(_ draft: String, with transcripts: [String]) -> String? {
        guard let latest = transcripts.last.map(Self.trim), !Self.contains(quotation, latest),
              let instruction = quantityStatement.firstMatch(in: latest, range: NSRange(latest.startIndex..., in: latest)),
              let interval = Range(instruction.range, in: latest) else { return nil }
        let name = Self.capture(instruction, "name", from: latest).lowercased()
        guard let first = name.split(separator: " ").first,
              !VoiceQuantityPatterns.quantityPronouns.contains(String(first)),
              let item = try? Self.pattern(Self.term(name)),
              !Self.contains(item, String(latest[..<interval.lowerBound])),
              let proposed = Self.count(Self.capture(instruction, "initial", from: latest)),
              let delta = Self.count(Self.capture(instruction, "revised", from: latest)), proposed != delta else { return nil }
        let originalUnit = Self.capture(instruction, "unit", from: latest).lowercased()
        let revisedUnit = Self.capture(instruction, "revisedUnit", from: latest).lowercased()
        guard let (unit, plural) = VoiceQuantityPatterns.units.first(where: { $0.key == originalUnit || $0.value == originalUnit }),
              originalUnit == (proposed == 1 ? unit : plural), revisedUnit == (delta == 1 ? unit : plural),
              let existing = earlierQuantity(for: name, item: item, unit: unit, plural: plural, in: Array(transcripts.dropLast())),
              existing + delta <= 20 else { return nil }
        return rewriteQuantity(draft, name: name, item: item, delta: delta, unit: revisedUnit, confirmedTotal: existing + delta)
    }

    private func earlierQuantity(for name: String, item: NSRegularExpression, unit: String, plural: String, in earlier: [String]) -> Int? {
        let text = earlier.joined(separator: " ")
        let pattern = #"\b(?<initial>"# + VoiceQuantityPatterns.number + ") (?<unit>" + unit + "|" + plural
            + ") of " + Self.term(name, leading: false)
        guard Self.unique(item, in: text) != nil,
              let source = earlier.first(where: { Self.contains(item, $0) }), !Self.contains(quotation, source),
              let statement = Self.split(source, at: sentences).first(where: { Self.contains(item, $0) }),
              Self.contains(quantityAssignment, statement),
              !Self.contains(quantityAmbiguity, statement), let exact = try? Self.pattern(pattern),
              let proof = exact.firstMatch(in: statement, range: NSRange(statement.startIndex..., in: statement)),
              let value = Self.count(Self.capture(proof, "initial", from: statement)),
              Self.capture(proof, "unit", from: statement).lowercased() == (value == 1 ? unit : plural) else { return nil }
        return value
    }

    private func rewriteQuantity(
        _ draft: String, name: String, item: NSRegularExpression, delta: Int, unit: String, confirmedTotal: Int
    ) -> String? {
        let pattern = #"(?m)^[-*] +(?<count>"# + String(delta) + ") " + unit + " of " + Self.escaped(name) + #"\.?\r?$"#
        let confirmation = #"^.*\b(?:we['’]ve|i['’]ve) added the extra "# + Self.escaped(name) + #"(?= and |[.!?])"#
        guard let numbered = try? Self.pattern(pattern), let acknowledgment = try? Self.pattern(confirmation),
              let row = Self.unique(numbered, in: draft), let range = Range(row.range, in: draft),
              let count = Range(row.range(withName: "count"), in: draft) else { return nil }
        let rest = String(draft[..<range.lowerBound]) + String(draft[range.upperBound...])
        let others = rest.components(separatedBy: .newlines).filter { Self.contains(item, $0) }
        guard others.count <= 1,
              others.allSatisfy({ Self.contains(acknowledgment, $0) && !Self.contains(numberMention, $0) }) else { return nil }
        return draft.replacingCharacters(in: count, with: String(confirmedTotal))
    }

    private static func count(_ word: String) -> Int? {
        VoiceQuantityPatterns.counts[word.lowercased()] ?? Int(word)
    }

    private static func escaped(_ text: String) -> String {
        NSRegularExpression.escapedPattern(for: text)
    }

    private static func term(_ text: String, leading: Bool = true) -> String {
        (leading ? #"\b"# : "") + escaped(text) + #"\b"#
    }

    private static func matchingCase(_ text: String, of old: Substring) -> String {
        guard old.first?.isUppercase == true else { return text }
        return text.prefix(1).uppercased() + text.dropFirst()
    }

    private static func pattern(_ pattern: String) throws -> NSRegularExpression {
        try NSRegularExpression(pattern: pattern, options: .caseInsensitive)
    }

    private static func matches(_ pattern: NSRegularExpression, in text: String) -> [NSTextCheckingResult] {
        pattern.matches(in: text, range: NSRange(text.startIndex..., in: text))
    }

    private static func unique(_ pattern: NSRegularExpression, in text: String) -> NSTextCheckingResult? {
        let choices = matches(pattern, in: text)
        return choices.count == 1 ? choices.first : nil
    }

    private static func entire(_ pattern: NSRegularExpression, _ text: String) -> Bool {
        let range = NSRange(text.startIndex..., in: text)
        return pattern.firstMatch(in: text, range: range)?.range == range
    }

    private static func contains(_ pattern: NSRegularExpression, _ text: String) -> Bool {
        pattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    private static func capture(_ match: NSTextCheckingResult, _ label: String, from text: String) -> String {
        guard let range = Range(match.range(withName: label), in: text) else { return "" }
        return String(text[range])
    }

    private static func trim(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func split(_ text: String, at pattern: NSRegularExpression) -> [String] {
        var fragments: [String] = []
        var start = text.startIndex
        for boundary in matches(pattern, in: text) {
            guard let range = Range(boundary.range, in: text) else { continue }
            fragments.append(String(text[start..<range.lowerBound]))
            start = range.upperBound
        }
        fragments.append(String(text[start...]))
        return fragments
    }
}
