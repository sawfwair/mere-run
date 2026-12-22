import Foundation

struct ScopedVoiceEdits {
    private let groupBoundary: NSRegularExpression
    private let groupScope: NSRegularExpression
    private let groupObjects: NSRegularExpression
    private let groupConditions: NSRegularExpression
    private let groupRetraction: NSRegularExpression
    private let sentence: NSRegularExpression
    private let concurrency: NSRegularExpression
    private let quotation: NSRegularExpression
    private let item: NSRegularExpression
    private let total: NSRegularExpression
    private let closing: NSRegularExpression
    private let duration: NSRegularExpression
    private let durationComponent: NSRegularExpression
    private let minutesFormat: NSRegularExpression
    private let normalWord: NSRegularExpression
    private let numberedLine: NSRegularExpression
    private let indirectRevision: NSRegularExpression

    init(quotation: NSRegularExpression) throws {
        self.quotation = quotation
        groupBoundary = try Self.pattern(ScopedVoicePatterns.groupBoundary, ignoreCase: false)
        groupScope = try Self.pattern(ScopedVoicePatterns.groupScope)
        groupObjects = try Self.pattern(ScopedVoicePatterns.groupObjects)
        groupConditions = try Self.pattern(ScopedVoicePatterns.groupConditions)
        groupRetraction = try Self.pattern(ScopedVoicePatterns.groupRetraction)
        sentence = try Self.pattern(ScopedVoicePatterns.sentence, ignoreCase: false)
        concurrency = try Self.pattern(ScopedVoicePatterns.concurrency)
        item = try Self.pattern(ScopedVoicePatterns.item)
        total = try Self.pattern(ScopedVoicePatterns.total)
        closing = try Self.pattern(ScopedVoicePatterns.closing)
        duration = try Self.pattern(#"\b"# + ScopedVoicePatterns.duration + #"\b"#)
        durationComponent = try Self.pattern(#"([0-9]+) (hours?|minutes?)"#)
        minutesFormat = try Self.pattern(ScopedVoicePatterns.minutesFormat)
        normalWord = try Self.pattern(ScopedVoicePatterns.word)
        numberedLine = try Self.pattern(#"^[0-9]{1,2}\. "#)
        indirectRevision = try Self.pattern(#"^(?:it|that step)\b.*\b(?:minutes?|hours?|half|double|longer|shorter)\b"#)
    }

    func changesWholeGroup(_ latest: String) -> Bool {
        guard !Self.contains(quotation, latest) else { return false }
        let clauses = Self.split(latest, at: groupBoundary)
        let matches = clauses.indices.filter { index in
            guard let match = Self.entire(groupScope, clauses[index]) else { return false }
            return Self.contains(groupObjects, Self.capture(match, "subject", clauses[index]))
        }
        guard matches.count == 1, let index = matches.first else { return false }
        return !clauses[index...].contains(where: { Self.contains(groupConditions, $0) })
            && !clauses.dropFirst(index + 1).contains(where: { Self.contains(groupRetraction, $0) })
    }

    func correctingElapsedTime(_ draft: String, with transcripts: [String]) -> String? {
        let statements = transcripts.flatMap { transcript in
            let quoted = Self.contains(quotation, transcript)
            return Self.split(transcript, at: sentence).map { Statement(text: $0, quoted: quoted) }
        }
        guard let final = statements.last, !final.quoted,
              let witness = Self.entire(concurrency, final.text) else { return nil }
        let subject = Self.capture(witness, "subject", final.text)
        let action = Self.capture(witness, "action", final.text)
        let label = keys(subject + " " + action)
        guard let spoken = earlierDuration(for: subject, action: action, in: Array(statements.dropLast())),
              let schedule = schedule(in: draft) else { return nil }
        let matching = schedule.steps.filter { keys($0.label) == label }
        guard matching.count == 1, let step = matching.first, step.minutes == spoken else { return nil }
        let elapsed = schedule.minutes - step.minutes
        guard elapsed >= step.minutes else { return nil }
        var lines = schedule.lines
        let suffix = lines[schedule.totalIndex].hasSuffix("\r") ? "\r" : ""
        lines[schedule.totalIndex] = schedule.lead + render(schedule.notation, minutes: elapsed) + schedule.period + suffix
        return lines.joined(separator: "\n")
    }

    private struct Statement {
        let text: String
        let quoted: Bool
    }

    private struct Step {
        let index: Int
        let label: String
        let minutes: Int
    }

    private struct Schedule {
        let lines: [String]
        let totalIndex: Int
        let lead: String
        let notation: String
        let period: String
        let minutes: Int
        let steps: [Step]
    }

    private func schedule(in draft: String) -> Schedule? {
        let lines = draft.components(separatedBy: "\n")
        let text = lines.map(Self.withoutCarriageReturn)
        let totals = text.indices.compactMap { index in
            Self.entire(total, text[index]).map { (index, $0) }
        }
        guard totals.count == 1, let (totalIndex, tally) = totals.first else { return nil }
        let following = text.dropFirst(totalIndex + 1).map(Self.trim).filter { !$0.isEmpty }
        if let footer = following.first, following.count != 1 || Self.entire(closing, footer) == nil { return nil }
        var steps: [Step] = []
        for index in text.indices.prefix(totalIndex) where Self.contains(numberedLine, text[index]) {
            let line = text[index]
            guard let match = Self.entire(item, line),
                  Int(Self.capture(match, "order", line)) == steps.count + 1,
                  let minutes = self.minutes(in: Self.capture(match, "duration", line)) else { return nil }
            steps.append(Step(index: index, label: Self.capture(match, "label", line), minutes: minutes))
        }
        let notation = Self.capture(tally, "duration", text[totalIndex])
        guard steps.count >= 2, let first = steps.first, let last = steps.last,
              !Self.contains(duration, text.prefix(first.index).joined(separator: "\n")),
              text[first.index...last.index].allSatisfy({ Self.trim($0).isEmpty || Self.entire(item, $0) != nil }),
              text[(last.index + 1)..<totalIndex].allSatisfy({ Self.trim($0).isEmpty }),
              let minutes = minutes(in: notation), steps.reduce(0, { $0 + $1.minutes }) == minutes else { return nil }
        return Schedule(lines: lines, totalIndex: totalIndex, lead: Self.capture(tally, "lead", text[totalIndex]),
                        notation: notation, period: Self.capture(tally, "period", text[totalIndex]),
                        minutes: minutes, steps: steps)
    }

    private func earlierDuration(for subject: String, action: String, in statements: [Statement]) -> Int? {
        let subject = NSRegularExpression.escapedPattern(for: subject)
        let action = NSRegularExpression.escapedPattern(for: action)
        let prefix = #"(?:but )?(?:then )?(?:after "# + ScopedVoicePatterns.word + #",? )?"#
        let source = #"the "# + subject + #" (?:needs to|should|must|will|can) "# + action
        let amount = #"(?: over (?:low|medium|high) heat)? for (?:just (?:like )?)?(?<duration>"#
            + ScopedVoicePatterns.duration + #")"#
        let ending = #"(?: to "# + ScopedVoicePatterns.word + #"(?: up)?)?[.!]?"#
        guard let earlier = try? Self.pattern(prefix + source + amount + ending),
              let mention = try? Self.pattern(#"\b"# + subject + #"\b"#) else { return nil }
        let evidence = statements.indices.compactMap { index in
            Self.entire(earlier, statements[index].text).map { (index, $0) }
        }
        guard evidence.count == 1, let (index, match) = evidence.first, !statements[index].quoted,
              !statements.dropFirst(index + 1).contains(where: {
                  Self.contains(mention, $0.text) || Self.contains(indirectRevision, $0.text)
              }) else { return nil }
        return minutes(in: Self.capture(match, "duration", statements[index].text))
    }

    private func keys(_ phrase: String) -> [String] {
        let text = phrase.lowercased() as NSString
        return normalWord.matches(in: text as String, range: NSRange(location: 0, length: text.length))
            .map { text.substring(with: $0.range) }.sorted()
    }

    private func expressions(_ value: String) -> [String] {
        let pieces = value.components(separatedBy: " (")
        return pieces.count == 2 ? [pieces[0], String(pieces[1].dropLast())] : pieces
    }

    private func minutes(in value: String) -> Int? {
        let amounts = expressions(value).map { component in
            let text = component as NSString
            return durationComponent.matches(in: component, range: NSRange(location: 0, length: text.length))
                .reduce(0) { amount, match in
                    let number = Int(text.substring(with: match.range(at: 1))) ?? 0
                    let unit = text.substring(with: match.range(at: 2)).lowercased()
                    return amount + number * (unit.hasPrefix("hour") ? 60 : 1)
                }
        }
        guard let first = amounts.first, first > 0, amounts.allSatisfy({ $0 == first }) else { return nil }
        return first
    }

    private func render(_ notation: String, minutes: Int) -> String {
        func unit(_ description: String, _ value: Int) -> String {
            "\(value) \(description)" + (value == 1 ? "" : "s")
        }
        let formatted = expressions(notation).map { style in
            if Self.entire(minutesFormat, style) != nil { return unit("minute", minutes) }
            let hours = minutes / 60
            let remainder = minutes % 60
            return [hours > 0 ? unit("hour", hours) : nil, remainder > 0 ? unit("minute", remainder) : nil]
                .compactMap { $0 }.joined(separator: " and ")
        }
        return formatted.count == 2 ? "\(formatted[0]) (\(formatted[1]))" : formatted[0]
    }

    private static func pattern(_ source: String, ignoreCase: Bool = true) throws -> NSRegularExpression {
        try NSRegularExpression(pattern: source, options: ignoreCase ? .caseInsensitive : [])
    }

    private static func entire(_ expression: NSRegularExpression, _ text: String) -> NSTextCheckingResult? {
        let range = NSRange(text.startIndex..., in: text)
        guard let match = expression.firstMatch(in: text, range: range), match.range == range else { return nil }
        return match
    }

    private static func contains(_ expression: NSRegularExpression, _ text: String) -> Bool {
        expression.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    private static func capture(_ match: NSTextCheckingResult, _ group: String, _ text: String) -> String {
        guard let range = Range(match.range(withName: group), in: text) else { return "" }
        return String(text[range])
    }

    private static func trim(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func withoutCarriageReturn(_ text: String) -> String {
        text.hasSuffix("\r") ? String(text.dropLast()) : text
    }

    private static func split(_ text: String, at expression: NSRegularExpression) -> [String] {
        let source = trim(text) as NSString
        let range = NSRange(location: 0, length: source.length)
        var pieces: [String] = []
        var start = 0
        for match in expression.matches(in: source as String, range: range) {
            pieces.append(trim(source.substring(with: NSRange(location: start, length: match.range.location - start))))
            start = NSMaxRange(match.range)
        }
        pieces.append(trim(source.substring(from: start)))
        return pieces
    }
}
