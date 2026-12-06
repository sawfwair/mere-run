import Foundation

struct CheckedVoiceHistoryRepairs {
    private let restore: VoiceHistoryPattern
    private let recap: VoiceHistoryPattern
    private let assignment: VoiceHistoryPattern
    private let review: VoiceHistoryPattern
    private let numeral: VoiceHistoryPattern
    private let quote: VoiceHistoryPattern
    private let uncertainScope: VoiceHistoryPattern
    private let politeRecap: VoiceHistoryPattern
    private let stop: VoiceHistoryPattern
    private let sentence: VoiceHistoryPattern
    private let retracted: VoiceHistoryPattern
    private let returnUpdate: VoiceHistoryPattern
    private let returnDate: VoiceHistoryPattern
    private let destination: VoiceHistoryPattern
    private let itinerarySections: VoiceHistoryPattern
    private let flightFields: VoiceHistoryPattern
    private let dayAtEnd: VoiceHistoryPattern
    private let itineraryNote: VoiceHistoryPattern

    init(quotation: NSRegularExpression) throws {
        restore = try VoiceHistoryPattern(VoiceHistoryPatterns.restore)
        recap = try VoiceHistoryPattern(VoiceHistoryPatterns.recap)
        assignment = try VoiceHistoryPattern(VoiceHistoryPatterns.assignment)
        review = try VoiceHistoryPattern(VoiceHistoryPatterns.review, options: [.caseInsensitive, .anchorsMatchLines])
        numeral = try VoiceHistoryPattern(VoiceHistoryPatterns.numeral)
        quote = VoiceHistoryPattern(quotation)
        uncertainScope = try VoiceHistoryPattern(VoiceHistoryPatterns.uncertainScope)
        politeRecap = try VoiceHistoryPattern(VoiceHistoryPatterns.politeRecap)
        stop = try VoiceHistoryPattern(VoiceHistoryPatterns.stop)
        sentence = try VoiceHistoryPattern(VoiceHistoryPatterns.sentence, options: [])
        retracted = try VoiceHistoryPattern(VoiceHistoryPatterns.retracted)
        returnUpdate = try VoiceHistoryPattern(VoiceHistoryPatterns.returnUpdate, options: [])
        returnDate = try VoiceHistoryPattern(VoiceHistoryPatterns.returnDate)
        destination = try VoiceHistoryPattern(VoiceHistoryPatterns.destination, options: [])
        itinerarySections = try VoiceHistoryPattern(VoiceHistoryPatterns.itinerarySections, options: [])
        flightFields = try VoiceHistoryPattern(VoiceHistoryPatterns.flightFields, options: [])
        dayAtEnd = try VoiceHistoryPattern(VoiceHistoryPatterns.dayAtEnd)
        itineraryNote = try VoiceHistoryPattern(
            #"Please (?:let me know if these details are correct so I can proceed with the booking\.|"#
                + #"note that you also mentioned flying into [^.]+\. Would you like me to proceed with the return to [^?]+\?)"#,
            options: []
        )
    }

    func restoringAssignment(_ draft: String, transcripts: [String], history: [String?]) -> String? {
        guard transcripts.count >= 3, history.count == transcripts.count - 1,
              let finalText = transcripts.last, let older = history[history.count - 2],
              let previousReply = history.last ?? nil, !older.isEmpty, !previousReply.isEmpty else { return nil }
        let final = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !quote.contains(final), !uncertainScope.contains(final), review.contains(draft), !numeral.contains(draft),
              let restoration = restore.unique(final) else { return nil }
        let name = restoration.text("name", in: final).lowercased()
        let pronouns = ["it", "them", "that", "those", "these", "this", "which", "all", "them all", "everything"]
        let escaped = NSRegularExpression.escapedPattern(for: name)
        guard !pronouns.contains(name), let namePattern = try? VoiceHistoryPattern("\\b" + escaped + "\\b"),
              !namePattern.contains(draft), !namePattern.contains(previousReply) else { return nil }
        let before = restoration.prefix(in: final)
        let after = restoration.suffix(in: final).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let request = recap.first(after), !stop.contains(sentence.lastSegment(before)), !stop.contains(after),
              !retracted.contains(after), !namePattern.contains(request.suffix(in: after)) else { return nil }
        let previous = transcripts[transcripts.count - 2]
        guard !quote.contains(previous), let withdrawn = withdrawal(escaped, in: previous),
              !namePattern.contains(withdrawn.suffix(in: previous)) else { return nil }
        let explicitlyAssigned = withdrawn.prefix(in: previous)

        var lines = draft.components(separatedBy: "\n")
        let matching = lines.indices.compactMap { i -> (Int, String)? in
            let line = lines[i].hasSuffix("\r") ? String(lines[i].dropLast()) : lines[i]
            guard let bullet = assignment.entire(line) else { return nil }
            let partner = bullet.text("name", in: line).lowercased()
            let actions = [bullet.text("first", in: line).lowercased(), bullet.text("second", in: line).lowercased()]
            guard confirmsGrouping(name: escaped, partner: partner, actions: actions, olderReply: older,
                                   assignments: explicitlyAssigned) else { return nil }
            let head = bullet.text("lead", in: line) + bullet.text("name", in: line)
            let revised = head + " and " + name.capitalized + bullet.text("ending", in: line)
            return (i, revised + (lines[i].hasSuffix("\r") ? "\r" : ""))
        }
        guard matching.count == 1, let match = matching.first else { return nil }
        lines[match.0] = match.1
        return lines.joined(separator: "\n")
    }

    private func withdrawal(_ name: String, in text: String) -> NSTextCheckingResult? {
        let expression = #"(?:^|(?<=[.!?]))\s*(?:just )?(?:forget|drop|remove) (?:the )?"# + name
            + "(?: " + VoiceHistoryPatterns.categories + #")?[.]?(?=$|[.!?]\s|(?<=[.!?])\s)"#
        return (try? VoiceHistoryPattern(expression))?.unique(text)
    }

    private func confirmsGrouping(name: String, partner: String, actions: [String], olderReply: String,
                                  assignments: String) -> Bool {
        let fullPartner = NSRegularExpression.escapedPattern(for: partner)
        let firstPartner = partner.split(separator: " ").first.map(String.init) ?? partner
        let firstWord = NSRegularExpression.escapedPattern(for: firstPartner)
        let categories = VoiceHistoryPatterns.categories
        let earlier = #"\bfor (?:your |the )?"# + fullPartner + " and (?:the )?" + name + " " + categories
            + ", you (?:would|will) (?<action>" + VoiceHistoryPatterns.action
            + #")(?: yourself)?, and a human editor (?:would|will) (?:do|perform) the final (?:review|oversight)\."#
        let peer = fullPartner == firstWord ? fullPartner : fullPartner + "|" + firstWord
        let pattern = #"\bfor (?:the )?"# + name + " and (?:the )?(?:" + peer + ")(?: " + categories + ")?, +"
        guard let anchor = (try? VoiceHistoryPattern(earlier))?.unique(olderReply),
              actions.contains(anchor.text("action", in: olderReply).lowercased()),
              let source = (try? VoiceHistoryPattern(pattern))?.unique(assignments) else { return false }
        let statements = source.suffix(in: assignments)
        return actions.allSatisfy { action in
            let phrase = #"(?:^|(?<=[.!?]))\s*"# + VoiceHistoryPatterns.firstPerson + " "
                + NSRegularExpression.escapedPattern(for: action) + "(?=$|[.!?,]| and then )"
            return (try? VoiceHistoryPattern(phrase))?.unique(statements) != nil
        }
    }

    func correctingReturnItinerary(_ answer: String, transcripts: [String]) -> String? {
        guard let final = transcripts.last, !quote.contains(final), !uncertainScope.contains(politeRecap.removingMatches(in: final)),
              let update = returnUpdate.first(final),
              let old = Self.day(update.text("old", in: final)), let new = Self.day(update.text("new", in: final)),
              old != new else { return nil }
        let priorDates = transcripts.dropLast().flatMap { text in
            let isQuoted = quote.contains(text)
            return returnDate.matches(text).map { (day: Self.day($0.text("day", in: text)), quoted: isQuoted) }
        }
        guard let lastDate = priorDates.last, !lastDate.quoted, lastDate.day == old else { return nil }

        let closing = "\n\nWould you like me to proceed with booking these flights?"
        let draft = answer.hasSuffix(closing) ? String(answer.dropLast(closing.count)) : answer
        let sections = itinerarySections.matches(draft)
        guard sections.map({ $0.text(in: draft) }) == ["**Outbound Flight:**", "**Return Flight:**"] else { return nil }
        let body = sections[1].suffix(in: draft)
        let fields = flightFields.matches(body)
        let keys = fields.map { $0.text(1, in: body) }
        guard keys == ["Date", "Route", "Airline", "Details", "Price"] else { return nil }
        let values = fields.map { $0.text(2, in: body) }
        let expected = zip(keys, values).map { "*   **\($0):** \($1)" }.joined(separator: "\n")
        let noteStart = body.range(of: "\n\n")
        let displayed = noteStart.map { String(body[..<$0.lowerBound]) } ?? body
        guard displayed.trimmingCharacters(in: .whitespacesAndNewlines) == expected,
              let route = destination.entire(values[1]), let day = dayAtEnd.first(values[0]),
              route.text("previous", in: values[1]).caseInsensitiveCompare(update.text("city", in: final)) != .orderedSame,
              Self.day(day.text(in: values[0]).trimmingCharacters(in: .whitespacesAndNewlines)) == new else { return nil }
        if let noteStart {
            let note = String(body[noteStart.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard itineraryNote.entire(note) != nil else { return nil }
        }
        let prefix = sections[1].prefix(in: draft)
        let origin = route.text("origin", in: values[1])
        let city = update.text("city", in: final)
        return prefix + "**Return Flight:**\n*   **Date:** \(values[0])\n*   **Route:** \(origin) to \(city)\n"
            + "*   **Preferred airline:** \(values[2])\n*   **Schedule and fare:** To be checked for the revised return."
    }

    private static func day(_ text: String) -> Int? {
        let normalized = text.lowercased().replacingOccurrences(of: "-", with: " ")
        if let index = VoiceHistoryPatterns.ordinals.firstIndex(of: normalized) { return index + 1 }
        guard let n = Int(normalized.dropLast(2)), (1...31).contains(n) else { return nil }
        return n
    }
}

private struct VoiceHistoryPattern {
    private let expression: NSRegularExpression

    init(_ pattern: String, options: NSRegularExpression.Options = .caseInsensitive) throws {
        expression = try NSRegularExpression(pattern: pattern, options: options)
    }

    init(_ expression: NSRegularExpression) {
        self.expression = expression
    }

    func first(_ text: String) -> NSTextCheckingResult? {
        expression.firstMatch(in: text, range: NSRange(text.startIndex..., in: text))
    }

    func contains(_ text: String) -> Bool { first(text) != nil }

    func entire(_ text: String) -> NSTextCheckingResult? {
        guard let result = first(text), result.range == NSRange(text.startIndex..., in: text) else { return nil }
        return result
    }

    func unique(_ text: String) -> NSTextCheckingResult? {
        let results = matches(text)
        return results.count == 1 ? results.first : nil
    }

    func matches(_ text: String) -> [NSTextCheckingResult] {
        expression.matches(in: text, range: NSRange(text.startIndex..., in: text))
    }

    func lastSegment(_ text: String) -> String {
        matches(text).last?.suffix(in: text) ?? text
    }

    func removingMatches(in text: String) -> String {
        expression.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "")
    }
}

private extension NSTextCheckingResult {
    func text(_ index: Int = 0, in value: String) -> String { extract(range(at: index), from: value) }
    func text(_ name: String, in value: String) -> String { extract(range(withName: name), from: value) }
    func prefix(in value: String) -> String { extract(NSRange(location: 0, length: range.location), from: value) }
    func suffix(in value: String) -> String {
        let end = NSMaxRange(range)
        return extract(NSRange(location: end, length: value.utf16.count - end), from: value)
    }

    private func extract(_ selection: NSRange, from value: String) -> String {
        guard let matched = Range(selection, in: value) else { return "" }
        return String(value[matched])
    }
}
