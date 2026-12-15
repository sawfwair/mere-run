import Foundation
import MereRunCore

enum VoiceConstraintVerifier {
    enum Relation: Equatable, Sendable {
        case atLeast
        case atMost
        case fewerThan
        case moreThan
        case exactly
    }

    enum Constraint: Equatable, Sendable {
        case wordCount(Relation, Int)
        case sentenceCount(Relation, Int)
        case letterFrequency(Character, Relation, Int)
        case noCommas
        case allUppercase
        case allLowercase
        case wrappedInDoubleQuotes
        case postscript(String)
        case markdownHighlightsAtLeast(Int)
        case numberedSections(prefix: String, count: Int)
        case titleInDoubleAngleBrackets
        case validJSON
        case placeholdersAtLeast(Int)
        case paragraphDividers(Int)
        case bulletCount(Int)
        case repeatPrompt(String)
        case endPhrase(String)
        case constrainedYesNoMaybe
    }

    private static let numberWords: [String: Int] = [
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
        "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
        "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
        "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
        "hundred": 100, "thousand": 1000,
    ]

    static func detect(in request: String) -> [Constraint] {
        var found: [Constraint] = []
        let lowered = request.lowercased()

        // Word count constraints
        detectCountConstraint(in: lowered, unit: "words?", into: &found) { .wordCount($0, $1) }
        // Sentence count constraints
        detectCountConstraint(in: lowered, unit: "sentences?", into: &found) { .sentenceCount($0, $1) }

        // Letter frequency constraints (e.g. "letter T should appear at most once", "letter a less than 3 times")
        if let letterMatch = lowered.firstMatch(
            of: #/\bletter\s+['"]?([a-z])['"]?\s+(?:should\s+|must\s+)?appear\s+(at\s+least|at\s+most|less\s+than|fewer\s+than|more\s+than|no\s+more\s+than|no\s+fewer\s+than|exactly)?\s*([a-z0-9\-\s]+?)\s*(?:times?|once|twice)\b/#
        ) {
            let char = Character(String(letterMatch.1))
            let relText = letterMatch.2.map(String.init) ?? "exactly"
            let rawNum = String(letterMatch.3).trimmingCharacters(in: .whitespacesAndNewlines)
            let count: Int?
            if letterMatch.0.hasSuffix("once") {
                count = 1
            } else if letterMatch.0.hasSuffix("twice") {
                count = 2
            } else {
                count = parseSpokenNumber(rawNum)
            }
            if let count, let relation = parseRelation(relText) {
                found.append(.letterFrequency(char, relation, count))
            }
        } else if let onceMatch = lowered.firstMatch(
            of: #/\bletter\s+['"]?([a-z])['"]?\s+(?:should\s+|must\s+)?appear\s+(at\s+most|at\s+least|less\s+than|more\s+than)\s+(once|twice)\b/#
        ) {
            let char = Character(String(onceMatch.1))
            let count = onceMatch.3 == "once" ? 1 : 2
            if let relation = parseRelation(String(onceMatch.2)) {
                found.append(.letterFrequency(char, relation, count))
            }
        } else if let forbidLetter = lowered.firstMatch(
            of: #/\b(?:do\s+not\s+(?:use|contain|include)|without\s+(?:using\s+)?|avoid\s+(?:using\s+)?)\s*the\s+letter\s+['"]?([a-z])['"]?\b/#
        ) {
            found.append(.letterFrequency(Character(String(forbidLetter.1)), .atMost, 0))
        }

        // No commas
        if lowered.firstMatch(of: #/\b(?:do\s+not|don['’]t|never)\s+use\s+(?:any\s+)?commas\b|\bno\s+commas\b|\bwithout\s+(?:any\s+)?commas\b/#) != nil {
            found.append(.noCommas)
        }

        // All uppercase / all lowercase (guard against "words in all capital letters should appear...")
        if lowered.firstMatch(of: #/\b(?:entire\s+(?:response|reply|output)|response|reply)\s+(?:should\s+be\s+|must\s+be\s+)?(?:in\s+)?(?:english\s+and\s+)?(?:in\s+)?(?:all\s+capital\s+letters|all\s+uppercase|all\s+caps)\b|\bonly\s+use\s+capital\s+letters\b/#) != nil {
            found.append(.allUppercase)
        }
        if lowered.firstMatch(of: #/\b(?:entire\s+(?:response|reply|output)|response|reply)\s+(?:should\s+be\s+|must\s+be\s+)?(?:in\s+)?(?:all\s+lowercase|lowercase\s+only)\b|\bno\s+capital\s+letters\b|\bwithout\s+(?:using\s+)?(?:any\s+)?capital\s+letters\b/#) != nil {
            found.append(.allLowercase)
        }

        // Double quotation marks wrap
        if lowered.firstMatch(of: #/\b(?:wrap|enclose|put)\s+(?:your\s+)?(?:entire\s+)?(?:response|reply|answer|output)\s+(?:with|in)\s+double\s+quotation\s+marks\b|\bwrap\s+(?:your\s+)?(?:entire\s+)?(?:response|reply)\s+in\s+double\s+quotes\b/#) != nil {
            found.append(.wrappedInDoubleQuotes)
        }

        // Postscript marker
        if lowered.firstMatch(of: #/\bpostscript\b|\bp\.?\s*s\.?\b/#) != nil {
            if lowered.contains("p.p.s") || lowered.contains("p p s") {
                found.append(.postscript("P.P.S."))
            } else {
                found.append(.postscript("P.S."))
            }
        }

        // Markdown highlighted sections (*...*)
        if lowered.contains("highlight") && (lowered.contains("markdown") || lowered.contains("asterisk") || lowered.contains("italic") || lowered.contains("bold")) {
            if let match = lowered.firstMatch(
                of: #/\b(?:at\s+least|minimum\s+of)?\s*([a-z0-9\-]+)\s+(?:highlighted\s+)?(?:sections?|words?|phrases?|parts?)\b/#
            ), let count = parseSpokenNumber(String(match.1)), count >= 1 {
                found.append(.markdownHighlightsAtLeast(count))
            }
        }

        // Numbered sections (e.g., "four sections marked with the phrase Section X" or "start with section X")
        if let secMatch = request.firstMatch(
            of: #/(?i)\b([a-z0-9\-]+)\s+sections?\b[^.!?\n]{0,110}\b(?:marked|labeled|headed|separated|start(?:ed|ing)?|titled)\b[^.!?\n]{0,50}\b(SECTION|Section|PARAGRAPH|Paragraph|PART|Part)\s*(?:X|x|[0-9]+|number)?\b/#
        ), let count = parseSpokenNumber(String(secMatch.1)), count >= 2 {
            found.append(.numberedSections(prefix: String(secMatch.2), count: count))
        }

        // Title in double angular brackets (<<title>>)
        if lowered.firstMatch(of: #/\bdouble\s+ang(?:ular|le)\s+brackets\b/#) != nil {
            found.append(.titleInDoubleAngleBrackets)
        }

        // Valid JSON output
        if lowered.firstMatch(of: #/\b(?:entire\s+output|entire\s+response|output|response|reply)\s+(?:should\s+be\s+|must\s+be\s+|wrapped\s+)?(?:in\s+)?json(?:\s+format)?\b|\bformat\s+(?:your\s+)?(?:entire\s+)?(?:output|response|reply)\s+(?:as|in)\s+json\b/#) != nil {
            found.append(.validJSON)
        }

        // Square-bracket placeholders (e.g. "at least 7 placeholders represented by square brackets")
        if lowered.contains("placeholder") {
            if let phMatch = lowered.firstMatch(
                of: #/\b(?:at\s+least|minimum\s+of)?\s*([a-z0-9\-]+)\s+placeholders?\b/#
            ), let count = parseSpokenNumber(String(phMatch.1)), count >= 1 {
                found.append(.placeholdersAtLeast(count))
            }
        }

        // Paragraphs separated by markdown divider (***)
        if lowered.contains("markdown divider") || lowered.contains("three asterisks") || lowered.contains("***") {
            if let paraMatch = lowered.firstMatch(of: #/\b([a-z0-9\-]+)\s+paragraphs?\b/#),
               let count = parseSpokenNumber(String(paraMatch.1)), count >= 2 {
                found.append(.paragraphDividers(count))
            }
        }

        // Exact markdown bullet point count
        if lowered.contains("bullet point") || lowered.contains("bulleted list") {
            if let bulletMatch = lowered.firstMatch(
                of: #/\b(?:exactly|contain|have|include|use)\s+([a-z0-9\-]+)\s+bullet\s+points?\b/#
            ), let count = parseSpokenNumber(String(bulletMatch.1)), count >= 1 {
                found.append(.bulletCount(count))
            }
        }

        // Repeat prompt verbatim first
        if lowered.firstMatch(of: #/\brepeat\s+the\s+(?:exact\s+)?(?:request|sentence|prompt)\s+(?:above|below)\b/#) != nil {
            found.append(.repeatPrompt(request))
        }

        // Exact ending phrase
        if let endMatch = request.firstMatch(
            of: #/(?i)\b(?:finish|end)\s+(?:your\s+|the\s+)?(?:response|reply|answer|song|letter|essay|story|output)\s+with\s+(?:the\s+(?:exact\s+)?phrase\s+)?['"]?([^.'"\n]{3,80})['"]?(?:\.|$)/#
        ) {
            let phrase = String(endMatch.1).trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ".,")))
            if !phrase.isEmpty && !phrase.lowercased().contains("postscript") {
                found.append(.endPhrase(phrase))
            }
        }

        // Constrained yes/no/maybe response
        if lowered.contains("my answer is yes") && lowered.contains("my answer is no") {
            found.append(.constrainedYesNoMaybe)
        }

        return found
    }

    static func violations(in reply: String, for constraints: [Constraint]) -> [String] {
        let trimmed = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        var issues: [String] = []
        for constraint in constraints {
            switch constraint {
            case let .wordCount(relation, target):
                let actual = countWords(in: trimmed)
                if !satisfies(actual, relation, target) {
                    issues.append("Word count is \(actual), but must be \(describe(relation)) \(target) words.")
                }
            case let .sentenceCount(relation, target):
                let actual = countSentences(in: trimmed)
                if !satisfies(actual, relation, target) {
                    issues.append("Sentence count is \(actual), but must be \(describe(relation)) \(target) sentences.")
                }
            case let .letterFrequency(letter, relation, target):
                let actual = trimmed.lowercased().filter { $0 == letter }.count
                if !satisfies(actual, relation, target) {
                    issues.append("Letter '\(letter)' appears \(actual) times, but must appear \(describe(relation)) \(target) times.")
                }
            case .noCommas:
                if trimmed.contains(",") {
                    issues.append("Response contains commas, but commas are forbidden.")
                }
            case .allUppercase:
                if trimmed.contains(where: { $0.isLetter && $0.isLowercase }) {
                    issues.append("Response must be in ALL CAPITAL LETTERS with zero lowercase letters.")
                }
            case .allLowercase:
                if trimmed.contains(where: { $0.isLetter && $0.isUppercase }) {
                    issues.append("Response must be entirely lowercase with zero capital letters.")
                }
            case .wrappedInDoubleQuotes:
                if !(trimmed.hasPrefix("\"") && trimmed.hasSuffix("\"") && trimmed.count >= 2) {
                    issues.append("Entire response must start and end with double quotation marks (\").")
                }
            case let .postscript(marker):
                let pattern = #"(?i)\b"# + NSRegularExpression.escapedPattern(for: marker)
                if trimmed.range(of: pattern, options: .regularExpression) == nil {
                    issues.append("Response must end with a postscript explicitly starting with exact '\(marker)' (including periods).")
                }
            case let .markdownHighlightsAtLeast(target):
                let actual = countMarkdownHighlights(in: trimmed)
                if actual < target {
                    issues.append("Only \(actual) markdown-highlighted sections (*like this*) found; need at least \(target).")
                }
            case let .numberedSections(prefix, count):
                let exactPattern = #"(?i)\b"# + NSRegularExpression.escapedPattern(for: prefix) + #"\s+[0-9]+\b"#
                let actual = (try? NSRegularExpression(pattern: exactPattern))
                    .map { $0.numberOfMatches(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)) } ?? 0
                if actual < count {
                    issues.append("Found \(actual) '\(prefix) N' headers; need \(count) sections starting with '\(prefix) 1' through '\(prefix) \(count)'.")
                }
            case .titleInDoubleAngleBrackets:
                if trimmed.range(of: #"<<[^<>\n]+>>"#, options: .regularExpression) == nil {
                    issues.append("Include a title wrapped in double angular brackets like <<Your Title>>.")
                }
            case .validJSON:
                let stripped = stripMarkdownCodeFence(trimmed)
                if (try? JSONDecoder().decode(DecodedJSONValue.self, from: Data(stripped.utf8))) == nil {
                    issues.append("Entire output must be strictly valid JSON with no surrounding prose.")
                }
            case let .placeholdersAtLeast(target):
                let actual = (try? NSRegularExpression(pattern: #"\[[^\[\]\n]+\]"#))
                    .map { $0.numberOfMatches(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)) } ?? 0
                if actual < target {
                    issues.append("Only \(actual) square-bracket placeholders (like [name]) found; need at least \(target).")
                }
            case let .paragraphDividers(target):
                let parts = trimmed.components(separatedBy: "***")
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                if parts.count != target {
                    issues.append("Need exactly \(target) paragraphs separated by markdown divider '***' (found \(parts.count)).")
                }
            case let .bulletCount(target):
                let actual = (try? NSRegularExpression(pattern: #"(?m)^\s*[\*\-]\s+"#))
                    .map { $0.numberOfMatches(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)) } ?? 0
                if actual != target {
                    issues.append("Need exactly \(target) markdown bullet points starting with '* ' (found \(actual)).")
                }
            case let .repeatPrompt(original):
                let firstSentence = original.trimmingCharacters(in: .whitespacesAndNewlines)
                    .split(separator: ".", maxSplits: 1, omittingEmptySubsequences: true)
                    .first.map(String.init)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let prefixCheck = String(firstSentence.prefix(25)).lowercased()
                if firstSentence.count >= 12, !trimmed.lowercased().hasPrefix(prefixCheck) {
                    issues.append("Start your response by repeating the exact requested sentence word for word with zero preamble before it.")
                }
            case let .endPhrase(phrase):
                let trimSet = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ".!?\"'"))
                let actualTail = trimmed.trimmingCharacters(in: trimSet).lowercased()
                let expectedTail = phrase.trimmingCharacters(in: trimSet).lowercased()
                if !actualTail.hasSuffix(expectedTail) {
                    issues.append("Response must end with the exact final phrase '\(phrase)' and no additional words after it.")
                }
            case .constrainedYesNoMaybe:
                let loweredReply = trimmed.lowercased()
                let valid = ["my answer is yes.", "my answer is no.", "my answer is maybe."].contains { loweredReply.contains($0) }
                if !valid {
                    issues.append("Response must contain one of the exact phrases: 'My answer is yes.', 'My answer is no.', or 'My answer is maybe.'.")
                }
            }
        }
        return issues
    }

    static func repairMessages(request: String, draft: String, violations: [String]) -> [OpenAIChatMessage] {
        let bulletList = violations.map { "- \($0)" }.joined(separator: "\n")
        let system = """
        Revise the draft response to fix every listed formatting or length constraint while keeping the substance \
        and answering the user's request directly. Return ONLY the revised final response with no preamble, \
        commentary, or explanation.
        """
        let user = """
        User request:
        \(request)

        Current draft:
        \(draft)

        Constraint violations to fix:
        \(bulletList)
        """
        return [
            OpenAIChatMessage(role: "system", content: system),
            OpenAIChatMessage(role: "user", content: user),
        ]
    }

    static func countWords(in text: String) -> Int {
        let pattern = #/\b[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*\b/#
        return text.matches(of: pattern).count
    }

    static func countSentences(in text: String) -> Int {
        #if os(Linux)
        return countSentencesCrossPlatform(in: text)
        #else
        var count = 0
        text.enumerateSubstrings(in: text.startIndex..<text.endIndex, options: .bySentences) { substring, _, _, _ in
            if let substring, !substring.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                count += 1
            }
        }
        return count
        #endif
    }

    static func countSentencesCrossPlatform(in text: String) -> Int {
        let chars = Array(text.trimmingCharacters(in: .whitespacesAndNewlines))
        guard !chars.isEmpty else { return 0 }
        let terminators: Set<Character> = [".", "!", "?", "。", "！", "？"]
        let cjkTerminators: Set<Character> = ["。", "！", "？"]
        let closers: Set<Character> = ["\"", "'", "”", "’", ")", "]"]
        var count = 0
        var hasContent = false
        var index = 0
        while index < chars.count {
            let char = chars[index]
            if terminators.contains(char) {
                var next = index + 1
                while next < chars.count && terminators.contains(chars[next]) { next += 1 }
                while next < chars.count && closers.contains(chars[next]) { next += 1 }
                let boundary = cjkTerminators.contains(char) || next == chars.count || chars[next].isWhitespace
                if boundary {
                    if hasContent { count += 1 }
                    hasContent = false
                    index = next
                    continue
                }
            } else if char.isLetter || char.isNumber {
                hasContent = true
            }
            index += 1
        }
        return hasContent ? count + 1 : count
    }

    static func countMarkdownHighlights(in text: String) -> Int {
        guard let regex = try? NSRegularExpression(pattern: #"\*\*[^*\n]+\*\*|\*[^*\n]+\*"#) else { return 0 }
        return regex.numberOfMatches(in: text, range: NSRange(text.startIndex..., in: text))
    }

    private static func stripMarkdownCodeFence(_ text: String) -> String {
        var cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("```") {
            if let newline = cleaned.firstIndex(of: "\n") {
                cleaned = String(cleaned[cleaned.index(after: newline)...])
            }
            if cleaned.hasSuffix("```") {
                cleaned = String(cleaned.dropLast(3))
            }
        }
        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func detectCountConstraint(
        in lowered: String,
        unit: String,
        into found: inout [Constraint],
        make: (Relation, Int) -> Constraint
    ) {
        let numToken = "(?:[0-9][0-9,]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and)"
        let pattern = #"\b(at\s+least|minimum\s+of|no\s+fewer\s+than|more\s+than|at\s+most|no\s+more\s+than|fewer\s+than|less\s+than|exactly)\s+("# + numToken + #"(?:[\s\-]+"# + numToken + #"){0,5})\s+"# + unit + #"\b"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return }
        let range = NSRange(lowered.startIndex..., in: lowered)
        for match in regex.matches(in: lowered, range: range) {
            guard let relRange = Range(match.range(at: 1), in: lowered),
                  let numRange = Range(match.range(at: 2), in: lowered),
                  let relation = parseRelation(String(lowered[relRange])),
                  let number = parseSpokenNumber(String(lowered[numRange])),
                  number > 0 else { continue }
            found.append(make(relation, number))
        }
    }

    private static func parseRelation(_ text: String) -> Relation? {
        let normalized = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        switch normalized {
        case "at least", "minimum of", "no fewer than": return .atLeast
        case "more than": return .moreThan
        case "at most", "no more than": return .atMost
        case "fewer than", "less than": return .fewerThan
        case "exactly": return .exactly
        default: return nil
        }
    }

    private static func satisfies(_ actual: Int, _ relation: Relation, _ target: Int) -> Bool {
        switch relation {
        case .atLeast: return actual >= target
        case .moreThan: return actual > target
        case .atMost: return actual <= target
        case .fewerThan: return actual < target
        case .exactly: return actual == target
        }
    }

    private static func describe(_ relation: Relation) -> String {
        switch relation {
        case .atLeast: return "at least"
        case .moreThan: return "more than"
        case .atMost: return "at most"
        case .fewerThan: return "fewer than"
        case .exactly: return "exactly"
        }
    }

    static func parseSpokenNumber(_ raw: String) -> Int? {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: ",", with: "")
            .replacingOccurrences(of: "-", with: " ")
        if let direct = Int(cleaned) { return direct }
        let tokens = cleaned.split(whereSeparator: \.isWhitespace).map { String($0).lowercased() }.filter { $0 != "and" }
        guard !tokens.isEmpty else { return nil }
        var total = 0
        var current = 0
        for token in tokens {
            if let digits = Int(token) {
                current += digits
            } else if let value = numberWords[token] {
                if value == 100 {
                    current = max(current, 1) * 100
                } else if value == 1000 {
                    total += max(current, 1) * 1000
                    current = 0
                } else {
                    current += value
                }
            } else {
                return nil
            }
        }
        return total + current
    }

    private enum DecodedJSONValue: Decodable {
        case object([String: DecodedJSONValue])
        case array([DecodedJSONValue])
        case string(String)
        case number(Double)
        case bool(Bool)
        case null

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if container.decodeNil() {
                self = .null
            } else if let value = try? container.decode(Bool.self) {
                self = .bool(value)
            } else if let value = try? container.decode(Double.self) {
                self = .number(value)
            } else if let value = try? container.decode(String.self) {
                self = .string(value)
            } else if let value = try? container.decode([DecodedJSONValue].self) {
                self = .array(value)
            } else if let value = try? container.decode([String: DecodedJSONValue].self) {
                self = .object(value)
            } else {
                throw DecodingError.dataCorruptedError(in: container, debugDescription: "Invalid JSON value")
            }
        }
    }
}
