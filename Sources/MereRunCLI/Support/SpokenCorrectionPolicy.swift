import Foundation
import MereRunCore

struct SpokenCorrectionDecision: Codable, Equatable, Sendable {
    let reason: String
    var turn: Int?
    var evidence: String?

    var keepsCompact: Bool {
        reason == "no_correction_detected" || reason == "settled_earlier_edit"
            || reason == "settled_spoken_edit" || reason == "tentative_alternative"
    }
}

struct SpokenCorrectionPolicy {
    struct ToolCorrectionEvidence {
        let precedingPhrase: [String]
        let revisedPhrases: [[String]]
        let revisedWords: Set<String>

        func supports(_ argument: String) -> Bool {
            let words = SpokenCorrectionPolicy.normalizedWords(in: argument)
            guard words.contains(where: revisedWords.contains) else { return false }
            if revisedPhrases.contains(where: { phrase in
                phrase.indices.contains { phrase[$0...].starts(with: words) }
            }) {
                return true
            }

            // A short reference such as "the loaf" can keep the modifier from "sourdough rolls."
            guard words.count > 1, let noun = words.last, let replacement = revisedPhrases.first,
                  replacement.last == noun, let article = replacement.dropLast().last,
                  precedingPhrase.dropLast().suffix(words.count - 1).elementsEqual(words.dropLast()) else { return false }
            return ["the", "this", "that"].contains(article)
        }
    }

    private struct Configuration: Decodable {
        struct WithdrawalPatterns: Decodable {
            let exchange: String
            let withdrawal: String
            let resume: String
            let quoted: String
        }

        struct CountPatterns: Decodable {
            let frame: String
            let between: String
            let reference: String
            let tail: String
        }

        struct PronounRule: Decodable {
            let noted: String
            let spoken: String
            let withdrawn: String
            let words: [String]
            let instruction: String
        }

        let instruction: String
        let replyInstruction: String
        let fallbackCorrectionInstruction: String
        let resolvedCountPatterns: CountPatterns
        let resolvedWithdrawalPatterns: WithdrawalPatterns
        let contextualReplyInstruction: String
        let structuredReplyInstruction: String
        let exactWordCountPattern: String
        let shortWordCountNames: [String]
        let rewriteWordCountInstruction: String
        let listedWordCountInstruction: String
        let pronounRule: PronounRule
        let tentativeAlternativePattern: String
        let retryPrefix: String
        let repairPattern: String
        let reversalPattern: String
        let recallPattern: String
        let soundPattern: String
        let acousticReferencePatterns: [String]
        let revisedOrderPattern: String
        let orderTotalsPattern: String
        let earlierEditInstruction: String
        let exactValuesPattern: String
        let recapPattern: String
        let recapInstruction: String
        let audioNecessityInstruction: String
        let exactRecapRequestPatterns: [String]
        let foodRequestPattern: String
        let foodRestrictionPattern: String
        let foodRestrictionInstruction: String
    }

    private struct Passage: Encodable {
        let evidence: String
        let text: String
    }

    private struct DialogueMessage: Encodable {
        let role: String
        var content: String?
        var user_turn: Int?
        var passages: [Passage]?
    }

    private struct FoodPassage: Encodable {
        let text: String
        let user_turn: Int
    }

    private struct FoodDialogue: Encodable {
        let dialogue: [OpenAIChatMessage]
        let food_passages: [FoodPassage]
    }

    private struct LengthRewrite: Encodable {
        let request: String
        let draft: String
    }

    private struct PronounRewrite: Encodable {
        let draft: String
        let forbidden_words: [String]
        let required_word_count: Int?
    }

    struct Evidence {
        let turn: Int
        let text: String
    }

    private let configuration: Configuration
    let scopedVoiceEdits: ScopedVoiceEdits
    let quantityEdits: VoiceQuantityCorrections
    let checkedHistoryEdits: CheckedVoiceHistoryRepairs
    let packingListCheck: PackingListCheck
    private let repair: NSRegularExpression
    private let reversal: NSRegularExpression
    private let recall: NSRegularExpression
    private let sound: NSRegularExpression
    private let revisedOrder: NSRegularExpression
    private let orderTotals: NSRegularExpression
    private let exactValues: NSRegularExpression
    private let recap: NSRegularExpression
    private let exactRecapRequests: [NSRegularExpression]
    private let foodRequest: NSRegularExpression
    private let foodRestriction: NSRegularExpression
    private let exactWordCount: NSRegularExpression
    private let notedPronounRule: NSRegularExpression
    private let spokenPronounRule: NSRegularExpression
    private let withdrawnPronounRule: NSRegularExpression
    private let personalPronouns: Set<String>
    private let tentativeAlternative: NSRegularExpression
    private let sentenceBreak: NSRegularExpression
    private let withdrawnExchange: NSRegularExpression
    private let standaloneWithdrawal: NSRegularExpression
    private let resumedChange: NSRegularExpression
    private let quotedText: NSRegularExpression
    private let countFrame: NSRegularExpression
    private let countRepairContext: NSRegularExpression
    private let countReference: NSRegularExpression
    private let countRepairTail: NSRegularExpression

    var replyInstruction: String { configuration.replyInstruction }

    func fallbackReplyInstruction(for reason: String) -> String? {
        switch reason {
        case "spoken_correction", "stacked_spoken_corrections":
            return replyInstruction + configuration.fallbackCorrectionInstruction
        default:
            return nil
        }
    }

    init() throws {
        let file = Bundle.module.url(forResource: "policy", withExtension: "json", subdirectory: "VoiceRouting")
        guard let file else { throw CocoaError(.fileNoSuchFile) }
        let config = try JSONDecoder().decode(Configuration.self, from: Data(contentsOf: file))
        configuration = config
        let withdrawal = config.resolvedWithdrawalPatterns
        let quotation = try NSRegularExpression(pattern: withdrawal.quoted, options: .caseInsensitive)
        quotedText = quotation
        scopedVoiceEdits = try ScopedVoiceEdits(quotation: quotation)
        quantityEdits = try VoiceQuantityCorrections(quotation: quotation)
        checkedHistoryEdits = try CheckedVoiceHistoryRepairs(quotation: quotation)
        packingListCheck = try PackingListCheck(quotation: quotation)
        repair = try NSRegularExpression(pattern: config.repairPattern, options: .caseInsensitive)
        reversal = try NSRegularExpression(pattern: config.reversalPattern, options: .caseInsensitive)
        recall = try NSRegularExpression(pattern: config.recallPattern, options: .caseInsensitive)
        sound = try NSRegularExpression(
            pattern: ([config.soundPattern] + config.acousticReferencePatterns).joined(separator: "|"), options: .caseInsensitive
        )
        revisedOrder = try NSRegularExpression(pattern: config.revisedOrderPattern, options: .caseInsensitive)
        orderTotals = try NSRegularExpression(pattern: config.orderTotalsPattern, options: .caseInsensitive)
        exactValues = try NSRegularExpression(pattern: config.exactValuesPattern, options: .caseInsensitive)
        recap = try NSRegularExpression(pattern: config.recapPattern, options: .caseInsensitive)
        exactRecapRequests = try config.exactRecapRequestPatterns.map {
            try NSRegularExpression(pattern: $0, options: .caseInsensitive)
        }
        foodRequest = try NSRegularExpression(pattern: config.foodRequestPattern, options: .caseInsensitive)
        foodRestriction = try NSRegularExpression(pattern: config.foodRestrictionPattern, options: .caseInsensitive)
        exactWordCount = try NSRegularExpression(pattern: config.exactWordCountPattern, options: .caseInsensitive)
        let pronouns = config.pronounRule
        notedPronounRule = try NSRegularExpression(pattern: pronouns.noted, options: .caseInsensitive)
        spokenPronounRule = try NSRegularExpression(pattern: pronouns.spoken, options: .caseInsensitive)
        withdrawnPronounRule = try NSRegularExpression(pattern: pronouns.withdrawn, options: .caseInsensitive)
        personalPronouns = Set(pronouns.words)
        tentativeAlternative = try NSRegularExpression(pattern: config.tentativeAlternativePattern, options: .caseInsensitive)
        sentenceBreak = try NSRegularExpression(pattern: #"(?<=[.!?])\s+"#)
        withdrawnExchange = try NSRegularExpression(pattern: withdrawal.exchange, options: .caseInsensitive)
        standaloneWithdrawal = try NSRegularExpression(pattern: withdrawal.withdrawal, options: .caseInsensitive)
        resumedChange = try NSRegularExpression(pattern: withdrawal.resume, options: .caseInsensitive)
        let numberWords = (["zero"] + config.shortWordCountNames).joined(separator: "|")
        let count = config.resolvedCountPatterns
        countFrame = try NSRegularExpression(
            pattern: count.frame.replacingOccurrences(of: "{numberWords}", with: numberWords), options: .caseInsensitive
        )
        countRepairContext = try NSRegularExpression(
            pattern: count.between.replacingOccurrences(of: "{numberWords}", with: numberWords), options: .caseInsensitive
        )
        countReference = try NSRegularExpression(pattern: count.reference, options: .caseInsensitive)
        countRepairTail = try NSRegularExpression(pattern: count.tail, options: .caseInsensitive)
    }

    func transcriptForCompactReply(_ transcript: String) -> String {
        func matches(_ pattern: NSRegularExpression, _ text: String) -> Bool {
            pattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
        }

        guard !matches(quotedText, transcript) else { return transcript }
        let ranges = passageRanges(in: transcript)
        let passages = ranges.map { transcript[$0].trimmingCharacters(in: .whitespacesAndNewlines) }
        let withdrawals = passages.indices.filter { matches(standaloneWithdrawal, passages[$0]) }
        if withdrawals.isEmpty {
            return transcriptWithResolvedCount(transcript)
        }
        guard withdrawals.count == 1, let index = withdrawals.first, index > 0, index + 1 < passages.count,
              matches(withdrawnExchange, passages[index - 1]),
              passages[(index + 1)...].contains(where: { matches(resumedChange, $0) }) else { return transcript }

        // Keep the confirmed earlier state and the resumed request in their original order.
        return String(transcript[..<ranges[index - 1].lowerBound]) + String(transcript[ranges[index + 1].lowerBound...])
    }

    private func transcriptWithResolvedCount(_ transcript: String) -> String {
        let frames = countFrame.matches(in: transcript, range: NSRange(transcript.startIndex..., in: transcript))
        guard frames.count == 2,
              let initialFrame = Range(frames[0].range, in: transcript),
              let revisedFrame = Range(frames[1].range, in: transcript),
              let initialCount = Range(frames[0].range(at: 1), in: transcript),
              let revisedCount = Range(frames[1].range(at: 1), in: transcript) else { return transcript }

        let prefix = transcript[..<initialFrame.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
        let intervening = String(transcript[initialFrame.upperBound..<revisedFrame.lowerBound])
        let tail = String(transcript[revisedFrame.upperBound...])
        guard prefix.isEmpty || prefix.last.map(",.!?;".contains) == true,
              let context = countRepairContext.firstMatch(in: intervening, range: NSRange(intervening.startIndex..., in: intervening)),
              let aside = Range(context.range(at: 1), in: intervening),
              countRepairTail.firstMatch(in: tail, range: NSRange(tail.startIndex..., in: tail)) != nil,
              spokenCount(transcript[initialCount]) != spokenCount(transcript[revisedCount]) else { return transcript }
        let reference = String(intervening[aside])
        guard countReference.firstMatch(in: reference, range: NSRange(reference.startIndex..., in: reference)) != nil else {
            return transcript
        }

        return transcript.replacingCharacters(in: initialCount, with: transcript[revisedCount])
    }

    private func spokenCount(_ word: Substring) -> Int? {
        if let value = Int(word) { return value }
        if word.lowercased() == "zero" { return 0 }
        return configuration.shortWordCountNames.firstIndex(of: word.lowercased()).map { $0 + 1 }
    }

    func compactReplyInstruction(for transcript: String?, turnCount: Int = 1) -> String {
        if turnCount > 1 { return configuration.contextualReplyInstruction }
        guard let transcript, recap.firstMatch(in: transcript, range: NSRange(transcript.startIndex..., in: transcript)) != nil else {
            return replyInstruction
        }
        return replyInstruction + configuration.recapInstruction
    }

    func structuredReplyMessages(
        for dialogue: [OpenAIChatMessage], retainFoodRestrictions: Bool = false
    ) throws -> [OpenAIChatMessage] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let foodPassages = retainFoodRestrictions ? foodRestrictionPassages(in: dialogue) : []
        let payload: Data
        var prompt = configuration.structuredReplyInstruction
        if foodPassages.isEmpty {
            payload = try encoder.encode(dialogue)
        } else {
            payload = try encoder.encode(FoodDialogue(dialogue: dialogue, food_passages: foodPassages))
            prompt += configuration.foodRestrictionInstruction
        }
        return [
            OpenAIChatMessage(role: "system", content: prompt),
            OpenAIChatMessage(role: "user", content: String(decoding: payload, as: UTF8.self)),
        ]
    }

    private func foodRestrictionPassages(in dialogue: [OpenAIChatMessage]) -> [FoodPassage] {
        guard let final = dialogue.last?.content,
              foodRequest.firstMatch(in: final, range: NSRange(final.startIndex..., in: final)) != nil else { return [] }
        let transcripts = dialogue.filter { $0.role == "user" }.map(\.content)
        return transcripts.enumerated().flatMap { index, original -> [FoodPassage] in
            let text = original.trimmingCharacters(in: .whitespacesAndNewlines)
            return passageRanges(in: text).compactMap { span -> FoodPassage? in
                let range = NSRange(span, in: text)
                guard foodRestriction.firstMatch(in: text, range: range) != nil else { return nil }
                return FoodPassage(text: String(text[span]), user_turn: index + 1)
            }
        }
    }

    func verifiedReplyLength(constraints: [String], dialogue: [OpenAIChatMessage]) -> Int? {
        let requested = Set(constraints.flatMap(wordCounts))
        guard requested.count == 1, let count = requested.compactMap({ $0 }).first,
              (1...configuration.shortWordCountNames.count).contains(count) else { return nil }
        for message in dialogue.reversed() where message.role == "user" {
            let spoken = Set(wordCounts(in: message.content))
            if !spoken.isEmpty { return spoken == requested ? count : nil }
        }
        return nil
    }

    func hasSpokenWordLimit(constraints: [String], dialogue: [OpenAIChatMessage]) -> Bool {
        !constraints.flatMap(wordCounts).isEmpty
            || dialogue.contains { $0.role == "user" && !wordCounts(in: $0.content).isEmpty }
    }

    private func wordCounts(in text: String) -> [Int?] {
        exactWordCount.matches(in: text, range: NSRange(text.startIndex..., in: text)).map { match in
            let word = (text as NSString).substring(with: match.range(at: 1)).lowercased()
            if let index = configuration.shortWordCountNames.firstIndex(of: word) { return index + 1 }
            return Int(word)
        }
    }

    static func wordCount(_ text: String) -> Int {
        let words = /[\p{L}\p{N}]+(?:[’'-][\p{L}\p{N}]+)*/
        return text.precomposedStringWithCanonicalMapping.matches(of: words).count
    }

    func verifiedPronounRule(constraints: [String], dialogue: [OpenAIChatMessage]) -> Bool {
        func matches(_ pattern: NSRegularExpression, _ text: String) -> Bool {
            pattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
        }
        guard constraints.contains(where: { matches(notedPronounRule, $0) }) else { return false }
        for message in dialogue.reversed() where message.role == "user" {
            for range in passageRanges(in: message.content).reversed() {
                let text = message.content[range].trimmingCharacters(in: .whitespacesAndNewlines)
                if matches(withdrawnPronounRule, text) { return false }
                if matches(spokenPronounRule, text) { return true }
            }
        }
        return false
    }

    func containsPersonalPronouns(_ text: String) -> Bool {
        Self.normalizedWords(in: text).contains(where: personalPronouns.contains)
    }

    func acceptsPronounRewrite(_ answer: String, of draft: String, requiredWordCount: Int?) -> Bool {
        let numbers = /[0-9]+/
        return !containsPersonalPronouns(answer)
            && answer.matches(of: numbers).map(\.output).elementsEqual(draft.matches(of: numbers).map(\.output))
            && (requiredWordCount.map { Self.wordCount(answer) == $0 } ?? true)
    }

    func pronounRewriteMessages(_ draft: String, requiredWordCount: Int?) throws -> [OpenAIChatMessage] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(PronounRewrite(
            draft: draft, forbidden_words: personalPronouns.sorted(), required_word_count: requiredWordCount
        ))
        return [
            OpenAIChatMessage(role: "system", content: configuration.pronounRule.instruction),
            OpenAIChatMessage(role: "user", content: String(decoding: data, as: UTF8.self)),
        ]
    }

    func toolCancellation(
        in transcripts: [String], confirm: (String) async throws -> Bool
    ) async throws -> SpokenCorrectionDecision? {
        let cancellation = #/(?i)(^|[,.!?]\s+)((?:no,?\s+)?(?:never\s+mind|scratch\s+that|forget\s+it))[.!]*\s*$/#
        guard let final = transcripts.last, let match = final.firstMatch(of: cancellation) else { return nil }
        if match.1.first == "," {
            do {
                guard try await confirm(final) else { return nil }
            } catch {
                try Task.checkCancellation()
                return nil
            }
        }
        return SpokenCorrectionDecision(reason: "spoken_tool_cancellation", turn: transcripts.count, evidence: String(match.2))
    }

    func toolCorrectionEvidence(for decision: SpokenCorrectionDecision, transcripts: [String]) -> ToolCorrectionEvidence? {
        guard decision.reason == "spoken_correction", decision.turn == transcripts.count, let final = transcripts.last else {
            return nil
        }
        let range = NSRange(final.startIndex..., in: final)
        let exactSpokenValues = #/
            (?i)\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|
            sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|
            thousand|code|phone|address|email|password)\b
            /#
        guard exactValues.firstMatch(in: final, range: range) == nil, final.firstMatch(of: exactSpokenValues) == nil,
              let (repairRange, end) = toolCorrectionRange(in: final, range: range) else { return nil }
        let before = Self.toolCorrectionPhrases(in: final[..<repairRange.lowerBound])
        let after = Self.toolCorrectionPhrases(in: final[repairRange.upperBound..<end])
        let commonWords: Set<String> = [
            "a", "an", "the", "that", "this", "please", "for", "to", "with", "instead", "it", "uh", "um", "and", "or",
        ]
        let revised = Set(after.joined()).subtracting(before.joined()).subtracting(commonWords)
        guard !revised.isEmpty else { return nil }
        return ToolCorrectionEvidence(precedingPhrase: before.last ?? [], revisedPhrases: after, revisedWords: revised)
    }

    private func toolCorrectionRange(in text: String, range: NSRange) -> (Range<String.Index>, String.Index)? {
        let repairs = repair.matches(in: text, range: range).compactMap { Range($0.range, in: text) }
        guard var cue = repairs.last else { return nil }
        var end = text.endIndex
        if text[cue].lowercased() == "instead" {
            let remainder = text[cue.upperBound...]
            // The words following "instead of" name an excluded option.
            guard remainder.firstMatch(of: #/(?i)^[^\p{L}\p{N}]*of\b/#) == nil else { return nil }
            if Self.normalizedWords(in: remainder).allSatisfy({ $0 == "please" || $0 == "thanks" }) {
                guard let earlier = repairs.dropLast().last, text[earlier].lowercased() != "instead" else { return nil }
                end = cue.lowerBound
                cue = earlier
            }
        }
        if text[cue].lowercased() == "never mind" {
            // A named withdrawal can contain the canceled argument before the replacement begins.
            let remainder = text[cue.upperBound..<end]
            guard let boundary = remainder.firstIndex(where: { ",.!?;".contains($0) }) else { return nil }
            cue = cue.lowerBound..<text.index(after: boundary)
        }
        return (cue, end)
    }

    private static func toolCorrectionPhrases(in text: Substring) -> [[String]] {
        let fillers = ["please", "thanks", "uh", "um"]
        return text.split(whereSeparator: { ".!?;".contains($0) }).compactMap { phrase in
            let words = normalizedWords(in: phrase)
            guard let last = words.lastIndex(where: { !fillers.contains($0) }) else { return nil }
            return Array(words[...last])
        }
    }

    static func normalizedWords(in text: some StringProtocol) -> [String] {
        String(text).precomposedStringWithCanonicalMapping.lowercased()
            .matches(of: /[\p{L}\p{N}]+/).map { String($0.output) }
    }

    func wordCountRewriteMessages(_ draft: String, request: String, count: Int, asList: Bool) throws -> [OpenAIChatMessage] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let payload = String(decoding: try encoder.encode(LengthRewrite(request: request, draft: draft)), as: UTF8.self)
        let template = asList ? configuration.listedWordCountInstruction : configuration.rewriteWordCountInstruction
        let instruction = template.replacingOccurrences(of: "{count}", with: String(count))
        return [OpenAIChatMessage(role: "system", content: instruction), OpenAIChatMessage(role: "user", content: payload)]
    }

    func assess(
        _ dialogue: [OpenAIChatMessage], useCandidateRouting: Bool = false,
        classify: (String, String, Int) async throws -> String?
    ) async throws -> SpokenCorrectionDecision {
        let transcripts = dialogue.filter { $0.role == "user" }.map(\.content)
        if let decision = preflight(transcripts) { return decision }
        let (payload, evidence) = try label(dialogue)
        let first = try await classify(configuration.instruction, payload, 96)
        var classified = verdict(first, evidence: evidence)
        if classified == nil {
            let retry = try await classify(configuration.instruction, configuration.retryPrefix + payload, 96)
            classified = verdict(retry, evidence: evidence)
        }
        guard let decision = classified else { return SpokenCorrectionDecision(reason: "invalid_detector_output") }
        if useCandidateRouting, decision.keepsCompact || decision.reason == "spoken_correction",
           let recap = exactRecapEscalation(transcripts) {
            return recap
        }
        if useCandidateRouting, decision.reason == "spoken_correction", let turn = decision.turn {
            if let latest = transcripts.last, scopedVoiceEdits.changesWholeGroup(latest),
               packingListCheck.verifiedRemoval(in: latest) == nil {
                return decision
            }
            do {
                if try await classify(configuration.audioNecessityInstruction, payload, 32) == "TEXT" {
                    return SpokenCorrectionDecision(reason: "settled_spoken_edit", turn: turn, evidence: decision.evidence)
                }
            } catch {
                try Task.checkCancellation()
            }
            return decision
        }
        guard decision.reason == "spoken_correction", let turn = decision.turn, turn < transcripts.count, let final = transcripts.last,
              exactValues.firstMatch(in: final, range: NSRange(final.startIndex..., in: final)) == nil else { return decision }
        do {
            if try await classify(configuration.earlierEditInstruction, payload, 16) == "TEXT" {
                return SpokenCorrectionDecision(reason: "settled_earlier_edit", turn: turn, evidence: decision.evidence)
            }
        } catch {
            try Task.checkCancellation()
        }
        return decision
    }

    private func exactRecapEscalation(_ transcripts: [String]) -> SpokenCorrectionDecision? {
        guard transcripts.count >= 3, let final = transcripts.last,
              transcripts.dropLast().reduce(0, { $0 + $1.split(whereSeparator: \.isWhitespace).count }) >= 75 else { return nil }
        let range = NSRange(final.startIndex..., in: final)
        guard quotedText.firstMatch(in: final, range: range) == nil else { return nil }
        for pattern in exactRecapRequests {
            guard let match = pattern.firstMatch(in: final, range: range),
                  let span = Range(match.range, in: final) else { continue }
            return SpokenCorrectionDecision(reason: "exact_recap", turn: transcripts.count, evidence: String(final[span]))
        }
        return nil
    }

    private func preflight(_ transcripts: [String]) -> SpokenCorrectionDecision? {
        if let empty = transcripts.firstIndex(where: { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) {
            return SpokenCorrectionDecision(reason: "empty_transcript", turn: empty + 1)
        }
        guard let final = transcripts.last else { return SpokenCorrectionDecision(reason: "empty_transcript") }
        let range = NSRange(final.startIndex..., in: final)
        if let match = sound.firstMatch(in: final, range: range), let cue = Range(match.range, in: final) {
            return SpokenCorrectionDecision(reason: "explicit_audio_cue", turn: transcripts.count, evidence: String(final[cue]))
        }
        if transcripts.count > 1, let match = revisedOrder.firstMatch(in: final, range: range),
           let cue = Range(match.range, in: final), orderTotals.firstMatch(in: final, range: range) != nil {
            return SpokenCorrectionDecision(reason: "revised_totals", turn: transcripts.count, evidence: String(final[cue]))
        }
        guard let match = reversal.firstMatch(in: final, range: range), let cue = Range(match.range, in: final),
              recall.firstMatch(in: final, range: range) != nil || repair.numberOfMatches(in: final, range: range) > 1 else {
            return nil
        }
        return SpokenCorrectionDecision(reason: "stacked_spoken_corrections", turn: transcripts.count, evidence: String(final[cue]))
    }

    private func passageRanges(in text: String) -> [Range<String.Index>] {
        var start = text.startIndex
        var ranges: [Range<String.Index>] = []
        for match in sentenceBreak.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let range = Range(match.range, in: text) else { continue }
            ranges.append(start..<range.lowerBound)
            start = range.upperBound
        }
        ranges.append(start..<text.endIndex)
        return ranges
    }

    private func label(_ dialogue: [OpenAIChatMessage]) throws -> (String, [String: Evidence]) {
        var evidence: [String: Evidence] = [:]
        var turn = 0
        let messages = dialogue.map { message -> DialogueMessage in
            guard message.role == "user" else { return DialogueMessage(role: message.role, content: message.content) }
            turn += 1
            let text = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            let passages = passageRanges(in: text).map { range in
                let chunk = String(text[range])
                let id = "E\(evidence.count + 1)"
                evidence[id] = Evidence(turn: turn, text: chunk)
                return Passage(evidence: id, text: chunk)
            }
            return DialogueMessage(role: "user", user_turn: turn, passages: passages)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return (String(decoding: try encoder.encode(messages), as: UTF8.self), evidence)
    }

    func verdict(_ raw: String?, evidence: [String: Evidence]) -> SpokenCorrectionDecision? {
        guard let raw else { return nil }
        let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "`*"))
            .trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        if line == "CLEAR" { return SpokenCorrectionDecision(reason: "no_correction_detected") }
        let pattern = /^(EDIT|INTERRUPTION)\s+(E[1-9]\d*(?:,\s*E[1-9]\d*)*)[.!]?$/
        guard let match = line.wholeMatch(of: pattern) else { return nil }
        let identifiers = match.2.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        let passages = identifiers.compactMap { evidence[$0] }
        guard passages.count == identifiers.count, let first = passages.first else { return nil }
        guard match.1 == "EDIT" else {
            return SpokenCorrectionDecision(reason: "contributing_interruption", turn: first.turn, evidence: first.text)
        }
        let newestFirst = zip(identifiers, passages)
            .sorted { $0.0.compare($1.0, options: .numeric) == .orderedDescending }
            .map { $0.1 }
        let corrections = newestFirst.filter { passage in
            let range = NSRange(passage.text.startIndex..., in: passage.text)
            return tentativeAlternative.firstMatch(in: passage.text, range: range) == nil || hasRepair(passage)
        }
        if let latest = corrections.first {
            let candidate = corrections.first { $0.turn == latest.turn && hasRepair($0) } ?? latest
            return SpokenCorrectionDecision(reason: "spoken_correction", turn: candidate.turn, evidence: candidate.text)
        }
        return SpokenCorrectionDecision(reason: "tentative_alternative", turn: first.turn, evidence: first.text)
    }

    private func hasRepair(_ passage: Evidence) -> Bool {
        repair.firstMatch(in: passage.text, range: NSRange(passage.text.startIndex..., in: passage.text)) != nil
    }
}
