import AudioCore
import Foundation
import MediaIO
import MereRunCore

struct VoiceReplyEnding {
    private static var directive: Regex<(Substring, Substring, Substring)> {
        #/(?i)(?:^|[.!?]+\s+)((?:you must|(?:please )?always|(?:i )?(?:want|need) you to) (?:always )?(?:end|finish|close) (?:your|the|every|each) (?:response|reply|answer) with (?:the (?:literal )?(?:phrase|words?)[: ]+)?([^.!?\r\n]{2,74}))(?=[.!?]+(?:\s|$)|$)/#
    }
    private static var constraint: Regex<(Substring, Substring)> { #/(?i)^(?:always )?end (?:(?:(?:your|the) )?(?:response|reply|answer) )?with\s+(.+)$/# }
    private static var plainEnding: Regex<Substring> { #/^[\p{L}]+(?:[ ,’'\-]+[\p{L}]+)*[.!?]?$/# }
    private static var override: Regex<Substring> {
        #/(?i)\b(?:sign(?:ing)? off|sign-off|closing phrase|(?:end|finish|close) (?:with|(?:your|the|every|each) (?:response|reply|answer))|at the end|(?:stop|quit|don't|never) (?:say(?:ing)?|end(?:ing)?)|(?:drop|skip|omit|remove|change|replace) (?:the |that |your )?(?:usual |previous )?(?:ending|closing|last line)|(?:never mind|scratch that|forget that|just kidding|just answer normally)|(?:only|exactly|at most|no more than|under) [\p{L}\p{N}]+ words|(?:single|one) (?:sentence|line)|(?:no|without) (?:other|extra|preamble|closing|sign-off)|(?:answer|respond|reply) (?:only|in json|with json)|(?:say|use|write) [^.!?]{1,48} instead|haiku|heiku)\b/#
    }

    let recordingIndex: Int
    private let requestedWords: [String]
    private let endingWords: [String]
    private let ending: String
    private let recordingFraction: Double?

    static func candidate(in dialogue: [OpenAIChatMessage]) -> VoiceReplyEnding? {
        let turns = dialogue.enumerated().filter { $0.element.role == "user" }
        let candidates = turns.enumerated().flatMap { turn, entry in
            entry.element.content.matches(of: directive).map { (turn, entry.offset, $0) }
        }
        guard candidates.count == 1, let (turn, messageIndex, match) = candidates.first else { return nil }
        let text = turns[turn].element.content
        let prefix = text[..<match.1.startIndex]
        let suffix = text[match.range.upperBound...]
        guard !isInQuotation(prefix), !containsOverride(prefix), !containsOverride(suffix),
              !turns.dropFirst(turn + 1).contains(where: { containsOverride($0.element.content) }) else { return nil }

        let requested = words(match.2)
        guard (2...6).contains(requested.count), isLiteral(match.2) else { return nil }
        let assistants = dialogue.dropFirst(messageIndex + 1).filter { $0.role == "assistant" }.suffix(3)
        let endings = assistants.compactMap { standaloneEnding(of: $0.content) }
        guard assistants.count >= 2, endings.count == assistants.count, let ending = endings.last else { return nil }
        let expected = words(ending)
        guard (2...6).contains(expected.count), endings.allSatisfy({ words($0) == expected }) else { return nil }

        if expected == requested {
            return VoiceReplyEnding(recordingIndex: turn, requestedWords: requested, endingWords: expected,
                                    ending: ending, recordingFraction: nil)
        }
        let collapsedRepeat = expected.count == requested.count + 1 && expected.dropFirst().elementsEqual(requested)
        let respelledRepeat = expected.count > 2 && requested[0] == requested[1]
            && expected.dropFirst(2).elementsEqual(requested.dropFirst(2))
        guard expected[0] == expected[1], collapsedRepeat || respelledRepeat else { return nil }
        let before = words(prefix).count
        let through = words(text[..<match.range.upperBound]).count
        let fraction = (Double(before) + Double(through)) / (2 * Double(words(text).count))
        return VoiceReplyEnding(recordingIndex: turn, requestedWords: requested, endingWords: expected,
                                ending: ending, recordingFraction: fraction)
    }

    func verified(using recording: URL, transcribe: (Data) async throws -> String) async throws -> Bool {
        guard let recordingFraction else { return true }
        let duration = try MediaAudioIO.probe(recording).durationSeconds
        guard duration.isFinite, duration > 0 else { return false }
        let center = duration * recordingFraction
        let plan = try AudioExportPlan(options: .referencePCM16)
        for radius in [3.0, 5.0] {
            let start = max(0, center - radius)
            let end = min(duration, center + radius)
            let audio = try MediaAudioIO.decodeSegment(recording, startTime: start, duration: end - start,
                                                       targetSampleRate: 16_000, channels: 1)
            let waveform = try AudioWaveform(interleaved: audio.samples, channels: 1, sampleRate: audio.sampleRate)
            let transcript = try await transcribe(AudioExportService.data(waveform, plan: plan).data)
            try Task.checkCancellation()
            guard supportsRepeatedEnding(transcript) else { return false }
        }
        return true
    }

    func supportsRepeatedEnding(_ transcript: String) -> Bool {
        let matches = transcript.matches(of: Self.directive)
        guard matches.count == 1, let match = matches.first else { return false }
        let prefix = transcript[..<match.1.startIndex]
        guard !Self.isInQuotation(prefix), !Self.containsOverride(prefix),
              !Self.containsOverride(transcript[match.range.upperBound...]) else { return false }
        return Self.words(match.2) == endingWords
    }

    func restoring(_ reply: VoiceRouteClient.Reply, constraints: [String]) -> VoiceRouteClient.Reply {
        let draft = Self.words(reply.answer)
        let endings = constraints.compactMap { $0.firstMatch(of: Self.constraint).map { Self.words($0.1) } }
        guard reply.finishReason == "stop", !reply.incomplete, reply.toolCalls?.isEmpty != false,
              !reply.answer.hasPrefix("{"), !reply.answer.hasPrefix("["), !reply.answer.contains("```"),
              !endings.isEmpty, endings.allSatisfy({ $0 == requestedWords || $0 == endingWords }) else { return reply }
        let answer: String
        if requestedWords != endingWords, let footer = Self.standaloneEnding(of: reply.answer),
           Self.words(footer) == requestedWords {
            answer = String(reply.answer.dropLast(footer.count)) + ending
        } else {
            guard !draft.indices.contains(where: {
                draft[$0...].starts(with: requestedWords) || draft[$0...].starts(with: endingWords)
            }) else { return reply }
            answer = reply.answer + "\n\n" + ending
        }
        return VoiceRouteClient.Reply(answer: answer, finishReason: reply.finishReason,
                                     seconds: reply.seconds, toolCalls: reply.toolCalls)
    }

    private static func containsOverride(_ text: some StringProtocol) -> Bool {
        String(text).firstMatch(of: override) != nil
    }

    private static func isInQuotation(_ prefix: Substring) -> Bool {
        let text = String(prefix)
        let apostrophes = text.indices.count { index in
            guard "'‘’".contains(text[index]) else { return false }
            let before = index > text.startIndex && text[text.index(before: index)].isLetter
            let after = text.index(after: index)
            return !before || after == text.endIndex || !text[after].isLetter
        }
        return !text.filter({ $0 == "\"" }).count.isMultiple(of: 2)
            || text.filter({ $0 == "“" }).count > text.filter({ $0 == "”" }).count
            || !text.filter({ $0 == "`" }).count.isMultiple(of: 2)
            || !apostrophes.isMultiple(of: 2)
    }

    private static func isLiteral(_ text: Substring) -> Bool {
        text.trimmingCharacters(in: CharacterSet(charactersIn: "\"“”'‘’ ")).firstMatch(of: plainEnding) != nil
    }

    private static func standaloneEnding(of text: String) -> String? {
        let lines = text.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: "\n", omittingEmptySubsequences: false)
        guard lines.count >= 3, lines[lines.count - 2].trimmingCharacters(in: .whitespaces).isEmpty,
              let line = lines.last?.trimmingCharacters(in: .whitespaces), line.firstMatch(of: plainEnding) != nil else { return nil }
        return line
    }

    private static func words(_ text: some StringProtocol) -> [String] {
        SpokenCorrectionPolicy.normalizedWords(in: text)
    }
}
