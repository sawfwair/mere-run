import Foundation
import MereRunCore

enum VoiceAcousticNotes {
    struct TurnObservation: Equatable, Sendable {
        let background: String?
        let tone: String?
    }

    static let backgroundPrompt = "Describe any distinct background sound or non-speech sound in this audio clip, or say 'none' if it is just quiet speech."
    static let tonePrompt = "Describe the speaker's vocal tone or speaking style in 1 to 3 words (e.g., neutral, happy, sad, somber, angry, rushed, whispered)."

    static let annotationInstruction = """
    Some user turns end with an automatic [Acoustic note: ...] hint from a local audio classifier describing \
    background sounds or vocal tone. Treat these notes as approximate acoustic context: use them when the user \
    implicitly refers to a sound, object, environment, or tone change from this or an earlier turn, and ignore \
    them when unrelated to the conversation.
    """

    private static let quietBackgrounds: Set<String> = [
        "none",
        "no",
        "nothing",
        "quiet",
        "quiet speech",
        "silence",
        "silent",
        "speech",
        "just speech",
        "clean speech",
        "only speech",
        "no sound",
        "no background sound",
        "no distinct background sound",
        "no non-speech sound",
        "background noise",
        "man talking and background noise",
        "woman talking and background noise",
        "person talking and background noise",
        "a person talking",
        "a man talking",
        "a woman talking",
    ]

    private static let neutralTones: Set<String> = [
        "none",
        "neutral",
        "normal",
        "calm",
        "conversational",
        "default",
        "matter-of-fact",
        "plain",
    ]

    private static let artifactStopWords: Set<String> = [
        "a", "an", "the", "and", "or", "in", "of", "to", "is", "are", "with", "there",
        "sound", "sounds", "background", "noise", "clip", "audio", "distinct",
        "person", "people", "man", "woman", "speaker", "voice", "speech", "talking", "speaking",
    ]

    static func normalizeBackground(_ raw: String) -> String? {
        let cleaned = trimDecorations(raw)
        guard !cleaned.isEmpty else { return nil }
        let lowered = cleaned.lowercased()
        if quietBackgrounds.contains(lowered)
            || lowered.hasPrefix("none")
            || lowered.hasPrefix("no distinct background")
            || lowered.hasPrefix("no background sound")
            || lowered.hasPrefix("just quiet speech") {
            return nil
        }
        return cleaned
    }

    static func normalizeTone(_ raw: String) -> String? {
        let cleaned = trimDecorations(raw)
        guard !cleaned.isEmpty else { return nil }
        let lowered = cleaned.lowercased()
        if neutralTones.contains(lowered) {
            return nil
        }
        return cleaned
    }

    static func suppressPersistentArtifacts(in observations: [TurnObservation]) -> [TurnObservation] {
        guard observations.count >= 3 else { return observations }
        var turnCountsByStem: [String: Int] = [:]
        let turnStems: [Set<String>] = observations.map { observation in
            guard let background = observation.background else { return [] }
            return contentStems(in: background)
        }
        for stems in turnStems {
            for stem in stems {
                turnCountsByStem[stem, default: 0] += 1
            }
        }
        let persistentStems = Set(turnCountsByStem.compactMap { stem, count -> String? in
            (count >= 3 && count * 5 >= observations.count * 2) ? stem : nil
        })
        guard !persistentStems.isEmpty else { return observations }
        return zip(observations, turnStems).map { observation, stems in
            guard let background = observation.background else { return observation }
            if !stems.isEmpty && !stems.isDisjoint(with: persistentStems) {
                return TurnObservation(background: nil, tone: observation.tone)
            }
            return TurnObservation(background: background, tone: observation.tone)
        }
    }

    static func formatNote(_ observation: TurnObservation) -> String? {
        var parts: [String] = []
        if let background = observation.background {
            parts.append("background=\(background)")
        }
        if let tone = observation.tone {
            parts.append("tone=\(tone)")
        }
        guard !parts.isEmpty else { return nil }
        return "[Acoustic note: \(parts.joined(separator: "; "))]"
    }

    static func notes(from observations: [TurnObservation]) -> [String?] {
        suppressPersistentArtifacts(in: observations).map(formatNote)
    }

    static func annotatingDialogue(_ dialogue: [OpenAIChatMessage], notes: [String?]) -> [OpenAIChatMessage] {
        guard notes.contains(where: { $0 != nil }) else { return dialogue }
        var annotated = dialogue
        var userTurn = 0
        for index in annotated.indices where annotated[index].role == "user" {
            if userTurn < notes.count, let note = notes[userTurn] {
                if annotated[index].content.isEmpty {
                    annotated[index].content = note
                } else {
                    annotated[index].content += "\n" + note
                }
            }
            userTurn += 1
        }
        return annotated
    }

    static func annotatingMessages(_ messages: [OpenAIChatMessage], notes: [String?]) -> [OpenAIChatMessage] {
        guard notes.contains(where: { $0 != nil }), !messages.isEmpty else { return messages }
        var annotated = annotatingDialogue(messages, notes: notes)
        if annotated[0].role == "system" {
            annotated[0].content += "\n" + annotationInstruction
        }
        return annotated
    }

    private static func trimDecorations(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while text.count >= 2,
              (text.hasPrefix("(") && text.hasSuffix(")"))
                || (text.hasPrefix("\"") && text.hasSuffix("\""))
                || (text.hasPrefix("'") && text.hasSuffix("'")) {
            text = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        while let last = text.last, [".", "!", ",", ";"].contains(last) {
            text.removeLast()
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return text
    }

    private static func contentStems(in text: String) -> Set<String> {
        let tokens = text.lowercased().split { !$0.isLetter }
        var stems: Set<String> = []
        for token in tokens {
            let word = String(token)
            guard word.count >= 3, !artifactStopWords.contains(word) else { continue }
            stems.insert(simpleStem(word))
        }
        return stems
    }

    private static func simpleStem(_ word: String) -> String {
        if word.count > 5, word.hasSuffix("ing") {
            return String(word.dropLast(3))
        }
        if word.count > 4, word.hasSuffix("ed") {
            return String(word.dropLast(2))
        }
        if word.count > 3, word.hasSuffix("s") {
            return String(word.dropLast())
        }
        return word
    }
}
