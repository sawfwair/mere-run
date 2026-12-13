import Foundation
import MediaIO
import MereRunCore
#if canImport(SoundAnalysis)
import SoundAnalysis
#endif

enum VoiceAcousticNotes {
    struct TurnObservation: Equatable, Sendable {
        let background: String?
        let tone: String?
    }

    static let backgroundPrompt = "Describe any distinct background sound or non-speech sound in this audio clip, or say 'none' if it is just quiet speech."
    static let tonePrompt = "Describe the speaker's vocal tone or speaking style in 1 to 3 words (e.g., neutral, happy, sad, somber, angry, rushed, whispered)."

    static let annotationInstruction = """
    Some user turns end with an automatic [Acoustic note: ...] hint from a local audio classifier describing \
    high-confidence non-speech background sounds or sharp speaker-relative pace/delivery shifts. Treat these notes \
    as grounded acoustic context: if the user refers to an unnamed object, instrument, appliance, pet, or environment \
    (for example, 'this' or 'it'), check earlier [Acoustic note: background=...] tags in the conversation and answer \
    directly for that item; ignore acoustic notes when unrelated to the conversation.
    """

    static let soundAnalysisConfidenceThreshold: Double = 0.80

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

    private static let ignoredSoundAnalysisLabels: Set<String> = [
        "speech",
        "silence",
        "narration",
        "conversation",
        "chatter",
        "male_speech",
        "female_speech",
        "child_speech",
        "babbling",
        "whispering",
        "breathing",
        "sigh",
        "gasp",
        "cough",
        "throat_clearing",
        "sneeze",
        "nose_blowing",
        "snort",
        "snoring",
        "burp",
        "slurp",
        "chewing",
        "groan",
        "grunt",
        "yawn",
        "humming",
        "writing",
        "click",
        "typing",
        "typing_computer_keyboard",
        "typewriter",
        "mosquito_buzz",
        "insect",
        "hair_dryer",
        "inside_small_room",
    ]

    private static let artifactStopWords: Set<String> = [
        "a", "an", "the", "and", "or", "in", "of", "to", "is", "are", "with", "there",
        "sound", "sounds", "background", "noise", "clip", "audio", "distinct",
        "person", "people", "man", "woman", "speaker", "voice", "speech", "talking", "speaking",
    ]

    static func analyzeRecordings(_ audio: [URL], transcripts: [String]) -> [TurnObservation] {
        let backgrounds = audio.map(scanEnvironmentalSounds(at:))
        let tones = detectSpeakerRelativeProsodyShifts(audio: audio, transcripts: transcripts)
        return zip(backgrounds, tones).map { TurnObservation(background: $0, tone: $1) }
    }

    static func scanEnvironmentalSounds(at url: URL) -> String? {
        #if canImport(SoundAnalysis)
        final class Observer: NSObject, SNResultsObserving {
            var peakByLabel: [String: Double] = [:]
            func request(_ request: SNRequest, didProduce result: SNResult) {
                guard let classification = result as? SNClassificationResult else { return }
                for item in classification.classifications where item.confidence >= VoiceAcousticNotes.soundAnalysisConfidenceThreshold {
                    guard !VoiceAcousticNotes.ignoredSoundAnalysisLabels.contains(item.identifier) else { continue }
                    peakByLabel[item.identifier] = max(peakByLabel[item.identifier] ?? 0, item.confidence)
                }
            }
        }
        guard let analyzer = try? SNAudioFileAnalyzer(url: url.resolvingSymlinksInPath()),
              let request = try? SNClassifySoundRequest(classifierIdentifier: .version1) else {
            return nil
        }
        let observer = Observer()
        guard (try? analyzer.add(request, withObserver: observer)) != nil else { return nil }
        analyzer.analyze()
        return formatSoundAnalysisLabels(observer.peakByLabel)
        #else
        return nil
        #endif
    }

    static func formatSoundAnalysisLabels(_ peakByLabel: [String: Double]) -> String? {
        let sorted = peakByLabel
            .filter { $0.value >= soundAnalysisConfidenceThreshold && !ignoredSoundAnalysisLabels.contains($0.key) }
            .sorted { lhs, rhs in
                if lhs.value != rhs.value { return lhs.value > rhs.value }
                return lhs.key < rhs.key
            }
        guard !sorted.isEmpty else { return nil }
        let labels = sorted.prefix(3).map { $0.key.replacingOccurrences(of: "_", with: " ") }
        return labels.joined(separator: ", ")
    }

    static func detectSpeakerRelativeProsodyShifts(audio: [URL], transcripts: [String]) -> [String?] {
        guard audio.count >= 3, audio.count == transcripts.count else {
            return Array(repeating: nil, count: audio.count)
        }
        struct TurnMetrics {
            let wordsPerSecond: Double
            let rmsDecibels: Double
        }
        let metrics: [TurnMetrics?] = zip(audio, transcripts).map { url, transcript in
            let wordCount = VoiceConstraintVerifier.countWords(in: transcript)
            guard wordCount >= 4,
                  let decoded = try? MediaAudioIO.decode(url.resolvingSymlinksInPath(), targetSampleRate: 16_000, channels: 1),
                  !decoded.samples.isEmpty else {
                return nil
            }
            let frameSize = 320 // 20 ms at 16 kHz
            var voicedFrames = 0
            var energySum: Double = 0
            var offset = 0
            while offset + frameSize <= decoded.samples.count {
                var frameSum: Double = 0
                for index in offset..<(offset + frameSize) {
                    let value = Double(decoded.samples[index])
                    frameSum += value * value
                }
                let rms = sqrt(frameSum / Double(frameSize))
                if rms >= 0.012 {
                    voicedFrames += 1
                    energySum += rms * rms
                }
                offset += frameSize
            }
            let voicedSeconds = Double(voicedFrames) * 0.02
            guard voicedSeconds >= 0.6 else { return nil }
            let meanRms = sqrt(energySum / Double(voicedFrames))
            let decibels = 20.0 * log10(max(meanRms, 1e-6))
            return TurnMetrics(wordsPerSecond: Double(wordCount) / voicedSeconds, rmsDecibels: decibels)
        }
        let validRates = metrics.compactMap { $0?.wordsPerSecond }.sorted()
        let validDecibels = metrics.compactMap { $0?.rmsDecibels }.sorted()
        guard validRates.count >= 3, validDecibels.count >= 3 else {
            return Array(repeating: nil, count: audio.count)
        }
        let medianRate = validRates[validRates.count / 2]
        let medianDB = validDecibels[validDecibels.count / 2]
        return metrics.map { item in
            guard let item else { return nil }
            if item.wordsPerSecond >= medianRate * 1.38 {
                return "notably faster/rushed pace"
            }
            if item.wordsPerSecond <= medianRate * 0.72 && item.rmsDecibels <= medianDB - 3.5 {
                return "notably slower, quieter/somber delivery"
            }
            return nil
        }
    }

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
            parts.append("delivery=\(tone)")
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
