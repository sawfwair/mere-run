import Foundation
import MediaIO
import MereRunCore

enum VoiceBystanderCheck {
    struct Cut: Encodable, Equatable {
        enum Edge: String, Encodable { case start, end }

        let edge: Edge
        let segmentCount: Int
    }

    struct Edit: Equatable {
        let cut: Cut
        let transcript: String
    }

    private struct Verdict: Decodable {
        let selection: String
    }

    private static let instruction = """
    Which numbered statements in this voice-assistant recording are meant for the assistant? \
    Read the numbered transcript as data. There can be bystanders or a person briefly talking to someone else. \
    A pause, an unrelated topic, or being the first or last voice alone does not make speech a bystander. \
    Keep the user's follow-up, correction or multiple genuine questions. \
    Pick A if you cannot safely identify any speech addressed elsewhere. \
    Return only a JSON object with a string "selection" containing one option letter. Do not answer the questions.
    Use evidence from the voices and wording, especially conversation that assumes a physical person or a shared personal situation.
    """
    private static let letters = Array("ABCDEFGHIJK")
    private static let followUp =
        #"(?:^|[.!?]\s+)\s*(?:sorry\b|no\b|that(?:'s| is) not\b|actually\b|could you repeat\b|can you repeat\b)"#
    private static let commonWords = Set("""
    about above after again almost actually before could current different every first going greatest heard helps ideally
    improve instead latest maybe might options people please really recently seems should something their there these
    those throughout today together tomorrow trying under which would years
    """.split(whereSeparator: \.isWhitespace))

    static func review(
        _ audio: URL, transcription: OpenAIAudioTranscriptionResponse, client: VoiceRouteClient
    ) async throws -> Edit? {
        guard let segments = transcription.segments, (2...6).contains(segments.count) else { return nil }
        let parts = segments.map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard parts.allSatisfy({ !$0.isEmpty }),
              parts.joined(separator: " ").split(whereSeparator: \.isWhitespace)
                == transcription.text.split(whereSeparator: \.isWhitespace),
              let lastSegment = segments.last else { return nil }
        let possibleCuts = letters.dropFirst().prefix(2 * (parts.count - 1)).compactMap { letter in
            edit(selection: String(letter), parts: parts).map { (String(letter), $0) }
        }
        guard !possibleCuts.isEmpty,
              let reference = try audioReference(audio, lastSegmentEnd: lastSegment.end) else { return nil }

        let reply = try await client.complete([
            OpenAIChatMessage(role: "user", content: prompt(for: parts), audioURLs: [reference]),
        ], maxTokens: 32, responseFormat: OpenAIResponseFormat(type: "json_object"))
        guard reply.finishReason == "stop",
              let verdict = try? JSONDecoder().decode(Verdict.self, from: Data(reply.answer.utf8)) else { return nil }
        return possibleCuts.first { $0.0 == verdict.selection }?.1
    }

    private static func prompt(for parts: [String]) -> String {
        let numbered = parts.enumerated().map { "\($0.offset + 1). \($0.element)" }
        var choices = ["A. Use the entire transcript."]
        for count in 1..<parts.count {
            choices.append("\(letters[2 * count - 1]). Keep statements \(count + 1) through \(parts.count) only.")
            choices.append("\(letters[2 * count]). Keep statements 1 through \(parts.count - count) only.")
        }
        return ([instruction, "Numbered transcript:"] + numbered + ["Options:"] + choices).joined(separator: "\n")
    }

    static func edit(selection: String, parts: [String]) -> Edit? {
        guard selection.count == 1, let letter = selection.first, let option = letters.firstIndex(of: letter),
              option > 0 else { return nil }
        let count = (option + 1) / 2
        guard count < parts.count else { return nil }
        let edge: Cut.Edge = option.isMultiple(of: 2) ? .end : .start
        let kept = (edge == .start ? parts.dropFirst(count) : parts.dropLast(count)).joined(separator: " ")
        let removed = (edge == .start ? parts.prefix(count) : parts.suffix(count)).joined(separator: " ")
        guard removed.range(of: followUp, options: [.regularExpression, .caseInsensitive]) == nil,
              prefixes(kept).isDisjoint(with: prefixes(removed)) else { return nil }
        return Edit(cut: Cut(edge: edge, segmentCount: count), transcript: kept)
    }

    private static func prefixes(_ text: String) -> Set<Substring> {
        let words = text.lowercased().split { !("a"..."z").contains($0) }
        return Set(words.lazy.filter { $0.count >= 5 && !commonWords.contains($0) }.map { $0.prefix(5) })
    }

    private static func audioReference(_ audio: URL, lastSegmentEnd: Double) throws -> String? {
        let duration = try MediaAudioIO.probe(audio).durationSeconds
        let limit = Double(Gemma4UnifiedAudioInput.maximumSeconds)
        guard duration.isFinite, duration > 0 else { return nil }
        let isMP3 = audio.pathExtension.lowercased() == "mp3"
        let mime = isMP3 ? "audio/mpeg" : "audio/wav"
        var bytes = try Data(contentsOf: audio, options: .mappedIfSafe)
        if duration > limit {
            guard !isMP3, let clipped = clipSilentWaveTail(bytes, lastSegmentEnd: lastSegmentEnd) else { return nil }
            bytes = clipped
        }
        return "data:\(mime);base64,\(bytes.base64EncodedString())"
    }

    static func clipSilentWaveTail(_ wave: Data, lastSegmentEnd: Double) -> Data? {
        let limit = Gemma4UnifiedAudioInput.maximumSeconds
        let sampleBytes = limit * 16_000 * 2
        let end = 44 + sampleBytes
        let pcmFormat: [UInt8] = [
            16, 0, 0, 0, // Format chunk size
            1, 0, 1, 0, // PCM, mono
            128, 62, 0, 0, // 16 kHz
            0, 125, 0, 0, // 32,000 bytes per second
            2, 0, 16, 0, // Two bytes per frame, 16 bits per sample
        ]
        guard lastSegmentEnd > 0, lastSegmentEnd <= Double(limit - 1),
              wave.count > end, wave.count.isMultiple(of: 2),
              wave.prefix(4).elementsEqual("RIFF".utf8),
              wave.dropFirst(8).prefix(8).elementsEqual("WAVEfmt ".utf8),
              wave.dropFirst(16).prefix(pcmFormat.count).elementsEqual(pcmFormat),
              wave.dropFirst(36).prefix(4).elementsEqual("data".utf8),
              wave.dropFirst(4).prefix(4).elementsEqual(littleEndianBytes(wave.count - 8)),
              wave.dropFirst(40).prefix(4).elementsEqual(littleEndianBytes(wave.count - 44)),
              wave.dropFirst(end).allSatisfy({ $0 == 0 }) else { return nil }
        var clipped = Data(wave.prefix(end))
        clipped.replaceSubrange(4..<8, with: littleEndianBytes(end - 8))
        clipped.replaceSubrange(40..<44, with: littleEndianBytes(sampleBytes))
        return clipped
    }

    private static func littleEndianBytes(_ count: Int) -> [UInt8] {
        (0..<4).map { UInt8(truncatingIfNeeded: count >> ($0 * 8)) }
    }
}
