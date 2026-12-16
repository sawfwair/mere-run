import AudioCore
import Foundation

/// Each generation has about 35 seconds to reach EOS. Leave room for pauses and slow
/// delivery. UTF-8 length gives scripts such as Han a smaller character budget.
enum Drama3Segments {
    static func split(_ text: String, budget: Int = 220) -> [String] {
        var remaining = text[...]
        var speaker: String?
        var parts: [String] = []
        while !remaining.isEmpty {
            let end = boundary(in: remaining, budget: budget)
            let body = remaining[..<end].trimmingCharacters(in: .whitespacesAndNewlines)
            if !body.isEmpty {
                if parts.isEmpty, end == text.endIndex { return [text] }
                if let speaker, !body.hasPrefix("<|speaker:") {
                    parts.append(speaker + " " + body)
                } else {
                    parts.append(body)
                }
                if let start = body.range(of: "<|speaker:", options: .backwards),
                   let close = body[start.upperBound...].range(of: "|>") {
                    speaker = String(body[start.lowerBound..<close.upperBound])
                }
            }
            remaining = remaining[end...]
        }
        return parts
    }

    private static func boundary(in text: Substring, budget: Int) -> String.Index {
        var cursor = text.startIndex
        var sentence: String.Index?
        var word: String.Index?
        var cost = 0
        var hasContent = false
        while cursor < text.endIndex {
            let character = text[cursor]
            var next = text.index(after: cursor)
            if character == "<", text[cursor...].hasPrefix("<|speaker:"),
               let end = text[cursor...].range(of: "|>") {
                if hasContent { sentence = cursor }
                cursor = end.upperBound
                continue
            }
            if character == "[", let close = text[next...].firstIndex(of: "]") {
                next = text.index(after: close)
                cost += 20
            } else {
                cost += character.isNumber ? 6 : character.utf8.count
            }
            if cost > budget, hasContent { return sentence ?? word ?? cursor }
            if !character.isWhitespace { hasContent = true }
            if hasContent {
                if character.isNewline || ".?!。？！".contains(character) { sentence = next }
                if character.isWhitespace || ",;:，；：".contains(character) { word = next }
            }
            cursor = next
        }
        return cursor
    }

    struct Generated {
        let codes: [[Int32]]
        let emittedSamples: Int
    }

    /// Streaming flushes each segment before the next starts. Batch synthesis holds
    /// only codes until the model has been released, then decodes one segment at a time.
    static func render(
        _ request: TTSRequest,
        generate: (TTSRequest, Int) throws -> Generated,
        prepareDecoder: (Int) throws -> Void,
        decode: ([[Int32]]) throws -> [Float],
        emit: (([Float]) -> Void)?
    ) throws -> [Float] {
        var pending: [Generated] = []
        var samples: [Float] = []
        var frameOffset = 0
        for (index, text) in split(request.text).enumerated() {
            try Task.checkCancellation()
            var part = request
            part.text = text
            part.seed = request.seed.map { $0 &+ UInt64(index) }
            let generated = try generate(part, frameOffset)
            try Task.checkCancellation()
            frameOffset += generated.codes[0].count
            if let emit {
                let audio = try decode(generated.codes)
                if audio.count > generated.emittedSamples { emit(Array(audio.dropFirst(generated.emittedSamples))) }
                samples += audio
            } else {
                pending.append(generated)
            }
        }
        if emit == nil {
            try prepareDecoder(frameOffset)
            for part in pending {
                try Task.checkCancellation()
                samples += try decode(part.codes)
            }
        }
        return samples
    }
}
