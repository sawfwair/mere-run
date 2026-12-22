// Swift adaptation of SGLang-Omni's native MLX text rules. See THIRD_PARTY_NOTICES.md.
import AudioDrama3Model
import Foundation

extension Drama3Segments {
    private static let chunkBytes = 300

    /// Count Unicode code points on the input before flattening lines, as the native server does.
    package static func split(_ text: String) throws -> [String] {
        guard text.unicodeScalars.count <= 4096 else {
            throw Drama3Error.invalid("input must be at most 4096 characters")
        }
        try Drama3Prompt.validate(text)
        let flat = text.replacingOccurrences(of: #"^\s*\R\s*|\s*\R\s*$"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\s*\R\s*"#, with: " ", options: .regularExpression)
        let tags = flat.ranges(of: /<\|speaker:[0-9]+\|>/)
        if tags.isEmpty { return try splitBody(flat) }

        var chunks: [String] = []
        var speakers = Set<String>()
        var bytes = 0
        var tag = "<|speaker:0|>"
        var start = flat.startIndex
        for range in tags + [flat.endIndex..<flat.endIndex] {
            for piece in try splitBody(String(flat[start..<range.lowerBound])) {
                let turn = tag + " " + piece
                if chunks.isEmpty || bytes + turn.utf8.count > chunkBytes
                    || (speakers.count == 3 && !speakers.contains(tag)) {
                    chunks.append(turn)
                    speakers.removeAll()
                    bytes = 0
                } else {
                    chunks[chunks.count - 1] += "\n" + turn
                }
                bytes += turn.utf8.count
                speakers.insert(tag)
            }
            tag = String(flat[range])
            start = range.upperBound
        }
        guard !chunks.isEmpty else { throw Drama3Error.invalid("input has nothing to speak") }
        return chunks
    }

    private static func splitBody(_ body: String) throws -> [String] {
        guard !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
        guard body.utf8.count > chunkBytes else { return [body] }

        // Keep control tokens, bracketed cues and paired markup intact, even when a
        // single protected span exceeds the target. Only free text is subdivided.
        let protected = try NSRegularExpression(
            pattern: #"<\|[^|>]*\|>|<([A-Za-z][\p{L}\p{N}_-]*)\b[^>]*>.*?</\1>|\[[^\[\]]*\]"#,
            options: .dotMatchesLineSeparators)
        var chunks: [String] = []
        var current = ""
        func pack(_ piece: Substring) {
            if !current.isEmpty, current.utf8.count + piece.utf8.count > chunkBytes {
                chunks.append(current)
                current = ""
            }
            current += piece
        }
        var start = body.startIndex
        for match in protected.matches(in: body, range: NSRange(body.startIndex..., in: body)) {
            guard let range = Range(match.range, in: body) else { continue }
            fit(body[start..<range.lowerBound], level: 0, pack: pack)
            pack(body[range])
            start = range.upperBound
        }
        fit(body[start...], level: 0, pack: pack)
        chunks.append(current)
        return chunks.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }

    private static let marks = [".!?;。！？；…", ",:，：、", " "]

    private static func fit(_ text: Substring, level: Int, pack: (Substring) -> Void) {
        guard !text.isEmpty else { return }
        if level > 0, text.utf8.count <= chunkBytes { return pack(text) }
        var start = text.startIndex
        if level == marks.count {
            // Keep composed characters together when even a single word is too long.
            var size = 0
            for i in text.indices {
                let bytes = text[i].utf8.count
                if size > 0, size + bytes > chunkBytes {
                    pack(text[start..<i])
                    start = i
                    size = 0
                }
                size += bytes
            }
            pack(text[start...])
            return
        }
        for i in text.indices where marks[level].contains(text[i]) {
            let next = text.index(after: i)
            if text[i] == ".", i > text.startIndex, next < text.endIndex,
               text[text.index(before: i)].isWholeNumber, text[next].isWholeNumber { continue }
            fit(text[start..<next], level: level + 1, pack: pack)
            start = next
        }
        fit(text[start...], level: level + 1, pack: pack)
    }
}
