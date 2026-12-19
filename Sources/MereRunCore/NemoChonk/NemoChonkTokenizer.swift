import Foundation

/// Tekken v15 uses ranked byte strings with a reserved control-token prefix.
/// Only the prompt builder inserts control IDs, even for literal marker text.
struct NemoChonkTokenizer {
    struct Vocabulary: Decodable {
        struct Config: Decodable {
            let version, pattern: String
            let default_num_special_tokens, default_vocab_size: Int
        }
        struct Entry: Decodable { let rank: Int; let token_bytes: Data }
        struct Marker: Decodable { let rank: Int; let token_str: String }
        let config: Config
        let vocab: [Entry]
        let special_tokens: [Marker]
    }

    private let pattern: NSRegularExpression
    private let ranks: [Data: Int]
    private let vocabulary: [Data]
    private static let reserved = 1000

    init(root: URL) throws {
        let data = try Data(contentsOf: root.appendingPathComponent("tekken.json"))
        let file = try JSONDecoder().decode(Vocabulary.self, from: data)
        let markers = [1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]",
                       7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 12: "[IMG_BREAK]",
                       13: "[IMG_END]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]",
                       34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"]
        guard file.config.version == "v15", file.config.default_num_special_tokens == Self.reserved,
              file.config.default_vocab_size == 262144, file.vocab.count == 262144 - Self.reserved,
              file.special_tokens.count == Self.reserved,
              markers.allSatisfy({ file.special_tokens[$0.key].rank == $0.key && file.special_tokens[$0.key].token_str == $0.value }),
              file.vocab.enumerated().allSatisfy({ $0.offset == $0.element.rank }) else {
            throw ChatRequestIssue("tokenizer", "Expected the Nano Preview Tekken v15 vocabulary.")
        }
        try self.init(pattern: file.config.pattern, vocabulary: file.vocab.map(\.token_bytes))
    }

    init(pattern: String, vocabulary: [Data]) throws {
        self.pattern = try NSRegularExpression(pattern: pattern)
        self.vocabulary = vocabulary
        var ranks = [Data: Int](minimumCapacity: vocabulary.count)
        for (i, bytes) in vocabulary.enumerated() {
            guard !bytes.isEmpty, ranks.updateValue(i, forKey: bytes) == nil else {
                throw ChatRequestIssue("tokenizer", "Invalid byte rank \(i).")
            }
        }
        guard (0...255).allSatisfy({ ranks[Data([UInt8($0)])] == $0 }) else {
            throw ChatRequestIssue("tokenizer", "Missing byte fallback.")
        }
        self.ranks = ranks
    }

    func encode(_ text: String) -> [Int] {
        let source = text as NSString
        var tokens = [Int]()
        for match in pattern.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            let piece = Data(source.substring(with: match.range).utf8)
            if let rank = ranks[piece] {
                tokens.append(Self.reserved + rank)
                continue
            }
            tokens += merge(piece)
        }
        return tokens
    }

    // A single-message client can replace just the last question. For
    // Tekken v15 a space between two ASCII letters starts a new piece.
    // Choose such a boundary near the previous end and verify every byte
    // leading up to it. Other patterns or earlier edits use full encoding.
    static let v15Pattern =
        #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"# +
        #"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"# +
        #"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    func encodeChangedSuffix(_ text: String, previous: String, tokens: [Int]) -> [Int]? {
        let old = previous.utf8
        guard pattern.pattern == Self.v15Pattern, old.count >= 8192,
              text.utf8.count >= old.count - 4096 else { return nil }
        let bytes = Array(old.suffix(4096))
        func letter(_ v: UInt8) -> Bool { (97...122).contains(v | 32) }
        guard let split = (1..<(bytes.count - 1)).first(where: {
            bytes[$0] == 32 && letter(bytes[$0-1]) && letter(bytes[$0+1])
        }) else { return nil }
        let offset = old.count - bytes.count + split
        guard text.utf8.prefix(offset + 2).elementsEqual(old.prefix(offset + 2)) else { return nil }
        let replaced = encode(String(decoding: bytes[split...], as: UTF8.self))
        guard tokens.suffix(replaced.count).elementsEqual(replaced) else { return nil }
        let new = encode(String(decoding: text.utf8.dropFirst(offset), as: UTF8.self))
        return Array(tokens.dropLast(replaced.count)) + new
    }

    /// Keep the original byte offsets as a linked list. Each merge changes
    /// only its two adjacent candidates, even for long unbroken input.
    private func merge(_ piece: Data) -> [Int] {
        let n = piece.count
        if n == 0 { return [] }
        var next = Array(1...n)
        var previous = Array(-1..<(n - 1))
        var ids = piece.map(Int.init)
        var queue = [(rank: Int, position: Int)]()

        func enqueue(_ left: Int) {
            guard left >= 0, next[left] < n else { return }
            let end = next[next[left]]
            guard let rank = ranks[piece[left..<end]] else { return }
            queue.append((rank, left))
            var i = queue.count - 1
            while i > 0 {
                let parent = (i - 1) / 2
                if queue[parent] <= queue[i] { break }
                queue.swapAt(i, parent)
                i = parent
            }
        }

        for i in 0..<n { enqueue(i) }
        while !queue.isEmpty {
            queue.swapAt(0, queue.count - 1)
            let (rank, left) = queue.removeLast()
            var i = 0
            while i * 2 + 1 < queue.count {
                var child = i * 2 + 1
                if child + 1 < queue.count && queue[child + 1] < queue[child] { child += 1 }
                if queue[i] <= queue[child] { break }
                queue.swapAt(i, child)
                i = child
            }
            // Either neighbour may already have merged with another token.
            let right = next[left]
            guard right < n, next[right] - left == vocabulary[rank].count else { continue }
            let end = next[right]
            ids[left] = rank
            next[left] = end
            next[right] = n
            if end < n { previous[end] = left }
            enqueue(previous[left])
            enqueue(left)
        }

        var output = [Int]()
        var i = 0
        while i < n {
            output.append(ids[i] + Self.reserved)
            i = next[i]
        }
        return output
    }

    func response(_ ids: [Int]) -> String {
        var reasoning = false
        let text = ids.prefix { id in
            if id == 34 { reasoning = true }
            if id == 35 { reasoning = false }
            return id != 9 || reasoning
        }
        return decode(Array(text))
    }

    func decode(_ ids: [Int]) -> String {
        var bytes = Data()
        for id in ids {
            switch id {
            case 34: bytes.append(contentsOf: "<think>".utf8)
            case 35: bytes.append(contentsOf: "</think>".utf8)
            case Self.reserved...: bytes.append(vocabulary[id - Self.reserved])
            default: break
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}
