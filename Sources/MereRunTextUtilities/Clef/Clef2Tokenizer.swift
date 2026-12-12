#if !os(iOS)
import Foundation
import MereRunQwenModel

/// Qwen4 splits text into regex pieces, then merges UTF-8 bytes by the ranks in tiktoken.model.
struct Clef2Tokenizer {
    private struct Configuration: Decodable {
        struct Token: Decodable { let content: String }
        let added_tokens_decoder: [String: Token]
        let tokenizer_class: String
        let pretokenize_regex: String
    }

    private let ranks: [Data: Int]
    private let specials: [String: Int]
    private let specialPattern: NSRegularExpression
    private let piecePattern: NSRegularExpression

    init(root: URL) throws {
        let config = try JSONDecoder().decode(Configuration.self, from: Data(contentsOf: root.appending(path: "tokenizer_config.json")))
        let pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        guard config.tokenizer_class == "Qwen4Tokenizer", config.pretokenize_regex == pattern else {
            throw ClefError.invalidConfiguration("Expected Clef 2's Qwen4 tokenizer.")
        }
        var tokens: [String: Int] = [:]
        for id in 248_044..<248_320 {
            let name = config.added_tokens_decoder[String(id)]?.content ?? "<|reserved_token_\(id)|>"
            guard !name.isEmpty, tokens.updateValue(id, forKey: name) == nil else {
                throw ClefError.invalidConfiguration("Duplicate or empty Qwen4 control token.")
            }
        }
        guard tokens["<|im_start|>"] == 248_045, tokens["<|im_end|>"] == 248_046,
              tokens["<|image_pad|>"] == 248_056, tokens["<|video_pad|>"] == 248_057 else {
            throw ClefError.invalidConfiguration("Missing Clef 2 control tokens.")
        }
        specials = tokens
        specialPattern = try NSRegularExpression(pattern: tokens.keys.map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
        piecePattern = try NSRegularExpression(pattern: pattern)
        let data = try Data(contentsOf: root.appending(path: "tiktoken.model"))
        var vocabulary = [Data: Int](minimumCapacity: 248_044)
        for line in data.split(whereSeparator: { $0 == 10 || $0 == 13 }) {
            let pair = line.split(separator: 32)
            guard pair.count == 2, let bytes = Data(base64Encoded: Data(pair[0])), !bytes.isEmpty,
                  Int(String(decoding: pair[1], as: UTF8.self)) == vocabulary.count,
                  vocabulary.updateValue(vocabulary.count, forKey: bytes) == nil else {
                throw ClefError.invalidConfiguration("Invalid Clef 2 byte rank.")
            }
        }
        guard vocabulary.count == 248_044,
              (UInt8.min...UInt8.max).allSatisfy({ vocabulary[Data([$0])] != nil }) else {
            throw ClefError.invalidConfiguration("Incomplete Clef 2 vocabulary.")
        }
        ranks = vocabulary
    }

    func encode(_ text: String) -> [Int] {
        var result: [Int] = []
        let source = text as NSString
        func ordinary(_ range: NSRange) {
            for match in piecePattern.matches(in: text, range: range) {
                let bytes = Data(source.substring(with: match.range).utf8)
                if let token = ranks[bytes] { result.append(token) }
                else { merge(bytes, into: &result) }
            }
        }
        var start = 0
        for match in specialPattern.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            ordinary(NSRange(location: start, length: match.range.location - start))
            result.append(specials[source.substring(with: match.range)]!)
            start = NSMaxRange(match.range)
        }
        ordinary(NSRange(location: start, length: source.length - start))
        return result
    }

    // Keep only adjacent candidates. A long unbroken state must not rescan the
    // entire piece after each merge. Equal ranks merge from left to right.
    private func merge(_ bytes: Data, into result: inout [Int]) {
        var next = Array(1...bytes.count)
        var previous = Array(-1..<bytes.count)
        var heap: [(rank: Int, start: Int)] = []
        func enqueue(_ start: Int) {
            guard start >= 0, next[start] < bytes.count,
                  let rank = ranks[bytes[start..<next[next[start]]]] else { return }
            var index = heap.count
            heap.append((rank, start))
            while index > 0, heap[index] < heap[(index - 1) / 2] {
                heap.swapAt(index, (index - 1) / 2)
                index = (index - 1) / 2
            }
        }
        for index in bytes.indices { enqueue(index) }
        while let (rank, start) = heap.first {
            heap.swapAt(0, heap.count - 1)
            heap.removeLast()
            var index = 0
            while 2 * index + 1 < heap.count {
                var child = 2 * index + 1
                if child + 1 < heap.count, heap[child + 1] < heap[child] { child += 1 }
                guard heap[child] < heap[index] else { break }
                heap.swapAt(index, child)
                index = child
            }
            let right = next[start]
            guard right < bytes.count, ranks[bytes[start..<next[right]]] == rank else { continue }
            next[start] = next[right]
            previous[next[start]] = start
            next[right] = bytes.count
            enqueue(previous[start])
            enqueue(start)
        }
        var index = 0
        while index < bytes.count {
            result.append(ranks[bytes[index..<next[index]]]!)
            index = next[index]
        }
    }
}
#endif
