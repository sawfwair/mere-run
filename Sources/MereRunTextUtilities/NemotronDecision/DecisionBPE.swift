/// The pinned tokenizer lists every valid byte-pair split in order of
/// (merged token ID, left token ID). The vocabulary therefore gives the
/// exact rank without building a second 269,443-entry merge dictionary.
/// IDs 0..<1000 are reserved, then the 256 byte tokens occur in byte order.
enum DecisionBPE {
    private struct Pair: Comparable {
        let merged: Int
        let left: Int
        let right: Int
        let index: Int

        static func < (lhs: Pair, rhs: Pair) -> Bool {
            (lhs.merged, lhs.left, lhs.index) < (rhs.merged, rhs.left, rhs.index)
        }
    }

    /// Only pieces missing from the whole-piece vocabulary reach this path.
    /// Keep adjacent symbols linked so a long unbroken input needs only two
    /// new candidate lookups per successful merge.
    static func merge(_ piece: String, _ bytes: String, _ vocab: [String: Int]) -> [Int] {
        var tokens = piece.utf8.map { 1_000 + Int($0) }
        var symbols = bytes.unicodeScalars.map(String.init)
        var previous = tokens.indices.map { $0 - 1 }
        var next = tokens.indices.map { $0 + 1 }
        var heap = [Pair]()

        func enqueue(_ i: Int) {
            guard i >= 0 else { return }
            let j = next[i]
            guard j < tokens.count, let id = vocab[symbols[i] + symbols[j]], id >= 1_256 else { return }
            heap.append(Pair(merged: id, left: tokens[i], right: tokens[j], index: i))
            var child = heap.count - 1
            while child > 0 {
                let parent = (child - 1) / 2
                guard heap[child] < heap[parent] else { break }
                heap.swapAt(parent, child)
                child = parent
            }
        }

        for i in tokens.indices { enqueue(i) }
        while let best = pop(&heap) {
            let i = best.index
            let j = next[i]
            guard tokens[i] == best.left, j < tokens.count, tokens[j] == best.right else { continue }
            tokens[i] = best.merged
            tokens[j] = -1
            symbols[i] += symbols[j]
            next[i] = next[j]
            if next[i] < tokens.count { previous[next[i]] = i }
            enqueue(previous[i])
            enqueue(i)
        }
        return tokens.filter { $0 >= 0 }
    }

    private static func pop(_ heap: inout [Pair]) -> Pair? {
        guard let best = heap.first else { return nil }
        heap.swapAt(0, heap.count - 1)
        heap.removeLast()
        var parent = 0
        while 2 * parent + 1 < heap.count {
            var child = 2 * parent + 1
            if child + 1 < heap.count && heap[child + 1] < heap[child] { child += 1 }
            guard heap[child] < heap[parent] else { break }
            heap.swapAt(parent, child)
            parent = child
        }
        return best
    }
}
