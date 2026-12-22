#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Attention and index keys are append-only. The recurrent layers overwrite
/// their history, so save just the samples that the next row will read.
struct NemoMetalRing {
    let buffer: MTLBuffer
    let width: Int
    let rows: Int
    let live: Int

    private func samples(endingAt position: Int) -> UnsafeMutableRawBufferPointer {
        let first = (position - live) % rows
        // Convolution checkpoints and ring sizes are multiples of four.
        // The delta rule only needs one row. Neither slice can wrap.
        precondition(first + live <= rows)
        let stride = width * MemoryLayout<Float>.stride
        return .init(start: buffer.contents().advanced(by: first * stride), count: live * stride)
    }

    func save(at position: Int) -> Data {
        let bytes = samples(endingAt: position)
        return Data(bytes: bytes.baseAddress!, count: bytes.count)
    }

    func restore(_ data: Data, at position: Int) {
        let bytes = samples(endingAt: position)
        data.withUnsafeBytes { bytes.copyMemory(from: $0) }
    }
}

/// A single text prefix, scoped to this decoder. Token IDs and attention
/// rows live in the normal Metal buffers. Only completed prefills publish
/// checkpoints, never the generated continuation or speculative rows.
struct NemoMetalPrefix {
    private var snapshots = [Int: [Data]]()

    var count: Int { snapshots.keys.max() ?? 0 }

    static func boundaries(for count: Int, documentEnd: Int? = nil) -> [Int] {
        guard count >= 4096 else { return [] }
        // Keep two near the question and up to three earlier points for
        // edits. Always replay the tail for the final readout and draft.
        let last = (count - 1) / 512 * 512
        // Base edit checkpoints on the document itself. A long reply
        // must not shift them past rows we already skipped on a hit.
        let stride = ((documentEnd ?? count) + 16383) / 16384 * 4096
        var earlier = [stride, 2 * stride, 3 * stride].filter { $0 < last - 512 }
        // Keep the document reusable even after a long conversation moves
        // both recent checkpoints beyond it. Leave a matching MTP successor.
        if let documentEnd {
            let anchor = (documentEnd - 1) / 512 * 512
            if anchor > 0 && anchor < last - 512 && !earlier.contains(anchor) {
                // Give the anchor the earliest slot to keep the middle
                // and late portions reusable when branching after a reply.
                if earlier.count == 3 { earlier.removeFirst() }
                earlier.append(anchor)
            }
        }
        return earlier.sorted() + [last - 512, last]
    }

    func match(_ prompt: [Int], previous: UnsafePointer<UInt32>, draft: Bool) -> Int {
        // Draft row i also used token i+1. A change to the first token
        // after the target prefix invalidates the final draft KV row.
        let extra = draft ? 1 : 0
        let end = min(count + extra, prompt.count)
        var common = 0
        while common < end, previous[common] == prompt[common] { common += 1 }
        return snapshots.keys.filter { $0 < prompt.count && $0 + extra <= common }.max() ?? 0
    }

    mutating func resume(at position: Int, history: [NemoMetalRing], retaining points: [Int]) {
        if let saved = snapshots[position] {
            for (ring, data) in zip(history, saved) { ring.restore(data, at: position) }
        }
        snapshots = snapshots.filter { $0.key <= position && points.contains($0.key) }
    }

    mutating func save(at position: Int, history: [NemoMetalRing]) {
        snapshots[position] = history.map { $0.save(at: position) }
    }
}
#endif
