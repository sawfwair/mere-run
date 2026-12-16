import AudioCore
import AudioDrama3Model
import Foundation

package enum Drama3Segments {
    package static func validateFrameLimit(_ limit: Int?) throws {
        if let limit, !Drama3Prompt.frameLimits.contains(limit) {
            throw Drama3Error.invalid("--max-new-tokens must be between 1 and 4096")
        }
    }

    typealias Turn = Drama3Prompt.Reference

    struct Rendered {
        var samples: [Float] = []
        var sampleCount = 0
    }

    /// Streaming pushes new frames as they arrive. Batch keeps integer codes until
    /// the model is released. Both modes feed one continuous causal decoder.
    static func render(
        _ request: TTSRequest, chunks: [String], streamInterval: Int?,
        generate: (TTSRequest, [Turn], Int, ([Int32]) throws -> Void) throws -> [[Int32]],
        prepareDecoder: (Int) throws -> Void,
        decode: @escaping ([[Int32]]) throws -> [Float],
        emit: (([Float]) -> Void)?
    ) throws -> Rendered {
        var pending: [[[Int32]]] = []
        var history: [Turn] = []
        var result = Rendered()
        var frameOffset = 0
        func push(_ codes: [[Int32]]) throws {
            try Task.checkCancellation()
            let audio = try decode(codes)
            try Task.checkCancellation()
            // The streaming exporter owns the audio once emitted. Only batch needs
            // the whole waveform in memory to normalize and publish it.
            if let emit { emit(audio) } else { result.samples += audio }
            result.sampleCount += audio.count
        }
        for (index, text) in chunks.enumerated() {
            try Task.checkCancellation()
            var part = request
            part.text = text
            part.seed = request.seed.map { $0 &+ UInt64(index) }
            var frames: [[Int32]] = []
            let codes = try generate(part, history, frameOffset) { frame in
                guard let streamInterval else { return }
                frames.append(frame)
                if frames.count == streamInterval {
                    try push(frame.indices.map { book in frames.map { $0[book] } })
                    frames.removeAll(keepingCapacity: true)
                }
            }
            try Task.checkCancellation()
            let count = codes[0].count
            guard count > 0 else { continue }
            frameOffset += count
            // Pin the first nonempty turn for voice identity, plus the latest for prosody.
            if history.count == 2 { history.removeLast() }
            history.append(Turn(transcript: text, codes: codes))
            if streamInterval == nil {
                pending.append(codes)
            } else if !frames.isEmpty {
                try push(codes.map { Array($0.suffix(frames.count)) })
            }
        }
        guard frameOffset > 0 else { throw Drama3Error.invalid("model generated no audio frames") }
        if streamInterval == nil {
            try prepareDecoder(frameOffset)
            for codes in pending {
                for start in stride(from: 0, to: codes[0].count, by: 128) {
                    let end = min(start + 128, codes[0].count)
                    try push(codes.map { Array($0[start..<end]) })
                }
            }
        }
        return result
    }
}
