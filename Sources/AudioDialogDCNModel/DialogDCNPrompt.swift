import Foundation

/// Pure-Swift prompt rendering, tree-attention mask construction, and RoPE computation
/// matching `dialog_dcn_coreml.py` bit-for-bit.
public enum DialogDCNPrompt {
    public static let letters = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    /// Renders conversation history with `<|audio_start|><|audio_pad|><|audio_end|>` markers.
    public static func renderConversation(_ messages: [DialogDCNMessage]) -> String {
        var out: [String] = []
        out.reserveCapacity(messages.count)
        for message in messages {
            let trimmed = message.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let body: String
            if message.role == .user {
                var blocks: [String] = []
                if message.audio != nil {
                    blocks.append("<|audio_start|><|audio_pad|><|audio_end|>")
                }
                if !trimmed.isEmpty {
                    blocks.append(trimmed)
                }
                body = blocks.joined(separator: "\n")
            } else {
                body = trimmed
            }
            out.append("<|im_start|>\(message.role.rawValue)\n\(body)<|im_end|>\n")
        }
        return out.joined()
    }

    /// Renders one multiple-choice question suffix.
    public static func renderQuestionSuffix(_ question: DialogDCNQuestion) -> String {
        let options = question.options.enumerated().map { index, option in
            "(\(letters[index])) \(option.trimmingCharacters(in: .whitespacesAndNewlines))"
        }.joined(separator: "\n")
        let content = "Question: \(question.text.trimmingCharacters(in: .whitespacesAndNewlines))\n"
            + "Options:\n\(options)\nAnswer with the letter of one option only."
        return "<|im_start|>system\n\(content)<|im_end|>\n<|im_start|>assistant\n"
    }

    /// Packed multi-question sequence ready for one Core ML forward pass.
    public struct PackedBatch: Equatable, Sendable {
        public let bucketLength: Int
        public let activeLength: Int
        public let tokenIDs: [Int]
        public let positions: [Int]
        public let owners: [Int]
        public let answerPositions: [Int]
    }

    /// Packs a shared prefix and question suffixes into the smallest available bucket length.
    /// Returns `nil` if the questions exceed `maxBucket` and should be split recursively.
    public static func pack(
        prefixIDs: [Int],
        questionSuffixes: [[Int]],
        availableLengths: [Int]
    ) throws -> PackedBatch? {
        let sortedLengths = availableLengths.sorted()
        guard let maxLength = sortedLengths.last else {
            throw DialogDCNError.invalidCheckpoint("Dialog-DCN meta.json has no bucket lengths.")
        }
        let prefixLen = prefixIDs.count
        let need = prefixLen + questionSuffixes.reduce(0) { $0 + $1.count }
        if need > maxLength {
            if questionSuffixes.count > 1 {
                return nil
            }
            throw DialogDCNError.promptTooLong(tokens: need, maximum: maxLength)
        }
        guard let bucket = sortedLengths.first(where: { $0 >= need }) else {
            throw DialogDCNError.promptTooLong(tokens: need, maximum: maxLength)
        }

        var seq = prefixIDs
        seq.reserveCapacity(need)
        var pos = Array(0..<prefixLen)
        pos.reserveCapacity(need)
        var owner = [Int](repeating: -1, count: prefixLen)
        owner.reserveCapacity(need)
        var ends: [Int] = []
        ends.reserveCapacity(questionSuffixes.count)

        for (qi, suffix) in questionSuffixes.enumerated() {
            seq.append(contentsOf: suffix)
            for offset in 0..<suffix.count {
                pos.append(prefixLen + offset)
            }
            owner.append(contentsOf: repeatElement(qi, count: suffix.count))
            ends.append(seq.count - 1)
        }

        return PackedBatch(
            bucketLength: bucket,
            activeLength: seq.count,
            tokenIDs: seq,
            positions: pos,
            owners: owner,
            answerPositions: ends
        )
    }

    /// Builds the `[T, T]` causal tree-attention Float16 mask (`0.0` allowed, `-1e4` masked).
    public static func buildAttentionMask(batch: PackedBatch) -> [UInt16] {
        let T = batch.bucketLength
        let L = batch.activeLength
        let zeroBits = DialogDCNNpyArray.float32ToFloat16Bits(0.0)
        let negBits = DialogDCNNpyArray.float32ToFloat16Bits(-1e4)

        var own = [Int](repeating: -2, count: T)
        for i in 0..<L { own[i] = batch.owners[i] }

        var mask = [UInt16](repeating: negBits, count: T * T)
        for row in 0..<T {
            let rowBase = row * T
            if row < L {
                let rowOwner = own[row]
                for col in 0...row {
                    let colOwner = own[col]
                    if colOwner == -1 || colOwner == rowOwner {
                        mask[rowBase + col] = zeroBits
                    }
                }
            }
            // Diagonal is always unmasked (`ok[idx, idx] = True`) to prevent NaN softmax on padding rows.
            mask[rowBase + row] = zeroBits
        }
        return mask
    }

    /// Computes RoPE `(cos, sin)` tables of shape `[T, headDim]` as IEEE-754 Float16 bits.
    public static func buildRoPE(
        batch: PackedBatch,
        headDim: Int,
        ropeTheta: Double
    ) -> (cos: [UInt16], sin: [UInt16]) {
        let T = batch.bucketLength
        let half = headDim / 2
        var invFreq = [Double](repeating: 0, count: half)
        for i in 0..<half {
            invFreq[i] = 1.0 / pow(ropeTheta, Double(i * 2) / Double(headDim))
        }

        var cosOut = [UInt16](repeating: 0, count: T * headDim)
        var sinOut = [UInt16](repeating: 0, count: T * headDim)
        for row in 0..<T {
            let pos = row < batch.activeLength ? Double(batch.positions[row]) : 0.0
            let base = row * headDim
            for i in 0..<half {
                let angle = pos * invFreq[i]
                let c = DialogDCNNpyArray.float32ToFloat16Bits(Float(Foundation.cos(angle)))
                let s = DialogDCNNpyArray.float32ToFloat16Bits(Float(Foundation.sin(angle)))
                cosOut[base + i] = c
                cosOut[base + half + i] = c
                sinOut[base + i] = s
                sinOut[base + half + i] = s
            }
        }
        return (cosOut, sinOut)
    }

    /// Computes numerically stable softmax over option logits.
    public static func softmax(_ logits: [Float]) -> [Double] {
        guard let maxVal = logits.max() else { return [] }
        var exps = [Double](repeating: 0, count: logits.count)
        var sum = 0.0
        for i in 0..<logits.count {
            let v = exp(Double(logits[i] - maxVal))
            exps[i] = v
            sum += v
        }
        guard sum > 0 else {
            return [Double](repeating: 1.0 / Double(max(1, logits.count)), count: logits.count)
        }
        return exps.map { $0 / sum }
    }
}
