import AudioDialogDCNModel
import Foundation
@testable import MereRunCLI
import MereRunCore
import XCTest

final class DialogDCNTests: XCTestCase {
    func testManagedCatalogRegistersFaithfulAndSmallCoreMLModels() {
        let faithful = ManagedModelCatalog.spec(for: DialogDCNResources.faithfulModelID)
        let small = ManagedModelCatalog.spec(for: DialogDCNResources.imperceptibleModelID)

        XCTAssertNotNil(faithful)
        XCTAssertNotNil(small)
        XCTAssertEqual(faithful?.upstreamRepoId, "typealias/Dialog-DCN-1-1.7B-CoreML")
        XCTAssertEqual(small?.upstreamRepoId, "typealias/Dialog-DCN-1-1.7B-CoreML")
        XCTAssertEqual(faithful?.validationKind, .dialogDCN17B)
        XCTAssertEqual(small?.validationKind, .dialogDCN17BSmall)
        XCTAssertTrue(faithful?.defaultCLICommands.contains("speech decide") == true)
    }

    func testNpyFloat16AndFloat32ParsingAndRowLookup() throws {
        // Build a valid NumPy v1.0 header for shape (2, 3) '<f2'
        let dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 3), }\n"
        var headerBytes = Data(dict.utf8)
        while (10 + headerBytes.count) % 16 != 0 {
            headerBytes.append(0x20)
        }
        var npy = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 1, 0])
        var lenLE = UInt16(headerBytes.count).littleEndian
        withUnsafeBytes(of: &lenLE) { npy.append(contentsOf: $0) }
        npy.append(headerBytes)

        let values: [Float] = [0.0, 1.0, -2.5, 0.5, 3.25, -0.125]
        for v in values {
            var bits = DialogDCNNpyArray.float32ToFloat16Bits(v).littleEndian
            withUnsafeBytes(of: &bits) { npy.append(contentsOf: $0) }
        }

        let array = try DialogDCNNpyArray.parse(data: npy, source: "test_f16.npy")
        XCTAssertEqual(array.dtype, .float16LE)
        XCTAssertEqual(array.shape, [2, 3])
        XCTAssertEqual(array.elementCount, 6)

        let f32 = array.toFloat32Array()
        for (actual, expected) in zip(f32, values) {
            XCTAssertEqual(actual, expected, accuracy: 1e-3)
        }

        var row1 = [UInt16](repeating: 0, count: 3)
        try row1.withUnsafeMutableBufferPointer { buf in
            try array.copyFloat16Row(1, into: buf.baseAddress!)
        }
        XCTAssertEqual(DialogDCNNpyArray.float16BitsToFloat32(row1[0]), 0.5, accuracy: 1e-3)
        XCTAssertEqual(DialogDCNNpyArray.float16BitsToFloat32(row1[1]), 3.25, accuracy: 1e-3)
        XCTAssertEqual(DialogDCNNpyArray.float16BitsToFloat32(row1[2]), -0.125, accuracy: 1e-3)
    }

    func testMelFrontendReflectPadAudioTokensAndDimensions() throws {
        let padded = DialogDCNMelSpectrogram.reflectPad([10, 20, 30, 40], pad: 2)
        XCTAssertEqual(padded, [30, 20, 10, 20, 30, 40, 30, 20])

        XCTAssertEqual(DialogDCNMelSpectrogram.audioTokenCount(frames: 0), 0)
        XCTAssertEqual(DialogDCNMelSpectrogram.audioTokenCount(frames: 1), 1)
        XCTAssertEqual(DialogDCNMelSpectrogram.audioTokenCount(frames: 50), 7)
        XCTAssertEqual(DialogDCNMelSpectrogram.audioTokenCount(frames: 100), 13)
        XCTAssertEqual(DialogDCNMelSpectrogram.audioTokenCount(frames: 800), 104)

        let filters = [Float](repeating: 0.01, count: DialogDCNMelSpectrogram.freqBins * DialogDCNMelSpectrogram.melBins)
        let mel = try DialogDCNMelSpectrogram(filters: filters)
        let sine = (0..<16_000).map { sinf(Float($0) * 2.0 * Float.pi * 440.0 / 16_000.0) }
        let (features, frames) = mel.extract(audio: sine)
        XCTAssertEqual(frames, 100)
        XCTAssertEqual(features.count, 128 * 100)
        XCTAssertTrue(features.allSatisfy(\.isFinite))
        XCTAssertEqual(DialogDCNMelSpectrogram.totalAudioTokens(sampleCount: 16_000), 13)
    }

    func testPromptTreeAttentionMaskIsolatesSiblingQuestionsAndRoPE() throws {
        let m1 = try DialogDCNMessage(role: .system, text: "Hotel assistant.")
        let m2 = try DialogDCNMessage(role: .user, text: "Caller audio", audio: [0, 0, 0])
        let rendered = DialogDCNPrompt.renderConversation([m1, m2])
        XCTAssertTrue(rendered.contains("<|im_start|>system\nHotel assistant.<|im_end|>\n"))
        XCTAssertTrue(rendered.contains("<|audio_start|><|audio_pad|><|audio_end|>\nCaller audio"))

        let q = try DialogDCNQuestion(text: "Finished?", options: ["Yes", "No"])
        let suffix = DialogDCNPrompt.renderQuestionSuffix(q)
        XCTAssertTrue(suffix.contains("(A) Yes\n(B) No"))
        XCTAssertTrue(suffix.hasSuffix("<|im_start|>assistant\n"))

        let batch = try XCTUnwrap(DialogDCNPrompt.pack(
            prefixIDs: [10, 11, 12],
            questionSuffixes: [[20, 21], [30, 31, 32]],
            availableLengths: [8, 16]
        ))
        XCTAssertEqual(batch.bucketLength, 8)
        XCTAssertEqual(batch.activeLength, 8)
        XCTAssertEqual(batch.positions, [0, 1, 2, 3, 4, 3, 4, 5])
        XCTAssertEqual(batch.answerPositions, [4, 7])

        let mask = DialogDCNPrompt.buildAttentionMask(batch: batch)
        let zero = DialogDCNNpyArray.float32ToFloat16Bits(0.0)
        let neg = DialogDCNNpyArray.float32ToFloat16Bits(-1e4)
        // Question 1 token (index 5) can attend to shared prefix (0..2) and itself (5), NOT Question 0 (3, 4)
        XCTAssertEqual(mask[5 * 8 + 0], zero)
        XCTAssertEqual(mask[5 * 8 + 2], zero)
        XCTAssertEqual(mask[5 * 8 + 3], neg)
        XCTAssertEqual(mask[5 * 8 + 4], neg)
        XCTAssertEqual(mask[5 * 8 + 5], zero)

        let (cosTable, sinTable) = DialogDCNPrompt.buildRoPE(batch: batch, headDim: 8, ropeTheta: 1_000_000)
        XCTAssertEqual(cosTable.count, 8 * 8)
        XCTAssertEqual(sinTable.count, 8 * 8)
        // Both question starts (idx 3 and idx 5) share position 3, so RoPE must match identically
        XCTAssertEqual(Array(cosTable[(3 * 8)..<(4 * 8)]), Array(cosTable[(5 * 8)..<(6 * 8)]))
        XCTAssertEqual(Array(sinTable[(3 * 8)..<(4 * 8)]), Array(sinTable[(5 * 8)..<(6 * 8)]))

        let probs = DialogDCNPrompt.softmax([2.0, 0.0])
        XCTAssertEqual(probs[0] + probs[1], 1.0, accuracy: 1e-6)
        XCTAssertGreaterThan(probs[0], 0.85)
    }

    func testSpeechDecideCLIValidation() throws {
        XCTAssertNoThrow(try SpeechDecide.parse(["/tmp/clip.wav", "--voice-turn"]))
        XCTAssertNoThrow(try SpeechDecide.parse(["--resident", "--model", DialogDCNResources.imperceptibleModelID]))
        XCTAssertThrowsError(try SpeechDecide.parse(["/tmp/clip.wav", "--question", "Only one?", "--option", "Yes"]))
        XCTAssertThrowsError(try SpeechDecide.parse(["/tmp/clip.wav", "--voice-turn", "--variant", "unknown"]))
    }
}
