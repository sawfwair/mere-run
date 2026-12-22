import Foundation

struct VoiceRouteWave {
    static let bytesPerSecond = 16_000 * 2
    private static let headerSize = 44
    private static let format: [UInt8] = [
        16, 0, 0, 0, // Format chunk size
        1, 0, 1, 0, // PCM, mono
        128, 62, 0, 0, // 16 kHz
        0, 125, 0, 0, // 32,000 bytes per second
        2, 0, 16, 0, // Two bytes per frame, 16 bits per sample
    ]

    let bytes: Data

    init?(_ bytes: Data) {
        guard bytes.count >= Self.headerSize, bytes.count.isMultiple(of: 2),
              bytes.prefix(4).elementsEqual("RIFF".utf8),
              bytes.dropFirst(8).prefix(8).elementsEqual("WAVEfmt ".utf8),
              bytes.dropFirst(16).prefix(Self.format.count).elementsEqual(Self.format),
              bytes.dropFirst(36).prefix(4).elementsEqual("data".utf8),
              bytes.dropFirst(4).prefix(4).elementsEqual(Self.littleEndianBytes(bytes.count - 8)),
              bytes.dropFirst(40).prefix(4).elementsEqual(Self.littleEndianBytes(bytes.count - Self.headerSize)) else {
            return nil
        }
        self.bytes = bytes
    }

    var canRetryEmptyTranscript: Bool {
        let length = bytes.count - Self.headerSize
        return (Self.bytesPerSecond / 2...10 * Self.bytesPerSecond).contains(length)
            && bytes.dropFirst(Self.headerSize).contains { $0 != 0 }
    }

    func addingSilence(milliseconds: Int) -> Data {
        var copy = bytes
        copy.append(Data(repeating: 0, count: milliseconds * Self.bytesPerSecond / 1_000))
        Self.updateSizes(&copy)
        return copy
    }

    func removingSilence(after seconds: Int) -> Data? {
        let end = Self.headerSize + seconds * Self.bytesPerSecond
        guard end < bytes.count, bytes.dropFirst(end).allSatisfy({ $0 == 0 }) else { return nil }
        var copy = Data(bytes.prefix(end))
        Self.updateSizes(&copy)
        return copy
    }

    private static func updateSizes(_ wave: inout Data) {
        wave.replaceSubrange(4..<8, with: littleEndianBytes(wave.count - 8))
        wave.replaceSubrange(40..<44, with: littleEndianBytes(wave.count - headerSize))
    }

    private static func littleEndianBytes(_ count: Int) -> [UInt8] {
        (0..<4).map { UInt8(truncatingIfNeeded: count >> ($0 * 8)) }
    }
}
