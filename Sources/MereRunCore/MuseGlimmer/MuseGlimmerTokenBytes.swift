import Foundation

/// The released tokenizer uses GPT-style ByteLevel BPE. Added protocol tokens
/// retain their literal spelling. Fuse is also supported for synthetic fixtures.
struct MuseGlimmerTokenBytes: Sendable {
    struct Metadata: Decodable {
        struct Decoder: Decodable { let type: String }
        struct Added: Decodable { let id: Int }
        let decoder: Decoder?
        let added_tokens: [Added]?
    }
    let byteLevel: Bool
    let added: Set<Int>
    init?(data: Data) throws {
        let metadata = try JSONDecoder().decode(Metadata.self, from: data)
        guard let type = metadata.decoder?.type, ["ByteLevel", "Fuse"].contains(type) else { return nil }
        byteLevel = type == "ByteLevel"
        added = Set((metadata.added_tokens ?? []).map(\.id))
    }
    func bytes(id: Int, spelling: String?) -> [UInt8] {
        guard let spelling else { return [] }
        if !byteLevel || added.contains(id) { return Array(spelling.utf8) }
        var result: [UInt8] = []
        for scalar in spelling.unicodeScalars {
            guard let byte = Self.inverse[scalar] else { return [] }
            result.append(byte)
        }
        return result
    }
    private static let inverse: [Unicode.Scalar: UInt8] = {
        let printable = Array(33...126) + Array(161...172) + Array(174...255)
        let retained = Set(printable)
        var result: [Unicode.Scalar: UInt8] = [:]
        var extra = 256
        for byte in 0...255 {
            let scalar = retained.contains(byte) ? byte : extra
            if !retained.contains(byte) { extra += 1 }
            result[Unicode.Scalar(scalar)!] = UInt8(byte)
        }
        return result
    }()
}

/// Decode the official ByteLevel vocabulary once, preserving code whitespace.
/// Keep only the incomplete UTF-8 suffix out of the recipient parser. A token
/// may complete a scalar, contain several more, then start another one.
struct MuseGlimmerByteStream {
    private var bytes: [UInt8] = []
    private var emitted = 0

    var text: String { String(decoding: bytes, as: UTF8.self) }

    mutating func append(_ token: [UInt8], final: Bool = false) -> String {
        bytes.append(contentsOf: token)
        var end = bytes.count
        if !final, let lead = bytes[emitted...].suffix(3).lastIndex(where: { $0 & 0xC0 != 0x80 }) {
            let size: Int
            switch bytes[lead] {
            case 0xC2...0xDF: size = 2
            case 0xE0...0xEF: size = 3
            case 0xF0...0xF4: size = 4
            default: size = 1
            }
            if end - lead < size { end = lead }
        }
        defer { emitted = end }
        return String(decoding: bytes[emitted..<end], as: UTF8.self)
    }
}
