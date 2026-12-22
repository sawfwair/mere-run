import Foundation

struct LFM3Vocabulary {
    let ids: [Int]
    let ranking: LFM3DecodeStats.DraftRanking

    /// Preserve special tokens in both drafts. Plain managed installations
    /// use BPE rank as a frequency proxy. An optional upstream frequency
    /// table selects the exact rows used in Liquid's Metal benchmarks.
    init(variant: LFM3Variant, directory: URL, frequencyTable: URL? = nil) throws {
        let special = 124_893..<(variant == .text ? 125_033 : 125_031)
        let count = (variant == .text ? 49_152 : 98_304) - special.count
        let url = frequencyTable ?? directory.appending(path: "token_freq_mix.npy")
        // An explicitly requested table must load. Only an absent optional
        // file inside the model bundle selects the default BPE ranking.
        guard frequencyTable != nil || FileManager.default.fileExists(atPath: url.path) else {
            ranking = .bpe
            ids = Array(0..<count) + special
            return
        }
        let file = try Data(contentsOf: url, options: .mappedIfSafe)
        let header: [UInt8] = [0x93] + "NUMPY".utf8 + [1, 0, 118, 0]
        guard file.count == 128 + 125_033 * 8, file.starts(with: header),
              String(decoding: file[10..<128], as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                == "{'descr': '<f8', 'fortran_order': False, 'shape': (125033,), }" else {
            throw LFM3Error("expected the 125033-entry token_freq_mix.npy table")
        }
        let frequencies = file.withUnsafeBytes { bytes in
            (0..<125_033).map { bytes.loadUnaligned(fromByteOffset: 128 + $0 * 8, as: Double.self) }
        }
        guard frequencies.allSatisfy({ $0.isFinite && $0 >= 0 }) else { throw LFM3Error("invalid token frequencies") }
        let ranked = (0..<special.lowerBound).sorted {
            frequencies[$0] == frequencies[$1] ? $0 < $1 : frequencies[$0] > frequencies[$1]
        }
        ranking = .frequency
        ids = (ranked.prefix(count) + special).sorted()
    }
}
