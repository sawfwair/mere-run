import Foundation
import MLX

/// A read-only view of the three published GGUF layouts. Skip tokenizer tables
/// without allocating the (large) arrays of strings. The chat adapter uses the
/// upstream tokenizer.json, including its ignore_merges and added-token rules.
struct LFM3GGUF {
    enum Format: UInt32 {
        case f32 = 0, f16 = 1, q4 = 2, q8 = 8, q6K = 14

        var block: (elements: Int, bytes: Int) {
            switch self {
            case .f32: (1, 4)
            case .f16: (1, 2)
            case .q4: (32, 18)
            case .q8: (32, 34)
            case .q6K: (256, 210)
            }
        }
    }

    enum Kind { case target, draft, projector }
    struct Tensor {
        let format: Format
        let shape: [Int]
        let bytes: Range<Int>
    }

    let data: Data
    let tensors: [String: Tensor]

    let useMetal: Bool

    init(url: URL, kind: Kind, variant: LFM3Variant, useMetal: Bool = true) throws {
        self.useMetal = useMetal
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        self.tensors = try data.withUnsafeBytes { bytes in
            var reader = Reader(bytes: bytes)
            return try reader.index(kind: kind, variant: variant)
        }
        self.data = data
    }

    func array(_ name: String, _ format: Format, _ shape: [Int]) throws -> MLXArray {
        guard let tensor = tensors[name], tensor.format == format, tensor.shape == shape else {
            throw LFM3Error("expected \(name) with shape \(shape) and type \(format)")
        }
        let dtype: DType = format == .f32 ? .float32 : format == .f16 ? .float16 : .uint8
        let layout = format.block.elements == 1 ? shape : [tensor.bytes.count / format.block.bytes, format.block.bytes]
        return MLXArray(data[tensor.bytes], layout, dtype: dtype)
    }

    private struct Reader {
        let bytes: UnsafeRawBufferPointer
        var offset = 0
        var strings = [String: String]()
        var numbers = [String: Int]()
        var taps = [Int]()

        mutating func index(kind: Kind, variant: LFM3Variant) throws -> [String: Tensor] {
            guard try word() == 0x4655_4747, try word() == 3 else { throw LFM3Error("expected GGUF v3") }
            let count = try size()
            let fields = try size()
            guard (1...1024).contains(count), fields <= 1024 else { throw LFM3Error("invalid GGUF index") }
            var keys = Set<String>()
            for _ in 0..<fields {
                let key = try string()
                guard keys.insert(key).inserted else { throw LFM3Error("duplicate GGUF metadata key") }
                try metadata(key, type: word())
            }
            try check(kind, variant, count: count)
            var raw = [String: Tensor]()
            for _ in 0..<count {
                let name = try string()
                let rank = Int(try word())
                guard (1...4).contains(rank), raw[name] == nil else { throw LFM3Error("invalid tensor \(name)") }
                var shape = try (0..<rank).map { _ in try size() }
                // llama-quantize pads the draft's outer dimensions with ones.
                while shape.count > 1 && shape.last == 1 { shape.removeLast() }
                guard let format = Format(rawValue: try word()), shape[0].isMultiple(of: format.block.elements) else {
                    throw LFM3Error("unsupported GGUF tensor format in \(name)")
                }
                var length = format.block.bytes
                for (axis, dimension) in shape.enumerated() {
                    let factor = axis == 0 ? dimension / format.block.elements : dimension
                    guard factor > 0, factor <= bytes.count / length else { throw LFM3Error("invalid shape in \(name)") }
                    length *= factor
                }
                let start = try size()
                guard start.isMultiple(of: 32), start <= bytes.count - length else {
                    throw LFM3Error("invalid offset for \(name)")
                }
                raw[name] = Tensor(format: format, shape: shape.reversed(), bytes: start..<(start + length))
            }
            let base = (offset + 31) & ~31
            var last = 0
            for (name, tensor) in raw.sorted(by: { $0.value.bytes.lowerBound < $1.value.bytes.lowerBound }) {
                guard tensor.bytes.lowerBound >= last, tensor.bytes.upperBound <= bytes.count - base else {
                    throw LFM3Error("truncated or overlapping tensor \(name)")
                }
                last = tensor.bytes.upperBound
            }
            return raw.mapValues {
                Tensor(format: $0.format, shape: $0.shape, bytes: ($0.bytes.lowerBound + base)..<($0.bytes.upperBound + base))
            }
        }

        private func check(_ kind: Kind, _ variant: LFM3Variant, count: Int) throws {
            guard (numbers["general.alignment"] ?? 32) == 32 else { throw LFM3Error("unsupported GGUF alignment") }
            let arch = strings["general.architecture"]
            if kind != .projector {
                guard numbers["tokenizer.ggml.bos_token_id"] == LFM3Variant.bos,
                      numbers["tokenizer.ggml.eos_token_id"] == LFM3Variant.eos,
                      numbers["tokenizer.ggml.padding_token_id"] == LFM3Variant.pad else {
                    throw LFM3Error("incompatible GGUF special token IDs")
                }
            }
            switch kind {
            case .target:
                guard count == 287, arch == "lfm3", numbers["lfm3.context_length"] == variant.contextLength,
                      numbers["lfm3.embedding_length"] == 2048, numbers["lfm3.feed_forward_length"] == 7680,
                      numbers["lfm3.attention.head_count"] == 16, numbers["lfm3.attention.key_length"] == 128,
                      numbers["lfm3.block_count"] == 24, numbers["lfm3.shortconv.l_cache"] == 7,
                      numbers["lfm3.attention.sliding_window"] == 256, numbers["general.file_type"] == 2 else {
                    throw LFM3Error("expected \(variant.targetFile)")
                }
            case .draft:
                let repo = "https://huggingface.co/LiquidAI/\(variant.rawValue)"
                let base = strings["general.base_model.0.repo_url"]
                guard count == 81, arch == "dflash", base == repo || (variant == .vision && base == repo + "-Preview"),
                      numbers["general.file_type"] == 2, numbers["dflash.block_count"] == 5,
                      numbers["dflash.context_length"] == 128_000, numbers["dflash.embedding_length"] == 2048,
                      numbers["dflash.feed_forward_length"] == 6144, numbers["dflash.attention.head_count"] == 16,
                      numbers["dflash.attention.head_count_kv"] == 4, numbers["dflash.attention.key_length"] == 128,
                      numbers["dflash.block_size"] == LFM3Variant.blockSize,
                      numbers["dflash.selector_rank"] == 256, numbers["dflash.selector_top_k"] == 16,
                      numbers["dflash.conv_kernel_size"] == 2, numbers["dflash.conv_group_size"] == 16,
                      numbers["tokenizer.ggml.mask_token_id"] == LFM3Variant.pad,
                      taps == LFM3Variant.layerIDs.map({ $0 + 1 }) else {
                    throw LFM3Error("expected the matching \(variant.draftFile) drafter")
                }
            case .projector:
                guard count == 139, variant == .vision, arch == "clip", strings["clip.vision.projector_type"] == "lfm3vl",
                      numbers["clip.vision.projection_dim"] == 2048, numbers["clip.vision.embedding_length"] == 1024,
                      numbers["clip.vision.attention.head_count"] == 16, numbers["clip.vision.attention.head_count_kv"] == 8,
                      numbers["clip.vision.block_count"] == 14, numbers["clip.vision.patch_size"] == 16,
                      numbers["clip.vision.spatial_merge_size"] == 2, numbers["general.file_type"] == 1 else {
                    throw LFM3Error("expected \(LFM3Variant.projectorFile)")
                }
            }
        }

        private mutating func metadata(_ key: String, type: UInt32) throws {
            switch type {
            case 4, 5: numbers[key] = Int(try word())
            case 8: strings[key] = try string()
            case 9:
                let element = try word()
                let count = try size()
                if key == "dflash.target_layers" {
                    guard element == 5, count == LFM3Variant.layerIDs.count else { throw LFM3Error("invalid tap list") }
                    taps = try (0..<count).map { _ in Int(try word()) }
                } else if element == 8 {
                    for _ in 0..<count { try skip(size()) }
                } else {
                    try skipValues(count, element)
                }
            default: try skipValues(1, type)
            }
        }

        private mutating func skipValues(_ count: Int, _ type: UInt32) throws {
            let width: Int
            switch type {
            case 0, 1, 7: width = 1
            case 2, 3: width = 2
            case 4, 5, 6: width = 4
            case 10, 11, 12: width = 8
            default: throw LFM3Error("unsupported GGUF field type \(type)")
            }
            guard count <= bytes.count / width else { throw LFM3Error("invalid GGUF field size") }
            try skip(count * width)
        }

        private mutating func string() throws -> String {
            let count = try size()
            let start = offset
            guard count < 1 << 20 else { throw LFM3Error("invalid GGUF string length") }
            try skip(count)
            return String(decoding: bytes[start..<offset], as: UTF8.self)
        }

        private mutating func skip(_ count: Int) throws {
            guard count <= bytes.count - offset else { throw LFM3Error("truncated GGUF header") }
            offset += count
        }

        private mutating func word() throws -> UInt32 {
            try skip(4)
            return UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset - 4, as: UInt32.self))
        }

        private mutating func size() throws -> Int {
            try skip(8)
            let value = UInt64(littleEndian: bytes.loadUnaligned(fromByteOffset: offset - 8, as: UInt64.self))
            guard value <= bytes.count else { throw LFM3Error("invalid GGUF length or offset") }
            return Int(value)
        }
    }
}
