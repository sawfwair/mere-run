#if os(macOS) && arch(arm64)
import Foundation
import Metal
import MereRunTensor

struct NativeMetalFailure: LocalizedError {
    let detail: String
    init(_ detail: String) { self.detail = detail }
    var errorDescription: String? { "Native Qwen4 Metal: \(detail)" }
}

/// The loader is short lived. Only PLE keeps read-only views of its backing files.
/// GPU constants start on new buffer boundaries even for odd Safetensors data offsets.
final class QwenMetalWeights {
    private struct Index: Decodable {
        let weight_map: [String: String]
    }
    struct View {
        let mapping: Data
        let start: Int
        let count: Int
        func read<T>(_ operation: (UnsafeRawPointer) throws -> T) rethrows -> T {
            try mapping.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                try operation(bytes.baseAddress!.advanced(by: start))
            }
        }
    }
    let device: MTLDevice
    private let files: [String: Data]
    private let manifest: [String: String]
    private let tensors: [String: SafetensorsStreamingLoader.TensorMetadata]

    init(root: URL, device: MTLDevice) throws {
        self.device = device
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf:
            root.appendingPathComponent("model.safetensors.index.json")))
        manifest = index.weight_map
        var mappings = [String: Data]()
        var entries = [String: SafetensorsStreamingLoader.TensorMetadata]()
        for shard in Set(manifest.values) {
            guard !shard.contains("/"), shard.hasSuffix(".safetensors") else {
                throw NativeMetalFailure("Invalid shard name.")
            }
            let url = root.appendingPathComponent(shard)
            let data = try Data(contentsOf: url, options: .alwaysMapped)
            mappings[shard] = data
            for (key, tensor) in try SafetensorsStreamingLoader.metadata(fileData: data, fileURL: url)
                where manifest[key] == shard {
                entries[key] = tensor
            }
        }
        files = mappings
        tensors = entries
    }

    init(draft: URL, device: MTLDevice) throws {
        self.device = device
        let file = draft.appendingPathComponent("model.safetensors")
        let data = try Data(contentsOf: file, options: .alwaysMapped)
        tensors = try SafetensorsStreamingLoader.metadata(fileData: data, fileURL: file)
        files = ["draft": data]
        manifest = Dictionary(uniqueKeysWithValues: tensors.keys.map { ($0, "draft") })
    }

    func view(_ key: String, _ shape: [Int], packed: Bool = false) throws -> View {
        let bytes = shape.reduce(1, *) * (packed ? 4 : 2)
        guard let shard = manifest[key], let file = files[shard], let meta = tensors[key],
              meta.shape == shape, meta.dtype == (packed ? .uint32 : .bfloat16),
              meta.startOffset >= 0, meta.endOffset <= file.count,
              meta.endOffset - meta.startOffset == bytes else {
            throw NativeMetalFailure("Missing or incompatible tensor \(key), expected \(shape).")
        }
        return View(mapping: file, start: meta.startOffset, count: bytes)
    }

    func tensor(_ key: String, _ shape: [Int], packed: Bool = false) throws -> MTLBuffer {
        let source = try view(key, shape, packed: packed)
        guard let buffer = source.read({ device.makeBuffer(bytes: $0, length: source.count, options: .storageModeShared) })
        else { throw NativeMetalFailure("Allocation failed for \(key).") }
        buffer.label = key
        return buffer
    }

    func affine(_ path: String, rows: Int, width: Int, experts: Bool) throws -> ([MTLBuffer], Int) {
        let prefix = experts ? [256, rows] : [rows]
        guard let packedWidth = tensors[path + ".weight"]?.shape.last,
              packedWidth == width/8 || packedWidth == width/4 else {
            throw NativeMetalFailure("Expected Q4 or Q8 for \(path).")
        }
        let packed = try tensor(path + ".weight", prefix + [packedWidth], packed: true)
        let scale = try tensor(path + ".scales", prefix + [width/64])
        let bias = try tensor(path + ".biases", prefix + [width/64])
        return ([packed, scale, bias], packedWidth * 32 / width)
    }

    func affineMerged(_ entries: [(String, Int)], width: Int) throws -> ([MTLBuffer], Int)? {
        guard let first = entries.first,
              let packedWidth = tensors[first.0 + ".weight"]?.shape.last,
              packedWidth == width/8 || packedWidth == width/4 else { return nil }
        for (path, _) in entries {
            guard tensors[path + ".weight"]?.shape.last == packedWidth else { return nil }
        }
        let totalRows = entries.reduce(0) { $0 + $1.1 }
        let pBytes = totalRows * packedWidth * 4
        let gBytes = totalRows * (width / 64) * 2
        guard let packed = device.makeBuffer(length: pBytes, options: .storageModeShared),
              let scale = device.makeBuffer(length: gBytes, options: .storageModeShared),
              let bias = device.makeBuffer(length: gBytes, options: .storageModeShared) else {
            throw NativeMetalFailure("Allocation failed for merged \(first.0).")
        }
        packed.label = first.0 + "+merged"
        var pOff = 0, gOff = 0
        for (path, rows) in entries {
            let pv = try view(path + ".weight", [rows, packedWidth], packed: true)
            let sv = try view(path + ".scales", [rows, width/64])
            let bv = try view(path + ".biases", [rows, width/64])
            _ = pv.read { memcpy(packed.contents().advanced(by: pOff), $0, pv.count) }
            _ = sv.read { memcpy(scale.contents().advanced(by: gOff), $0, sv.count) }
            _ = bv.read { memcpy(bias.contents().advanced(by: gOff), $0, bv.count) }
            pOff += pv.count
            gOff += sv.count
        }
        return ([packed, scale, bias], packedWidth * 32 / width)
    }

    /// Loads an [8192, 256] Q8 or Q4 HC up-projection reordered from [4, 2048, ...] to [2048, 4, ...]
    /// so all four streams for each output channel are contiguous in memory.
    func affineInterleavedStreams(_ path: String) throws -> ([MTLBuffer], Int)? {
        let width = 256, rows = 8192
        guard let packedWidth = tensors[path + ".weight"]?.shape.last,
              packedWidth == width / 4 || packedWidth == width / 8 else {
            return nil
        }
        let bits = packedWidth * 32 / width
        let pv = try view(path + ".weight", [rows, packedWidth], packed: true)
        let sv = try view(path + ".scales", [rows, width / 64])
        let bv = try view(path + ".biases", [rows, width / 64])
        guard let packed = device.makeBuffer(length: pv.count, options: .storageModeShared),
              let scale = device.makeBuffer(length: sv.count, options: .storageModeShared),
              let bias = device.makeBuffer(length: bv.count, options: .storageModeShared) else {
            throw NativeMetalFailure("Allocation failed for interleaved \(path).")
        }
        packed.label = path + ".weight"
        let pRowBytes = packedWidth * 4
        let gRowBytes = (width / 64) * 2
        pv.read { src in
            let dst = packed.contents()
            for i in 0..<2048 {
                for s in 0..<4 {
                    memcpy(dst.advanced(by: (i * 4 + s) * pRowBytes), src.advanced(by: (s * 2048 + i) * pRowBytes), pRowBytes)
                }
            }
        }
        sv.read { src in
            let dst = scale.contents()
            for i in 0..<2048 {
                for s in 0..<4 {
                    memcpy(dst.advanced(by: (i * 4 + s) * gRowBytes), src.advanced(by: (s * 2048 + i) * gRowBytes), gRowBytes)
                }
            }
        }
        bv.read { src in
            let dst = bias.contents()
            for i in 0..<2048 {
                for s in 0..<4 {
                    memcpy(dst.advanced(by: (i * 4 + s) * gRowBytes), src.advanced(by: (s * 2048 + i) * gRowBytes), gRowBytes)
                }
            }
        }
        return ([packed, scale, bias], bits)
    }

    /// Quantizes one or more vertically concatenated [rows, width] BF16 matrices into group-64 affine Q4 or Q8.
    /// Used exclusively for the proposal-only DFlash2 draft network; target verification weights are untouched.
    func quantizedAffine(_ entries: [(String, Int)], width: Int, bits: Int) throws -> [MTLBuffer] {
        guard bits == 4 || bits == 8, width.isMultiple(of: 64) else {
            throw NativeMetalFailure("Unsupported draft quantization geometry: \(bits)-bit, width \(width).")
        }
        let packedWidth = width * bits / 32
        let groupCount = width / 64
        let totalRows = entries.reduce(0) { $0 + $1.1 }
        let views = try entries.map { (path, rows) in (try view(path + ".weight", [rows, width]), rows) }
        guard let packed = device.makeBuffer(length: totalRows * packedWidth * 4, options: .storageModeShared),
              let scales = device.makeBuffer(length: totalRows * groupCount * 2, options: .storageModeShared),
              let biases = device.makeBuffer(length: totalRows * groupCount * 2, options: .storageModeShared) else {
            throw NativeMetalFailure("Allocation failed for quantized draft tensor.")
        }
        packed.label = (entries.first?.0 ?? "draft") + ".q\(bits)"
        let pAddr = UInt(bitPattern: packed.contents())
        let sAddr = UInt(bitPattern: scales.contents())
        let bAddr = UInt(bitPattern: biases.contents())
        let maxQ: Float = bits == 4 ? 15.0 : 255.0
        @Sendable @inline(__always) func toBF16(_ x: Float) -> UInt16 {
            let u = x.bitPattern
            return UInt16((u &+ 32767 &+ ((u >> 16) & 1)) >> 16)
        }
        @Sendable @inline(__always) func fromBF16(_ h: UInt16) -> Float {
            Float(bitPattern: UInt32(h) << 16)
        }
        var rowBase = 0
        for (srcView, rows) in views {
            srcView.read { raw in
                let srcAddr = UInt(bitPattern: raw)
                let curRowBase = rowBase
                DispatchQueue.concurrentPerform(iterations: rows) { r in
                    let src = UnsafePointer<UInt16>(bitPattern: srcAddr)!
                    let pOut = UnsafeMutablePointer<UInt32>(bitPattern: pAddr)!
                    let sOut = UnsafeMutablePointer<UInt16>(bitPattern: sAddr)!
                    let bOut = UnsafeMutablePointer<UInt16>(bitPattern: bAddr)!
                    let dstRow = curRowBase + r
                    let srcRow = src.advanced(by: r * width)
                    let pRow = pOut.advanced(by: dstRow * packedWidth)
                    let sRow = sOut.advanced(by: dstRow * groupCount)
                    let bRow = bOut.advanced(by: dstRow * groupCount)
                    for g in 0..<groupCount {
                        let gSrc = srcRow.advanced(by: g * 64)
                        var lo = Float.infinity
                        var hi = -Float.infinity
                        for k in 0..<64 {
                            let v = fromBF16(gSrc[k])
                            if v < lo { lo = v }
                            if v > hi { hi = v }
                        }
                        let rawScale = (hi - lo) / maxQ
                        let scaleBF = toBF16(rawScale > 0 ? rawScale : 1.0)
                        let biasBF = toBF16(lo)
                        sRow[g] = scaleBF
                        bRow[g] = biasBF
                        let scaleF = fromBF16(scaleBF)
                        let biasF = fromBF16(biasBF)
                        let invScale: Float = scaleF > 0 ? (1.0 / scaleF) : 0.0
                        if bits == 4 {
                            for w in 0..<8 {
                                var word: UInt32 = 0
                                let base = w * 8
                                for n in 0..<8 {
                                    let v = fromBF16(gSrc[base + n])
                                    let q = UInt32(max(0.0, min(15.0, ((v - biasF) * invScale).rounded())))
                                    word |= q << (n * 4)
                                }
                                pRow[g * 8 + w] = word
                            }
                        } else {
                            for w in 0..<16 {
                                var word: UInt32 = 0
                                let base = w * 4
                                for n in 0..<4 {
                                    let v = fromBF16(gSrc[base + n])
                                    let q = UInt32(max(0.0, min(255.0, ((v - biasF) * invScale).rounded())))
                                    word |= q << (n * 8)
                                }
                                pRow[g * 16 + w] = word
                            }
                        }
                    }
                }
            }
            rowBase += rows
        }
        return [packed, scales, biases]
    }
}

struct QwenMetalNGrams {
    private struct Head {
        let rows: Int
        let codes: QwenMetalWeights.View
        let scales: QwenMetalWeights.View
        let biases: QwenMetalWeights.View
    }
    private let heads: [Head]
    private let factors: [Int64]
    private let eos: Int
    init(_ weights: QwenMetalWeights, config: Q35Config) throws {
        let text = config.textConfig
        eos = text.eosTokenId ?? 248044
        factors = Q38NGramEmbedding.layerMultipliers(
            vocabularySize: text.vocabSize, ngramSize: 3, pleLayerIndex: 0, seed: text.ngramSeed
        )
        heads = try (0..<16).map { i in
            let path = "model.layers.1.ple.ple_embedding.ngram_embedding.\(i)"
            let n = Q38NGramEmbedding.nthPrime(after: text.ngramVocabSizeBase - 1, count: i+1)
            return try Head(rows: n, codes: weights.view(path + ".weight", [n, 16], packed: true),
                            scales: weights.view(path + ".scales", [n, 2]),
                            biases: weights.view(path + ".biases", [n, 2]))
        }
        // Advise random access on n-gram backing files so cold lookups do not trigger 256 KB read-ahead.
        var advised = Set<UInt>()
        for head in heads {
            for view in [head.codes, head.scales, head.biases] {
                view.mapping.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    let key = UInt(bitPattern: base)
                    if advised.insert(key).inserted {
                        madvise(UnsafeMutableRawPointer(mutating: base), raw.count, MADV_RANDOM)
                    }
                }
            }
        }
    }

    private func coefficient(_ pointer: UnsafeRawPointer, _ index: Int) -> Float {
        Float(bitPattern: UInt32(pointer.loadUnaligned(fromByteOffset: index*2, as: UInt16.self)) << 16)
    }

    /// Only 16 rows are read per token. Hashing uses the same model-defined multipliers as MLX.
    func populate(_ destination: MTLBuffer, rowIndex: Int, token: Int, previous: [Int]) {
        let last = previous.last ?? eos
        let older = last == eos || previous.count < 2 ? eos : previous[previous.count-2]
        let pair = Int64(token) &* factors[0] ^ (Int64(last) &* factors[1])
        let triple = pair ^ (Int64(older) &* factors[2])
        let output = destination.contents().assumingMemoryBound(to: Float.self).advanced(by: rowIndex*2048)
        populateRow(output: output, pair: pair, triple: triple)
    }

    /// Populates all rows for a verification/prefill block concurrently so cold SSD page faults
    /// execute at high queue depth instead of serially.
    func populateBatch(_ destination: MTLBuffer, tokens: [Int], history: inout [Int]) {
        var pairs = [Int64]()
        var triples = [Int64]()
        pairs.reserveCapacity(tokens.count)
        triples.reserveCapacity(tokens.count)
        for token in tokens {
            let last = history.last ?? eos
            let older = last == eos || history.count < 2 ? eos : history[history.count - 2]
            let pair = Int64(token) &* factors[0] ^ (Int64(last) &* factors[1])
            pairs.append(pair)
            triples.append(pair ^ (Int64(older) &* factors[2]))
            history.append(token)
        }
        let finalPairs = pairs
        let finalTriples = triples
        let baseAddr = UInt(bitPattern: destination.contents())
        let totalTasks = tokens.count * 16
        DispatchQueue.concurrentPerform(iterations: totalTasks) { task in
            let rowIndex = task >> 4
            let headIndex = task & 15
            let baseOut = UnsafeMutablePointer<Float>(bitPattern: baseAddr)!
            populateHead(output: baseOut.advanced(by: rowIndex * 2048),
                         headIndex: headIndex, pair: finalPairs[rowIndex], triple: finalTriples[rowIndex])
        }
    }

    private func populateRow(output: UnsafeMutablePointer<Float>, pair: Int64, triple: Int64) {
        for i in 0..<16 {
            populateHead(output: output, headIndex: i, pair: pair, triple: triple)
        }
    }

    private func populateHead(output: UnsafeMutablePointer<Float>, headIndex i: Int, pair: Int64, triple: Int64) {
        let head = heads[i]
        let row = Int(i < 8 ? pair : triple) % head.rows
        head.codes.read { codes in
            head.scales.read { scales in
                head.biases.read { biases in
                    for group in 0..<2 {
                        let scale = coefficient(scales, row*2+group)
                        let bias = coefficient(biases, row*2+group)
                        for byte in 0..<32 {
                            let bits = codes.load(fromByteOffset: row*64+group*32+byte, as: UInt8.self)
                            let j = i*128 + group*64 + 2*byte
                            output[j] = Self.rounded(Float(bits & 15)*scale + bias)
                            output[j+1] = Self.rounded(Float(bits >> 4)*scale + bias)
                        }
                    }
                }
            }
        }
    }

    static func rounded(_ x: Float) -> Float {
        let bits = x.bitPattern
        return Float(bitPattern: (bits &+ 32767 &+ ((bits >> 16) & 1)) & 0xffff0000)
    }
}
#endif
