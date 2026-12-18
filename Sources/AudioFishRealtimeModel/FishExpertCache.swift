import Crypto
import Foundation
import MLX

/// One independently replaceable bank per file. The source determines the layout,
/// so a cache entry cannot supply tensor shapes, dtypes or parameter names.
struct FishExpertCache {
    private let directory: URL

    init(directory: URL, root: URL, shards: [String]) throws {
        var hash = SHA256()
        hash.update(data: Data("fish-affine-q4-g64-v1".utf8))
        for name in ["config.json", "model.safetensors.index.json"] {
            hash.update(data: try Data(contentsOf: root.appending(path: name)))
        }
        for name in shards.sorted() {
            let file = root.appending(path: name).resolvingSymlinksInPath()
            let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
            guard let modified = attributes[.modificationDate] as? Date,
                  let inode = attributes[.systemFileNumber] as? NSNumber,
                  let bytes = attributes[.size] as? NSNumber else {
                throw FishError("Missing file identity for \(name).")
            }
            let identity = [name, file.path, inode.stringValue, bytes.stringValue,
                            String(modified.timeIntervalSinceReferenceDate.bitPattern)]
            hash.update(data: try JSONEncoder().encode(identity))
        }
        let key = hash.finalize().map { String(format: "%02x", $0) }.joined()
        self.directory = directory.appending(path: "fish-q4-\(key)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: self.directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
    }

    struct Bank {
        let name: String
        let shape: [Int]
        let fused: Bool
        let dtype: DType

        var layout: [(shape: [Int], dtype: DType)] {
            let count = fused ? 2 : 1
            let rows = [shape[0], shape[1] / count]
            let scale = (rows + [shape[2] / 64], dtype)
            let projection = [(rows + [shape[2] / 8], DType.uint32), scale, scale]
            return fused ? projection + projection : projection
        }

        func checksum(_ bytes: Data) -> SHA256.Digest {
            var hash = SHA256()
            hash.update(data: Data(name.utf8))
            hash.update(data: bytes)
            return hash.finalize()
        }
    }

    // Foundation's FileHandle can autorelease the full bank. Drain each read
    // before loading the next one, including when the caller is a long-lived task.
    private func read(_ count: Int, from handle: FileHandle) throws -> Data? {
        #if canImport(ObjectiveC)
        return try autoreleasepool { try handle.read(upToCount: count) }
        #else
        return try handle.read(upToCount: count)
        #endif
    }

    func tensors(_ bank: Bank, pack: () throws -> [MLXArray]) throws -> (arrays: [MLXArray], hit: Bool) {
        let filename = SHA256.hash(data: Data(bank.name.utf8)).map { String(format: "%02x", $0) }.joined()
        let file = directory.appending(path: "\(filename).q4")
        let layout = bank.layout
        let sizes = layout.map { $0.shape.reduce($0.dtype.size, *) }
        let length = sizes.reduce(0, +)
        if let handle = try? FileHandle(forReadingFrom: file) {
            defer { try? handle.close() }
            if let bytes = try read(length + SHA256.byteCount + 1, from: handle),
               bytes.count == length + SHA256.byteCount,
               bank.checksum(bytes.prefix(length)).elementsEqual(bytes.suffix(SHA256.byteCount)) {
                var offset = 0
                let arrays = zip(layout, sizes).map { slot, size in
                    defer { offset += size }
                    return MLXArray(bytes[offset..<(offset + size)], slot.shape, dtype: slot.dtype)
                }
                return (arrays, true)
            }
        }
        let arrays = try pack()
        guard arrays.count == layout.count, zip(arrays, layout).allSatisfy({
            $0.shape == $1.shape && $0.dtype == $1.dtype
        }) else { throw FishError("Unexpected Q4 layout for \(bank.name).") }
        var bytes = Data(capacity: length + SHA256.byteCount)
        for array in arrays {
            withExtendedLifetime(array) { bytes.append(array.asData(access: .noCopyIfContiguous).data) }
        }
        bytes.append(contentsOf: bank.checksum(bytes))
        try Task.checkCancellation()
        try bytes.write(to: file, options: .atomic)
        return (arrays, false)
    }
}
