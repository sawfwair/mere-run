import Foundation

/// Minimal, bounds-checked NumPy `.npy` reader supporting memory-mapped Float16 tables
/// (`embed_f16.npy`, `head_f16.npy`) and Float32 matrices (`mel_filters.npy`).
public struct DialogDCNNpyArray: Sendable {
    public enum DType: Equatable, Sendable {
        case float16LE
        case float32LE

        public var byteWidth: Int {
            switch self {
            case .float16LE: return 2
            case .float32LE: return 4
            }
        }
    }

    public let dtype: DType
    public let shape: [Int]
    public let dataOffset: Int
    public let rawData: Data

    public var elementCount: Int {
        shape.reduce(1, *)
    }

    /// Loads an `.npy` file using OS memory-mapping so large embedding tables only page in
    /// the specific token rows touched by each prompt.
    public static func load(contentsOf url: URL) throws -> DialogDCNNpyArray {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw DialogDCNError.missingFile(url.path)
        }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        return try parse(data: data, source: url.lastPathComponent)
    }

    public static func parse(data: Data, source: String = "array.npy") throws -> DialogDCNNpyArray {
        let magic: [UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59] // \x93NUMPY
        guard data.count >= 10, Array(data.prefix(6)) == magic else {
            throw DialogDCNError.invalidCheckpoint("\(source) is not a valid NumPy .npy file.")
        }
        let major = data[6]
        let headerLen: Int
        let headerStart: Int
        if major == 1 {
            headerLen = Int(UInt16(data[8]) | (UInt16(data[9]) << 8))
            headerStart = 10
        } else if major == 2 || major == 3 {
            guard data.count >= 12 else {
                throw DialogDCNError.invalidCheckpoint("\(source) has a truncated v\(major) header.")
            }
            let b0 = UInt32(data[8])
            let b1 = UInt32(data[9]) << 8
            let b2 = UInt32(data[10]) << 16
            let b3 = UInt32(data[11]) << 24
            headerLen = Int(b0 | b1 | b2 | b3)
            headerStart = 12
        } else {
            throw DialogDCNError.invalidCheckpoint("\(source) uses unsupported .npy version \(major).")
        }

        let dataOffset = headerStart + headerLen
        guard dataOffset <= data.count else {
            throw DialogDCNError.invalidCheckpoint("\(source) header exceeds file length.")
        }
        let headerText = String(decoding: data[headerStart..<dataOffset], as: UTF8.self)

        guard let dtype = parseDType(in: headerText) else {
            throw DialogDCNError.invalidCheckpoint("\(source) has unsupported dtype in header: \(headerText)")
        }
        guard !headerText.contains("'fortran_order': True") && !headerText.contains("\"fortran_order\": True") else {
            throw DialogDCNError.invalidCheckpoint("\(source) uses Fortran column-major order, expected C order.")
        }
        guard let shape = parseShape(in: headerText), !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else {
            throw DialogDCNError.invalidCheckpoint("\(source) has an invalid shape in header: \(headerText)")
        }

        var count = 1
        for dim in shape {
            let (next, overflow) = count.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw DialogDCNError.invalidCheckpoint("\(source) shape overflows element count.")
            }
            count = next
        }
        let (byteCount, byteOverflow) = count.multipliedReportingOverflow(by: dtype.byteWidth)
        guard !byteOverflow, dataOffset + byteCount <= data.count else {
            throw DialogDCNError.invalidCheckpoint("\(source) payload is smaller than declared shape \(shape).")
        }

        return DialogDCNNpyArray(dtype: dtype, shape: shape, dataOffset: dataOffset, rawData: data)
    }

    /// Reads the raw IEEE-754 Float16 bit patterns for one row of a 2D `<f2` array.
    public func copyFloat16Row(_ rowIndex: Int, into destination: UnsafeMutablePointer<UInt16>) throws {
        guard dtype == .float16LE, shape.count == 2 else {
            throw DialogDCNError.invalidCheckpoint("Expected 2D float16 table for row lookup.")
        }
        let rows = shape[0]
        let cols = shape[1]
        guard rowIndex >= 0, rowIndex < rows else {
            throw DialogDCNError.invalidInput("Token ID \(rowIndex) is out of range 0..<\(rows).")
        }
        let byteOffset = dataOffset + rowIndex * cols * 2
        rawData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.advanced(by: byteOffset)
            memcpy(destination, src, cols * 2)
        }
    }

    /// Converts the entire array into contiguous Float32 values.
    public func toFloat32Array() -> [Float] {
        let count = elementCount
        var result = [Float](repeating: 0, count: count)
        rawData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let payload = base.advanced(by: dataOffset)
            switch dtype {
            case .float32LE:
                let src = payload.assumingMemoryBound(to: UInt32.self)
                for i in 0..<count {
                    result[i] = Float(bitPattern: UInt32(littleEndian: src[i]))
                }
            case .float16LE:
                let src = payload.assumingMemoryBound(to: UInt16.self)
                for i in 0..<count {
                    result[i] = Self.float16BitsToFloat32(UInt16(littleEndian: src[i]))
                }
            }
        }
        return result
    }

    /// IEEE-754 binary16 -> binary32 conversion portable across macOS and Linux.
    public static func float16BitsToFloat32(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 {
                return Float(bitPattern: sign)
            }
            var sub = frac
            var e = -14
            while (sub & 0x0400) == 0 {
                sub <<= 1
                e -= 1
            }
            sub &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (sub << 13))
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (frac << 13))
        } else {
            let fExp = UInt32(exp - 15 + 127) << 23
            return Float(bitPattern: sign | fExp | (frac << 13))
        }
    }

    /// IEEE-754 binary32 -> binary16 (round-to-nearest-even) portable across macOS and Linux.
    public static func float32ToFloat16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127
        let mantissa = bits & 0x007F_FFFF

        if exp == 128 {
            return sign | 0x7C00 | (mantissa != 0 ? 0x0200 : 0)
        }
        if exp > 15 {
            return sign | 0x7C00
        }
        if exp >= -14 {
            let hExp = UInt16(exp + 15) << 10
            let rounded = (mantissa + 0x0000_0FFF + ((mantissa >> 13) & 1)) >> 13
            if rounded == 0x0400 {
                return sign | UInt16(exp + 16) << 10
            }
            return sign | hExp | UInt16(rounded)
        }
        if exp >= -24 {
            let shift = -14 - exp
            let full = mantissa | 0x0080_0000
            let half = full >> (shift + 13)
            return sign | UInt16(half)
        }
        return sign
    }

    private static func parseDType(in header: String) -> DType? {
        if header.contains("'<f2'") || header.contains("\"<f2\"") || header.contains("'f2'") {
            return .float16LE
        }
        if header.contains("'<f4'") || header.contains("\"<f4\"") || header.contains("'f4'") {
            return .float32LE
        }
        return nil
    }

    private static func parseShape(in header: String) -> [Int]? {
        guard let shapeKeyRange = header.range(of: "shape") else { return nil }
        let suffix = header[shapeKeyRange.upperBound...]
        guard let open = suffix.firstIndex(of: "("),
              let close = suffix[open...].firstIndex(of: ")") else {
            return nil
        }
        let inside = suffix[suffix.index(after: open)..<close]
        let parts = inside.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        var dims: [Int] = []
        for part in parts {
            guard let dim = Int(part) else { return nil }
            dims.append(dim)
        }
        return dims
    }
}
