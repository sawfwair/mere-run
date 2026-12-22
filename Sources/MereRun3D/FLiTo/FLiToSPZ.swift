import Foundation
@preconcurrency import MLX
#if canImport(zlib)
import zlib
#endif

/// SPZ v3 (Niantic Labs, https://github.com/nianticlabs/spz). A single
/// gzip stream contains the header followed by six attribute planes. Keep
/// only the quantized bytes between batches, preserving the full SH degree.
struct FLiToSPZ {
    private let count: Int
    private var written = 0
    private(set) var bytes: [UInt8]

    init(count: Int) {
        self.count = count
        bytes = [UInt8](repeating: 0, count: 16 + count * 65)
        bytes[0..<4] = [0x4e, 0x47, 0x53, 0x50] // NGSP
        bytes[4] = 3
        for i in 0..<4 { bytes[8 + i] = UInt8(truncatingIfNeeded: count >> (i * 8)) }
        bytes[12] = 3   // SH degree
        bytes[13] = 12  // fixed-point fractional bits
        bytes[14] = 1   // FlagAntialiased, matching the FLiTo demo's mip splats
    }

    mutating func append(_ batch: FLiToGaussians) throws {
        let n = batch.xyz.dim(0)
        guard written + n <= count else { throw FLiToError.invalidOutput("More SPZ points than declared.") }
        let xyz = batch.xyz.asArray(Float.self)
        let opacity = sigmoid(batch.opacityLogit).asArray(Float.self)
        let scales = batch.logScale.asArray(Float.self)
        let rotation = batch.rotation.asArray(Float.self)
        // The export-frame rotation returns a transposed view. Pack its RGB
        // triples on device before the bulk read instead of copying by scalar.
        let coefficients = batch.coefficients.contiguous().asArray(Float.self)
        let alphaStart = 16 + 9 * count
        let colorStart = alphaStart + count
        let scaleStart = colorStart + 3 * count
        let rotationStart = scaleStart + 3 * count
        let shStart = rotationStart + 4 * count
        for i in 0..<n {
            let point = written + i
            for c in 0..<3 {
                let index = point * 3 + c
                let fixed = Int32((xyz[3 * i + c] * 4_096).rounded())
                bytes[16 + index * 3] = UInt8(truncatingIfNeeded: fixed)
                bytes[17 + index * 3] = UInt8(truncatingIfNeeded: fixed >> 8)
                bytes[18 + index * 3] = UInt8(truncatingIfNeeded: fixed >> 16)
                bytes[colorStart + index] = Self.byte(coefficients[i * 48 + c] * (0.15 * 255) + 127.5)
                bytes[scaleStart + index] = Self.byte((scales[3 * i + c] + 10) * 16)
            }
            bytes[alphaStart + point] = Self.byte(opacity[i] * 255)
            let r = i * 4
            // The checkpoint is WXYZ. SPZ encodes the index in XYZW order.
            let q = SIMD4(rotation[r + 1], rotation[r + 2], rotation[r + 3], rotation[r])
            let packed = Self.smallestThree(q)
            for j in 0..<4 {
                bytes[rotationStart + point * 4 + j] = UInt8(truncatingIfNeeded: packed >> (8 * j))
            }
            for j in 0..<45 {
                // Five bits for l=1 and four for l=2,3, interleaved by RGB.
                let step = j < 9 ? 8 : 16
                let value = coefficients[i * 48 + 3 + j]
                let quantized = min(255, max(0, (value * 128).rounded() + 128))
                let bucket = (Int(quantized) + step / 2) / step
                bytes[shStart + point * 45 + j] = UInt8(clamping: bucket * step)
            }
        }
        written += n
    }

    private static func byte(_ value: Float) -> UInt8 {
        UInt8(min(255, max(0, value.rounded())))
    }

    private static func smallestThree(_ rotation: SIMD4<Float>) -> UInt32 {
        // SPZ normalizes again after the WXYZ → XYZW permutation, which can
        // affect a value on the boundary between two 9-bit magnitudes.
        let squaredNorm = (rotation.y * rotation.y).addingProduct(rotation.x, rotation.x)
            .addingProduct(rotation.z, rotation.z).addingProduct(rotation.w, rotation.w)
        let q = rotation / sqrt(squaredNorm)
        var largest = 0
        for i in 1...3 where abs(q[i]) > abs(q[largest]) { largest = i }
        var encoded = UInt32(largest)
        for i in 0..<4 where i != largest {
            let sign: UInt32 = (q[i] < 0) != (q[largest] < 0) ? 512 : 0
            let magnitude = UInt32(511 * (abs(q[i]) / sqrt(Float(0.5))) + 0.5)
            encoded = (encoded << 10) | sign | magnitude
        }
        return encoded
    }

    func write(to url: URL) throws {
        guard written == count else { throw FLiToError.invalidOutput("Incomplete SPZ point data.") }
        #if canImport(zlib)
        guard let file = gzopen(url.path, "wb") else {
            throw FLiToError.invalidOutput("Could not create the SPZ file.")
        }
        let size = bytes.withUnsafeBytes { gzwrite(file, $0.baseAddress, UInt32($0.count)) }
        let result = gzclose(file)
        guard size == bytes.count, result == Z_OK else {
            throw FLiToError.invalidOutput("Could not write the compressed SPZ data.")
        }
        #else
        throw FLiToError.invalidInput("SPZ export requires zlib support. Use --format ply on this platform.")
        #endif
    }
}
