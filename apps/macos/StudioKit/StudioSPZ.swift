import Foundation
import simd
import zlib

/// Read the gzip-compressed SPZ v3 layout written by FLiTo. Each attribute
/// occupies a separate plane. Keep only the rows the viewer will draw, even
/// when a plane expands to hundreds of megabytes.
enum StudioSPZ {
    enum Failure: LocalizedError {
        case unsupportedHeader
        case invalidStream

        var errorDescription: String? {
            switch self {
            case .unsupportedHeader:
                "Studio supports FLiTo's degree-three SPZ v3 files."
            case .invalidStream:
                "The compressed splat data is incomplete or invalid."
            }
        }
    }

    static func load(from url: URL, maximumCount: Int) throws -> StudioGaussianSplat {
        guard let file = gzopen(url.path, "rb") else { throw CocoaError(.fileReadUnknown) }
        defer { gzclose(file) }
        var header = [UInt8](repeating: 0, count: 16)
        guard gzread(file, &header, 16) == 16, gzdirect(file) == 0,
              header.prefix(8).elementsEqual([78, 71, 83, 80, 3, 0, 0, 0]),
              header[12] == 3, header[13] == 12, header[14] <= 1, header[15] == 0 else {
            throw Failure.unsupportedHeader
        }
        let count = header[8..<12].reversed().reduce(0) { $0 * 256 + Int($1) }
        // At most 64 splats per cell of the 64³ grid.
        guard (1...16_777_216).contains(count) else { throw Failure.unsupportedHeader }
        let step = (count - 1) / max(maximumCount, 1) + 1
        let capacity = (count - 1) / step + 1
        func plane(_ width: Int, append: ([UInt8], Int) -> Void) throws {
            let batch = 8_192
            var bytes = [UInt8](repeating: 0, count: batch * width)
            var selected = 0
            for start in stride(from: 0, to: count, by: batch) {
                try Task.checkCancellation()
                let end = min(count, start + batch)
                let size = (end - start) * width
                guard gzread(file, &bytes, UInt32(size)) == size else { throw Failure.invalidStream }
                while selected < end {
                    append(bytes, (selected - start) * width)
                    selected += step
                }
            }
        }

        var positions = [SIMD3<Float>]()
        var opacities = [Float]()
        var colors = [SIMD3<Float>]()
        var scales = [SIMD3<Float>]()
        var rotations = [simd_quatf]()
        var harmonics = [Float]()
        positions.reserveCapacity(capacity)
        opacities.reserveCapacity(capacity)
        colors.reserveCapacity(capacity)
        scales.reserveCapacity(capacity)
        rotations.reserveCapacity(capacity)
        harmonics.reserveCapacity(capacity * 45)
        try plane(9) { bytes, i in
            func coordinate(_ offset: Int) -> Float {
                let low = Int32(bytes[offset]) | (Int32(bytes[offset + 1]) << 8)
                let high = Int32(Int8(bitPattern: bytes[offset + 2])) << 16
                return Float(low | high) / 4_096
            }
            positions.append(SIMD3(coordinate(i), coordinate(i + 3), coordinate(i + 6)))
        }
        try plane(1) { bytes, i in opacities.append(Float(bytes[i]) / 255) }
        try plane(3) { bytes, i in
            let dc = SIMD3(Float(bytes[i]), Float(bytes[i + 1]), Float(bytes[i + 2]))
            colors.append((dc / 255 - 0.5) * (StudioGaussianSplat.shC0 / 0.15) + 0.5)
        }
        try plane(3) { bytes, i in
            func scale(_ offset: Int) -> Float { exp(Float(bytes[offset]) / 16 - 10) }
            scales.append(SIMD3(scale(i), scale(i + 1), scale(i + 2)))
        }
        try plane(4) { bytes, i in
            var bits = UInt32(bytes[i]) | UInt32(bytes[i + 1]) << 8
            bits |= UInt32(bytes[i + 2]) << 16 | UInt32(bytes[i + 3]) << 24
            let largest = Int(bits >> 30)
            var q = SIMD4<Float>.zero
            for axis in (0..<4).reversed() where axis != largest {
                let magnitude = Float(bits & 511) * (sqrt(Float(0.5)) / 511)
                q[axis] = bits & 512 == 0 ? magnitude : -magnitude
                bits >>= 10
            }
            q[largest] = sqrt(max(0, 1 - simd_length_squared(q)))
            rotations.append(simd_quatf(vector: simd_normalize(q)))
        }
        try plane(45) { bytes, i in
            for j in i..<(i + 45) { harmonics.append((Float(bytes[j]) - 128) / 128) }
        }
        var trailing: UInt8 = 0
        var status: Int32 = 0
        guard gzread(file, &trailing, 1) == 0 else { throw Failure.invalidStream }
        _ = gzerror(file, &status)
        guard status == Z_OK else { throw Failure.invalidStream }
        return StudioGaussianSplat(
            positions: positions, colors: colors, opacities: opacities, scales: scales, rotations: rotations,
            fileCount: count, stride: step, harmonics: harmonics, yUp: true, antialiased: header[14] == 1
        )
    }
}
