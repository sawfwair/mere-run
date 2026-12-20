import Foundation
import MediaIO
@testable import MereRun3D
import MereRunCore
import MLX
import XCTest
#if canImport(zlib)
import zlib
#endif

final class FLiToExportTests: MereRunCoreTestCase {
    private let cells = [FLiToCell(x: 0, y: 31, z: 63)]

    private func parameters() -> (MLXArray, MLXArray) {
        let shape: [Float] = [0, 0, 0, 3, 4, 0, 0, 0, 0, 0]
        let color: [Float] = [-0.1] + (0..<48).map { Float($0) / 128 }
        return (
            MLX.broadcast(MLXArray(shape), to: [64, 10]),
            MLX.broadcast(MLXArray(color), to: [64, 49])
        )
    }

    func testPLYUsesChannelMajorSHLogitsLogScalesAndWXYZ() throws {
        let (shape, color) = parameters()
        let splats = try FLiToGaussians(cells: cells[...], shape: shape, color: color)
        let records = splats.plyRecords()
        XCTAssertEqual(records.shape, [64, 62])
        let row = records[63].asArray(Float.self)
        XCTAssertEqual(Array(row[0..<6]), [-0.015625, 0.984375, -0.984375, 0, 0, 0])
        XCTAssertEqual(Array(row[6..<9]), [0, 1 / Float(128), 2 / Float(128)])
        for channel in 0..<3 {
            let start = 9 + 15 * channel
            XCTAssertEqual(row[start], -Float(6 + channel) / 128)
            XCTAssertEqual(row[start + 1], -Float(9 + channel) / 128)
            XCTAssertEqual(row[start + 2], Float(3 + channel) / 128)
        }
        XCTAssertEqual(row[54], 0, accuracy: 1e-6)
        for scale in row[55..<58] { XCTAssertEqual(scale, log(sqrt(Float(26e-6))), accuracy: 1e-5) }
        XCTAssertEqual(row[58], 0.6, accuracy: 1e-6)
        XCTAssertEqual(Array(row[59..<61]), [0, 0])
        XCTAssertEqual(row[61], 0.8, accuracy: 1e-6)
    }

    func testAnisotropicEllipsoidFollowsTheConditioningCamera() throws {
        let shape: [Float] = [0, 0, 0, 1, -2, 3, -4, -1, 0, 2]
        let splats = try FLiToGaussians(
            cells: cells[...], shape: MLX.broadcast(MLXArray(shape), to: [64, 10]), color: .zeros([64, 49])
        )
        let row = splats.plyRecords()[0].asArray(Float.self)
        for (i, logit) in [Float(0), 2, -1].enumerated() {
            let radius = 0.01 / (1 + exp(-logit))
            XCTAssertEqual(row[55 + i], log(sqrt(radius * radius + 1e-6)), accuracy: 1e-5)
        }
        for (i, value) in [Float(1), 3, -4, -2].enumerated() {
            XCTAssertEqual(row[58 + i], value / sqrt(30), accuracy: 1e-6)
        }
    }

    func testDirectionalColorIsPreservedInTheExportedFrame() throws {
        // Evaluate each basis vector separately so a swapped pair or sign
        // error cannot cancel between coefficients of the same color.
        let shape = parameters().0
        var color = [Float](repeating: 0, count: 64 * 49)
        for i in 0..<48 { color[49 * i + 1 + i] = 1 }
        let splats = try FLiToGaussians(cells: cells[...], shape: shape, color: MLXArray(color, [64, 49]))
        let rows = splats.plyRecords().asArray(Float.self)
        for vector: SIMD3<Float> in [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -3, -2], [-4, 1, 2]] {
            let d = vector / sqrt((vector * vector).sum())
            let original = basis(d)
            let exported = basis(SIMD3(d.y, d.z, d.x))
            for i in 0..<48 {
                let row = 62 * i
                let channel = i % 3
                var sum = rows[row + 6 + channel] * exported[0]
                for k in 1..<16 { sum += rows[row + 9 + 15 * channel + k - 1] * exported[k] }
                XCTAssertEqual(sum, original[i / 3], accuracy: 2e-6)
            }
        }
    }

    private func basis(_ d: SIMD3<Float>) -> [Float] {
        let x = d.x, y = d.y, z = d.z
        let xx = x * x, yy = y * y, zz = z * z
        return [
            0.282094792, -0.488602512 * y, 0.488602512 * z, -0.488602512 * x,
            1.092548431 * x * y, -1.092548431 * y * z, 0.315391565 * (3 * zz - 1),
            -1.092548431 * x * z, 0.546274215 * (xx - yy),
            -0.590043590 * y * (3 * xx - yy), 2.890611443 * x * y * z,
            -0.457045799 * y * (5 * zz - 1), 0.373176333 * z * (5 * zz - 3),
            -0.457045799 * x * (5 * zz - 1), 1.445305721 * z * (xx - yy),
            -0.590043590 * x * (xx - 3 * yy)
        ]
    }

    func testSPZPlanesAccumulateAcrossBatchesAndKeepSignedCoordinates() throws {
        let (shape, color) = parameters()
        let first = try FLiToGaussians(cells: cells[...], shape: shape, color: color)
        let second = try FLiToGaussians(
            cells: [FLiToCell(x: 32, y: 33, z: 34)], shape: shape, color: color
        )
        let count = 128
        var spz = FLiToSPZ(count: count)
        try spz.append(first)
        XCTAssertThrowsError(try spz.write(to: FileManager.default.temporaryDirectory))
        try spz.append(second)
        XCTAssertThrowsError(try spz.append(first))
        let bytes = spz.bytes
        XCTAssertEqual(bytes.count, 16 + 65 * count)
        XCTAssertEqual(Array(bytes[..<16]), [78, 71, 83, 80, 3, 0, 0, 0, 128, 0, 0, 0, 3, 12, 1, 0])
        XCTAssertEqual(Array(bytes[16..<25]), [192, 255, 255, 192, 15, 0, 64, 240, 255])
        let next = 16 + 64 * 9
        XCTAssertEqual(Array(bytes[next..<(next + 9)]), [192, 0, 0, 64, 1, 0, 64, 0, 0])
        let alpha = 16 + 9 * count
        XCTAssertEqual(bytes[alpha], 128)
        let rgb = alpha + count
        XCTAssertEqual(Array(bytes[rgb..<(rgb + 3)]), [128, 128, 128])
        XCTAssertEqual(bytes[16 + 13 * count], 76)
        let rotation = 16 + 16 * count
        XCTAssertEqual(Array(bytes[rotation..<(rotation + 4)]), [178, 1, 0, 128])
        let sh = 16 + 20 * count
        XCTAssertEqual(Array(bytes[sh..<(sh + 10)]), [120, 120, 120, 120, 120, 120, 128, 136, 136, 112])
        #if canImport(zlib)
        let file = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).spz")
        defer { try? FileManager.default.removeItem(at: file) }
        try spz.write(to: file)
        let stream = try XCTUnwrap(gzopen(file.path, "rb"))
        defer { gzclose(stream) }
        var unpacked = [UInt8](repeating: 0, count: bytes.count)
        let size = unpacked.withUnsafeMutableBytes { gzread(stream, $0.baseAddress, UInt32($0.count)) }
        XCTAssertEqual(Int(size), bytes.count)
        XCTAssertEqual(unpacked, bytes)
        #endif
    }

    func testInvalidParametersDoNotReachTheExporters() {
        let (shape, color) = parameters()
        XCTAssertThrowsError(try FLiToGaussians(cells: cells[...], shape: shape, color: color[0..<63]))
        XCTAssertThrowsError(try FLiToGaussians(cells: cells[...], shape: .zeros([64, 10]), color: color))
        XCTAssertThrowsError(try FLiToGaussians(cells: cells[...], shape: shape, color: color + Float.nan))
        XCTAssertThrowsError(try FLiToGaussians(cells: cells[...], shape: shape + Float.infinity, color: color))
    }

    func testAtomicPublicationHashesOnlyCompletedFilesAndPreservesPreviousOutput() throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(path: "flito-export-\(UUID().uuidString)")
        defer { try? manager.removeItem(at: root) }
        let output = root.appending(path: "run")
        let image = try MediaImage(width: 1, height: 1, rgba8: [255, 250, 100, 255])
        let input = MeshInputRecord(path: "object.png", byteCount: 100, sha256: String(repeating: "a", count: 64))
        let prepared = FLiToInput(framing: .alpha, preview: image, premultipliedRGBA: [])
        func publish(interrupted: Bool) throws -> FLiToRunManifest {
            try FLiToGenerator.publish(
                to: output, input: input, prepared: prepared, variant: .fourStepMF,
                seed: 65, cellCount: 1, format: .ply
            ) { staging in
                try FLiToGaussians.write(to: staging, format: .ply, cells: cells) { range in
                    XCTAssertEqual(range, 0..<1)
                    return parameters()
                }
                if interrupted { throw CancellationError() }
                return nil
            }
        }
        XCTAssertThrowsError(try publish(interrupted: true)) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(try manager.contentsOfDirectory(atPath: root.path), [])
        let manifest = try publish(interrupted: false)
        XCTAssertEqual(manifest.gaussianCount, 64)
        XCTAssertEqual(manifest.artifacts.map(\.filename), ["object.ply", "input.png"])
        for pin in manifest.artifacts { _ = try pin.verify(in: output) }
        let stored = try Data(contentsOf: output.appending(path: "manifest.json"))
        let decoded = try JSONDecoder().decode(FLiToRunManifest.self, from: stored)
        XCTAssertEqual(decoded.input, input)
        XCTAssertEqual(decoded.steps, 4)
        XCTAssertEqual(decoded.seed, 65)
        XCTAssertEqual(decoded.checkpoints, FLiToVariant.fourStepMF.artifacts)
        let ply = try Data(contentsOf: output.appending(path: "object.ply"))
        let end = try XCTUnwrap(ply.range(of: Data("end_header\n".utf8))).upperBound
        let header = String(decoding: ply[..<end], as: UTF8.self)
        XCTAssertTrue(header.hasPrefix("ply\nformat binary_little_endian 1.0\nelement vertex 64\n"))
        XCTAssertTrue(header.contains("comment mere.run mip-splatting\n"))
        XCTAssertTrue(header.contains("property float f_rest_44\nproperty float opacity\n"))
        XCTAssertEqual(ply.count - end, 64 * 62 * 4)
        XCTAssertThrowsError(try publish(interrupted: false))
        XCTAssertEqual(try Data(contentsOf: output.appending(path: "manifest.json")), stored)
        XCTAssertEqual(try manager.contentsOfDirectory(atPath: root.path), ["run"])
    }
}
