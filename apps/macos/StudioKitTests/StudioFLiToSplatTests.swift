import Foundation
@testable import StudioKit
import StudioTestSupport
import XCTest
import simd
import zlib

final class StudioFLiToSplatTests: XCTestCase {
    func testPLYReordersDegreeThreeHarmonicsAndFramesTheNativeAxes() throws {
        let row = SplatFixtures.Row(position: SIMD3(0.25, -0.5, 0.75))
        let properties = SplatFixtures.idolProperties + (0..<45).map { "f_rest_\($0)" }
        var data = SplatFixtures.ply(
            [row], properties: properties, extraHeader: [
                "comment mere.run coordinate-system model-x-right-y-up-z-forward",
                "comment mere.run mip-splatting",
            ]
        )
        let offset = data.count - 45 * 4
        for i in 0..<45 {
            let start = offset + 4 * i
            let bytes = withUnsafeBytes(of: Float(i).bitPattern.littleEndian) { Data($0) }
            data.replaceSubrange(start..<(start + 4), with: bytes)
        }
        let splat = try StudioGaussianSplat.decode(data)
        XCTAssertTrue(splat.yUp)
        XCTAssertTrue(splat.antialiased)
        XCTAssertFalse(try StudioGaussianSplat.decode(SplatFixtures.ply([row])).antialiased)
        XCTAssertEqual(splat.harmonics.count, 45)
        XCTAssertEqual(Array(splat.harmonics.prefix(6)), [0, 15, 30, 1, 16, 31])
        XCTAssertEqual(Array(splat.harmonics.suffix(3)), [14, 29, 44])
        let orbit = StudioGaussianSplatOrbit.framing(splat, camera: nil)
        XCTAssertEqual(orbit.target, row.position)
        XCTAssertEqual(orbit.yaw, 0)
        XCTAssertEqual(orbit.pitch, 0)
        XCTAssertLessThan(simd_distance(orbit.forward, [0, 0, -1]), 1e-6)
        XCTAssertEqual(orbit.eye, orbit.fileEye)
        XCTAssertEqual(orbit.forward, orbit.fileForward)
        XCTAssertEqual(orbit.interpolated(to: orbit, progress: 0.5).fileEye, orbit.fileEye)
    }

    func testSPZDecodesSignedPositionsRotationAndSHAcrossReadBatches() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "studio-flito-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "object.spz")
        let count = 8_195
        var bytes: [UInt8] = [78, 71, 83, 80, 3, 0, 0, 0, 3, 32, 0, 0, 3, 12, 1, 0]
        let point: [UInt8] = [64, 240, 255, 192, 255, 255, 192, 15, 0]
        for _ in 0..<count { bytes += point }
        bytes += (0..<count).map { UInt8(truncatingIfNeeded: $0) }
        for _ in 0..<count { bytes += [128, 90, 166] }
        for _ in 0..<count { bytes += [76, 80, 84] }
        for _ in 0..<count { bytes += [178, 1, 0, 0] }
        let sh: [UInt8] = [128, 136, 120] + [UInt8](repeating: 144, count: 42)
        for _ in 0..<count { bytes += sh }
        try gzip(bytes, to: url)
        let splat = try StudioGaussianSplat.load(from: url, maximumCount: 3_000)
        XCTAssertEqual(splat.fileCount, count)
        XCTAssertTrue(splat.antialiased)
        XCTAssertEqual(splat.stride, 3)
        XCTAssertEqual(splat.count, 2_732)
        XCTAssertEqual(splat.positions.last, [-0.984375, -0.015625, 0.984375])
        XCTAssertEqual(try XCTUnwrap(splat.opacities.last), 1 / Float(255), accuracy: 1e-6)
        XCTAssertEqual(splat.scales[0].y, exp(Float(-5)), accuracy: 1e-6)
        XCTAssertEqual(splat.colors[0].x, 0.50369, accuracy: 1e-4)
        XCTAssertLessThan(splat.colors[0].y, splat.colors[0].z)
        XCTAssertEqual(splat.rotations[0].real, 0.6, accuracy: 0.002)
        XCTAssertEqual(splat.rotations[0].imag.x, 0.8, accuracy: 0.002)
        XCTAssertEqual(splat.harmonics.count, splat.count * 45)
        XCTAssertEqual(Array(splat.harmonics.prefix(4)), [0, 0.0625, -0.0625, 0.125])
        XCTAssertTrue(splat.yUp)
        XCTAssertEqual(StudioOutputFileKind.classify(url), .model3D)
        XCTAssertEqual(StudioGaussianSplatResult.find(in: [url])?.splatURL, url)
        let ply = folder.appending(path: "object.ply")
        try SplatFixtures.ply([SplatFixtures.Row(position: .zero)]).write(to: ply)
        XCTAssertEqual(StudioGaussianSplatResult.find(in: [url, ply])?.splatURL, ply)
        try gzip(Array(bytes.dropLast()), to: url)
        XCTAssertThrowsError(try StudioSPZ.load(from: url, maximumCount: 1))
        bytes[14] = 0
        try gzip(bytes, to: url)
        XCTAssertFalse(try StudioSPZ.load(from: url, maximumCount: 1).antialiased)
        bytes[4] = 4
        try gzip(bytes, to: url)
        XCTAssertThrowsError(try StudioSPZ.load(from: url, maximumCount: 1))
    }

    private func gzip(_ bytes: [UInt8], to url: URL) throws {
        let stream = try XCTUnwrap(gzopen(url.path, "wb"))
        let written = bytes.withUnsafeBytes { gzwrite(stream, $0.baseAddress, UInt32($0.count)) }
        XCTAssertEqual(gzclose(stream), Z_OK)
        XCTAssertEqual(Int(written), bytes.count)
    }
}
