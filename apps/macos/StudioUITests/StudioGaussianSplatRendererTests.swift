import AppKit
@testable import StudioKit
@testable import StudioUI
import StudioTestSupport
import simd
import XCTest

/// The splat viewer: an IDOL run's card draws the splat PLY with Metal in place of the Quick
/// Look tile, chosen by the PLY's header, while a mesh keeps Quick Look and its counts. The
/// renderer draws upright, sorted, and blended offscreen, which is also how a bitmap capture of
/// the view gets its pixels.
@MainActor
final class StudioGaussianSplatRendererTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        root = FileManager.default.temporaryDirectory.appendingPathComponent("splat-renderer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
        try super.tearDownWithError()
    }

    func testAnIDOLCardDrawsTheSplatInPlaceOfTheQuickLookTile() throws {
        let folder = root.appendingPathComponent("idol", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let ply = folder.appendingPathComponent("object.ply")
        let camera = folder.appendingPathComponent("camera.json")
        let input = folder.appendingPathComponent("input.png")
        let manifest = folder.appendingPathComponent("manifest.json")
        try SplatFixtures.ply(SplatFixtures.sphere(count: 64)).write(to: ply)
        try Data(#"{"fov": 23.6, "pitch": 0.2, "radius": 4, "yaw": 2.2}"#.utf8).write(to: camera)
        try Data([0]).write(to: input)
        try Data(#"{"schemaVersion": 1, "gaussianCount": 64}"#.utf8).write(to: manifest)
        let files = [ply, input, camera, manifest]
        let item = row(templateID: .visionImageTo3DIdol, output: manifest, artifacts: files)

        let card = try XCTUnwrap(StudioResultRenderers.cardRendering(for: item, files: files))
        let result = StudioGaussianSplatResult(splatURL: ply, cameraURL: camera, preparedInputURL: input)
        XCTAssertEqual(card, StudioCardRendering(rendering: .gaussianSplat(result, summary: StudioMeshSummary(gaussianCount: 64)),
                                                 placement: .replacesOutputs))
        XCTAssertEqual(StudioResultRenderers.renderedFiles(of: card.rendering, item: item), [ply])
    }

    /// A mesh or point cloud PLY keeps the Quick Look tile and the counts under it.
    func testAMeshCardKeepsQuickLook() throws {
        let cloud = root.appendingPathComponent("chair.ply")
        try SplatFixtures.ply([SplatFixtures.Row(position: .zero)], properties: ["x", "y", "z", "red", "green", "blue"]).write(to: cloud)
        let manifest = root.appendingPathComponent("chair-manifest.json")
        try Data(#"{"vertexCount": 8, "triangleCount": 12}"#.utf8).write(to: manifest)
        let item = row(templateID: .imageReconstruct3D, output: cloud, artifacts: [cloud, manifest])
        XCTAssertEqual(StudioResultRenderers.cardRendering(for: item, files: [cloud, manifest]),
                       StudioCardRendering(rendering: .meshSummary(StudioMeshSummary(vertexCount: 8, triangleCount: 12)), placement: .belowOutputs))
    }

    func testDegreeThreeColorsChangeWithTheFileSpaceViewingDirection() throws {
        var coefficients = [Float](repeating: 0, count: 45)
        coefficients[3] = 0.8   // red, degree 1, m = 0
        coefficients[16] = 0.5  // green, degree 2, m = 0
        coefficients[35] = -1   // blue, degree 3, m = 0
        let splat = StudioGaussianSplat(
            positions: [.zero], colors: [SIMD3(repeating: 0.5)], opacities: [1],
            scales: [SIMD3(repeating: 0.15)], rotations: [simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)],
            harmonics: coefficients, yUp: true
        )
        let renderer = try XCTUnwrap(StudioGaussianSplatRenderer(splat: splat))
        func center(at yaw: Float) throws -> NSColor {
            let orbit = StudioGaussianSplatOrbit(yaw: yaw, pitch: 0, distance: 3, target: .zero, yUp: true)
            let image = try XCTUnwrap(renderer.image(orbit: orbit, width: 65, height: 65))
            return try XCTUnwrap(NSBitmapImageRep(cgImage: image).colorAt(x: 32, y: 32))
        }
        let front = try center(at: 0), back = try center(at: .pi)
        XCTAssertLessThan(front.redComponent, 0.15)
        XCTAssertGreaterThan(back.redComponent, 0.85)
        XCTAssertEqual(front.greenComponent, 0.815, accuracy: 0.02)
        XCTAssertEqual(front.greenComponent, back.greenComponent, accuracy: 0.01)
        XCTAssertGreaterThan(front.blueComponent, 0.98)
        XCTAssertLessThan(back.blueComponent, 0.02)
    }

    func testMipSplattingPreservesIntegratedOpacityAtSubpixelScale() throws {
        let orbit = StudioGaussianSplatOrbit(yaw: 0, pitch: 0, distance: 3, target: .zero, yUp: true)
        // With a projected variance of 0.1 pixels² in each direction, the
        // 0.1 mip filter doubles the area and halves the center opacity.
        let focal = 32.5 / tan(orbit.fieldOfView / 2)
        let scale = sqrt(Float(0.1)) * orbit.distance / focal
        func opacity(antialiased: Bool) throws -> CGFloat {
            let splat = StudioGaussianSplat(
                positions: [.zero], colors: [SIMD3(repeating: 1)], opacities: [1],
                scales: [SIMD3(repeating: scale)], rotations: [simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)],
                yUp: true, antialiased: antialiased
            )
            let renderer = try XCTUnwrap(StudioGaussianSplatRenderer(splat: splat))
            let image = try XCTUnwrap(renderer.image(orbit: orbit, width: 65, height: 65))
            return try XCTUnwrap(NSBitmapImageRep(cgImage: image).colorAt(x: 32, y: 32)).alphaComponent
        }
        XCTAssertEqual(try opacity(antialiased: true), 0.5, accuracy: 0.01)
        XCTAssertEqual(try opacity(antialiased: false), 0.99, accuracy: 0.01)
    }

    /// The sort puts the farthest Gaussian first for any eye.
    func testTheSortDrawsBackToFront() throws {
        let rows = (0..<200).map { index in
            SplatFixtures.Row(position: SIMD3(Float(index % 7) * 0.1, Float(index % 5) * 0.1, Float(index) * 0.01 - 1))
        }
        let splat = try StudioGaussianSplat.decode(SplatFixtures.ply(rows))
        let renderer = try XCTUnwrap(StudioGaussianSplatRenderer(splat: splat))
        for yaw in stride(from: Float(0), to: 2 * .pi, by: 0.9) {
            let orbit = StudioGaussianSplatOrbit(yaw: yaw, pitch: 0.4, distance: 4, target: .zero)
            let order = try XCTUnwrap(renderer.order(for: orbit))
            let indices = UnsafeBufferPointer(start: order.buffer.contents().assumingMemoryBound(to: UInt32.self), count: renderer.count)
            XCTAssertEqual(Set(indices).count, renderer.count, "every Gaussian exactly once")
            let depths = indices.map { simd_dot(splat.positions[Int($0)] - orbit.fileEye, orbit.fileForward) }
            XCTAssertTrue(zip(depths, depths.dropFirst()).allSatisfy { $0 >= $1 - 1e-4 }, "farthest first at yaw \(yaw)")
        }
    }

    /// Offscreen, the sphere fixture fills the middle of the frame and its bright cap (file −y)
    /// is on top: the viewer stands a 3DGS file upright.
    func testTheRendererDrawsTheSplatUpright() throws {
        let splat = try StudioGaussianSplat.decode(SplatFixtures.ply(SplatFixtures.sphere(count: 4_096)))
        let renderer = try XCTUnwrap(StudioGaussianSplatRenderer(splat: splat))
        let orbit = StudioGaussianSplatOrbit.framing(splat, camera: nil)
        let image = try XCTUnwrap(renderer.image(orbit: orbit, width: 128, height: 128))
        let bitmap = NSBitmapImageRep(cgImage: image)
        func pixel(_ x: Int, _ y: Int) -> NSColor { bitmap.colorAt(x: x, y: y) ?? .clear }
        XCTAssertEqual(pixel(2, 2).alphaComponent, 0, accuracy: 0.01, "the corner is clear for the card's background")
        XCTAssertGreaterThan(pixel(64, 64).alphaComponent, 0.95, "the sphere covers the center")
        func lightness(row y: Int) -> CGFloat {
            (44..<84).reduce(0) { total, x in
                let color = pixel(x, y)
                return total + color.redComponent + color.greenComponent + color.blueComponent
            } / 120
        }
        XCTAssertGreaterThan(lightness(row: 38), lightness(row: 90) + 0.15, "the bright cap is on top")
    }

    /// A bitmap capture (`cacheDisplay`, what the snapshot harness and printing use) never sees a
    /// CAMetalLayer's contents; the view draws an offscreen frame for it instead.
    func testABitmapCaptureOfTheViewShowsTheSplat() throws {
        let splat = try StudioGaussianSplat.decode(SplatFixtures.ply(SplatFixtures.sphere(count: 2_048)))
        let renderer = try XCTUnwrap(StudioGaussianSplatRenderer(splat: splat))
        let view = StudioGaussianSplatMetalView(scene: StudioGaussianSplatScene(renderer: renderer, splat: splat, camera: nil))
        view.frame = CGRect(x: 0, y: 0, width: 120, height: 90)
        view.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        XCTAssertGreaterThan(bitmap.colorAt(x: bitmap.pixelsWide / 2, y: bitmap.pixelsHigh / 2)?.alphaComponent ?? 0, 0.95)
    }

    func testTheSceneLabelCountsTheGaussiansAndAnyStride() throws {
        let rows = (0..<10).map { SplatFixtures.Row(position: SIMD3(Float($0), 0, 0)) }
        let whole = try StudioGaussianSplat.decode(SplatFixtures.ply(rows))
        let strided = try StudioGaussianSplat.decode(SplatFixtures.ply(rows), maximumCount: 5)
        let renderer = try XCTUnwrap(StudioGaussianSplatRenderer(splat: whole))
        XCTAssertEqual(StudioGaussianSplatScene(renderer: renderer, splat: whole, camera: nil).countText, "10 Gaussians")
        XCTAssertEqual(StudioGaussianSplatScene(renderer: renderer, splat: strided, camera: nil).countText, "5 of 10 Gaussians")
    }

    private func row(templateID: CommandTemplateID, output: URL, artifacts: [URL]) -> StudioLibraryItem {
        StudioLibraryItem(
            id: UUID(), mode: templateID.studioTask.mode ?? .createImage, prompt: "", inputURL: nil, outputURL: output,
            createdAt: Date(), updatedAt: Date(), status: .completed, exitCode: 0, commandPreview: "mere.run",
            outputText: nil, templateID: templateID, commandDraft: nil, artifactURLs: artifacts
        )
    }
}
