import MereRunCore
import XCTest
@testable import MereRunCLI

final class ImageUpscaleCommandTests: XCTestCase {
    func testDefaultsAndLocalSnapshotOptions() throws {
        let defaults = try ImageUpscale.parse(["photo.png"])
        XCTAssertEqual(defaults.model, ManagedModelID.kandinskyImageSR.rawValue)
        XCTAssertEqual(defaults.scale, 4)
        XCTAssertEqual(defaults.creativity, 4)
        try defaults.validate()

        let specified = try ImageUpscale.parse([
            "photo.png", "--model", "kandinskylab/Kandinsky-ImageSR-2.0",
            "--model-path", "/tmp/snapshot", "--scale", "1", "--creativity", "8", "-o", "enhanced.png", "-q"
        ])
        try specified.validate()
        XCTAssertEqual(specified.modelPath, "/tmp/snapshot")
        XCTAssertEqual(specified.scale, 1)
        XCTAssertEqual(specified.creativity, 8)
        XCTAssertEqual(specified.output, "enhanced.png")
        XCTAssertTrue(specified.quiet)
    }

    func testRejectsUnsupportedScaleCreativityAndModel() {
        for options in [["--scale", "3"], ["--creativity", "9"], ["--model", "image-klein-max"]] {
            XCTAssertThrowsError(try ImageUpscale.parse(["photo.png"] + options).validate())
        }
    }
}
