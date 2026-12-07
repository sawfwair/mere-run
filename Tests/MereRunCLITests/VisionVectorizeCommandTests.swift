import MediaIO
import XCTest
@testable import MereRunCLI
@testable import MereRunVision

final class VisionVectorizeCommandTests: XCTestCase {
    func testOptionsAndRouting() throws {
        let command = try VisionVectorize.parse(
            ["input.png", "-m", "/tmp/local-svg", "-o", "vector.svg", "--max-tokens", "12000", "--temperature", "0.4", "--quiet"]
        )
        XCTAssertEqual(command.image, "input.png")
        XCTAssertEqual(command.model, "/tmp/local-svg")
        XCTAssertEqual(command.output, "vector.svg")
        XCTAssertEqual(command.maxTokens, 12_000)
        XCTAssertEqual(command.temperature, 0.4)
        XCTAssertTrue(command.quiet)
        let defaults = try VisionVectorize.parse(["input.png"])
        XCTAssertEqual(defaults.maxTokens, 30_000)
        XCTAssertEqual(defaults.temperature, 0)
        XCTAssertThrowsError(try VisionVectorize.parse(["input.png", "--max-tokens", "30001"]))
        XCTAssertThrowsError(try VisionVectorize.parse(["input.png", "--temperature", "nan"]))
        XCTAssertNoThrow(try CLICapabilityGate.check(arguments: ["mere.run", "vision", "vectorize", "input.png"]))
        XCTAssertNoThrow(try CLICapabilityGate.check(arguments: [
            "mere.run", "vision", "vectorize", "input.png", "-m", "baidu/Unlimited-SVG"
        ]))
        XCTAssertThrowsError(try VisionVectorize.parse(["input.png", "-m", "vision-ocr-unlimited-2"]))
    }

    func testExtractsStandaloneSVGFromModelText() throws {
        let input = """
        ```svg
        <svg xmlns="http://www.w3.org/2000/svg"><!-- </svg> --><svg><path d="M0 0"/></svg></svg>
        ```
        """
        XCTAssertEqual(
            try UnlimitedSVGDocument.extract(from: input),
            #"<svg xmlns="http://www.w3.org/2000/svg"><!-- </svg> --><svg><path d="M0 0"/></svg></svg>"#
        )
        XCTAssertEqual(try UnlimitedSVGDocument.extract(from: "SVG: <svg/>"), "<svg/>")
        XCTAssertThrowsError(try UnlimitedSVGDocument.extract(from: "<svg><g>"))
        XCTAssertThrowsError(try UnlimitedSVGDocument.extract(from: "<svg><g></svg>"))
    }

    #if !os(iOS)
    func testImageOrientationAndWhiteAlphaComposite() throws {
        let source = try MediaImage(width: 1, height: 2, rgba8: [0, 0, 0, 128, 20, 40, 80, 255])
        let prepared = try UnlimitedSVGImage.opaqueImage(source, orientation: 6)
        XCTAssertEqual(prepared.width, 2)
        XCTAssertEqual(prepared.height, 1)
        XCTAssertEqual(prepared.rgba8, [20, 40, 80, 255, 127, 127, 127, 255])
    }
    #endif
}
