import MereRunContract
import XCTest
@testable import MereRunCLI

final class ImageDecomposeCommandParsingTests: XCTestCase {
    func testAcceptsOrderedForegroundBoxesAndAddsBackground() throws {
        let boxes = ["10,20,80,100,logo", "50,80,450,740,illustration"]
        let command = try ImageDecompose.parse([
            "/tmp/poster.png", "--box", boxes[0], "--box", boxes[1],
            "--resolution", "1024", "-o", "/tmp/layers", "--receipt", "--progress-json",
        ])
        XCTAssertEqual(command.box, boxes)
        XCTAssertEqual(command.resolution, 1024)
        XCTAssertTrue(command.receipt)
        XCTAssertTrue(command.progressJSON)
        let plan = try ImageLayerPlan(specification: nil, boxes: command.box)
        XCTAssertEqual(plan.count, 3)
        XCTAssertTrue(plan.prompt.contains("Layer 1: The foreground element at bbox [10, 20, 80, 100]"))
        XCTAssertTrue(plan.prompt.contains("Layer 2: The foreground element at bbox [50, 80, 450, 740]"))
        XCTAssertTrue(plan.prompt.hasSuffix("Layer 3: The remaining background."))
        XCTAssertEqual(try ImageLayerPlan(specification: nil, count: 3, boxes: boxes), plan)
        XCTAssertThrowsError(try ImageLayerPlan(specification: nil, count: 2, boxes: boxes))
        XCTAssertThrowsError(try ImageLayerPlan(
            specification: nil, boxes: Array(repeating: boxes[0], count: ImageLayerPlan.maxBoxes + 1)
        ))
    }

    func testRejectsContradictoryAndInvalidPlans() throws {
        let base = ["/tmp/poster.png", "-o", "/tmp/layers"]
        for arguments in [
            ["--prompt", "Number of layers: 3", "--num-layers", "2"],
            ["--box", "0,0,1000,999"],
            ["--box", "10,0,5,20"],
            ["--box", "0,0,100,99", "--prompt", "Separate the logo"],
            ["--resolution", "640"],
        ] {
            XCTAssertThrowsError(try ImageDecompose.parse(base + arguments), arguments.joined(separator: " "))
        }
    }

    func testLayerPlanInfersCountAndResolvesAutomaticDefault() throws {
        XCTAssertEqual(try ImageLayerPlan(specification: nil).count, 4)
        let plan = try ImageLayerPlan(specification: "Layer 1: hair\nLayer 2: face\nLayer 3: body")
        XCTAssertEqual(plan.count, 3)
        XCTAssertTrue(plan.prompt.contains("Number of layers: 3"))
    }

    func testLayerPlanCountsCommaSeparatedLayersAndKeepsDescriptionCommas() throws {
        let plan = try ImageLayerPlan(
            specification: "layer 1: a man, wearing a helmet, layer 2: a racecar, layer 3: the background"
        )
        XCTAssertEqual(plan.count, 3)
        XCTAssertTrue(plan.prompt.hasSuffix("layer 1: a man, wearing a helmet\nlayer 2: a racecar\nlayer 3: the background"))
    }
}
