import XCTest
@testable import MereRunQwenModel

final class MirageFrameLayoutTests: XCTestCase {
    func testImageExtendsRotaryPositionWithoutConsumingTextCacheRows() {
        let layout = MirageFrameLayout(tokenCount: 5, insertion: 2, height: 2, width: 3, position: 10)

        XCTAssertEqual(layout.image, 2..<8)
        XCTAssertEqual(layout.crossStart, 1)
        XCTAssertEqual(layout.nextPosition, 18)
        XCTAssertEqual(layout.textPositions, [10, 11, 15, 16, 17])
    }
}
