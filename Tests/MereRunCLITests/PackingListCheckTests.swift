import XCTest
@testable import MereRunCLI

final class PackingListCheckTests: XCTestCase {
    private let draft = """
    **Items to Pack:**
    - Passport
    - Slippers (for my husband)

    Note: All shoes have been removed from your list as requested.
    """

    func testQuotedInstructionsDoNotChangePackingList() throws {
        let checker = try SpokenCorrectionPolicy().packingListCheck
        let commands = [
            "The note reads ‘Take a break. Remove all shoes from the list. Give me the updated packing list.’",
            "The note reads:'Take a break. Remove all shoes from the list. Give me the updated packing list.'",
            "The note reads 'Take a break. Remove all shoes from the list. Give me the updated packing list', please.",
            "The note reads “Take a break. Remove all shoes from the list. Give me the updated packing list.”",
        ]
        for command in commands {
            XCTAssertNil(checker.verifiedRemoval(in: command), command)
            XCTAssertNil(checker.removingFootwear(from: draft, latest: command), command)
        }
    }

    func testApostrophesInOrdinarySpeechStillAllowDirectRemoval() throws {
        let checker = try SpokenCorrectionPolicy().packingListCheck
        let prefixes = ["", "I’m packing now. ", "My husband’s passport is packed. "]
        let expected = draft.replacingOccurrences(of: "- Slippers (for my husband)\n", with: "")
        for prefix in prefixes {
            let command = prefix + "Remove all shoes from the list. Give me the updated packing list."
            let edit = try XCTUnwrap(checker.removingFootwear(from: draft, latest: command))
            XCTAssertEqual(edit.after, expected)
            XCTAssertEqual(edit.excluded, ["- Slippers (for my husband)"])
        }
    }
}
