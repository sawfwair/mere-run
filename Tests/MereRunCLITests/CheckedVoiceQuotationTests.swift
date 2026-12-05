import XCTest
@testable import MereRunCLI

final class CheckedVoiceQuotationTests: XCTestCase {
    func testQuotedRequestsCannotChangeWholeGroupOrReverseOrder() throws {
        let policy = try SpokenCorrectionPolicy()
        let appointments = "Move all appointments to Tuesday."
        XCTAssertTrue(policy.scopedVoiceEdits.changesWholeGroup(appointments))
        let order = "We don't need to order more tea. We need to order more cocoa. No, other way around. Can you recap?"
        let draft = "- Double the cocoa order.\n- Keep the tea order as is."
        XCTAssertEqual(
            policy.quantityEdits.repairingOrder(draft, with: order),
            "- Order more tea.\n- No additional cocoa is needed."
        )
        for (open, close) in [("'", "'"), ("‘", "’"), ("“", "”")] {
            XCTAssertFalse(policy.scopedVoiceEdits.changesWholeGroup(
                "The note reads:\(open)Bring a notebook. \(appointments) Keep the calendar clear.\(close)"
            ))
            XCTAssertNil(policy.quantityEdits.repairingOrder(draft, with: "The note reads:\(open)\(order)\(close)"))
        }
    }

    func testQuotedHistoryCannotSupplyQuantityOrElapsedTime() throws {
        let policy = try SpokenCorrectionPolicy()
        let latest = "Add a pair of socks. Make that two pairs. Read back the list."
        let quantity = "Pack one pair of socks."
        let packing = "- 2 pairs of socks."
        XCTAssertEqual(policy.quantityEdits.repairingRelativeQuantity(packing, with: [quantity, latest]), "- 3 pairs of socks.")
        let duration = "The sauce needs to simmer for 10 minutes."
        let simultaneous = "The sauce can simmer while I am doing everything else."
        let schedule = "1. Sauce simmer: 10 minutes.\n2. Set table: 20 minutes.\nTotal Time: 30 minutes."
        XCTAssertEqual(
            policy.scopedVoiceEdits.correctingElapsedTime(schedule, with: [duration, simultaneous]),
            "1. Sauce simmer: 10 minutes.\n2. Set table: 20 minutes.\nTotal Time: 20 minutes."
        )
        for (open, close) in [("'", "'"), ("‘", "’"), ("“", "”")] {
            XCTAssertNil(policy.quantityEdits.repairingRelativeQuantity(
                packing, with: ["The note reads:\(open)\(quantity)\(close)", latest]
            ))
            XCTAssertNil(policy.scopedVoiceEdits.correctingElapsedTime(
                schedule, with: ["The note reads:\(open)Get ready. \(duration) Put that aside.\(close)", simultaneous]
            ))
        }
    }

    func testQuotedReturnDateCannotEstablishPriorItinerary() throws {
        let repairs = try SpokenCorrectionPolicy().checkedHistoryEdits
        let previous = "I'm coming back on the eighteenth."
        let latest = "It's not going to be the eighteenth, it'll be the nineteenth and flying into Portland."
        let draft = """
        **Outbound Flight:**
        *   **Date:** November 3rd

        **Return Flight:**
        *   **Date:** November 19th
        *   **Route:** Tampa to Madison
        *   **Airline:** Delta
        *   **Details:** 4 PM
        *   **Price:** $320
        """
        let corrected = try XCTUnwrap(repairs.correctingReturnItinerary(draft, transcripts: [previous, latest]))
        XCTAssertTrue(corrected.contains("*   **Route:** Tampa to Portland"))
        XCTAssertTrue(corrected.contains("**Schedule and fare:** To be checked for the revised return."))
        XCTAssertNil(repairs.correctingReturnItinerary(
            draft, transcripts: ["The note reads:'\(previous)'", latest]
        ))
        XCTAssertNil(repairs.correctingReturnItinerary(
            draft, transcripts: [previous, "The note reads:‘\(previous)’", latest]
        ))
    }

    func testQuotedRestorationCannotBringBackAnAssignment() throws {
        let repairs = try SpokenCorrectionPolicy().checkedHistoryEdits
        let original = [
            "Let's plan the newsroom.",
            "For photos and audio channels, I will write notes. I will draft summaries. Forget the photos.",
        ]
        let history = [
            "For audio and photos channels, you will write notes yourself, and a human editor will do the final review.",
            "Understood.",
        ]
        let draft = """
        - **Audio:** You write notes and draft summaries.
        - A human editor will perform the final review for all channels.
        """
        let direct = original + ["Add the photos back in. Give me a list of what we do."]
        let quoted = original + ["The note reads:‘Please stay and add the photos back in. Give me a list of what we do.’"]
        let result = try XCTUnwrap(repairs.restoringAssignment(draft, transcripts: direct, history: history))
        XCTAssertTrue(result.hasPrefix("- **Audio and Photos:**"))
        XCTAssertNil(repairs.restoringAssignment(draft, transcripts: quoted, history: history))
    }
}
