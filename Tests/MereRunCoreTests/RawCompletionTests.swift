import XCTest
@testable import MereRunCore

final class RawCompletionTests: XCTestCase {
    func testNaturalBoundariesAllowClosingPunctuation() {
        for text in ["It rained.", "Why?\u{201D}", "Stop!)", "Then\n", "and so\u{2026}", "the end.\"*"] {
            XCTAssertTrue(Inkling2Generator.endsAtBoundary(text), text)
        }
        for text in ["", "It rained", "Mr", "a, b", "\"quoted\" word"] {
            XCTAssertFalse(Inkling2Generator.endsAtBoundary(text), text)
        }
    }

    func testCheckpointsKeepAShortPrefixAndSeparateTheLastToken() {
        XCTAssertEqual(Inkling2Generator.rawCompletionCheckpoints(total: 10, separateLastToken: false), [])
        XCTAssertEqual(Inkling2Generator.rawCompletionCheckpoints(total: 100, separateLastToken: false), [92])
        XCTAssertEqual(Inkling2Generator.rawCompletionCheckpoints(total: 100, separateLastToken: true), [92, 99])
        XCTAssertEqual(Inkling2Generator.rawCompletionCheckpoints(total: 1, separateLastToken: true), [])
    }

    func testOnlyLoopControlsNeedTheirOwnLastForward() {
        XCTAssertFalse(Inkling2Generator.rawCompletionNeedsSeparateLastToken(nil))
        XCTAssertFalse(Inkling2Generator.rawCompletionNeedsSeparateLastToken(RawCompletionOptions(choices: 4, stopMode: .fork)))
        XCTAssertTrue(Inkling2Generator.rawCompletionNeedsSeparateLastToken(RawCompletionOptions(loopPasses: 2)))
        XCTAssertTrue(Inkling2Generator.rawCompletionNeedsSeparateLastToken(RawCompletionOptions(passTopLogprobs: 1)))
    }

    func testValidationNamesTheField() {
        XCTAssertNil(RawCompletionOptions(choices: 8, loopPasses: 3, passTopLogprobs: 20).validationIssue())
        XCTAssertEqual(RawCompletionOptions(choices: 0).validationIssue()?.field, "n")
        XCTAssertEqual(RawCompletionOptions(forkEntropy: .nan).validationIssue()?.field, "fork_entropy")
        XCTAssertEqual(RawCompletionOptions(loopPasses: 0).validationIssue()?.field, "loop_passes")
        XCTAssertEqual(RawCompletionOptions(passTopLogprobs: -1).validationIssue()?.field, "pass_logprobs")
        XCTAssertTrue(RawCompletionOptions(stopMode: .fork).measuresTokens)
        XCTAssertFalse(RawCompletionOptions(stopMode: .natural).measuresTokens)
    }
}
