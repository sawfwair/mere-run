import Foundation
import MereRunRelayKit
import XCTest
@testable import MereRunCLI

final class WorkflowNodeProgressTests: XCTestCase {
    func testSplitterSeparatesProgressFromDiagnosticsAcrossReads() {
        var splitter = WorkflowStderrProgressSplitter()
        let first = splitter.consume(Data("Loading model…\n{\"event\":\"progress\",\"stage\":\"deno".utf8))
        XCTAssertEqual(String(decoding: first.diagnostics, as: UTF8.self), "Loading model…\n")
        XCTAssertTrue(first.progress.isEmpty)

        let second = splitter.consume(Data("ising\",\"step\":2,\"total_steps\":4}\nwarning: slow disk\n".utf8))
        XCTAssertEqual(second.progress, [.init(stage: "denoising", step: 2, totalSteps: 4)])
        XCTAssertEqual(String(decoding: second.diagnostics, as: UTF8.self), "warning: slow disk\n")
        XCTAssertTrue(splitter.finish().isEmpty)
    }

    func testSplitterKeepsOtherJSONAndUnterminatedOutput() {
        var splitter = WorkflowStderrProgressSplitter()
        let result = splitter.consume(Data("{\"event\":\"stats\",\"tokens\":3}\n\rGenerating (1/4)".utf8))
        XCTAssertTrue(result.progress.isEmpty)
        XCTAssertEqual(
            String(decoding: result.diagnostics, as: UTF8.self),
            "{\"event\":\"stats\",\"tokens\":3}\n\rGenerating (1/4)"
        )
        _ = splitter.consume(Data("{\"event\":\"progress\"".utf8))
        XCTAssertEqual(String(decoding: splitter.finish(), as: UTF8.self), "{\"event\":\"progress\"")
    }

    func testRunProgressReportsAFractionOnlyForMultiStepStages() {
        let denoising = WorkflowCommandProgress(stage: "denoising", step: 4, totalSteps: 16).runProgress
        XCTAssertEqual(denoising.phase, "denoising")
        XCTAssertEqual(denoising.current, 4)
        XCTAssertEqual(denoising.total, 16)
        XCTAssertEqual(denoising.fraction, 0.25)

        for total in [0, 1] {
            let loading = WorkflowCommandProgress(stage: "loadingEncoder", step: 0, totalSteps: total).runProgress
            XCTAssertEqual(loading.phase, "loadingEncoder")
            XCTAssertNil(loading.total)
            XCTAssertNil(loading.fraction)
        }
        XCTAssertEqual(WorkflowCommandProgress(stage: "denoising", step: 9, totalSteps: 4).runProgress.fraction, 1)
    }

    func testThrottleKeepsPhaseChangesAndEndsButLimitsSteps() {
        var throttle = WorkflowProgressThrottle(interval: 1)
        let start = Date(timeIntervalSince1970: 0)
        func accepts(_ stage: String, _ step: Int, at seconds: TimeInterval) -> Bool {
            throttle.accepts(.init(stage: stage, step: step, totalSteps: 100), at: start.addingTimeInterval(seconds))
        }
        XCTAssertTrue(accepts("denoising", 0, at: 0))
        XCTAssertFalse(accepts("denoising", 1, at: 0.1))
        XCTAssertTrue(accepts("denoising", 2, at: 1.2))
        XCTAssertTrue(accepts("decoding", 0, at: 1.3))
        XCTAssertTrue(accepts("decoding", 100, at: 1.4))
        XCTAssertFalse(accepts("decoding", 100, at: 9))
    }

    func testThrottleRecordsLongSequencesInVisibleSteps() {
        var throttle = WorkflowProgressThrottle()
        let start = Date(timeIntervalSince1970: 0)
        // A 4,096-token score at 10 tokens a second.
        let recorded = (0..<200).filter { token in
            throttle.accepts(
                .init(stage: "score", step: token, totalSteps: 4_096), at: start.addingTimeInterval(Double(token) / 10)
            )
        }
        XCTAssertEqual(Array(recorded.prefix(4)), [0, 20, 40, 60])
        XCTAssertEqual(recorded.count, 10)
    }

    func testGenerationNodesRequestProgressWithoutChangingPreflight() throws {
        let root = try temporaryDirectory()
        let nodes: [(kind: String, field: String)] = [
            ("image.generate", "prompt"), ("video.generate", "prompt"), ("music.generate", "prompt"),
            ("sfx.generate", "prompt"), ("speech.synthesize", "text"),
        ]
        for (kind, field) in nodes {
            let arguments: [String: WorkflowValue] = [field: .string("fixture")]
            let invocation = try WorkflowNodeCommandBuilder.invocation(
                node: WorkflowNode(id: "make", kind: kind, arguments: arguments, dependsOn: nil),
                arguments: arguments,
                nodeDirectory: root
            )
            XCTAssertTrue(invocation.streamsProgress, kind)
            XCTAssertEqual(invocation.runArguments.last, "--progress-json", kind)
            XCTAssertFalse(invocation.preflightArguments.contains("--progress-json"), kind)
        }
    }

    func testRunRecordsProgressInOrderForOneNode() throws {
        let events = try run(parallel: 1)
        let make = events.filter { $0.nodeID == "first" }.map(\.type)
        let started = try XCTUnwrap(make.firstIndex(of: "node_started"))
        let finished = try XCTUnwrap(make.firstIndex(of: "node_finished"))
        XCTAssertTrue(make[started...finished].contains("node_progress"))
        XCTAssertEqual(events.map(\.sequence), Array(0..<events.count))
    }

    func testParallelNodesRecordProgressWhileTheyRun() throws {
        let events = try run(parallel: 2)
        XCTAssertEqual(Set(events.filter { $0.type == "node_progress" }.compactMap(\.nodeID)), ["first", "second"])
        let lastProgress = try XCTUnwrap(events.lastIndex { $0.type == "node_progress" })
        let firstFinish = try XCTUnwrap(events.firstIndex { $0.type == "node_finished" })
        XCTAssertLessThan(lastProgress, firstFinish)
        XCTAssertEqual(events.map(\.sequence), Array(0..<events.count))
    }

    func testFailedProgressWriteStopsEveryNodeBeforeTheRunEnds() throws {
        let root = try temporaryDirectory()
        let directory = root.appendingPathComponent("run")
        let runner = UnwritableLogProcessRunner(eventLog: directory.appendingPathComponent("events.jsonl"))
        XCTAssertThrowsError(try execute(parallel: 2, root: root, directory: directory, processRunner: runner))
        XCTAssertEqual(runner.started, 2)
        XCTAssertEqual(runner.stopped, 2)
    }

    private func run(parallel: Int) throws -> [GraphRunEvent] {
        let root = try temporaryDirectory()
        let directory = root.appendingPathComponent("run")
        let outcome = try execute(
            parallel: parallel, root: root, directory: directory, processRunner: ProgressWorkflowProcessRunner()
        )
        XCTAssertEqual(outcome.state, .finished)
        return try String(contentsOf: directory.appendingPathComponent("events.jsonl"), encoding: .utf8)
            .split(separator: "\n")
            .map { try WorkflowBundleCodec.decoder().decode(GraphRunEvent.self, from: Data($0.utf8)) }
    }

    private func execute(
        parallel: Int, root: URL, directory: URL, processRunner: any WorkflowProcessRunning
    ) throws -> WorkflowRunOutcome {
        let graph = try JSONDecoder().decode(WorkflowGraphDocument.self, from: Data("""
        {"schema_version":1,"kind":"mere.run/workflow-graph","name":"progress",
         "execution":{"max_parallel_nodes":\(parallel)},"inputs":{},
         "nodes":[
          {"id":"first","kind":"image.generate","arguments":{"prompt":"fixture","model":"image-zimage-nano"}},
          {"id":"second","kind":"image.generate","arguments":{"prompt":"fixture","model":"image-zimage-nano"}}],
         "outputs":{}}
        """.utf8))
        let bundle = try WorkflowBundleMaterializer(
            graph: graph, suppliedInputs: .init(values: [:]),
            destination: root.appendingPathComponent("bundle"), seed: { 42 }
        ).materialize()
        return try WorkflowRunner(
            bundleDirectory: bundle.directory, runDirectory: directory,
            processRunner: processRunner,
            cacheDirectory: root.appendingPathComponent("cache")
        ).execute()
    }

    private func temporaryDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        return root
    }
}

/// Writes a tiny PNG where the node expects its image and reports two steps.
private struct ProgressWorkflowProcessRunner: WorkflowProcessRunning, WorkflowProgressProcessRunning {
    private static let png = Data(base64Encoded:
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

    func run(arguments: [String], currentDirectory: URL) throws -> WorkflowProcessResult {
        WorkflowProcessResult(status: 0, stdout: "{}")
    }

    func run(
        executable: URL, arguments: [String], currentDirectory: URL,
        timeoutSeconds: Int?, progressHandler: @escaping (WorkflowCommandProgress) throws -> Void,
        isCancelled: () -> Bool
    ) throws -> WorkflowProcessResult {
        try progressHandler(.init(stage: "denoising", step: 1, totalSteps: 2))
        try progressHandler(.init(stage: "denoising", step: 2, totalSteps: 2))
        let index = try XCTUnwrap(arguments.firstIndex(of: "--output"))
        let output = URL(fileURLWithPath: arguments[index + 1])
        try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
        try XCTUnwrap(Self.png).write(to: output)
        return WorkflowProcessResult(status: 0, stdout: "")
    }
}

/// Makes the event log read-only once both nodes run, then runs until it is cancelled.
private final class UnwritableLogProcessRunner: WorkflowProcessRunning, WorkflowProgressProcessRunning, @unchecked Sendable {
    private let eventLog: URL
    private let lock = NSLock()
    private var startedCount = 0
    private var stoppedCount = 0

    init(eventLog: URL) {
        self.eventLog = eventLog
    }

    var started: Int { lock.withLock { startedCount } }
    var stopped: Int { lock.withLock { stoppedCount } }

    func run(arguments: [String], currentDirectory: URL) throws -> WorkflowProcessResult {
        WorkflowProcessResult(status: 0, stdout: "{}")
    }

    func run(
        executable: URL, arguments: [String], currentDirectory: URL,
        timeoutSeconds: Int?, progressHandler: @escaping (WorkflowCommandProgress) throws -> Void,
        isCancelled: () -> Bool
    ) throws -> WorkflowProcessResult {
        lock.withLock { startedCount += 1 }
        let deadline = Date().addingTimeInterval(10)
        while started < 2, Date() < deadline { Thread.sleep(forTimeInterval: 0.005) }
        try FileManager.default.setAttributes([.posixPermissions: 0o400], ofItemAtPath: eventLog.path)
        try progressHandler(.init(stage: "denoising", step: 1, totalSteps: 2))
        while Date() < deadline {
            if isCancelled() {
                lock.withLock { stoppedCount += 1 }
                throw WorkflowCancellationError()
            }
            Thread.sleep(forTimeInterval: 0.005)
        }
        return WorkflowProcessResult(status: 1, stdout: "")
    }
}
