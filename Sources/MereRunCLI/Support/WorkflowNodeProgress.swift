import Foundation
import MereRunRelayKit

/// One `--progress-json` line written to stderr by a generation command, e.g.
/// `{"event":"progress","stage":"denoising","step":2,"total_steps":4}`.
struct WorkflowCommandProgress: Decodable, Equatable, Sendable {
    let stage: String
    let step: Int
    let totalSteps: Int

    private enum CodingKeys: String, CodingKey {
        case event
        case stage
        case step
        case totalSteps = "total_steps"
    }

    init(stage: String, step: Int, totalSteps: Int) {
        self.stage = stage
        self.step = step
        self.totalSteps = totalSteps
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        guard try container.decode(String.self, forKey: .event) == "progress" else {
            throw DecodingError.dataCorruptedError(
                forKey: .event, in: container, debugDescription: "Not a progress event."
            )
        }
        stage = try container.decode(String.self, forKey: .stage)
        step = try container.decode(Int.self, forKey: .step)
        totalSteps = try container.decode(Int.self, forKey: .totalSteps)
    }

    /// Nil for ordinary diagnostics, which stay on stderr.
    init?(line: Data) {
        guard line.first == UInt8(ascii: "{"),
              let decoded = try? JSONDecoder().decode(Self.self, from: line) else {
            return nil
        }
        self = decoded
    }

    /// `step` counts completed steps: it is 0-based while a stage runs and equals
    /// `total_steps` once the stage ends. A stage with one step or no known length
    /// reports only its phase, so readers show activity instead of a stuck 0%.
    var runProgress: GraphRunProgress {
        guard totalSteps > 1 else {
            return GraphRunProgress(phase: stage, current: nil, total: nil, fraction: nil, unit: nil)
        }
        let completed = min(max(step, 0), totalSteps)
        return GraphRunProgress(
            phase: stage,
            current: Double(completed),
            total: Double(totalSteps),
            fraction: Double(completed) / Double(totalSteps),
            unit: "steps"
        )
    }
}

/// Splits a child's stderr into progress events and ordinary diagnostics. Only
/// complete lines are classified, because pipe reads split lines anywhere.
struct WorkflowStderrProgressSplitter {
    private var pending = Data()

    /// Longest partial line held back while waiting for its newline.
    static let maximumPendingBytes = 4 * 1_024

    mutating func consume(_ data: Data) -> (diagnostics: Data, progress: [WorkflowCommandProgress]) {
        pending.append(data)
        var diagnostics = Data()
        var progress: [WorkflowCommandProgress] = []
        while let newline = pending.firstIndex(of: 0x0A) {
            let line = Data(pending[pending.startIndex..<newline])
            pending.removeSubrange(pending.startIndex...newline)
            if let event = WorkflowCommandProgress(line: line) {
                progress.append(event)
            } else {
                diagnostics.append(line)
                diagnostics.append(0x0A)
            }
        }
        // A partial line that cannot become a progress event is passed on at once,
        // so carriage-return progress bars keep updating.
        if let first = pending.first, first != UInt8(ascii: "{") || pending.count > Self.maximumPendingBytes {
            diagnostics.append(pending)
            pending = Data()
        }
        return (diagnostics, progress)
    }

    mutating func finish() -> Data {
        defer { pending = Data() }
        return pending
    }
}

/// Limits how often a node records progress, so a run's event log stays small
/// enough to reread while it grows. A new phase and the end of a phase always
/// pass. Visible steps pass at most once per interval; smaller ones, such as
/// single tokens of a long sequence, wait for the longer quiet interval.
struct WorkflowProgressThrottle {
    let interval: TimeInterval
    let quietInterval: TimeInterval
    private var recordedAt = Date.distantPast
    private var last: WorkflowCommandProgress?

    /// The smallest share of a phase worth recording on its own.
    private static let visibleSharesPerPhase = 200

    init(interval: TimeInterval = 0.25, quietInterval: TimeInterval = 2) {
        self.interval = interval
        self.quietInterval = quietInterval
    }

    mutating func accepts(_ progress: WorkflowCommandProgress, at time: Date) -> Bool {
        guard progress != last else { return false }
        if let last, last.stage == progress.stage {
            let finished = progress.totalSteps > 0 && progress.step >= progress.totalSteps
            let advance = abs(progress.step - last.step)
            let isVisible = progress.totalSteps > 1 && advance * Self.visibleSharesPerPhase >= progress.totalSteps
            let elapsed = time.timeIntervalSince(recordedAt)
            guard finished || elapsed >= (isVisible ? interval : quietInterval) else { return false }
        }
        recordedAt = time
        last = progress
        return true
    }
}

/// Carries progress from parallel node workers to the runner, which owns the
/// event sequence and is the only writer of run events.
final class WorkflowProgressQueue: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [(nodeID: String, progress: GraphRunProgress)] = []

    func append(nodeID: String, progress: GraphRunProgress) {
        lock.lock()
        defer { lock.unlock() }
        entries.append((nodeID, progress))
    }

    func drain() -> [(nodeID: String, progress: GraphRunProgress)] {
        lock.lock()
        defer { lock.unlock() }
        defer { entries = [] }
        return entries
    }
}
