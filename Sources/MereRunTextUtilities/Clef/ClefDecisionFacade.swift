import MereRunCore
#if !os(iOS)
import Foundation

/// Select the checkpoint's native thinker; Qwen3.5/Qwen4 and Omni retain distinct media/attention policies.
public final class ClefDecisionOperation {
    private enum Runtime {
        case qwen(ClefQwenDecisionOperation)
        case omni(ClefOmniDecisionOperation)
    }
    private let runtime: Runtime
    public let modelID: String

    public init(root: URL, modelID: String = ClefCatalog.modelID) throws {
        self.modelID = modelID
        if try ClefCatalog.isOmni(root: root) {
            runtime = .omni(try ClefOmniDecisionOperation(root: root, modelID: modelID))
        } else { runtime = .qwen(try ClefQwenDecisionOperation(root: root, modelID: modelID)) }
    }

    public func prepare(_ request: ClefDecisionRequest) throws -> ClefDecisionPlan {
        switch runtime {
        case .qwen(let operation): try operation.prepare(request)
        case .omni(let operation): try operation.prepare(request)
        }
    }

    public func predict(_ request: ClefDecisionRequest) throws -> ClefDecisionResponse {
        switch runtime {
        case .qwen(let operation): try operation.predict(request)
        case .omni(let operation): try operation.predict(request)
        }
    }

    public func unload() {
        switch runtime {
        case .qwen(let operation): operation.unload()
        case .omni(let operation): operation.unload()
        }
    }
}
#endif
