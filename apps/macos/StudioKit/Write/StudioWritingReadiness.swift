import Foundation

/// What stands between the Write page and its first continuation.
package enum StudioWritingReadiness: Equatable, Sendable {
    case ready
    /// The model is not on this Mac.
    case notInstalled
    /// No server answers; Studio can start one.
    case serverStopped
    case serverStarting
    /// A server answers but does not offer the model, as when someone else's server runs without it.
    case modelUnavailable

    /// Readiness from the model inventory and the local server. A running server loads any
    /// installed model on demand, so the server's options need not name it.
    package static func evaluate(modelID: String, installed: Bool?, serverStarting: Bool, serverReachable: Bool,
                                 servedModelIDs: [String]?) -> Self {
        if installed == false { return .notInstalled }
        if serverStarting { return .serverStarting }
        guard serverReachable else { return .serverStopped }
        if let servedModelIDs, !servedModelIDs.contains(modelID) { return .modelUnavailable }
        return .ready
    }

    package var message: String? {
        switch self {
        case .ready: return nil
        case .notInstalled: return "Inkling 2 Mini Base is not installed. It needs about 19.6 GB of disk and 32 GB of memory."
        case .serverStopped: return "The local server is not running. Write sends continuations to it."
        case .serverStarting: return "The local server is starting."
        case .modelUnavailable: return "The server that is running does not offer Inkling 2 Mini Base."
        }
    }
}
