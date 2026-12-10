#if os(macOS) && arch(arm64)
import Darwin
import Foundation
import MereRunCore

final class MagentaNativeLibrary {
    private let handle: UnsafeMutableRawPointer

    init(_ runtime: MagentaRuntime, modelID: String? = nil) throws {
        let url = try runtime.verifiedLibrary(modelID: modelID)
        // MLX retains process-wide Metal objects even after an engine stops.
        guard let handle = dlopen(url.path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST | RTLD_NODELETE) else {
            throw Failure.load(dlerror().map { String(cString: $0) } ?? url.path)
        }
        self.handle = handle
    }

    deinit {
        dlclose(handle)
    }

    func symbol<Function>(_ name: String) throws -> Function {
        guard let address = dlsym(handle, name) else { throw Failure.symbol(name) }
        return unsafeBitCast(address, to: Function.self)
    }

    private enum Failure: LocalizedError {
        case load(String)
        case symbol(String)

        var errorDescription: String? {
            switch self {
            case .load(let details): "Could not load the Magenta runtime. \(details)"
            case .symbol(let name): "The Magenta runtime is missing native function \(name)."
            }
        }
    }
}
#endif
