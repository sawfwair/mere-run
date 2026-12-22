import Foundation
import MLX

#if os(macOS)
/// MLX's allocator is shared by sessions on the same device.
package enum Inkling2Allocator {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var users = 0
    nonisolated(unsafe) private static var originalLimit = 0

    package static func enter() {
        lock.withLock {
            if users == 0 {
                originalLimit = Memory.cacheLimit
                Memory.cacheLimit = min(originalLimit, 4 * 1_024 * 1_024 * 1_024)
            }
            users += 1
        }
    }

    package static func leave() {
        lock.withLock {
            users -= 1
            if users == 0 { Memory.cacheLimit = originalLimit }
        }
    }
}
#endif
