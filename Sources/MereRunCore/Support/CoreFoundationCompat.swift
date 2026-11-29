import Foundation

#if os(Linux)
package typealias CFTimeInterval = TimeInterval

package func CFAbsoluteTimeGetCurrent() -> CFTimeInterval {
    Date().timeIntervalSinceReferenceDate
}
#endif
