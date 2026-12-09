import ArgumentParser
import Foundation
import MereRunMusic

final class MusicAccompanySteering: @unchecked Sendable {
    static let help = "Enter role <value>, temperature <value>, top-k <value>, "
        + "cfg-musiccoca <value>, cfg-audio <value>, cfg-role <value>, style-levels <value>, quit."

    private let lock = NSLock()
    private var controls: MagentaRT3.Controls
    private var finished = false

    init(controls: MagentaRT3.Controls) {
        self.controls = controls
    }

    func snapshot() -> MagentaRT3.Controls {
        lock.withLock { controls }
    }

    func shouldFinish() -> Bool {
        lock.withLock { finished }
    }

    func finish() {
        lock.withLock { finished = true }
    }

    func apply(_ line: String) throws {
        let tokens = line.split(whereSeparator: \.isWhitespace)
        if tokens.isEmpty { return }
        if tokens == ["quit"] {
            finish()
            return
        }
        guard tokens.count == 2 else { throw ValidationError(Self.help) }
        let value = tokens[1]
        var updated = snapshot()
        switch tokens[0] {
        case "role":
            guard let role = MagentaRT3.Role(rawValue: String(value)) else {
                throw ValidationError("Unknown accompaniment role '\(value)'.")
            }
            updated.role = role
        case "top-k", "style-levels":
            guard let number = Int(value) else { throw ValidationError("Expected an integer.") }
            if tokens[0] == "top-k" { updated.topK = number } else { updated.styleLevels = number }
        default:
            guard let number = Float(value) else { throw ValidationError(Self.help) }
            switch tokens[0] {
            case "temperature": updated.temperature = number
            case "cfg-musiccoca": updated.styleGuidance = number
            case "cfg-audio": updated.audioGuidance = number
            case "cfg-role": updated.roleGuidance = number
            default: throw ValidationError(Self.help)
            }
        }
        try updated.validate()
        lock.withLock { controls = updated }
    }
}
