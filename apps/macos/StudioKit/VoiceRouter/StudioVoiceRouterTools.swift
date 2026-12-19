import AppKit
import Foundation

/// Typed JSON value mirroring `ChatJSONValue` without importing `MereRunCore` into `StudioKit`.
package enum StudioVoiceJSONValue: Codable, Equatable, Sendable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: StudioVoiceJSONValue])
    case array([StudioVoiceJSONValue])
    case null

    package init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let bool = try? container.decode(Bool.self) {
            self = .bool(bool)
        } else if let number = try? container.decode(Double.self) {
            self = .number(number)
        } else if let string = try? container.decode(String.self) {
            self = .string(string)
        } else if let array = try? container.decode([StudioVoiceJSONValue].self) {
            self = .array(array)
        } else if let object = try? container.decode([String: StudioVoiceJSONValue].self) {
            self = .object(object)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported JSON value")
        }
    }

    package func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .object(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .null: try container.encodeNil()
        }
    }

    package var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    package var numberValue: Double? {
        if case .number(let value) = self { return value }
        return nil
    }

    package var objectValue: [String: StudioVoiceJSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }
}

/// OpenAI-compatible function tool schema passed to `mere.run speech route`.
package struct StudioVoiceToolSchema: Codable, Equatable, Sendable {
    package struct Function: Codable, Equatable, Sendable {
        package let name: String
        package let description: String?
        package let parameters: StudioVoiceJSONValue?

        package init(name: String, description: String?, parameters: StudioVoiceJSONValue?) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }
    }

    package let type: String
    package let function: Function

    package init(type: String = "function", function: Function) {
        self.type = type
        self.function = function
    }
}

/// Function call emitted or staged by `mere.run speech route`.
package struct StudioVoiceToolCall: Identifiable, Codable, Equatable, Sendable {
    package struct Function: Codable, Equatable, Sendable {
        package let name: String
        package let arguments: String

        package init(name: String, arguments: String) {
            self.name = name
            self.arguments = arguments
        }
    }

    package let id: String
    package let type: String
    package let function: Function

    package init(id: String, type: String = "function", function: Function) {
        self.id = id
        self.type = type
        self.function = function
    }
}

/// Mirrors `VoiceToolSession` in `mere.run speech route` for app-owned pending-action confirmation.
package struct StudioVoiceToolSessionState: Codable, Equatable, Sendable {
    package struct Pending: Codable, Equatable, Sendable {
        package let offeredAfterTurn: Int
        package let calls: [StudioVoiceToolCall]

        private enum CodingKeys: String, CodingKey {
            case offeredAfterTurn = "offered_after_turn"
            case calls
        }

        package init(offeredAfterTurn: Int, calls: [StudioVoiceToolCall]) {
            self.offeredAfterTurn = offeredAfterTurn
            self.calls = calls
        }
    }

    package var pending: Pending?
    package var firstReply: String?

    private enum CodingKeys: String, CodingKey {
        case pending
        case firstReply = "first_reply"
    }

    package init(pending: Pending? = nil, firstReply: String? = "native") {
        self.pending = pending
        self.firstReply = firstReply
    }
}

/// How Studio executes a confirmed or emitted voice tool call.
package enum StudioVoiceToolHandlerKind: String, Codable, Equatable, Sendable, CaseIterable {
    case builtInTime = "builtin_time"
    case builtInTimer = "builtin_timer"
    case builtInNote = "builtin_note"
    case builtInCalculate = "builtin_calculate"
    case builtInListModels = "builtin_list_models"
    case builtInOpenURL = "builtin_open_url"
    case localWebhook = "local_webhook"
    case simulated = "simulated"

    package var displayLabel: String {
        switch self {
        case .builtInTime: return "Built-in · Clock"
        case .builtInTimer: return "Built-in · Live Timer"
        case .builtInNote: return "Built-in · Local Note"
        case .builtInCalculate: return "Built-in · Calculator"
        case .builtInListModels: return "Built-in · Local Server"
        case .builtInOpenURL: return "Built-in · Browser (HTTPS)"
        case .localWebhook: return "Local HTTP Webhook"
        case .simulated: return "Simulated (Inspector)"
        }
    }

    package var isBuiltIn: Bool {
        self != .localWebhook && self != .simulated
    }
}

/// A configurable tool linked to the Voice Router workspace.
package struct StudioVoiceLinkedTool: Identifiable, Codable, Equatable, Sendable {
    package let id: UUID
    package var name: String
    package var description: String
    package var parametersJSON: String
    package var isEnabled: Bool
    package var handler: StudioVoiceToolHandlerKind
    package var webhookURL: String?

    package init(
        id: UUID = UUID(),
        name: String,
        description: String,
        parametersJSON: String,
        isEnabled: Bool = true,
        handler: StudioVoiceToolHandlerKind,
        webhookURL: String? = nil
    ) {
        self.id = id
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
        self.isEnabled = isEnabled
        self.handler = handler
        self.webhookURL = webhookURL
    }

    package func toOpenAITool() -> StudioVoiceToolSchema? {
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedName.isEmpty else { return nil }
        let params: StudioVoiceJSONValue?
        let trimmedParams = parametersJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedParams.isEmpty {
            params = .object([
                "type": .string("object"),
                "properties": .object([:]),
                "additionalProperties": .bool(false),
            ])
        } else if let decoded = try? JSONDecoder().decode(StudioVoiceJSONValue.self, from: Data(trimmedParams.utf8)) {
            params = decoded
        } else {
            return nil
        }
        return StudioVoiceToolSchema(
            function: .init(
                name: trimmedName,
                description: description.trimmingCharacters(in: .whitespacesAndNewlines),
                parameters: params
            )
        )
    }

    package static func builtInDefaults() -> [StudioVoiceLinkedTool] {
        [
            StudioVoiceLinkedTool(
                id: UUID(uuidString: "A1000000-0000-4000-8000-000000000001") ?? UUID(),
                name: "get_current_time",
                description: "Get the current local date, time, day of week, and timezone on this Mac.",
                parametersJSON: """
                {"type":"object","properties":{},"additionalProperties":false}
                """,
                isEnabled: true,
                handler: .builtInTime
            ),
            StudioVoiceLinkedTool(
                id: UUID(uuidString: "A1000000-0000-4000-8000-000000000002") ?? UUID(),
                name: "set_timer",
                description: "Start a live countdown timer in Studio for a duration in seconds and an optional label.",
                parametersJSON: """
                {
                  "type": "object",
                  "properties": {
                    "duration_seconds": {
                      "type": "integer",
                      "description": "Duration of the timer in seconds (for example 180 for 3 minutes)."
                    },
                    "label": {
                      "type": "string",
                      "description": "Short label for what the timer is for (for example pasta or tea)."
                    }
                  },
                  "required": ["duration_seconds"],
                  "additionalProperties": false
                }
                """,
                isEnabled: true,
                handler: .builtInTimer
            ),
            StudioVoiceLinkedTool(
                id: UUID(uuidString: "A1000000-0000-4000-8000-000000000003") ?? UUID(),
                name: "create_note",
                description: "Save a local Markdown note with a title and body text.",
                parametersJSON: """
                {
                  "type": "object",
                  "properties": {
                    "title": {"type": "string", "description": "Short title for the note."},
                    "body": {"type": "string", "description": "Note content to save."}
                  },
                  "required": ["title", "body"],
                  "additionalProperties": false
                }
                """,
                isEnabled: true,
                handler: .builtInNote
            ),
            StudioVoiceLinkedTool(
                id: UUID(uuidString: "A1000000-0000-4000-8000-000000000004") ?? UUID(),
                name: "run_calculation",
                description: "Evaluate a mathematical arithmetic expression accurately (supports +, -, *, /, parentheses).",
                parametersJSON: """
                {
                  "type": "object",
                  "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression, e.g. (42.5 * 3) + 18."}
                  },
                  "required": ["expression"],
                  "additionalProperties": false
                }
                """,
                isEnabled: true,
                handler: .builtInCalculate
            ),
            StudioVoiceLinkedTool(
                id: UUID(uuidString: "A1000000-0000-4000-8000-000000000005") ?? UUID(),
                name: "list_loaded_models",
                description: "List the local models currently served by this Mac's mere.run API server.",
                parametersJSON: """
                {"type":"object","properties":{},"additionalProperties":false}
                """,
                isEnabled: true,
                handler: .builtInListModels
            ),
            StudioVoiceLinkedTool(
                id: UUID(uuidString: "A1000000-0000-4000-8000-000000000006") ?? UUID(),
                name: "open_url",
                description: "Open an HTTPS web page in the default browser on this Mac.",
                parametersJSON: """
                {
                  "type": "object",
                  "properties": {
                    "url": {"type": "string", "description": "Full https:// URL to open."}
                  },
                  "required": ["url"],
                  "additionalProperties": false
                }
                """,
                isEnabled: false,
                handler: .builtInOpenURL
            ),
        ]
    }
}

/// Recorded result of executing one released tool call in the Voice Router thread.
package struct StudioVoiceToolExecutionRecord: Identifiable, Codable, Equatable, Sendable {
    package let id: String
    package let toolName: String
    package let argumentsJSON: String
    package let output: String
    package let succeeded: Bool
    package let artifactPath: String?
    package let executedAt: Date

    package init(
        id: String,
        toolName: String,
        argumentsJSON: String,
        output: String,
        succeeded: Bool,
        artifactPath: String? = nil,
        executedAt: Date = Date()
    ) {
        self.id = id
        self.toolName = toolName
        self.argumentsJSON = argumentsJSON
        self.output = output
        self.succeeded = succeeded
        self.artifactPath = artifactPath
        self.executedAt = executedAt
    }
}

/// Live countdown timer started by the built-in `set_timer` voice tool.
package struct StudioVoiceActiveTimer: Identifiable, Equatable, Sendable {
    package let id: UUID
    package let label: String
    package let durationSeconds: Int
    package let endsAt: Date

    package init(id: UUID = UUID(), label: String, durationSeconds: Int, endsAt: Date) {
        self.id = id
        self.label = label
        self.durationSeconds = durationSeconds
        self.endsAt = endsAt
    }

    package func remainingSeconds(at now: Date = Date()) -> Int {
        max(0, Int(ceil(endsAt.timeIntervalSince(now))))
    }
}

/// Executes confirmed or auto-emitted tool calls locally inside macOS Studio.
package enum StudioVoiceToolExecutor {
    package struct Context: Sendable {
        package let compactEndpoint: String
        package let apiKey: String?
        package let notesDirectory: URL
        package let onStartTimer: @MainActor @Sendable (_ label: String, _ durationSeconds: Int) -> Void

        package init(
            compactEndpoint: String,
            apiKey: String?,
            notesDirectory: URL,
            onStartTimer: @MainActor @Sendable @escaping (_ label: String, _ durationSeconds: Int) -> Void
        ) {
            self.compactEndpoint = compactEndpoint
            self.apiKey = apiKey
            self.notesDirectory = notesDirectory
            self.onStartTimer = onStartTimer
        }
    }

    package static func execute(
        call: StudioVoiceToolCall,
        tools: [StudioVoiceLinkedTool],
        context: Context
    ) async -> StudioVoiceToolExecutionRecord {
        let name = call.function.name
        let rawArgs = call.function.arguments
        let parsed = (try? JSONDecoder().decode(StudioVoiceJSONValue.self, from: Data(rawArgs.utf8)))?.objectValue ?? [:]

        guard let tool = tools.first(where: { $0.name == name }) else {
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: name,
                argumentsJSON: rawArgs,
                output: "No registered handler for tool '\(name)'.",
                succeeded: false
            )
        }

        switch tool.handler {
        case .builtInTime:
            let formatter = DateFormatter()
            formatter.dateStyle = .full
            formatter.timeStyle = .medium
            let tz = TimeZone.current.localizedName(for: .shortStandard, locale: .current) ?? TimeZone.current.identifier
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: name,
                argumentsJSON: rawArgs,
                output: "\(formatter.string(from: Date())) (\(tz))",
                succeeded: true
            )

        case .builtInTimer:
            let seconds = max(1, Int(parsed["duration_seconds"]?.numberValue ?? 60))
            let label = parsed["label"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines)
            let displayLabel = (label?.isEmpty == false ? label : nil) ?? "Voice timer"
            await context.onStartTimer(displayLabel, seconds)
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: name,
                argumentsJSON: rawArgs,
                output: "Started \(formatDuration(seconds)) timer for \"\(displayLabel)\".",
                succeeded: true
            )

        case .builtInNote:
            let title = parsed["title"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "Voice Note"
            let body = parsed["body"]?.stringValue ?? ""
            return writeNote(callID: call.id, toolName: name, rawArgs: rawArgs, title: title, body: body, directory: context.notesDirectory)

        case .builtInCalculate:
            let expression = parsed["expression"]?.stringValue ?? ""
            return evaluateCalculation(callID: call.id, toolName: name, rawArgs: rawArgs, expression: expression)

        case .builtInListModels:
            return await fetchLoadedModels(callID: call.id, toolName: name, rawArgs: rawArgs, endpoint: context.compactEndpoint, apiKey: context.apiKey)

        case .builtInOpenURL:
            let rawURL = parsed["url"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard let url = URL(string: rawURL), url.scheme?.lowercased() == "https", url.host != nil else {
                return StudioVoiceToolExecutionRecord(
                    id: call.id,
                    toolName: name,
                    argumentsJSON: rawArgs,
                    output: "Blocked URL: only valid https:// URLs are allowed.",
                    succeeded: false
                )
            }
            let opened = await MainActor.run { NSWorkspace.shared.open(url) }
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: name,
                argumentsJSON: rawArgs,
                output: opened ? "Opened \(url.absoluteString) in default browser." : "Could not open \(url.absoluteString).",
                succeeded: opened
            )

        case .localWebhook:
            return await invokeLocalWebhook(call: call, webhookURL: tool.webhookURL ?? "")

        case .simulated:
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: name,
                argumentsJSON: rawArgs,
                output: "Simulated execution succeeded with validated arguments: \(rawArgs)",
                succeeded: true
            )
        }
    }

    private static func writeNote(
        callID: String,
        toolName: String,
        rawArgs: String,
        title: String,
        body: String,
        directory: URL
    ) -> StudioVoiceToolExecutionRecord {
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let slug = title
                .lowercased()
                .map { $0.isLetter || $0.isNumber ? $0 : "-" }
                .reduce(into: "") { acc, ch in
                    if ch == "-", acc.last == "-" { return }
                    acc.append(ch)
                }
                .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
            let safeSlug = slug.isEmpty ? "voice-note" : String(slug.prefix(48))
            let stamp = Int(Date().timeIntervalSince1970)
            let url = directory.appendingPathComponent("\(safeSlug)-\(stamp).md")
            let markdown = "# \(title)\n\n\(body)\n"
            try markdown.write(to: url, atomically: true, encoding: .utf8)
            return StudioVoiceToolExecutionRecord(
                id: callID,
                toolName: toolName,
                argumentsJSON: rawArgs,
                output: "Saved note \"\(title)\" to \(url.lastPathComponent).",
                succeeded: true,
                artifactPath: url.path
            )
        } catch {
            return StudioVoiceToolExecutionRecord(
                id: callID,
                toolName: toolName,
                argumentsJSON: rawArgs,
                output: "Failed to save note: \(error.localizedDescription)",
                succeeded: false
            )
        }
    }

    private static func evaluateCalculation(
        callID: String,
        toolName: String,
        rawArgs: String,
        expression: String
    ) -> StudioVoiceToolExecutionRecord {
        let trimmed = expression.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = ArithmeticParser.evaluate(trimmed), value.isFinite else {
            return StudioVoiceToolExecutionRecord(
                id: callID,
                toolName: toolName,
                argumentsJSON: rawArgs,
                output: "Could not evaluate '\(trimmed)'.",
                succeeded: false
            )
        }
        let formatted = NumberFormatter.localizedString(from: NSNumber(value: value), number: .decimal)
        return StudioVoiceToolExecutionRecord(
            id: callID,
            toolName: toolName,
            argumentsJSON: rawArgs,
            output: "\(trimmed) = \(formatted)",
            succeeded: true
        )
    }

    private struct ArithmeticParser {
        private let chars: [Character]
        private var index = 0

        static func evaluate(_ input: String) -> Double? {
            var parser = ArithmeticParser(chars: Array(input))
            guard let value = parser.parseExpression() else { return nil }
            parser.skipWhitespace()
            return parser.index == parser.chars.count ? value : nil
        }

        private mutating func skipWhitespace() {
            while index < chars.count, chars[index].isWhitespace { index += 1 }
        }

        private mutating func parseExpression() -> Double? {
            guard var lhs = parseTerm() else { return nil }
            while true {
                skipWhitespace()
                guard index < chars.count else { break }
                let op = chars[index]
                guard op == "+" || op == "-" else { break }
                index += 1
                guard let rhs = parseTerm() else { return nil }
                lhs = op == "+" ? lhs + rhs : lhs - rhs
            }
            return lhs
        }

        private mutating func parseTerm() -> Double? {
            guard var lhs = parseFactor() else { return nil }
            while true {
                skipWhitespace()
                guard index < chars.count else { break }
                let op = chars[index]
                guard op == "*" || op == "/" else { break }
                index += 1
                guard let rhs = parseFactor() else { return nil }
                if op == "/" {
                    guard rhs != 0 else { return nil }
                    lhs /= rhs
                } else {
                    lhs *= rhs
                }
            }
            return lhs
        }

        private mutating func parseFactor() -> Double? {
            skipWhitespace()
            guard index < chars.count else { return nil }
            if chars[index] == "-" {
                index += 1
                return parseFactor().map { -$0 }
            }
            if chars[index] == "+" {
                index += 1
                return parseFactor()
            }
            if chars[index] == "(" {
                index += 1
                guard let inner = parseExpression() else { return nil }
                skipWhitespace()
                guard index < chars.count, chars[index] == ")" else { return nil }
                index += 1
                return inner
            }
            let start = index
            var sawDot = false
            while index < chars.count {
                let ch = chars[index]
                if ch.isNumber {
                    index += 1
                } else if ch == ".", !sawDot {
                    sawDot = true
                    index += 1
                } else {
                    break
                }
            }
            guard index > start else { return nil }
            return Double(String(chars[start..<index]))
        }
    }

    private struct ModelsEnvelope: Decodable {
        struct ModelItem: Decodable { let id: String }
        let data: [ModelItem]
    }

    private static func fetchLoadedModels(
        callID: String,
        toolName: String,
        rawArgs: String,
        endpoint: String,
        apiKey: String?
    ) async -> StudioVoiceToolExecutionRecord {
        guard let base = URL(string: endpoint),
              let url = URL(string: "/v1/models", relativeTo: base) else {
            return StudioVoiceToolExecutionRecord(
                id: callID,
                toolName: toolName,
                argumentsJSON: rawArgs,
                output: "Invalid local server endpoint: \(endpoint)",
                succeeded: false
            )
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 10
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                return StudioVoiceToolExecutionRecord(
                    id: callID,
                    toolName: toolName,
                    argumentsJSON: rawArgs,
                    output: "Local server returned an error for /v1/models.",
                    succeeded: false
                )
            }
            let decoded = try JSONDecoder().decode(ModelsEnvelope.self, from: data)
            let ids = decoded.data.map(\.id)
            let summary = ids.isEmpty ? "No models reported by local server." : ids.joined(separator: ", ")
            return StudioVoiceToolExecutionRecord(
                id: callID,
                toolName: toolName,
                argumentsJSON: rawArgs,
                output: summary,
                succeeded: true
            )
        } catch {
            return StudioVoiceToolExecutionRecord(
                id: callID,
                toolName: toolName,
                argumentsJSON: rawArgs,
                output: "Could not reach \(url.absoluteString): \(error.localizedDescription)",
                succeeded: false
            )
        }
    }

    private struct WebhookPayload: Encodable {
        let callID: String
        let tool: String
        let arguments: StudioVoiceJSONValue

        private enum CodingKeys: String, CodingKey {
            case callID = "call_id"
            case tool
            case arguments
        }
    }

    private static func invokeLocalWebhook(
        call: StudioVoiceToolCall,
        webhookURL: String
    ) async -> StudioVoiceToolExecutionRecord {
        let trimmed = webhookURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed),
              let host = url.host?.lowercased(),
              ["127.0.0.1", "localhost", "::1"].contains(host),
              ["http", "https"].contains(url.scheme?.lowercased() ?? "") else {
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: call.function.name,
                argumentsJSON: call.function.arguments,
                output: "Blocked webhook: custom voice tool webhooks must target localhost / 127.0.0.1.",
                succeeded: false
            )
        }
        let parsedArgs = (try? JSONDecoder().decode(StudioVoiceJSONValue.self, from: Data(call.function.arguments.utf8)))
            ?? .string(call.function.arguments)
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 15
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONEncoder().encode(
            WebhookPayload(callID: call.id, tool: call.function.name, arguments: parsedArgs)
        )
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            let ok = (200..<300).contains(status)
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: call.function.name,
                argumentsJSON: call.function.arguments,
                output: body.isEmpty ? "HTTP \(status)" : body,
                succeeded: ok
            )
        } catch {
            return StudioVoiceToolExecutionRecord(
                id: call.id,
                toolName: call.function.name,
                argumentsJSON: call.function.arguments,
                output: "Webhook failed: \(error.localizedDescription)",
                succeeded: false
            )
        }
    }

    package static func formatDuration(_ seconds: Int) -> String {
        let mins = seconds / 60
        let secs = seconds % 60
        if mins == 0 { return "\(secs)s" }
        if secs == 0 { return "\(mins)m" }
        return "\(mins)m \(secs)s"
    }
}
