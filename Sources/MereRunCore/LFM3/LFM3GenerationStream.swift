import Foundation

/// Only confirmed token IDs reach this buffer. Keep incomplete UTF-8 and a
/// possible stop-sequence prefix private until the next verified token.
struct LFM3GenerationStream {
    private let stops: [String]
    private let showThinking: Bool
    private let handler: (@Sendable (ChatProgress) -> Void)?
    private var pendingIDs = [Int]()
    private var pending = ""
    private var channels: NativeChatContentStream
    private let rawProgress: Bool
    var events: [ChatGenerationEvent] {
        channels.events.filter { event in
            if case .reasoning = event { return showThinking }
            return true
        }
    }
    private(set) var text = ""
    private(set) var matchedStop: String?

    init(showThinking: Bool, stops: [String], parseTools: Bool = false, handler: (@Sendable (ChatProgress) -> Void)?) {
        self.stops = TextGenerationStopSequences.merged(stops)
        self.showThinking = showThinking
        self.handler = handler
        channels = .init(initialReasoning: false, parseTools: parseTools)
        rawProgress = showThinking && !parseTools
    }

    mutating func append(_ id: Int, decode: ([Int]) -> String) -> Bool {
        if text.isEmpty, showThinking { send("<think>") }
        pendingIDs.append(id)
        let fragment = decode(pendingIDs)
        if fragment.unicodeScalars.last?.value == 0xfffd { return true }
        pendingIDs.removeAll(keepingCapacity: true)
        accept(fragment)
        return matchedStop == nil
    }

    mutating func finish(decode: ([Int]) -> String) {
        if !pendingIDs.isEmpty { accept(decode(pendingIDs)) }
        send(matchedStop == nil ? pending : "", final: true)
        pending = ""
    }

    private mutating func accept(_ fragment: String) {
        guard !stops.isEmpty else { send(fragment); return }
        pending += fragment
        if let match = TextGenerationStopSequences.firstMatch(in: pending, sequences: stops) {
            send(String(pending[..<match.range.lowerBound]))
            matchedStop = match.sequence
            pending = ""
            return
        }
        let retained = stops.reduce(0) { current, stop in
            let count = min(pending.count, stop.count - 1)
            guard count > current else { return current }
            return stride(from: count, through: current + 1, by: -1)
                .first(where: { pending.hasSuffix(stop.prefix($0)) }) ?? current
        }
        send(String(pending.dropLast(retained)))
        pending = String(pending.suffix(retained))
    }

    private mutating func send(_ piece: String, final: Bool = false) {
        guard final || !piece.isEmpty else { return }
        text += piece
        // CLI consumers read message, while the OpenAI and native content
        // adapters receive separate reasoning and answer events.
        var raw = rawProgress && !piece.isEmpty ? piece : nil
        for event in channels.append(piece, final: final) {
            let value: String
            switch event {
            case .reasoning(let fragment) where showThinking: value = fragment
            case .text(let fragment): value = fragment
            default: continue
            }
            handler?(.init(stage: .generating, message: rawProgress ? raw : value, event: event))
            raw = nil
        }
        if let raw { handler?(.init(stage: .generating, message: raw)) }
    }
}
