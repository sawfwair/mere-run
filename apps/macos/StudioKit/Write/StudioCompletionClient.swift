import Foundation

/// The body of a streamed `/v1/completions` request to the local server.
package struct StudioCompletionRequest: Encodable, Equatable, Sendable {
    package var model: String
    package var prompt: String
    package var max_tokens: Int
    package var temperature: Double
    package var top_p: Double
    package var min_p: Double
    package var n: Int
    package var stream = true
    /// Runners-up to report per token.
    package var logprobs: Int
    package var mere_stop_mode: String
    package var mere_fork_entropy: Double
    package var mere_loop_passes: Int?
    package var mere_pass_logprobs: Int?

    /// Runners-up the click-to-fork popover lists.
    package static let alternatives = 8
    /// Runners-up recorded from each earlier loop pass.
    package static let passAlternatives = 5

    package init(model: String, prompt: String, sampling: StudioWritingSampling) {
        self.model = model
        self.prompt = prompt
        max_tokens = sampling.maxTokens
        temperature = sampling.temperature
        top_p = sampling.topP
        min_p = sampling.minP
        n = sampling.branches
        logprobs = Self.alternatives
        mere_stop_mode = sampling.stopMode.rawValue
        mere_fork_entropy = sampling.forkEntropy
        mere_loop_passes = sampling.loopPasses
        mere_pass_logprobs = sampling.recordsPasses ? Self.passAlternatives : nil
    }
}

package enum StudioCompletionEvent: Equatable, Sendable {
    case token(choice: Int, StudioWritingToken)
    case finished(choice: Int, reason: String)
}

package struct StudioCompletionError: Error, LocalizedError, Equatable {
    package let message: String
    package init(_ message: String) { self.message = message }
    package var errorDescription: String? { message }
}

/// Reads the server's SSE lines into events. One `data:` line can carry several choices.
package enum StudioCompletionStreamParser {
    private struct Chunk: Decodable {
        struct Choice: Decodable {
            let index: Int
            let text: String
            let logprobs: Logprobs?
            let finish_reason: String?
        }
        struct Logprobs: Decodable {
            let mere_tokens: [Detail]
        }
        struct Detail: Decodable {
            let token_id: Int
            let text: String
            let logprob: Double?
            let entropy: Double?
            let top_logprobs: [Alternative]?
            let passes: [Pass]?
        }
        struct Alternative: Decodable {
            let token_id: Int
            let token: String
            let logprob: Double
        }
        struct Pass: Decodable {
            let pass: Int
            let logprob: Double
            let entropy: Double
            let top_logprobs: [Alternative]
        }
        let choices: [Choice]?
        let error: ServerError?
    }

    private struct ServerError: Decodable {
        let message: String
    }

    private struct ErrorBody: Decodable {
        let error: ServerError
    }

    /// The events on one line, or nil for the end of the stream. Comments and blank lines carry none.
    package static func events(fromLine line: String) throws -> [StudioCompletionEvent]? {
        guard line.hasPrefix("data:") else { return [] }
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { return nil }
        let chunk = try JSONDecoder().decode(Chunk.self, from: Data(payload.utf8))
        if let error = chunk.error { throw StudioCompletionError(error.message) }
        return (chunk.choices ?? []).flatMap { choice -> [StudioCompletionEvent] in
            if let reason = choice.finish_reason { return [.finished(choice: choice.index, reason: reason)] }
            let details = choice.logprobs?.mere_tokens ?? []
            if details.isEmpty {
                return [.token(choice: choice.index, StudioWritingToken(tokenID: -1, text: choice.text))]
            }
            return details.map { detail in
                func alternatives(_ list: [Chunk.Alternative]?) -> [StudioWritingAlternative] {
                    (list ?? []).map { StudioWritingAlternative(tokenID: $0.token_id, text: $0.token, logprob: $0.logprob) }
                }
                return .token(choice: choice.index, StudioWritingToken(
                    tokenID: detail.token_id, text: detail.text, logprob: detail.logprob, entropy: detail.entropy,
                    alternatives: alternatives(detail.top_logprobs),
                    passes: detail.passes?.map {
                        StudioWritingPassView(pass: $0.pass, logprob: $0.logprob, entropy: $0.entropy,
                                              alternatives: alternatives($0.top_logprobs))
                    }))
            }
        }
    }

    /// The server's message in an error response body, or a generic one with the status.
    package static func message(fromErrorBody data: Data, status: Int) -> String {
        if let body = try? JSONDecoder().decode(ErrorBody.self, from: data) { return body.error.message }
        return "The local server answered with HTTP \(status)."
    }
}

package protocol StudioCompletionStreaming: Sendable {
    func stream(_ request: StudioCompletionRequest, url: URL, authorization: String?) -> AsyncThrowingStream<StudioCompletionEvent, Error>
}

/// Streams continuations from the local server's `/v1/completions`. Cancelling the consuming task
/// closes the connection, and the server stops decoding.
package struct StudioCompletionClient: StudioCompletionStreaming {
    private let session: URLSession

    package init(session: URLSession = .shared) {
        self.session = session
    }

    package func stream(_ request: StudioCompletionRequest, url: URL, authorization: String?) -> AsyncThrowingStream<StudioCompletionEvent, Error> {
        let session = session
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var urlRequest = URLRequest(url: url)
                    urlRequest.httpMethod = "POST"
                    urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    urlRequest.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    if let authorization { urlRequest.setValue(authorization, forHTTPHeaderField: "Authorization") }
                    urlRequest.httpBody = try JSONEncoder().encode(request)
                    urlRequest.timeoutInterval = 600
                    let (bytes, response) = try await session.bytes(for: urlRequest)
                    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                    guard status == 200 else {
                        var body = Data()
                        for try await byte in bytes { body.append(byte) }
                        throw StudioCompletionError(StudioCompletionStreamParser.message(fromErrorBody: body, status: status))
                    }
                    for try await line in bytes.lines {
                        guard let events = try StudioCompletionStreamParser.events(fromLine: line) else { break }
                        for event in events { continuation.yield(event) }
                    }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch let error as URLError where error.code == .cancelled {
                    continuation.finish()
                } catch let error as URLError where error.code == .cannotConnectToHost {
                    continuation.finish(throwing: StudioCompletionError("The local server is not running."))
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
