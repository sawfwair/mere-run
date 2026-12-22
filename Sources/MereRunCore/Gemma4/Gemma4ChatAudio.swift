import Foundation

enum Gemma4ChatAudio {
    static func withLocalFile<Result>(
        _ reference: String, model: String, _ body: (URL) throws -> Result
    ) throws -> Result {
        if reference.hasPrefix("data:") {
            let parts = reference.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
            let types: [Substring: String] = ["data:audio/wav;base64": "wav", "data:audio/mpeg;base64": "mp3"]
            guard parts.count == 2, let ext = types[parts[0]],
                  let bytes = Data(base64Encoded: String(parts[1])), !bytes.isEmpty else {
                throw ChatRequestIssue("audio", "Inline audio must contain base64-encoded WAV or MP3 data.")
            }
            let fileManager = FileManager.default
            let directory = fileManager.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
            try fileManager.createDirectory(at: directory, withIntermediateDirectories: false,
                                            attributes: [.posixPermissions: 0o700])
            defer { try? fileManager.removeItem(at: directory) }
            let url = directory.appending(path: "audio.\(ext)")
            try bytes.write(to: url)
            return try body(url)
        }
        let url: URL
        if let location = URL(string: reference), location.scheme != nil {
            guard location.isFileURL else { throw ChatRequestIssue("audio", "\(model) expects a local audio file.") }
            url = location
        } else {
            url = URL(fileURLWithPath: reference)
        }
        return try body(url)
    }
}

struct Gemma4AudioMarkers {
    let soft: Int
    var begin: Int?
    var end: Int?
}

struct Gemma4AudioPrompt<Clip> {
    let tokens: [Int]
    let audio: [Clip]

    init(
        messages: [ChatMessage], request: ChatRequest, tokenizer: Gemma4TokenizerAndTemplate,
        model: String, markers: Gemma4AudioMarkers, context: Int,
        prepare: (String, Int) throws -> (Clip, Int)
    ) throws {
        guard messages.allSatisfy({ $0.imageUrl == nil && $0.videoUrl == nil }) else {
            throw ChatRequestIssue("messages", "\(model) supports text and audio inputs.")
        }
        var clips: [Clip] = []
        var counts: [Int] = []
        var remaining = context
        let wrapperCount = [markers.begin, markers.end].compactMap { $0 }.count
        for message in messages {
            guard let reference = message.audioUrl else { continue }
            let (clip, count) = try prepare(reference, remaining - wrapperCount)
            remaining -= count + wrapperCount
            clips.append(clip)
            counts.append(count)
        }
        let base = try tokenizer.encodeForGeneration(
            messages: messages, tools: NativeChatToolPolicy.templateTools(request), includeThinking: request.showThinking,
            maxLength: context, truncate: false, renderAudio: true
        )
        tokens = try Self.expand(base, marker: markers.soft, counts: counts, context: context,
                                 begin: markers.begin, end: markers.end, model: model)
        audio = clips
    }

    static func expand(
        _ tokens: [Int], marker: Int, counts: [Int], context: Int,
        begin: Int? = nil, end: Int? = nil, model: String = "SOV-Omni"
    ) throws -> [Int] {
        let markers = tokens.count(where: { $0 == marker })
        guard markers == counts.count else {
            throw ChatRequestIssue("audio", "The chat template must emit one audio marker per clip.")
        }
        let wrappers = [begin, end].compactMap { $0 }.count
        guard counts.reduce(0, +) + tokens.count + markers * (wrappers - 1) < context else {
            throw ChatRequestIssue("messages", "\(model) needs room for the complete prompt and at least one output token.")
        }
        var result: [Int] = []
        var next = counts.makeIterator()
        for token in tokens {
            if token == marker, let count = next.next() {
                if let begin { result.append(begin) }
                result.append(contentsOf: repeatElement(marker, count: count))
                if let end { result.append(end) }
            } else {
                result.append(token)
            }
        }
        return result
    }
}
