import Foundation
import MediaIO
import MereRunQwenModel
import MLX

/// Stateful Qwen3.5 MIRAGE inference over an ordered stream of frames.
/// Create a separate session for each stream and call it serially.
public final class MirageSession {
    private let model: MirageQwen35
    private let state: MirageQwen35State
    private let format: MirageStreamFormat
    private var pending: [Int]
    private var lastTimestamp: Double?

    /// Loads an unmodified Kyutai checkpoint directory, including its tokenizer.
    public init(checkpointURL: URL, systemPrompt: String? = nil) throws {
        let config = try Self.loadConfiguration(from: checkpointURL)
        let tokenizer = try QwenTokenizer.load(from: checkpointURL)
        format = try MirageStreamFormat(tokenizer: tokenizer, vocabularySize: config.qwen.textConfig.vocabSize)
        pending = format.turn(role: "system", text: systemPrompt ?? config.systemPrompt)
        model = try MirageQwen35(config: config.qwen, weightsURL: checkpointURL.appending(path: "model.safetensors"))
        state = model.makeState()
    }

    static func loadConfiguration(from checkpointURL: URL) throws -> MirageCheckpointConfig {
        try JSONDecoder().decode(
            MirageCheckpointConfig.self, from: Data(contentsOf: checkpointURL.appending(path: "mirage.json"))
        )
    }

    /// Evaluates one frame and optional user turn. A silent frame returns an empty string.
    /// Pass the frame's presentation time in seconds. Kyutai trained MIRAGE at one frame per second.
    public func observe(
        _ frame: MediaImage, at seconds: Double, userMessage: String? = nil, maxNewTokens: Int = 64,
        speakBias: Float = 0, forceReply: Bool = false
    ) throws -> String {
        try Task.checkCancellation()
        guard seconds.isFinite, seconds >= 0, seconds <= Double(Int32.max),
              lastTimestamp.map({ seconds >= $0 }) ?? true else {
            throw Q35Error.generationFailed("MIRAGE requires finite, nondecreasing frame timestamps.")
        }
        guard maxNewTokens > 0, speakBias.isFinite else {
            throw Q35Error.generationFailed("MIRAGE requires a positive token limit and finite speak bias.")
        }

        let insertion = pending.count + 1
        var tokens = pending + format.frame(at: seconds)
        if let userMessage {
            tokens += format.turn(role: "user", text: userMessage)
        }
        let multiple = model.patchSize * model.mergeSize
        let target = MirageStreamFormat.frameSize(width: frame.width, height: frame.height, multiple: multiple)
        let prefillPositions = tokens.count + max(target.width, target.height) / multiple
        let remainingPositions = model.maximumPositions - state.position - prefillPositions
        guard maxNewTokens <= remainingPositions else {
            throw Q35Error.generationFailed("MIRAGE has insufficient context remaining for this frame and reply limit.")
        }

        let resized = try MediaImageIO.bicubicResizedRGB(frame, width: target.width, height: target.height)
        let rgb = MediaImageIO.rgbCHWFloat(resized, normalizedToMinusOneToOne: false)
        let pixels = MLXArray(rgb, [1, 3, target.height, target.width]).asType(.bfloat16)
        let half = MLXArray(Float(0.5)).asType(.bfloat16)
        let vision = try model.encodeFrame((pixels - half) / half)
        var hidden = model.prefill(tokens, insertion: insertion, frame: vision, state: state)
        var generated: [Int] = []
        for _ in 0..<maxNewTokens {
            let scores = model.logits(hidden).asType(.float32)
            scores[0, 0, format.speak] = scores[0, 0, format.speak] + speakBias
            if forceReply {
                scores[0, 0, format.silence] = MLXArray(-Float.infinity)
            }
            let token = scores.argMax().item(Int.self)
            generated.append(token)
            // Feed stop tokens back too. Their states are part of the next frame's history.
            hidden = model.accept(token, state: state)
            if format.stopTokens.contains(token) { break }
        }
        MLX.eval(hidden)
        state.endFrame()
        pending = generated.last == format.imEnd ? format.newline : []
        lastTimestamp = seconds
        return format.decode(generated)
    }
}

struct MirageStreamFormat {
    let tokenizer: QwenTokenizer
    let silence: Int
    let speak: Int
    let imEnd: Int
    let newline: [Int]
    let stopTokens: Set<Int>
    private let imStart: Int
    private let visionStart: Int
    private let visionEnd: Int

    init(tokenizer: QwenTokenizer, vocabularySize: Int) throws {
        guard let imStart = tokenizer.tokenID(for: "<|im_start|>"),
              let imEnd = tokenizer.tokenID(for: "<|im_end|>"),
              let visionStart = tokenizer.visionStartTokenId, let visionEnd = tokenizer.visionEndTokenId else {
            throw Q35Error.generationFailed("MIRAGE tokenizer is missing its chat or vision delimiters.")
        }
        self.tokenizer = tokenizer
        self.imStart = imStart
        self.imEnd = imEnd
        self.visionStart = visionStart
        self.visionEnd = visionEnd
        silence = vocabularySize
        speak = vocabularySize + 1
        newline = tokenizer.encodeRawChatText("\n")
        stopTokens = [imEnd, vocabularySize, tokenizer.eosTokenId ?? imEnd]
    }

    func turn(role: String, text: String) -> [Int] {
        [imStart] + tokenizer.encodeRawChatText(role + "\n")
            + tokenizer.encodeRawChatText(text.trimmingCharacters(in: .whitespacesAndNewlines)) + [imEnd] + newline
    }

    func frame(at seconds: Double) -> [Int] {
        [visionStart, visionEnd] + tokenizer.encodeRawChatText(Self.timestamp(seconds))
    }

    func decode(_ tokens: [Int]) -> String {
        tokenizer.decode(tokens: tokens.filter { $0 < silence }, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func timestamp(_ seconds: Double) -> String {
        let centiseconds = Int((seconds * 100).rounded(.toNearestOrEven))
        return String(format: "%02lld:%02lld.%02lld", centiseconds / 6000, centiseconds / 100 % 60, centiseconds % 100)
    }

    static func frameSize(width: Int, height: Int, multiple: Int) -> (width: Int, height: Int) {
        let constrainedWidth = max(width, height / 10)
        let constrainedHeight = max(height, width / 10)
        let scale = min(1, sqrt(Double(448 * 448) / (Double(constrainedWidth) * Double(constrainedHeight))))
        let minimum = ((56 + multiple - 1) / multiple) * multiple
        func aligned(_ size: Int) -> Int {
            max(minimum, Int(Double(size) * scale) / multiple * multiple)
        }
        return (aligned(constrainedWidth), aligned(constrainedHeight))
    }
}
