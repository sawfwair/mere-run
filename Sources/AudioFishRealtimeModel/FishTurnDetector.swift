import AudioCodecs
import Foundation
import MereRunQwenModel
import MLX

// The order is the checkpoint's turn_token_ids order, not ascending vocabulary ID.
enum TurnToken: String, CaseIterable {
    case silent = "<|background_user_silent|>"
    case speech = "<|background_user_speak|>"
    case thirdParty = "<|background_third_party|>"
    case taken = "<|user_turn_taken|>"
    case backchannel = "<|user_backchannel|>"
    case eager = "<|user_turn_end_eager|>"
    case resumed = "<|user_turn_resumed|>"
    case end = "<|user_turn_end|>"

    var voice: Bool { self == .speech || self == .taken || self == .backchannel || self == .resumed }
    var background: Self { voice ? .speech : self == .thirdParty ? .thirdParty : .silent }
}

struct TurnDecoder {
    private var previous = Array(repeating: 0.0, count: 8)
    private var last = [TurnToken: Int]()
    private var step = 0
    private(set) var active = false
    private var heardVoice = false
    private var silence = 0
    private var confirmation: Int?

    // Pool evidence across adjacent chunks. A new onset re-arms eager end immediately.
    mutating func aggregate(_ raw: TurnToken, probabilities: [Double]) -> TurnToken {
        var chosen = raw.background
        var best = (0.0, 0.0, "")
        for (i, token) in TurnToken.allCases.enumerated().dropFirst(3) {
            let p = probabilities[i]
            if let seen = last[token], step - seen <= 2 {
                if p >= 0.2 { last[token] = step }
            } else {
                let candidate = (p + previous[i], p, token.rawValue)
                if candidate.0 >= 0.6 && candidate > best {
                    best = candidate
                    chosen = token
                }
            }
        }
        if chosen != raw.background { last[chosen] = step }
        if chosen.voice { last[.eager] = nil }
        previous = probabilities
        step += 1
        return chosen
    }

    mutating func decode(_ token: TurnToken) -> TurnToken {
        if token.voice { heardVoice = true }
        if !active {
            switch token {
            case .resumed, .taken:
                active = true
                return token == .resumed ? .speech : token
            case .eager, .end:
                guard heardVoice else { return .silent }
                active = true
            default: return token
            }
        }
        if token == .end { return commit() }
        if let elapsed = confirmation {
            if token.voice {
                confirmation = nil
                silence = 0
                return .resumed
            }
            if elapsed + 1 >= 3 { return commit() }
            confirmation = elapsed + 1
            return token == .eager ? .silent : token
        }
        if token == .eager {
            confirmation = 0
            return .eager
        }
        silence = token.voice ? 0 : silence + 1
        if silence >= 6 { return commit() }
        return token.background
    }

    private mutating func commit() -> TurnToken {
        active = false
        heardVoice = false
        confirmation = nil
        silence = 0
        return .end
    }
}

package struct FishTurn: Encodable, Sendable {
    package let chunk: Int
    package let t_end_s: Double
    package let playing: Bool
    package let raw, aggregated, decoded: String
    package let probs: [String: Double]
    package let reset: String?
    package var committed: Bool { decoded == TurnToken.end.rawValue }
}

/// Feed consecutive 16 kHz mono windows, including the same 240 samples at the
/// end of one window and the start of the next. The session owns the mel and LM history.
package final class FishTurnDetector {
    package static let stride = 5120
    package static let window = stride + 240
    private let model: FishModel
    private let config: FishConfiguration.Turn
    private let mel = MelSpectrogram()
    private var history = MLXArray.zeros([1, 128, 300])
    private var cache: [Q35LayerCache]
    private var decoder = TurnDecoder()
    private var prefix: Int
    private var background: Int
    private var context = 0
    private var chunk = 0
    private var quiet = 0
    private let head: MLXArray

    package init(root: URL, realtime: Bool = false) throws {
        let configuration = try FishConfiguration.load(root)
        guard configuration.component == .atd, let turn = configuration.turn else { throw FishError("Expected ATD.") }
        config = turn
        model = try FishModel.load(root, config: configuration, realtime: realtime)
        cache = model.backbone.makeCache()
        prefix = turn.turn_token_ids[0]
        background = prefix
        head = model.embed(turn.turn_token_ids)[0].transposed()
        MLX.eval(head)
    }

    package func reset() {
        cache = model.backbone.makeCache()
        history = MLXArray.zeros([1, 128, 300])
        decoder = TurnDecoder()
        prefix = config.turn_token_ids[0]
        background = prefix
        context = 0
        chunk = 0
        quiet = 0
    }

    package func step(_ pcm: [Float], playing: Bool) throws -> FishTurn {
        guard pcm.count == Self.window, pcm.allSatisfy(\.isFinite) else {
            throw FishError("Expected 5,360 finite PCM samples per ATD window.")
        }
        if chunk == 0 {
            let zeros = Array(repeating: Float.zero, count: Self.window)
            for _ in 0..<(config.preroll_chunks - 1) { _ = try forward(zeros, playing: false) }
            _ = try forward(Array(zeros.prefix(Self.stride) + pcm.prefix(240)), playing: false)
        }
        let (index, probs) = try forward(pcm, playing: playing)
        let raw = TurnToken.allCases[index]
        if index < 3 { background = config.turn_token_ids[index] }
        let aggregated = decoder.aggregate(raw, probabilities: probs)
        let decoded = decoder.decode(aggregated)
        quiet = decoded.voice || decoded == .end ? 0 : quiet + 1
        var reset: String?
        if context >= 2000 || (context > 906 && !decoder.active && quiet >= 6) {
            reset = context >= 2000 ? "hard" : "quiet"
            cache = model.backbone.makeCache()
            history = MLXArray.zeros([1, 128, 300])
            prefix = background
            context = 0
            if !decoder.active { decoder = TurnDecoder() }
        }
        defer { chunk += 1 }
        return FishTurn(chunk: chunk, t_end_s: Double(chunk + 1) * 0.32, playing: playing,
                        raw: raw.rawValue, aggregated: aggregated.rawValue, decoded: decoded.rawValue,
                        probs: Dictionary(uniqueKeysWithValues: zip(TurnToken.allCases.map(\.rawValue), probs)),
                        reset: reset)
    }

    private func forward(_ pcm: [Float], playing: Bool) throws -> (Int, [Double]) {
        let next = mel.nonCentered(pcm, dropLast: false, floor: config.mel_calibration.floor)
        history = concatenated([history[.ellipsis, 32...], next], axis: 2)
        let audio = try model.encoder(history)[0..., 35..<39]
        let state = playing ? config.state_token_ids.playing : config.state_token_ids.idle
        let input = concatenated([model.embed([prefix, config.audio_start_token_id]), audio,
                                  model.embed([config.audio_end_token_id, state])], axis: 1)
        let last = model.backbone(input, cache: cache)[0, -1]
        let logits = matmul(last, head).asType(.float32)
        let probabilities = MLX.softmax(logits).asArray(Float.self)
        guard probabilities.allSatisfy(\.isFinite) else { throw FishError("Non-finite turn probabilities.") }
        context += 1
        prefix = config.turn_slot_token_id
        return (logits.argMax().item(Int.self), probabilities.map { (Double($0) * 1e5).rounded(.toNearestOrEven) / 1e5 })
    }
}
