import Foundation
import MereRunCore

public struct NemotronDecisionPlan: Encodable, Sendable {
    public struct Field: Encodable, Sendable {
        public let id: String
        public let optionIDs: [String]
        public let questionTokens: Int
        public let readoutPosition: Int
    }
    public let model: String
    public let runtime = "native-swift-mlx-nvfp4-fp8"
    public let layout: NemotronDecisionRequest.Layout
    public let stateTokens: Int
    public let inputTokens: Int
    public let reads: Int
    public let questions: [Field]
}

struct NemotronDecisionInput {
    let plan: NemotronDecisionPlan
    let state: [Int]
    let suffixes: [[Int]]
    let candidates: [[Int]]

    /// A packed independent batch still has a separate attention range for
    /// each read. The FP8 K/V projections use MLX's split-K reduction while
    /// 4096 >= 3 * max(rows, 1024). Never cross that boundary by batching.
    static func batches(stateCount: Int, lengths: [Int], shared: Bool, optimized: Bool) -> [Range<Int>] {
        if shared { return [lengths.indices] }
        var batches = [Range<Int>]()
        var start = 0
        while start < lengths.count {
            var end = start + 1
            var rows = stateCount + lengths[start]
            if optimized && rows > 64 {
                while end < lengths.count {
                    let next = stateCount + lengths[end]
                    guard next > 64, rows + next <= 4_096 / 3 else { break }
                    rows += next
                    end += 1
                }
            }
            batches.append(start..<end)
            start = end
        }
        return batches
    }
}

public final class NemotronDecisionOperation {
    private struct Settings: Decodable {
        let labels: [String: [String]]
        let state_end_token_id: Int
        let readout_token_id: Int
        let max_input_tokens: Int
    }

    private let root: URL
    private let modelID: String
    private let settings: Settings
    private let tokenizer: LFM2IgnoreMergesEncoder
    let labelTokens: [Int]
    private let prefix: [Int]
    private let ending: [Int]
    private var model: NemotronDecisionModel?

    public init(root: URL, modelID: String = NemotronDecisionCatalog.modelID) throws {
        if let file = NemotronDecisionCatalog.invalidResources(root: root, includeWeights: false).first {
            throw NemotronDecisionError("Missing or incompatible \(file.lastPathComponent). Use the original NVIDIA NVFP4 snapshot.")
        }
        self.root = root
        self.modelID = modelID
        settings = try JSONDecoder().decode(Settings.self, from: Data(contentsOf: root.appending(path: "decision.json")))

        guard let tokenizer = try LFM2IgnoreMergesEncoder.load(from: root, merge: { DecisionBPE.merge($0, $1, $2) }) else {
            throw NemotronDecisionError("Expected a byte-level BPE tokenizer with ignore_merges.")
        }
        self.tokenizer = tokenizer
        // All three heads use prefixes of the same ordered codebook.
        guard let labels = settings.labels["choice"], settings.labels.values.allSatisfy({ labels.starts(with: $0) }) else {
            throw NemotronDecisionError("Incompatible candidate codebook.")
        }
        labelTokens = try labels.map { label in
            var ids = [Int]()
            tokenizer.encodePlain(label, into: &ids)
            guard ids.count == 1, let id = ids.first else { throw NemotronDecisionError("Invalid candidate code \(label).") }
            return id
        }

        // The pinned template has two literal wrappers. Only the wrappers may emit added tokens.
        let template = try String(contentsOf: root.appending(path: "decision_template.jinja"), encoding: .utf8)
        let wrappers = template.components(separatedBy: "{{- '").dropFirst().compactMap { part -> String? in
            guard let end = part.range(of: "' -}}") else { return nil }
            return String(part[..<end.lowerBound]).replacingOccurrences(of: "\\n", with: "\n")
        }
        guard wrappers.count == 2 else { throw NemotronDecisionError("Invalid decision template.") }
        prefix = tokenizer.encode(wrappers[0])
        ending = tokenizer.encode(wrappers[1])
        guard ending.last == settings.readout_token_id else { throw NemotronDecisionError("Invalid readout token.") }
    }

    func inputs(_ request: NemotronDecisionRequest) throws -> NemotronDecisionInput {
        var state = prefix
        tokenizer.encodePlain(try "{\"state\": " + D1JSON.render(request.state), into: &state)
        state.append(settings.state_end_token_id)
        var suffixes = [[Int]](), candidates = [[Int]](), fields = [NemotronDecisionPlan.Field]()
        let shared = request.layout == .shared
        var total = shared ? state.count : 0
        for question in request.questions {
            guard let labels = settings.labels[question.kind.rawValue], labels.count >= question.options.count else {
                throw NemotronDecisionError("Missing candidate labels for \(question.id).")
            }
            var suffix = [Int]()
            tokenizer.encodePlain(try question.suffix(labels: labels), into: &suffix)
            suffix += ending
            let length = (shared ? total : state.count) + suffix.count
            guard length <= settings.max_input_tokens else {
                throw NemotronDecisionError("\(question.id) needs \(length) tokens in this read. Maximum is \(settings.max_input_tokens).")
            }
            total = shared ? length : total + length
            fields.append(.init(id: question.id, optionIDs: question.options.map(\.id),
                                questionTokens: suffix.count, readoutPosition: length - 1))
            suffixes.append(suffix)
            candidates.append(Array(labelTokens.prefix(question.options.count)))
        }
        let plan = NemotronDecisionPlan(model: modelID, layout: request.layout, stateTokens: state.count,
                                        inputTokens: total, reads: shared ? 1 : fields.count, questions: fields)
        return .init(plan: plan, state: state, suffixes: suffixes, candidates: candidates)
    }

    public func prepare(_ request: NemotronDecisionRequest) throws -> NemotronDecisionPlan {
        try inputs(request).plan
    }

    public func unload() { model = nil }

    public func predict(_ request: NemotronDecisionRequest) throws -> NemotronDecisionResponse {
        let input = try inputs(request)
        let model = try self.model ?? NemotronDecisionModel(root: root, labelTokens: labelTokens)
        self.model = model
        var answers = [String: NemotronDecisionResponse.Answer]()
        let shared = request.layout == .shared
        let batches = NemotronDecisionInput.batches(
            stateCount: input.state.count, lengths: input.suffixes.map(\.count), shared: shared, optimized: model.optimized)
        for indices in batches {
            let rows = model.probabilities(
                state: input.state, suffixes: Array(input.suffixes[indices]),
                optionCounts: input.candidates[indices].map(\.count), shared: shared)
            for (index, probabilities) in zip(indices, rows) {
                let question = request.questions[index]
                answers[question.id] = try question.answer(probabilities: probabilities)
            }
        }
        return .init(model: modelID, answers: answers, usage: .init(input_tokens: input.plan.inputTokens))
    }
}
