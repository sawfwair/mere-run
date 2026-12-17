import Foundation

struct NemotronDecisionError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = "Nemotron Decision: \(message)" }
}

public struct NemotronDecisionRequest: Sendable {
    public enum Layout: String, Codable, Sendable {
        case independent = "state_sees_own_question"
        case shared = "state_sees_no_questions"
    }

    struct Question: Sendable {
        enum Kind: String, Sendable { case choice, score, noul }
        let id: String
        let kind: Kind
        let instructions: ClefJSON
        let options: [(id: String, meaning: ClefJSON)]

        init(_ field: ClefJSON.Field) throws {
            let value = field.value
            guard !field.key.isEmpty, let raw = value["type"]?.string, let kind = Kind(rawValue: raw),
                  let instructions = value["instructions"],
                  value.fields?.allSatisfy({ ["type", "instructions", "criteria"].contains($0.key) }) == true else {
                throw NemotronDecisionError("Each named question needs a type, instructions and optional criteria.")
            }
            id = field.key
            self.kind = kind
            self.instructions = instructions
            let criteria = value["criteria"]
            switch kind {
            case .choice:
                guard let entries = criteria?.fields, (2...256).contains(entries.count),
                      entries.allSatisfy({ !$0.key.isEmpty }) else {
                    throw NemotronDecisionError("\(id) requires 2–256 named choices.")
                }
                options = entries.map { ($0.key, $0.value) }
            case .score:
                guard let levels = criteria?.array, (2...256).contains(levels.count) else {
                    throw NemotronDecisionError("\(id) requires 2–256 ordered score levels.")
                }
                options = levels.enumerated().map { (String($0.offset), $0.element) }
            case .noul:
                if case .null = criteria ?? .null {
                    // Use the trained defaults for omitted or null criteria.
                } else if criteria?.fields?.allSatisfy({ ["false", "true"].contains($0.key) }) != true {
                    throw NemotronDecisionError("\(id) accepts only false and true criteria.")
                }
                options = [
                    ("false", criteria?["false"] ?? .string("No, the condition does not hold.")),
                    ("true", criteria?["true"] ?? .string("Yes, the condition holds."))
                ]
            }
        }

        func suffix(labels: [String]) throws -> String {
            let entries = zip(labels, options).map { code, option in
                ClefJSON.object([
                    .init(key: "code", value: .string(code)),
                    .init(key: "label", value: .string(option.id)),
                    .init(key: "meaning", value: option.meaning)
                ])
            }
            return try ", \"question\": " + D1JSON.render(instructions) + ", \"options\": " + D1JSON.render(.array(entries)) + "}"
        }

        func answer(probabilities p: [Double]) throws -> NemotronDecisionResponse.Answer {
            guard p.count == options.count, p.allSatisfy({ $0.isFinite && (0...1).contains($0) }),
                  abs(p.reduce(0, +) - 1) < 0.0001, let best = p.indices.max(by: { p[$0] < p[$1] }) else {
                throw NemotronDecisionError("Invalid probabilities for \(id).")
            }
            var answer = NemotronDecisionResponse.Answer(type: kind.rawValue)
            if kind == .noul {
                answer.noul = p[1]
                return answer
            }
            let count = Double(p.count)
            answer.probabilities = Dictionary(uniqueKeysWithValues: zip(options.map(\.id), p))
            if kind == .choice {
                answer.choice = options[best].id
                answer.confidence = max(0, (p[best] - 1 / count) / (1 - 1 / count))
            } else {
                let distance = p.indices.reduce(0.0) { $0 + p[$1] * Double(abs($1 - best)) }
                let uniform = p.indices.reduce(0.0) { $0 + abs(Double($1) - (count - 1) / 2) } / count
                answer.confidence = max(0, 1 - distance / uniform)
                answer.score = p.indices.reduce(0.0) { $0 + Double($1) * p[$1] }
                answer.legend = Dictionary(uniqueKeysWithValues: options.map { ($0.id, $0.meaning) })
            }
            return answer
        }
    }

    let state: ClefJSON
    let questions: [Question]
    let layout: Layout

    public static func decode(_ data: Data) throws -> Self {
        guard data.count <= 2 * 1_024 * 1_024 else { throw NemotronDecisionError("Request exceeds 2 MiB.") }
        let json = try ClefJSON.parse(data)
        guard let state = json["state"], let fields = json["questions"]?.fields, (1...512).contains(fields.count),
              json.fields?.allSatisfy({ ["state", "questions", "assets", "read_kwargs", "model"].contains($0.key) }) == true,
              json["assets"] == nil || json["assets"]?.fields?.isEmpty == true else {
            throw NemotronDecisionError("Provide text or JSON state and 1–512 named questions without media.")
        }
        let layout: Layout
        if let kwargs = json["read_kwargs"] {
            guard kwargs.fields?.count == 1, let raw = kwargs["decision_attention_layout"]?.string,
                  let selected = Layout(rawValue: raw) else {
                throw NemotronDecisionError("Expected state_sees_own_question or state_sees_no_questions in read_kwargs.decision_attention_layout.")
            }
            layout = selected
        } else {
            layout = .independent
        }
        let questions = try fields.map(Question.init)
        if layout == .shared, questions.reduce(0, { $0 + $1.options.count }) > 1_024 {
            throw NemotronDecisionError("A shared read allows at most 1,024 candidates.")
        }
        return Self(state: state, questions: questions, layout: layout)
    }
}

public struct NemotronDecisionResponse: Encodable, Sendable {
    public struct Answer: Encodable, Sendable {
        public let type: String
        public var choice: String?
        public var score: Double?
        public var noul: Double?
        public var confidence: Double?
        public var probabilities: [String: Double]?
        public var legend: [String: ClefJSON]?
    }
    public struct Usage: Encodable, Sendable {
        public let input_tokens: Int
        public let output_tokens = 0
    }
    public let model: String
    public let answers: [String: Answer]
    public let usage: Usage
}
