import AudioCore
import Foundation
import Testing
@testable import AudioSTT

@Test func cohereCTCKeepsRepeatedLabelsSeparatedByBlank() throws {
    let labels = [2, 0, 2, 0, 2]
    let emissions: [Float] = [
        1, 8, 1, 8, 1,
        9, 0, 9, 0, 9,
        1, 8, 1, 8, 1,
        9, 0, 9, 0, 9
    ]
    let spans = try CohereASRAlignment.labelSpans(emissions, states: labels, frames: 4)
    #expect(spans == [0..<1, 2..<3])
}

@Test func cohereLocalConfigRoutesNanoWithAutoLanguage() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let config = #"{"model_type":"cohere_asr_v2","encoder_config":{"num_hidden_layers":24}}"#
    try Data(config.utf8).write(to: root.appendingPathComponent("config.json"))
    let audio = root.appendingPathComponent("audio.wav")
    try Data().write(to: audio)
    let plan = try SpeechTranscriptionResolver.resolve(
        request: ASRRequest(audioURL: audio, language: "auto"), preferredBackend: .auto, modelOverride: root.path)
    #expect(plan.decision.backend == .cohere)
    #expect(plan.modelID == "speech-asr-cohere-transcribe-2-nano")
    #expect(plan.modelPath == root.standardizedFileURL.path)
}
