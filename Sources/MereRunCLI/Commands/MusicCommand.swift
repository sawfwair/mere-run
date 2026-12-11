import ArgumentParser

struct Music: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "music",
        abstract: "Generate, accompany, analyze, transcribe, and separate music locally.",
        subcommands: [
            MusicAccompany.self,
            MusicACE.self,
            MusicACEServe.self,
            MusicACEExamples.self,
            MusicAnalyze.self,
            MusicGenerate.self,
            MusicRealtime.self,
            MusicServe.self,
            MusicSeparate.self,
            MusicTrainAdapter.self,
            MusicTranscribe.self,
            MusicYuE2.self,
        ]
    )
}
