import ArgumentParser
import AudioCore
import Foundation
import MediaIO
import MereRunMusic

struct MusicACE: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "ace",
        abstract: "Generate music with native ACE Music V1 Flash.",
        discussion: "ACE Music · acemusic.ai. Supply a local checkpoint after reviewing the Community License Agreement."
    )

    @Argument(help: "Description of the song.") var caption: String?
    @Option(name: .shortAndLong, help: "Local ACE Music V1 Flash snapshot directory.") var model: String
    @Option(name: .shortAndLong, help: "Destination WAV, FLAC, MP3, or ABC file.") var output: String
    @Option(name: .long, help: "UTF-8 lyrics file.") var lyricsFile: String?
    @Option(name: .long, help: "Upper duration in seconds, from 0.08 to 600.") var duration: Double?
    @Option(name: .long, help: "Random seed.") var seed: UInt64 = 0
    @Option(name: .long, help: "Select a built-in example by ID.") var example: String?
    @Option(name: .long, help: "Load generation and stage sampling settings from JSON.") var settings: String?
    @Flag(name: .long, help: "Generate an ABC score before music synthesis.") var abc = false
    @Option(name: .long, help: "Supply an edited ABC score.") var scoreFile: String?
    @Option(name: .long, help: "Save the score as ABC alongside the audio.") var scoreOutput: String?
    @Option(name: .long, help: "Transcribe a recording into an ABC score for a cover.") var cover: String?
    @Option(name: .long, help: "Managed SheetSage2 ID or local transcription checkpoint.") var transcriberModel = "music-sheetsage2"
    @Flag(name: .long, help: "Keep the source harmony when transcribing a cover.") var fullScore = false
    @Flag(name: .long, help: "Play stable audio while the song is generating.") var play = false
    @Option(name: .long, help: "New directory for saved model stages.") var session: String?
    @Flag(name: .long, help: "Resume the saved request from --session.") var resume = false
    @Option(name: .long, help: "Start a retake from an existing completed session.") var retake: String?
    @Option(name: .long, help: "Retake start time in seconds.") var at: Double?
    @Option(name: .long, help: "Pause at the next safe point when this file exists.") var pauseFile: String?
    @Option(name: .long, help: "Maximum DSpark music proposals per round. Zero uses target-only sampling.") var draftTokens: Int?
    @Option(name: .long, help: "Maximum DSpark plan and score proposals per round. Zero uses target-only sampling.") var draftTextTokens: Int?
    @Option(name: .long, help: "Diffusion solver. Use ab3, euler, or euler50.") var solver: ACEMusicOptions.Solver?
    @Option(name: .long, help: "Number of diffusion intervals.") var steps: Int?
    @Option(name: .long, help: "Diffusion guidance scale, from 1 to 20.") var guidance: Float?
    @Flag(name: .long, help: "Confirm acceptance of the ACE Music V1 Flash Community License Agreement.") var acceptModelLicense = false

    mutating func validate() throws {
        try ACEMusicCLI.validateLicense(acceptModelLicense)
        let path = fileURL(output)
        let ext = path.pathExtension.lowercased()
        guard ["wav", "flac", "mp3", "abc"].contains(ext) else {
            throw ValidationError("--output must name a .wav, .flac, .mp3, or .abc file.")
        }
        guard !resume || retake == nil, (retake == nil) == (at == nil), !(resume || retake != nil) || session != nil,
              pauseFile == nil || session != nil else {
            throw ValidationError("Resume and retake require --session. Retake also requires --at. Pausing requires --session.")
        }
        let supplied = [caption, example].compactMap { $0 }.count
        guard resume || retake != nil ? supplied == 0 : supplied == 1 else {
            throw ValidationError("Provide a song description or --example for a new request.")
        }
        guard scoreFile == nil || cover == nil, !fullScore || cover != nil,
              ext != "abc" || (!play && session == nil && scoreOutput == nil) else {
            throw ValidationError("A cover supplies its own score. ABC output runs the planner only.")
        }
        let inputs = [lyricsFile, scoreFile, cover, settings].compactMap { $0 }.map { fileURL($0).resolvingSymlinksInPath() }
        let outputs = [output, scoreOutput].compactMap { $0 }.map { fileURL($0).resolvingSymlinksInPath() }
        guard Set(outputs).count == outputs.count, Set(inputs).isDisjoint(with: outputs) else {
            throw ValidationError("The output paths must be distinct from each other and from input files.")
        }
        if let caption {
            _ = try ACEMusicRequest(caption: caption, duration: duration, seed: seed)
        }
    }

    func run() async throws {
        try MLXBundleSupport.ensureAvailable(quiet: false)
        let generation = ACEMusicGeneration(directory: fileURL(model))
        let destination = fileURL(output)
        let sessionURL = session.map(fileURL)
        let request: ACEMusicRequest
        if let retake, let at, let sessionURL {
            let original = try ACEMusicSession.open(directory: fileURL(retake))
            request = try ACEMusicSession.retake(from: original, to: sessionURL, at: at, seed: seed).request
        } else if resume, let sessionURL {
            request = try ACEMusicSession.open(directory: sessionURL).request
        } else {
            request = try await makeRequest(scoreOnly: destination.pathExtension.lowercased() == "abc")
        }
        let control = ACEMusicControl(pauseFile: pauseFile.map(fileURL))
        if destination.pathExtension.lowercased() == "abc" {
            let score = try await generation.score(for: request, control: control, progress: ACEMusicCLI.progress)
            try ACEMusicCLI.write(score: score, to: destination)
        } else {
            let player = try play ? ACEMusicPlayback() : nil
            let needsScore = scoreOutput != nil && sessionURL == nil
            let temporary = needsScore ? FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString) : nil
            defer { if let temporary { try? FileManager.default.removeItem(at: temporary) } }
            let stages = sessionURL ?? temporary
            let result = try await generation.generate(
                request, sessionDirectory: stages, resume: resume || retake != nil, control: control, live: play,
                progress: ACEMusicCLI.progress
            ) { try player?.append($0) }
            try ACEMusicCLI.export(result, to: destination)
            if let scoreOutput, let stages {
                let saved = try ACEMusicSession.open(directory: stages)
                guard let score = saved.score else { throw ValidationError("The planner emitted no complete ABC measures.") }
                try ACEMusicCLI.write(score: score, to: fileURL(scoreOutput))
            }
            await player?.drain()
        }
        print(destination.path)
    }

    private func makeRequest(scoreOnly: Bool) async throws -> ACEMusicRequest {
        let example = try example.map { try MusicACEExamples.find($0) }
        let lyrics = try lyricsFile.map { try String(contentsOf: fileURL($0), encoding: .utf8) } ?? example?.lyrics ?? ""
        var options = try settings.map {
            try JSONDecoder().decode(ACEMusicOptions.self, from: Data(contentsOf: fileURL($0)))
        } ?? ACEMusicOptions()
        if let solver { options.solver = solver }
        if let steps { options.steps = steps }
        if let guidance { options.guidance = guidance }
        if let draftTokens { options.draftTokens = draftTokens }
        if let draftTextTokens { options.draftTextTokens = draftTextTokens }
        options.writeScore = options.writeScore || abc || scoreOnly || scoreOutput != nil
        if let scoreFile { options.score = try String(contentsOf: fileURL(scoreFile), encoding: .utf8) }
        if let cover {
            let transcription = try await YuE2Transcribe.transcribe(input: cover, model: transcriberModel, melodyOnly: !fullScore)
            guard let score = transcription.abc else {
                throw ValidationError(transcription.notationError ?? "SheetSage2 emitted no ABC score.")
            }
            options.score = score
        }
        return try ACEMusicRequest(caption: caption ?? example?.caption ?? "", lyrics: lyrics, duration: duration, seed: seed, options: options)
    }

    private func fileURL(_ path: String) -> URL { YuE2Transcribe.url(path) }
}

extension ACEMusicOptions.Solver: ExpressibleByArgument {}

enum ACEMusicCLI {
    static func validateLicense(_ accepted: Bool) throws {
        guard accepted else {
            throw ValidationError(
                "Review the ACE Music V1 Flash Community License Agreement at "
                + "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE, then pass --accept-model-license."
            )
        }
    }

    static func progress(_ event: ACEMusicGeneration.Progress) {
        switch event {
        case .languageModel: CLIStderr.write("ACE Music is planning and generating music tokens.\n")
        case .draft(let accepted, let proposed): CLIStderr.write("ACE Music DSpark accepted \(accepted) of \(proposed) proposals.\n")
        case .render(let window, let total):
            CLIStderr.write(total > 0 ? "ACE Music is rendering window \(window)/\(total).\n" : "ACE Music is rendering window \(window).\n")
        }
    }

    static func write(score: String, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try (score + "\n").write(to: url, atomically: true, encoding: .utf8)
    }

    static func export(_ wave: AudioWaveform, to url: URL) throws {
        let format = url.pathExtension.lowercased()
        let plan = try AudioExportPlan(options: .referencePCM16)
        if format == "wav" {
            _ = try AudioExportService.write(wave, plan: plan, to: url)
        } else {
            let source = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
            let staged = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).\(format)")
            defer {
                try? FileManager.default.removeItem(at: source)
                try? FileManager.default.removeItem(at: staged)
            }
            _ = try AudioExportService.write(wave, plan: plan, to: source)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try MediaAudioIO.transcode(source, to: staged, format: format)
            if FileManager.default.fileExists(atPath: url.path) {
                _ = try FileManager.default.replaceItemAt(url, withItemAt: staged)
            } else { try FileManager.default.moveItem(at: staged, to: url) }
        }
    }
}
