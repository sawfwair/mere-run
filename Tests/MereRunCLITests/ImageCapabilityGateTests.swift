import Foundation
import MereRunContract
import MereRunCore
import Testing

@testable import MereRunCLI

/// Image routing the generated gate cases don't reach: defaults that follow another option,
/// numeric values the CLI compares as numbers, and the models the gate stops before load.

private func report(_ commandLine: [String]) throws -> MereRunFamilyResolutionReport {
    try #require(CLICapabilityGate.evaluate(commandLine: commandLine)).report
}

@Test func nemotronImageRoutesTextPromptsAndRejectsDiffusionAndEditFlags() throws {
    let command = ["image", "generate", "--model", "image-nemotron-labs-30b-a3b", "--prompt", "A lighthouse"]
    #expect(try report(command).family == "nemotron-image")
    #expect(try report(["image", "generate", "--model", "image-nemotron-labs-30b-a3b-q6",
                        "--prompt", "A lighthouse"]).family == "nemotron-image")
    #expect(try report(["image", "generate", "--model", "image-nemotron-labs-30b-a3b-q8",
                        "--prompt", "A lighthouse"]).family == "nemotron-image")
    #expect(try report(command + ["--width", "1184", "--height", "880", "--seed", "42"]).violations.isEmpty)
    for flags in [["--steps", "4"], ["--cfg", "2"], ["--input", "/tmp/edit.png"], ["--negative-prompt", "fog"]] {
        #expect(try report(command + flags).violations.count == 1)
    }
}

@Test func h3ImageUsesSixPDDStepsAndSixteenReferenceLimit() throws {
    let command = ["image", "generate", "--prompt", "A camera", "--model", "image-minimax-h3"]
    #expect(try report(command).family == "h3-image")
    #expect(try report(command + ["--steps", "6", "--cfg", "1", "--width", "6272", "--height", "2688"]).violations.isEmpty)
    for flags in [["--steps", "7"], ["--cfg", "2"], ["--negative-prompt", "blurry"], ["--sigma-shift", "3"],
                  ["--strength", "0.5"], ["--sigmas", "1,0.5"], ["--lora", "/tmp/style.safetensors"]] {
        #expect(try report(command + flags).violations.count == 1)
    }
    let references = (0..<16).flatMap { ["--ref-image", "/tmp/ref-\($0).png"] }
    #expect(try report(command + references).violations.isEmpty)
    #expect(try report(command + references + ["--ref-image", "/tmp/extra.png"]).violations.count == 1)
}

@Test func flux3UsesDistilledFlowSamplingAndRejectsUnsupportedOptions() throws {
    let command = ["image", "generate", "--prompt", "A camera", "--model", "image-flux3-klein"]
    #expect(try report(command).family == "flux3")
    #expect(try report(command + ["--steps", "16", "--cfg", "1"]).violations.isEmpty)
    #expect(try report(command + ["--width", "64", "--height", "4096"]).violations.isEmpty)
    for flags in [["--cfg", "3.5"], ["--negative-prompt", "blurry"], ["--sigma-shift", "3"],
                  ["--strength", "0.5"], ["--sigmas", "1,0.5"], ["--lora", "/tmp/style.safetensors"]] {
        #expect(try report(command + flags).violations.count == 1)
        #expect(throws: CLICapabilityGate.Rejection.self) {
            try CLICapabilityGate.check(arguments: ["mere.run"] + command + flags)
        }
    }
}

@Test func ideogram46RoutesOrderedReferencesAndUsesDistilledSampling() throws {
    let command = ["image", "generate", "--model", "image-ideogram4-6-dev", "--prompt", "Recolor the coat"]
    #expect(try report(command).family == "ideogram-4.6")
    let edit = command + ["--input", "/tmp/edit.png", "--ref-image", "/tmp/ref.png"]
    #expect(try report(edit + ["--steps", "12", "--cfg", "1", "--width", "4096", "--height", "2304"]).violations.isEmpty)
    let mlx8Bit = edit.map { $0 == "image-ideogram4-6-dev" ? "image-ideogram4-6-dev-mlx-8bit" : $0 }
    #expect(try report(mlx8Bit).family == "ideogram-4.6")
    #expect(try report(mlx8Bit + ["--steps", "12", "--cfg", "1"]).violations.isEmpty)
    for flags in [["--steps", "20"], ["--cfg", "7"], ["--mask", "/tmp/mask.png"], ["--strength", "0.5"]] {
        #expect(try report(edit + flags).violations.count == 1)
    }
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try MereRunModelManifest.template(for: .ideogram46Dev, createdAt: Date(timeIntervalSince1970: 0)).write(to: root)
    let byPath = edit.map { $0 == "image-ideogram4-6-dev" ? root.path : $0 }
    #expect(try report(byPath).family == "ideogram-4.6")
    #expect(try report(byPath).violations.isEmpty)
    let previous = command.map { $0 == "image-ideogram4-6-dev" ? "image-ideogram4-sdnq-uint4" : $0 }
    #expect(try report(previous + ["--ref-image", "/tmp/ref.png"]).violations.count == 1)
}

@Test func imageGenerateDefaultsToZImageNano() throws {
    let blank = try report(["image", "generate", "--prompt", "a mug"])
    #expect(blank.family == "zimage" && blank.model == "image-zimage-turbo-4bit" && blank.source == .defaultModel)
}

@Test func qwenImageTurboUsesItsSavedEightStepRecipe() throws {
    let turbo = ["image", "generate", "-p", "A teapot", "--model", "image-qwen-21-turbo"]
    #expect(try report(turbo).family == "qwen-21-turbo")
    #expect(try report(turbo + ["--steps", "8", "--cfg", "1"]).violations.isEmpty)
    for flags in [["--steps", "40"], ["--sigma-shift", "3"], ["--sigmas", "1,0.5"], ["--strength", "0.5"]] {
        #expect(try report(turbo + flags).violations.count == 1)
        #expect(throws: CLICapabilityGate.Rejection.self) {
            try CLICapabilityGate.check(arguments: ["mere.run"] + turbo + flags)
        }
    }
}

@Test func theKleinRecipeChoosesTheKleinBaseWhenNoModelIsGiven() throws {
    let output = ["--output", "/tmp/style.safetensors"]
    let klein = try report(["image", "train-lora", "--data", "/tmp/data", "--recipe", "klein-fast-style"] + output)
    #expect(klein.family == "klein" && klein.model == "image-flux2-klein-base-9b" && klein.source == .defaultModel)
    #expect(klein.violations.isEmpty)

    let krea = try report(["image", "train-lora", "--data", "/tmp/data", "--recipe", "krea-fast-style"] + output)
    #expect(krea.family == "krea" && krea.model == "image-krea2-raw" && krea.violations.isEmpty)

    let mismatched = try report(["image", "train-lora", "--recipe", "klein-fast-style", "--model", "image-krea2-raw"] + output)
    #expect(mismatched.violations == [
        "--recipe klein-fast-style is not supported by Krea 2; use krea-fast-style or krea-cinematic-style."
    ])
}

@Test func kleinTrainingNeedsADatasetAndKreaTrainingOptionsStayOnKrea() throws {
    let base = ["image", "train-lora", "--output", "/tmp/style.safetensors", "--model", "image-klein-base-9b"]
    #expect(try report(base).violations == ["FLUX.2 Klein requires --data."])
    let quantized = try report(base + ["--data", "/tmp/data", "--base-quantization-bits", "8"])
    #expect(quantized.violations == ["--base-quantization-bits is not supported by FLUX.2 Klein. It applies to Krea 2."])
    let synthetic = try report(["image", "train-lora", "--output", "/tmp/style.safetensors", "--synthetic-samples", "2"])
    #expect(synthetic.family == "krea" && synthetic.violations.isEmpty, "Krea 2 trains without a dataset")
}

@Test func lightningGuidanceIsComparedAsANumber() throws {
    let lightning = ["image", "generate", "-p", "edit", "--input", "/tmp/in.png", "--model", "image-qwen-edit-2511-lightning"]
    #expect(try report(lightning + ["--cfg", "1.0", "--steps", "4"]).violations.isEmpty)
    #expect(try report(lightning + ["--cfg-scale", "1"]).violations.isEmpty)
    #expect(try report(lightning + ["--cfg", "4"]).violations == ["--cfg 4 is not supported by Qwen-Image-Edit Lightning; use 1."])
    // Lightning runs without guidance, so a negative prompt runs and has no effect.
    let negative = try report(lightning + ["--negative-prompt", "blurry"])
    #expect(negative.violations.isEmpty && negative.warnings.count == 1 && negative.warnings[0].hasPrefix("--negative-prompt has no effect"))
    #expect(try report(lightning + ["-s", "8"]).violations == [
        "--steps 8 is not supported by Qwen-Image-Edit Lightning; it runs 4. Remove --steps or pass 4."
    ])
}

@Test func ignoredImageOptionsWarnAndRejectedOnesFailBeforeLoad() throws {
    let krea = try report(["image", "generate", "-p", "a mug", "-m", "image-krea2-turbo", "--cfg", "4", "-n", "blurry"])
    #expect(krea.violations.isEmpty)
    #expect(krea.warnings == [
        "--negative-prompt has no effect with Krea 2. It applies to FLUX.2 Klein, Z-Image, HiDream-O1, SenseNova U1.5, "
            + "Qwen-Image 2.1, Qwen-Image 2.1 Turbo and Qwen-Image-Edit.",
        "--cfg has no effect with Krea 2. It applies to Nemotron Labs Image 30B-A3B, MiniMax-H3-Image, FLUX 3 Klein, FLUX.1-dev, FLUX.2 Klein, FLUX.2-dev, Z-Image, HiDream-O1, "
            + "SenseNova U1.5, Qwen-Image 2.1, Qwen-Image 2.1 Turbo, Qwen-Image-Edit, Qwen-Image-Edit Lightning, Ideogram 4, Ideogram 4.6 Dev and Cosmos3-Super 4-Step."
    ])
    let stacked = try report(["image", "generate", "-p", "a mug", "-m", "image-zimage-nano", "-l", "a.safetensors", "-l", "b.safetensors"])
    #expect(stacked.violations == ["Z-Image takes --lora at most 1 time; got 2."])
    let flux1 = try report(["image", "generate", "-p", "a mug", "-m", "image-flux1-dev", "-i", "/tmp/in.png"])
    #expect(flux1.violations == [
        "--input is not supported by FLUX.1-dev. It applies to MiniMax-H3-Image, FLUX 3 Klein, FLUX.2 Klein, FLUX.2-dev, Z-Image, HiDream-O1, "
            + "SenseNova U1.5, Qwen-Image 2.1, Qwen-Image 2.1 Turbo, Qwen-Image-Edit, Qwen-Image-Edit Lightning and Ideogram 4.6 Dev."
    ])
}

@Test func modelsTheImageCommandsCannotRunStopAtTheGate() throws {
    let shared = try report(["image", "generate", "-p", "a mug", "--model", "image-klein-shared"])
    #expect(shared.source == .excluded && shared.violations.count == 1)
    let turbo = try report(["image", "train-lora", "--output", "/tmp/style.safetensors", "--model", "image-krea2-turbo"])
    #expect(turbo.source == .excluded && turbo.violations.first?.hasPrefix("image-krea2-turbo can't run image train-lora") == true)
}

/// The Krea 2 trainer used to check four Klein options by value: their defaults ran without
/// effect and anything else was refused. The gate keeps both halves, warning for the default.
@Test func kleinOptionDefaultsRunOnKreaWithAWarning() throws {
    let krea = ["image", "train-lora", "--data", "/tmp/data", "--output", "/tmp/style.safetensors"]
    let cases: [(flag: String, defaults: [String], other: String)] = [
        ("--sample-steps", ["8"], "4"),
        ("--sample-cfg", ["1", "1.0"], "2.5"),
        ("--sample-lora-scale", ["1", "1.00"], "0.5"),
        ("--benchmark-warmup-steps", ["5"], "0")
    ]
    for (flag, defaults, other) in cases {
        for value in defaults {
            let tolerated = try report(krea + [flag, value])
            #expect(tolerated.family == "krea" && tolerated.violations.isEmpty, "\(flag) \(value)")
            #expect(tolerated.warnings == ["\(flag) has no effect with Krea 2. It applies to FLUX.2 Klein."])
            #expect(throws: Never.self) { try CLICapabilityGate.check(arguments: ["mere.run"] + krea + [flag, value]) }
        }
        #expect(try report(krea + [flag, other]).violations == ["\(flag) is not supported by Krea 2. It applies to FLUX.2 Klein."])
        #expect(throws: CLICapabilityGate.Rejection.self) {
            try CLICapabilityGate.check(arguments: ["mere.run"] + krea + [flag, other])
        }
    }
    let flux1 = ["image", "generate", "-p", "a mug", "-m", "image-flux1-dev"]
    #expect(try report(flux1 + ["-n", ""]).warnings == [
        "--negative-prompt has no effect with FLUX.1-dev. It applies to FLUX.2 Klein, Z-Image, HiDream-O1, SenseNova U1.5, "
            + "Qwen-Image 2.1, Qwen-Image 2.1 Turbo and Qwen-Image-Edit."
    ])
    #expect(try report(flux1 + ["-n", "blurry"]).violations.count == 1)
}

/// Every recipe spelling `image train-lora` accepts, in any case and with surrounding space,
/// chooses the recipe's trainer through the default rule and meets the Krea recipe rule the
/// way the recipe does, in `catalog resolve` (which prints `evaluate`) and in the gate.
@Test func everyRecipeSpellingResolvesLikeItsRecipe() throws {
    let recipe = try #require(MereRunCapabilityCatalog.imageTrainLoRA.options.first { $0.flag == "--recipe" })
    let aliases = try #require(recipe.choiceSpellings).aliases
    let spellings = recipe.choices.map { ($0, $0) } + aliases.map { ($0.key, $0.value) }
    #expect(spellings.count == 10)
    let base = ["image", "train-lora", "--data", "/tmp/data", "--output", "/tmp/style.safetensors"]
    for (spelling, canonical) in spellings {
        let trainsKlein = canonical == "klein-fast-style"
        for written in [spelling, spelling.uppercased(), " \(spelling.capitalized) "] {
            let blank = base + ["--recipe", written]
            let resolved = try report(blank)
            #expect(resolved.family == (trainsKlein ? "klein" : "krea"), "\(written)")
            #expect(resolved.model == (trainsKlein ? "image-flux2-klein-base-9b" : "image-krea2-raw"), "\(written)")
            #expect(resolved.violations.isEmpty && resolved.warnings.isEmpty, "\(written)")
            #expect(throws: Never.self, "\(written)") { try CLICapabilityGate.check(arguments: ["mere.run"] + blank) }

            let onKrea = blank + ["--model", "image-krea2-raw"]
            if trainsKlein {
                #expect(try report(onKrea).violations.count == 1, "\(written)")
                #expect(throws: CLICapabilityGate.Rejection.self, "\(written)") {
                    try CLICapabilityGate.check(arguments: ["mere.run"] + onKrea)
                }
            } else {
                #expect(try report(onKrea).violations.isEmpty, "\(written)")
            }
        }
    }
}
