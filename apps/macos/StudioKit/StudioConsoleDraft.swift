import Foundation
import MereRunContract

// The Command Console edits a capability, not a template. Where a designed task binds each
// contract option to a typed `StudioDraft` property, the console keeps one entry per flag and
// builds the argv from `MereRunCapabilityCatalog` itself: the command path, the positional
// arguments, then every option that carries a value, in the order the contract declares them.
//
// A console draft is seeded by reading the argv the template already produces for a
// `CommandDraft` (`StudioConsoleDraft.seed`), so opening a template — or a Library row's saved
// command — starts at exactly the command the app would have run, and `StudioConsoleDraftTests`
// holds that identity for every template in the catalog.

/// Every option of one capability, keyed by the flag the contract declares, plus its positional
/// arguments and anything typed by hand.
package struct StudioConsoleDraft: Codable, Equatable, Sendable {
    /// Positional values, in the order `MereRunCommandCapability.arguments` declares them.
    package var arguments: [String] = []
    /// One entry per flag the form carries a value for. A flag with no entry is not emitted.
    package var values: [String: StudioContractValue] = [:]
    /// Arguments the contract does not describe, split as a shell would and appended verbatim.
    package var extraArguments = ""
    /// nil identifies forms saved before inherited sampling values were omitted.
    package var modelSamplingDefaults: Bool? = true

    package init(
        arguments: [String] = [],
        values: [String: StudioContractValue] = [:],
        extraArguments: String = ""
    ) {
        self.arguments = arguments
        self.values = values
        self.extraArguments = extraArguments
    }

    package subscript(flag: String) -> StudioContractValue {
        get { values[flag] ?? .unset }
        set { values[flag] = newValue }
    }

    /// The text a flag carries, empty when it carries nothing.
    package func text(_ flag: String) -> String {
        switch self[flag] {
        case .text(let text): return text
        case .integer(let value): return String(value)
        case .number(let value): return StudioComposerPresets.argumentText(value)
        case .flag(let on): return on ? "true" : ""
        case .unset: return ""
        }
    }
}

extension StudioContractBinding where Draft == StudioConsoleDraft {
    /// One flag's entry. The flag doubles as the field id: the console has no typed draft
    /// property to name it after.
    package static func flag(_ flag: String) -> Self {
        Self(
            fieldID: flag,
            read: { $0[flag] },
            write: { draft, value in draft[flag] = value }
        )
    }

    /// One positional argument, by the index the contract declares it at.
    package static func argument(_ index: Int) -> Self {
        Self(
            fieldID: "argument.\(index)",
            read: { draft in
                guard index < draft.arguments.count else { return .unset }
                let value = draft.arguments[index]
                return value.isEmpty ? .unset : .text(value)
            },
            write: { draft, value in
                while draft.arguments.count <= index { draft.arguments.append("") }
                draft.arguments[index] = value.text ?? ""
            }
        )
    }
}

/// The console's form and argv, both read from `MereRunCapabilityCatalog`.
package enum StudioConsoleCommand {
    package static func connectionValidationMessage(for templateID: CommandTemplateID, draft: CommandDraft) -> String? {
        guard [.apiServe, .musicServe, .worldServe, .visionServe].contains(templateID),
              !["127.0.0.1", "localhost", "::1"].contains(draft.host.trimmingCharacters(in: .whitespacesAndNewlines)),
              draft.apiKey.isBlank else { return nil }
        return "An API key is required before serving beyond this Mac."
    }

    /// A capability's positional arguments as contract fields, so the form draws them with the
    /// same controls it draws options with. They file under their own eyebrow, ahead of the
    /// contract's groups, the way the Command view lists them.
    package static func argumentFields(for capability: MereRunCommandCapability) -> [StudioContractField<StudioConsoleDraft>] {
        capability.arguments.enumerated().map { index, argument in
            StudioContractField(
                option: MereRunCapabilityOption(
                    flag: argument.name,
                    label: argument.label,
                    kind: argument.kind,
                    required: argument.required
                ),
                bindings: [.argument(index)]
            )
        }
    }

    /// Every option the model the form runs takes, in contract order, each narrowed to its
    /// family (`StudioOptionScope`); every option the capability declares when the family is not
    /// known. Nothing else is filtered: the console is the surface that must reach an option no
    /// designed task has a control for. The options the family leaves out are listed under the
    /// form's note (`StudioOptionScope.notice(form:)`), with their values kept.
    package static func optionFields(
        for capability: MereRunCommandCapability,
        scope: StudioOptionScope? = nil
    ) -> [StudioContractField<StudioConsoleDraft>] {
        (scope?.options ?? capability.options).map {
            let flag = $0.flag
            let binding = StudioContractBinding<StudioConsoleDraft>(
                fieldID: flag,
                read: { StudioSamplingDefaults.migrating($0, capability: capability)[flag] },
                write: { draft, value in
                    draft = StudioSamplingDefaults.migrating(draft, capability: capability)
                    draft[flag] = value
                }
            )
            return StudioContractField(option: $0, bindings: [binding], family: scope?.family?.id)
        }
    }

    /// The rows of one eyebrow group, in the order both the console and the Command view show
    /// them: positionals first, then the contract's own groups.
    package static func groups(for capability: MereRunCommandCapability, scope: StudioOptionScope? = nil) -> [StudioConsoleGroup] {
        var groups: [StudioConsoleGroup] = []
        let arguments = argumentFields(for: capability)
        if !arguments.isEmpty {
            groups.append(StudioConsoleGroup(group: .arguments, fields: arguments))
        }
        let options = optionFields(for: capability, scope: scope)
        for group in StudioContractGroup.allCases {
            let fields = options.filter { $0.group == group }
            guard !fields.isEmpty else { continue }
            groups.append(StudioConsoleGroup(group: .contract(group), fields: fields))
        }
        return groups
    }

    /// Whether each flag carries a value, and what it in turn depends on, so `ContractForm`
    /// can hide a row whose `depends_on` option is empty.
    package static func dependencies(
        for capability: MereRunCommandCapability,
        draft: StudioConsoleDraft
    ) -> [String: (carries: Bool, dependsOn: String?)] {
        var entries: [String: (carries: Bool, dependsOn: String?)] = [:]
        for option in capability.options {
            entries[option.flag] = (carries(option, in: draft), option.dependsOn)
        }
        return entries
    }

    /// What the console will launch: the command path, the positional arguments the draft fills,
    /// every option that carries a value in the contract's own order, then anything typed into
    /// Extra arguments.
    ///
    /// A value is emitted exactly when the draft holds one, rather than when it differs from the
    /// contract's declared default: the console is the raw surface, and what it shows is what it
    /// runs. A repeatable option emits once per non-empty line.
    package static func arguments(
        for capability: MereRunCommandCapability,
        draft: StudioConsoleDraft,
        secretFlags: Set<String> = []
    ) -> [String] {
        let draft = StudioSamplingDefaults.migrating(draft, capability: capability)
        var argv = capability.command
        // A repeatable last positional (`vision face batch a b c`) takes every value after it.
        let positionals = capability.arguments.last?.repeatable == true
            ? draft.arguments.count
            : min(capability.arguments.count, draft.arguments.count)
        for index in 0..<positionals {
            let value = draft.arguments[index].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !value.isEmpty else { continue }
            argv.append(value)
        }
        for option in capability.options {
            // A secret never reaches argv: `commandDraft` puts it in the environment instead.
            guard !secretFlags.contains(option.flag), carries(option, in: draft) else { continue }
            if option.kind == .boolean {
                argv.append(option.flag)
                continue
            }
            // A value that starts with "-" rides joined to its flag, the one spelling
            // ArgumentParser reads as a value (`--target-peak-db=-1`).
            for value in values(option, in: draft) {
                argv += ArgumentBuilder.optionArguments(option.flag, value)
            }
        }
        argv += ShellWords.split(draft.extraArguments)
        return argv
    }

    /// The reason the command cannot run yet, in the contract's own words: a required positional
    /// or a required option with nothing in it. With the scope of the command line that
    /// launches, the CLI gate's own sentence follows the form's checks: an excluded model, a
    /// family a required option is missing for, an Extra argument the family refuses.
    package static func validationMessage(
        for capability: MereRunCommandCapability,
        draft: StudioConsoleDraft,
        launching scope: StudioOptionScope? = nil
    ) -> String? {
        for (index, argument) in capability.arguments.enumerated() where argument.required {
            let value = index < draft.arguments.count ? draft.arguments[index] : ""
            if value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return "\(argument.label) is required."
            }
        }
        for option in capability.options where option.required && option.kind != .boolean {
            if !carries(option, in: draft) {
                return "\(option.label) (\(option.flag)) is required."
            }
        }
        if ["music.ace", "music.ace-serve"].contains(capability.id), draft[CommandFlags.MusicAce.acceptModelLicense].flag != true {
            return "Accept the ACE Music V1 Flash Community License Agreement before generating."
        }
        for option in capability.options where carries(option, in: draft) {
            for value in values(option, in: draft) {
                if option.kind == .integer, Int(value) == nil {
                    return "\(option.label) must be a whole number."
                }
                if option.kind == .number, Double(value)?.isFinite != true {
                    return "\(option.label) must be a finite number."
                }
                if !option.choices.isEmpty, !option.choices.contains(value), option.kind != .boolean {
                    return "Choose a supported value for \(option.label): \(option.choices.joined(separator: ", "))."
                }
            }
        }
        // Any command that declares a reply budget shares the runtime's bounds: Chat, Code, and
        // the vision commands all reject a zero or negative budget, and Chat's context size caps
        // it. Capabilities without `--context-size` read as unbounded above.
        if let budget = capability.options.first(where: { $0.flag == "--max-tokens" }) {
            let maxTokens = Int(draft.text("--max-tokens")) ?? budget.defaultValue.flatMap { Int($0) }
            if let issue = TextChatTokenBudget.issue(maxTokens: maxTokens, contextSize: Int(draft.text("--context-size"))) {
                let flag = "--" + issue.field.replacingOccurrences(of: "_", with: "-")
                let label = capability.options.first { $0.flag == flag }?.label ?? flag
                return "\(label) \(issue.message)."
            }
        }
        if capability.id == "image.decompose" {
            do {
                _ = try ImageLayerPlan(
                    specification: draft.text("--prompt"), count: Int(draft.text("--num-layers")),
                    boxes: values(capability.options.first { $0.flag == "--box" }, in: draft)
                )
            } catch { return error.localizedDescription }
        }
        if let message = StudioCommandChecks.message(for: capability, draft: draft) { return message }
        // A launch waits for the CLI's answer about a command line only it can place.
        if scope?.awaitsCLI == true { return StudioOptionScope.awaitingCLIMessage }
        return scope?.refusal
    }

    /// Where the run will write, when the contract names the option that says so. `JobStore`
    /// creates the enclosing folder from this and `ArtifactResolver` adopts the file.
    package static func outputPath(for capability: MereRunCommandCapability, draft: StudioConsoleDraft) -> String {
        guard let flag = capability.output.flag else { return "" }
        return values(capability.options.first { $0.flag == flag }, in: draft).first ?? ""
    }

    /// The draft the console starts from: the argv `template` already builds for `draft`, read
    /// back into contract values. Opening a template, or a Library row's saved command, therefore
    /// starts at exactly the command the app would have run.
    package static func seed(template: CommandTemplate, draft: CommandDraft, source: StudioScopeSource) -> StudioConsoleDraft {
        guard let capability = template.id.capability else {
            return StudioConsoleDraft(extraArguments: draft.extraArguments)
        }
        return seed(capability: capability, arguments: template.arguments(from: draft, source: source))
    }

    /// The same reading, from argv the caller already has: a Library row records the exact
    /// arguments its run launched, so "Edit command" reopens the console on that command rather
    /// than on the draft it was built from.
    ///
    /// Options are read by `StudioArgvToken.read`, so an alias lands under its canonical flag and
    /// an option takes a separate value exactly when its kind takes one — a negative number after
    /// a numeric option is its value, not another flag.
    package static func seed(capability: MereRunCommandCapability, arguments argv: [String]) -> StudioConsoleDraft {
        var console = StudioConsoleDraft()
        var extras: [String] = []
        let tokens = StudioArgvToken.read(Array(argv.dropFirst(capability.command.count)), capability: capability)
        var index = 0
        while index < tokens.count {
            switch tokens[index] {
            case let .option(flag, _, values):
                guard let option = capability.options.first(where: { $0.flag == flag }) else { break }
                if option.kind == .boolean {
                    console[flag] = .flag(true)
                } else {
                    let value = values.first ?? ""
                    let previous = console.text(flag)
                    console[flag] = .text(option.repeatable && !previous.isEmpty ? previous + "\n" + value : value)
                }
            case .positional(let token)
                where console.arguments.count < capability.arguments.count || capability.arguments.last?.repeatable == true:
                // A repeatable last positional (`vision face batch a b c`) keeps taking bare tokens.
                console.arguments.append(token)
            case .positional(let token):
                extras.append(token)
            case .undeclared(let token):
                extras.append(token)
                // An option the contract does not describe keeps the value typed after it.
                if token.hasPrefix("--"), !token.contains("="), index + 1 < tokens.count,
                   case .positional(let value) = tokens[index + 1] {
                    extras.append(value)
                    index += 1
                }
            }
            index += 1
        }
        console.extraArguments = extras.shellQuoted()
        return console
    }

    /// The `CommandDraft` the job lifecycle reads alongside the console's argv: the seed with the
    /// destination the console's own form names, so the output folder is prepared and the written
    /// file is adopted as the run's artifact.
    package static func commandDraft(
        seed: CommandDraft,
        template: CommandTemplate,
        capability: MereRunCommandCapability,
        draft: StudioConsoleDraft
    ) -> CommandDraft {
        var command = seed
        command.samplingOverrides = Set(capability.options.filter {
            StudioSamplingDefaults.applies(to: $0.flag, in: capability) && carries($0, in: draft)
        }.map(\.flag))
        let defaults = Dictionary(capability.options.map { ($0.flag, $0.defaultValue ?? "") }, uniquingKeysWith: { first, _ in first })
        func value(_ flag: String) -> String { draft.values[flag] == nil ? (defaults[flag] ?? "") : draft.text(flag) }
        func argument(ofKind kinds: [MereRunCapabilityValueKind]) -> String? {
            guard let index = capability.arguments.firstIndex(where: { kinds.contains($0.kind) }),
                  index < draft.arguments.count else { return nil }
            return draft.arguments[index]
        }
        // A positional is the prompt only when the contract says it is text; a file positional
        // (`audio enhance <audio>`) is the run's input, so the Library row knows what it read.
        command.prompt = ["--prompt", "--text", "--query"].first(where: { defaults[$0] != nil }).map(value)
            ?? argument(ofKind: [.string, .choice]) ?? ""
        command.secondaryText = ["--negative-prompt", "--system", "--system-prompt", "--lyrics"]
            .first(where: { defaults[$0] != nil }).map(value) ?? ""
        command.model = value("--model")
        if defaults["--host"] != nil {
            command.host = value("--host").isEmpty ? "127.0.0.1" : value("--host")
        }
        command.port = Int(value("--port")) ?? seed.port
        if [.modelPull, .modelInfo, .modelRemove, .modelRuntimeGet, .modelRuntimeSet].contains(template.id) {
            command.model = draft.arguments.first ?? ""
        }
        command.inputPath = ["--input", "--image", "--audio", "--video", "--data", "--dataset"]
            .first(where: { defaults[$0] != nil }).map(value)
            ?? argument(ofKind: [.file, .directory]) ?? ""
        command.outputPath = outputPath(for: capability, draft: draft)
        command.width = Int(value("--width")) ?? 0
        command.height = Int(value("--height")) ?? 0
        command.steps = Int(value("--steps")) ?? seed.steps
        command.seed = value("--seed")
        command.cfgScale = Double(value("--cfg")) ?? seed.cfgScale
        command.strength = Double(value("--strength")) ?? 0
        command.sigmaShift = Double(value("--sigma-shift")) ?? 0
        command.referenceImagePaths = value("--ref-image")
        command.imageMaskPath = value("--mask").isEmpty ? nil : value("--mask")
        command.imageOutpaint = value("--outpaint").isEmpty ? nil : value("--outpaint")
        command.imageMaskFeather = Int(value("--mask-feather"))
        if template.id == .imageUpscale {
            command.imageUpscaleScale = Int(value("--scale"))
            command.imageUpscaleCreativity = Int(value("--creativity"))
            command.modelRoot = value("--model-path")
            command.quiet = draft["--quiet"].flag == true
        }
        command.loraPath = value("--lora")
        command.loraScale = Double(value("--lora-scale")) ?? 1
        command.maxTokens = Int(value("--max-tokens")) ?? 0
        command.contextSize = Int(value("--context-size")) ?? 0
        command.temperature = Double(value("--temperature")) ?? seed.temperature
        command.topP = Double(value("--top-p")) ?? seed.topP
        command.visionJSONOutputPath = value("--json-output")
        command.visionMaskOutputDirectory = value("--mask-output-dir")
        command.structuredPromptOutputPath = value("--structured-prompt-output")
        command.musicRecipeOutput = value("--recipe-output")
        command.musicLRCOutput = value("--lrc-output")
        command.musicDAWBundle = value("--daw-bundle")
        command.timingsOutputPath = value("--timings-output")
        command.durationSeconds = Double(value("--duration")) ?? seed.durationSeconds
        command.fps = Int(value("--fps")) ?? seed.fps
        command.numFrames = Int(value("--num-frames")) ?? seed.numFrames
        command.musicInteractive = draft["--interactive"].flag == true
        command.musicPlay = draft["--play"].flag == true
        command.all = draft["--all"].flag == true
        command.force = draft["--force"].flag == true
        command.dryRun = draft["--dry-run"].flag == true
        command.preflight = draft["--preflight"].flag == true
        command.json = draft["--json"].flag == true
        for (flag, keyPath) in CommandLaunchEnvironment.secretFlags(for: template.id) where draft.values[flag] != nil {
            command[keyPath: keyPath] = draft.text(flag)
        }
        return command
    }

    // MARK: Values

    /// Whether the draft gives `option` something the argv would carry.
    private static func carries(_ option: MereRunCapabilityOption, in draft: StudioConsoleDraft) -> Bool {
        if option.kind == .boolean { return draft[option.flag].flag == true }
        return !values(option, in: draft).isEmpty
    }

    /// The values one option contributes: one for a plain option, one per non-empty line for a
    /// repeatable one.
    private static func values(_ option: MereRunCapabilityOption?, in draft: StudioConsoleDraft) -> [String] {
        guard let option else { return [] }
        let text = draft.text(option.flag)
        guard !text.isEmpty else { return [] }
        guard option.repeatable else {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? [] : [trimmed]
        }
        return text
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }
}

/// What the console will launch for one template: the argv, the `CommandDraft` the job
/// lifecycle reads beside it (the destination, and any secret that travels in the environment),
/// and the reason it cannot run yet.
///
/// A template the contract describes builds its argv from `MereRunCapabilityCatalog`. The Custom
/// row has no capability and keeps the catalog's own raw-argument path, which is the one editor
/// the console still writes by hand. A template that hands off to another product has nothing to
/// launch, and initializes to nil.
package struct StudioConsoleRun {
    package let arguments: [String]
    package let commandDraft: CommandDraft
    package let validationMessage: String?

    /// The form's scope decides what launches: a value the model does not use stays in `draft`
    /// but not in `arguments`, and the validation reads what launches.
    package init?(template: CommandTemplate, draft: StudioConsoleDraft, seed: CommandDraft, source: StudioScopeSource) {
        guard template.externalURL == nil else { return nil }
        guard let capability = source.capability(for: template.id) else {
            var command = seed
            command.extraArguments = draft.extraArguments
            arguments = template.arguments(from: command, source: source)
            commandDraft = command
            validationMessage = template.validationMessage(for: command, source: source)
            return
        }
        let secretFields = CommandLaunchEnvironment.secretFlags(for: template.id)
        var launchSeed = seed
        for (flag, keyPath) in secretFields where draft.values[flag] != nil {
            launchSeed[keyPath: keyPath] = draft.text(flag)
        }
        let scoped = draft.scoped(to: source.scope(capability: capability, form: draft))
        let allArguments = StudioConsoleCommand.arguments(for: capability, draft: scoped)
        let effective = StudioConsoleCommand.seed(capability: capability, arguments: allArguments)
        var execution = StudioExecution(templateID: template.id, arguments: allArguments)
        for flag in secretFields.keys { execution = execution.replacing(flag, with: nil) }
        arguments = execution.arguments
        commandDraft = StudioConsoleCommand.commandDraft(
            seed: launchSeed, template: template, capability: capability, draft: effective
        )
        validationMessage = StudioConsoleCommand.validationMessage(
            for: capability, draft: effective,
            launching: source.scope(capability: capability, commandLine: allArguments)
        ) ?? StudioConsoleCommand.connectionValidationMessage(for: template.id, draft: commandDraft)
    }
}

/// One eyebrow of the console's form.
package struct StudioConsoleGroup: Identifiable {
    package let group: StudioCommandRowGroup
    package let fields: [StudioContractField<StudioConsoleDraft>]

    package var id: StudioCommandRowGroup { group }
    package var title: String { group.title }
}
