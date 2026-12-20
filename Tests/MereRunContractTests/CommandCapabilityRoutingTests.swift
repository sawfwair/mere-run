import Foundation
import Testing

@testable import MereRunContract

@Test func previousChatIDsWorkWithoutARuntimeIdentifier() {
    typealias Family = MereRunCapabilityCatalog.TextChatFamily
    let previous: [String: Family] = [
        "text-chat-psi-agent": .psi,
        "text-chat-gemma4-nano": .gemma4,
        "text-chat-gemma4-max": .gemma4,
        "text-chat-gemma4-turbo": .gemma4,
        "text-chat-q36-nano": .q35,
        "text-chat-q36-nano-gguf": .gguf,
    ]
    for (id, expected) in previous {
        #expect(Family(managedModel: id) == expected)
        #expect(Family(rawValue: id) == nil)
    }
    for other in [
        "text-chat-gemma4-turbo-acoustic-projector", "image-klein-nano", "TEXT-CHAT-PSI-AGENT",
        " text-chat-psi-agent", "text-chat-psi-agent-local", "org/text-chat-psi-agent", "./text-chat-psi-agent"
    ] {
        #expect(Family(managedModel: other) == nil)
    }
    let chat = MereRunCapabilityCatalog.textChat
    let invocation = MereRunCommandInvocation(capability: chat, arguments: ["--model", "text-chat-psi-agent"])
    let resolved = chat.resolveFamily(invocation) { _ in
        Issue.record("A previous chat ID should not require a runtime probe")
        return nil
    }
    #expect(resolved == .family(id: "psi", model: "text-chat-glm-4.7-flash", source: .model))
}

@Test func aDecodedCatalogKeepsItsExplicitFormerIDs() throws {
    let chat = MereRunCapabilityCatalog.textChat
    let previous = "text-chat-psi-agent"
    let legacy = MereRunCommandCapability(
        id: chat.id, command: chat.command, title: chat.title, summary: chat.summary,
        options: chat.options, output: chat.output,
        routing: .init(modelFlags: ["--model"], families: [.init(id: "psi", title: "GLM", models: [previous])])
    )
    let decoded = try JSONDecoder().decode(MereRunCommandCapability.self, from: JSONEncoder().encode(legacy))
    let invocation = MereRunCommandInvocation(capability: decoded, arguments: ["--model", previous])
    #expect(decoded.resolveFamily(invocation) == .family(id: "psi", model: previous, source: .model))
}

@Test func unlistedModelProbesReceiveTheOriginalSpelling() {
    let train = MereRunCapabilityCatalog.imageTrainLoRA
    let previous = "image-klein-nano"
    let invocation = MereRunCommandInvocation(capability: train, arguments: ["--model", previous])
    #expect(train.resolveFamily(invocation) == .unidentified(model: previous))
    let resolved = train.resolveFamily(invocation) { model in
        #expect(model == previous)
        return .family("klein")
    }
    #expect(resolved == .family(id: "klein", model: previous, source: .identified))
}

@Test func previousIDsRespectExclusionsAndSelectorWarnings() throws {
    let image = MereRunCapabilityCatalog.imageGenerate
    let excluded = try #require(image.routing?.excludedModel(id: "image-flux2-klein-shared"))
    #expect(image.routing?.excludedModel(id: "image-klein-shared") == excluded)
    let generate = MereRunCommandInvocation(capability: image, arguments: ["--model", "image-klein-shared"])
    #expect(image.resolveFamily(generate) == .excluded(excluded))

    let speech = MereRunCapabilityCatalog.speechTranscribe
    let translate = MereRunCommandInvocation(
        capability: speech, arguments: ["--task", "translate", "--model", "speech-asr-parakeet"]
    )
    let report = speech.resolutionReport(translate)
    #expect(report.family == "qwen3-asr")
    #expect(report.violations.isEmpty)
    #expect(report.warnings.contains { $0.contains("speech-asr-parakeet has no effect") })
}

// MARK: - Every routed capability in the catalog is well formed

private let routed = MereRunCapabilityCatalog.document.commands.compactMap { capability in
    capability.routing.map { (capability, $0) }
}

@Test func routedCapabilitiesDeclareUniqueFamiliesAndKnownFlags() {
    #expect(!routed.isEmpty)
    for (capability, routing) in routed {
        let id = capability.id
        let familyIDs = routing.families.map(\.id)
        let flags = Set(capability.options.map(\.flag))
        #expect(!familyIDs.isEmpty, "\(id): routing declares no family")
        #expect(Set(familyIDs).count == familyIDs.count, "\(id): duplicate family ids")
        #expect(familyIDs.allSatisfy { $0.range(of: #"^[a-z0-9]+(-[a-z0-9.]+)*$"#, options: .regularExpression) != nil },
                "\(id): family ids are kebab-case")
        #expect(Set(routing.modelFlags).isSubset(of: flags), "\(id): model flags must be declared options")
        for family in routing.families {
            if family.localCheckpointOnly {
                #expect(family.models.isEmpty && !routing.modelFlags.isEmpty,
                        "\(id) \(family.id): local checkpoint families need a model flag and no managed ids")
            }
            if let modelFlag = family.modelFlag {
                #expect(flags.contains(modelFlag), "\(id) \(family.id): model flag \(modelFlag) is not declared")
            }
            for selector in family.selectors {
                expectValid(selector, in: capability, context: "\(id) \(family.id) selector")
            }
        }
        for rule in routing.defaultModels {
            for condition in rule.whenAny {
                expectValid(condition, in: capability, context: "\(id) default rule")
            }
        }
        let excluded = Set(routing.excludedModels.map(\.id))
        #expect(excluded.count == routing.excludedModels.count, "\(id): duplicate excluded ids")
        #expect(routing.excludedModels.allSatisfy { !$0.reason.isEmpty }, "\(id): excluded models need a reason")
        let listed = Set(routing.families.flatMap(\.models))
        #expect(listed.isDisjoint(with: excluded), "\(id): \(listed.intersection(excluded)) are both listed and excluded")
        let identified = Set(routing.identifiedModels)
        #expect(identified.count == routing.identifiedModels.count, "\(id): duplicate identified ids")
        // An id both identified and excluded stays refused until the identifier finds a root the
        // command loads first.
        for model in identified.intersection(excluded) {
            guard let flag = routing.modelFlags.last else { continue }
            let resolution = capability.resolveFamily(MereRunCommandInvocation(capability: capability, arguments: [flag, model]))
            #expect(routing.excludedModel(id: model).map { resolution == .excluded($0) } == true, "\(id) \(model)")
        }
        #expect(identified.isEmpty || !routing.modelFlags.isEmpty, "\(id): identified models need a model flag")
    }
}

@Test func noModelBelongsToTwoFamiliesWhoseSelectorsCanBothMatch() {
    for (capability, routing) in routed {
        for (index, first) in routing.families.enumerated() {
            for second in routing.families.dropFirst(index + 1) {
                let shared = Set(first.models).intersection(second.models)
                guard !shared.isEmpty || routing.routesBySelectors else { continue }
                let disjoint = first.selectors.contains { left in second.selectors.contains(where: left.excludes) }
                #expect(disjoint, "\(capability.id): \(first.id) and \(second.id) can both match \(shared.sorted())")
            }
        }
    }
}

@Test func everyFamilyIsReachable() {
    for (capability, routing) in routed {
        // A family reached only through an identified model is checked by the CLI's identifier
        // tests, which know which checkpoints each identified model can land on.
        for family in routing.families where family.models.isEmpty && !family.localCheckpointOnly && !routing.routesBySelectors
            && routing.identifiedModels.isEmpty {
            #expect(
                routing.defaultModels.contains { $0.family == family.id },
                "\(capability.id) \(family.id) lists no model, so a default rule has to name it"
            )
        }
    }
}

/// A macOS default rule names one family, or lists candidates the CLI picks between by machine.
/// Candidates that span families resolve through the caller's `chooseDefault`; Core's
/// `ModelFamilyIdentifier` must register a chooser for them (`ManagedModelFamilyCoverageTests`).
@Test func everyDefaultRuleResolvesToOneFamilyOnMacOS() {
    for (capability, routing) in routed {
        for rule in routing.defaultModels where rule.applies(on: "macos") {
            if rule.family == nil, rule.models.count == 1, routing.identifiedModels.contains(rule.models[0]) {
                continue  // the identifier answers it, as for an explicit --model
            }
            let families = rule.family.map { [$0] }
                ?? Array(Set(rule.models.flatMap { model in routing.families.filter { $0.models.contains(model) }.map(\.id) }))
            let machineChosen = rule.family == nil && rule.models.count > 1
                && rule.models.allSatisfy { model in routing.families.contains { $0.models.contains(model) } }
            #expect(families.count == 1 || machineChosen && families.count > 1,
                    "\(capability.id): default \(rule.models) resolves to \(families)")
            #expect(families.allSatisfy { routing.family(id: $0) != nil }, "\(capability.id): default names an unknown family")
        }
        let blank = MereRunCommandInvocation(capability: capability, arguments: [])
        let chosen = capability.resolveFamily(blank, chooseDefault: { $0.last })
        guard case .family = chosen else {
            Issue.record("\(capability.id): a blank command line must resolve to a family on macOS, got \(chosen)")
            continue
        }
    }
}

@Test func aDefaultThatSpansFamiliesResolvesThroughTheMachineChooser() {
    enum TierFamily: String, MereRunFamilyID { case small, large }
    let tiers = MereRunCommandCapability(
        id: "tier.run", command: ["tier", "run"], title: "Run", summary: "A test capability.",
        options: [MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string)],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [.always("tier-small", "tier-large")],
            families: [
                .init(TierFamily.small, title: "Small", models: ["tier-small"]),
                .init(TierFamily.large, title: "Large", models: ["tier-large"])
            ]
        )
    )
    let blank = MereRunCommandInvocation(capability: tiers, arguments: [])
    #expect(tiers.resolveFamily(blank) == .unidentified(model: "tier-small, tier-large"))
    #expect(tiers.resolveFamily(blank, chooseDefault: { _ in "tier-large" }) == .family(id: "large", model: "tier-large", source: .defaultModel))
    #expect(tiers.resolveFamily(blank, chooseDefault: { _ in "tier-other" }) == .unidentified(model: "tier-small, tier-large"),
            "a choice outside the candidates is not trusted")
    #expect(tiers.resolutionReport(blank, chooseDefault: { _ in "tier-small" }).family == "small")
}

@Test func optionScopesNameDeclaredFamiliesAndValidValues() {
    for (capability, routing) in routed {
        let familyIDs = Set(routing.families.map(\.id))
        for option in capability.options {
            let context = "\(capability.id) \(option.flag)"
            let used = Set(option.families ?? Array(familyIDs))
            #expect(used.isSubset(of: familyIDs), "\(context): families \(used.subtracting(familyIDs))")
            #expect(Set(option.ignoredBy).isSubset(of: familyIDs), "\(context): ignored_by names an unknown family")
            #expect(used.isDisjoint(with: option.ignoredBy), "\(context): a family both uses and ignores it")
            // One unconditional rule per family; a family may carry several conditional rules, each
            // for a different way the command reaches the same behaviour.
            let unconditional = option.familyRules.filter(\.when.isEmpty).map(\.family)
            #expect(Set(unconditional).count == unconditional.count, "\(context): one unconditional rule per family")
            for family in Set(option.familyRules.map(\.family)) {
                let rules = option.familyRules.filter { $0.family == family }
                #expect(rules.count == 1 || rules.allSatisfy { !$0.when.isEmpty }, "\(context): \(family) mixes a plain rule with conditional ones")
            }
            for rule in option.familyRules {
                let ruleContext = "\(context) rule \(rule.family)"
                if option.ignoredBy.contains(rule.family) {
                    #expect(rule.values != nil || rule.range != nil, "\(ruleContext): name the values the family tolerates")
                    #expect(rule.defaultValue == nil && !rule.required && rule.maxCount == nil && rule.severity == .error,
                            "\(ruleContext): a rule on an ignoring family only lists tolerated values")
                } else {
                    #expect(used.contains(rule.family), "\(ruleContext): the family must use or ignore the option")
                    // `options(forFamily:)` has no command line to test a condition against.
                    #expect(rule.when.isEmpty, "\(ruleContext): only a rule on an ignoring family is conditional")
                }
                for condition in rule.when {
                    #expect(condition.flag != option.flag && capability.options.contains { $0.flag == condition.flag },
                            "\(ruleContext): a condition names another declared option")
                }
                // A Boolean is refused outright or not at all, and only while a condition holds.
                #expect(option.kind != .boolean || rule.values == ["false"] && !rule.when.isEmpty,
                        "\(ruleContext): a Boolean takes only a conditional refusal")
                for value in (rule.values ?? []) + [rule.defaultValue].compactMap({ $0 }) {
                    #expect(parses(value, as: option), "\(ruleContext): \(value) is not a valid \(option.kind)")
                    #expect(within(value, option.range), "\(ruleContext): \(value) is outside the option's range")
                }
                if rule.values?.count == 1 {
                    #expect(rule.defaultValue == nil, "\(ruleContext): a single allowed value is already the default")
                }
                if let range = rule.range, let min = range.min, let max = range.max {
                    #expect(min <= max, "\(ruleContext): empty range")
                }
                if rule.maxCount != nil {
                    #expect(option.repeatable, "\(ruleContext): max_count needs a repeatable option")
                }
            }
        }
    }
}

@Test func choiceSpellingsNameDeclaredChoices() {
    for capability in MereRunCapabilityCatalog.document.commands {
        for option in capability.options {
            guard let spellings = option.choiceSpellings else { continue }
            let context = "\(capability.id) \(option.flag)"
            #expect(option.kind == .choice, "\(context): only a choice has other spellings")
            for (alias, choice) in spellings.aliases {
                #expect(option.choices.contains(choice), "\(context): \(alias) names \(choice), which is not a choice")
                #expect(!option.choices.contains(alias), "\(context): \(alias) is already a choice")
                if spellings.ignoresCase {
                    #expect(alias == alias.lowercased(), "\(context): case-insensitive aliases are written lowercased")
                }
            }
        }
    }
}

@Test func spellingsAreUniqueWithinACapability() {
    for capability in MereRunCapabilityCatalog.document.commands {
        let spellings = capability.options.flatMap(\.spellings)
        #expect(Set(spellings).count == spellings.count, "\(capability.id): two options share a spelling")
    }
}

@Test func unroutedCapabilitiesCarryNoOptionScopes() {
    for capability in MereRunCapabilityCatalog.document.commands where capability.routing == nil {
        #expect(
            capability.options.allSatisfy { $0.families == nil && $0.ignoredBy.isEmpty && $0.familyRules.isEmpty },
            "\(capability.id) scopes options by family but declares no routing"
        )
    }
}

@Test func excludedModelsFailBeforeAnythingElse() {
    for (capability, routing) in routed {
        for excluded in routing.excludedModels {
            guard let flag = routing.modelFlags.last else { continue }
            let invocation = MereRunCommandInvocation(capability: capability, arguments: [flag, excluded.id])
            let report = capability.resolutionReport(invocation)
            let context = "\(capability.id) \(excluded.id)"
            guard excluded.severity == .error else {
                // A model the command accepts and replaces runs the default, with a warning.
                let plain = capability.resolutionReport(MereRunCommandInvocation(capability: capability, arguments: []))
                #expect(report.family == plain.family && report.model == plain.model && report.violations.isEmpty, "\(context)")
                #expect(report.warnings.count == 1 && report.warnings[0].contains(excluded.reason), "\(context): \(report.warnings)")
                continue
            }
            #expect(capability.resolveFamily(invocation) == .excluded(excluded), "\(context)")
            #expect(report.violations == ["\(excluded.id) can't run \(capability.command.joined(separator: " ")): \(excluded.reason)"])
        }
    }
}

/// A listing flag answers before the command reads anything else, so no option, excluded model,
/// or rule is checked; a model the command would refuse resolves as no family at all, and any
/// other keeps its family for the shells that scope their controls by it.
@Test func listingFlagsAreBooleansThatStopTheChecks() throws {
    for (capability, routing) in routed {
        for flag in routing.listingFlags {
            let option = try #require(capability.options.first { $0.flag == flag }, "\(capability.id) \(flag)")
            #expect(option.kind == .boolean, "\(capability.id) \(flag) must be a Boolean")
            guard let modelFlag = routing.modelFlags.last else { continue }
            for excluded in routing.excludedModels where excluded.severity == .error {
                let invocation = MereRunCommandInvocation(capability: capability, arguments: [flag, modelFlag, excluded.id])
                #expect(capability.resolveFamily(invocation) == .unrouted, "\(capability.id) \(flag) \(excluded.id)")
                #expect(capability.resolutionReport(invocation).violations.isEmpty)
            }
            let family = try #require(routing.families.first)
            let model = try #require(family.models.first)
            let listed = capability.resolutionReport(
                MereRunCommandInvocation(capability: capability, arguments: [flag, modelFlag, model])
            )
            #expect(listed.family == family.id && listed.violations.isEmpty && listed.warnings.isEmpty, "\(capability.id)")
        }
    }
    let listed = routed.filter { !$0.1.listingFlags.isEmpty }.map(\.0.id).sorted()
    #expect(listed == ["music.realtime", "music.transcribe", "speech.diarize-live", "speech.listen"])
}

private func expectValid(_ condition: MereRunFlagCondition, in capability: MereRunCommandCapability, context: String) {
    guard let option = capability.options.first(where: { $0.flag == condition.flag }) else {
        Issue.record("\(context): \(condition.flag) is not a declared option")
        return
    }
    for value in condition.values ?? [] {
        #expect(parses(value, as: option), "\(context): \(value) is not a valid \(condition.flag)")
    }
}

private func parses(_ value: String, as option: MereRunCapabilityOption) -> Bool {
    switch option.kind {
    case .integer: Int(value) != nil
    case .number: Double(value) != nil
    case .choice: option.choices.contains(value)
    case .boolean: value == "true" || value == "false"
    case .string, .file, .directory: true
    }
}

private func within(_ value: String, _ range: MereRunCapabilityRange?) -> Bool {
    guard let range, let number = Double(value) else { return true }
    return (range.min.map { number >= $0 } ?? true) && (range.max.map { number <= $0 } ?? true)
}

// MARK: - The resolver, on a capability that exercises every branch

private enum ClipFamily: String, MereRunFamilyID {
    case quick
    case full
    case wide
    case remote
}

private let clipOptions: [MereRunCapabilityOption] = [
    MereRunCapabilityOption(flag: "--model", aliases: ["-m"], label: "Model", kind: .string),
    MereRunCapabilityOption(flag: "--model-root", label: "Model root", kind: .directory),
    MereRunCapabilityOption(flag: "--backend", label: "Backend", kind: .choice, choices: ["local", "remote"],
                            defaultValue: "local"),
    MereRunCapabilityOption(flag: "--hq", label: "High quality", kind: .boolean),
    MereRunCapabilityOption(flag: "--steps", aliases: ["-s"], label: "Steps", kind: .integer, defaultValue: "8",
                            range: .init(min: 1, max: 100))
        .scoped(ClipFamily.except(.remote), .rule(.quick, values: ["4"]), .rule(.full, range: .init(min: 10, max: 60))),
    MereRunCapabilityOption(flag: "--cfg", label: "CFG", kind: .number)
        .scoped(ClipFamily.only(.full, ignoredBy: [.quick])),
    MereRunCapabilityOption(flag: "--image", label: "Image", kind: .file, repeatable: true)
        .scoped(ClipFamily.only(.full, .wide), .rule(.wide, required: true), .rule(.full, maxCount: 2, severity: .warning)),
    MereRunCapabilityOption(flag: "--mode", label: "Mode", kind: .choice, choices: ["fast", "slow", "exact"])
        .scoped(ClipFamily.rule(.full, values: ["slow", "exact"], defaultValue: "slow")),
    MereRunCapabilityOption(flag: "--strength", label: "Strength", kind: .number, defaultValue: "0.5")
        .scoped(ClipFamily.only(.full, ignoredBy: [.quick]), .rule(.quick, values: ["0.5"]))
]

private let clip = MereRunCommandCapability(
    id: "clip.render",
    command: ["clip", "render"],
    title: "Render clips",
    summary: "A test capability.",
    options: clipOptions,
    output: .init(kind: .text),
    routing: MereRunCapabilityRouting(
        modelFlags: ["--model-root", "--model"],
        defaultModels: [
            .init(whenAny: [.init(flag: "--hq")], models: ["clip-full"]),
            .always("clip-quick")
        ],
        families: [
            .init(ClipFamily.quick, title: "Quick", models: ["clip-quick", "clip-shared"],
                  selectors: [.init(flag: "--backend", values: ["local"])]),
            .init(ClipFamily.full, title: "Full", models: ["clip-full"]),
            .init(ClipFamily.wide, title: "Wide", models: ["clip-wide"]),
            .init(ClipFamily.remote, title: "Remote", models: ["clip-shared"],
                  selectors: [.init(flag: "--backend", values: ["remote"])])
        ],
        excludedModels: .models(["clip-lm"], reason: "It is a language model; use `clip caption`.")
    )
)

/// A capability without routing: every option, no family.
private let plain = MereRunCommandCapability(
    id: "plain.run", command: ["plain", "run"], title: "Run", summary: "A test capability.",
    options: [MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string)],
    output: .init(kind: .text)
)

private func invocation(_ arguments: String...) -> MereRunCommandInvocation {
    MereRunCommandInvocation(capability: clip, arguments: arguments)
}

@Test func theResolverFollowsTheDocumentedOrder() {
    let identify: (String) -> MereRunModelIdentification? = { model in
        switch model {
        case "Clip-Full": .managedModel("clip-full")
        case "/models/wide": .family("wide")
        case "/models/remote-looking": .family("remote")
        default: nil
        }
    }
    let cases: [(MereRunCommandInvocation, MereRunFamilyResolution)] = [
        (invocation(), .family(id: "quick", model: "clip-quick", source: .defaultModel)),
        (invocation("--hq"), .family(id: "full", model: "clip-full", source: .defaultModel)),
        (invocation("-m", "clip-full"), .family(id: "full", model: "clip-full", source: .model)),
        (invocation("--model=clip-wide"), .family(id: "wide", model: "clip-wide", source: .model)),
        (invocation("--model", "clip-full", "--model-root", "clip-wide"),
         .family(id: "wide", model: "clip-wide", source: .model)),
        (invocation("--model", "clip-shared"), .family(id: "quick", model: "clip-shared", source: .selector)),
        (invocation("--model", "clip-shared", "--backend", "remote"),
         .family(id: "remote", model: "clip-shared", source: .selector)),
        (invocation("--model", "clip-quick", "--backend", "remote"),
         .unmatched(model: "clip-quick", detail: "clip-quick can't run with these options: Quick needs --backend local.")),
        (invocation("--model", "clip-lm"),
         .excluded(.init(id: "clip-lm", reason: "It is a language model; use `clip caption`."))),
        (invocation("--model", "/models/unknown"), .unidentified(model: "/models/unknown")),
        (invocation("--model", "Clip-Full"), .family(id: "full", model: "clip-full", source: .model)),
        (invocation("--model", "/models/wide"), .family(id: "wide", model: "/models/wide", source: .identified)),
        (invocation("--model", "/models/remote-looking"),
         .unmatched(model: "/models/remote-looking",
                    detail: "/models/remote-looking can't run with these options: Remote needs --backend remote."))
    ]
    for (given, expected) in cases {
        #expect(clip.resolveFamily(given, identify: identify) == expected, "\(given.values)")
    }
    #expect(plain.resolveFamily(MereRunCommandInvocation(capability: plain, arguments: [])) == .unrouted)
}

/// A listed model can also be identified: what is installed decides first (an override root holds
/// a Full checkpoint whatever quick id or default names it), and the listed family applies when
/// the identifier can't tell.
@Test func aListedIdentifiedModelFallsBackToItsFamily() throws {
    let identify: (String) -> MereRunModelIdentification? = { _ in .family("full") }
    let listed = invocation("--model", "clip-quick")
    #expect(clip.resolveFamily(listed, identify: identify) == .family(id: "quick", model: "clip-quick", source: .model))

    let routing = try #require(clip.routing)
    let installed = MereRunCommandCapability(
        id: clip.id, command: clip.command, title: clip.title, summary: clip.summary, options: clip.options,
        output: clip.output,
        routing: MereRunCapabilityRouting(
            modelFlags: routing.modelFlags, defaultModels: routing.defaultModels, families: routing.families,
            excludedModels: routing.excludedModels, identifiedModels: ["clip-quick"]
        )
    )
    let read = { (arguments: [String], identify: (String) -> MereRunModelIdentification?) in
        installed.resolveFamily(MereRunCommandInvocation(capability: installed, arguments: arguments), identify: identify)
    }
    #expect(read(["--model", "clip-quick"], identify) == .family(id: "full", model: "clip-quick", source: .identified))
    #expect(read([], identify) == .family(id: "full", model: "clip-quick", source: .defaultModel))
    #expect(read(["--model", "clip-quick"], { _ in nil }) == .family(id: "quick", model: "clip-quick", source: .model))
    #expect(read([], { _ in nil }) == .family(id: "quick", model: "clip-quick", source: .defaultModel))
    #expect(read(["--model", "clip-lm"], identify)
        == .excluded(.init(id: "clip-lm", reason: "It is a language model; use `clip caption`.")))

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let json = String(decoding: try encoder.encode(try #require(installed.routing)), as: UTF8.self)
    #expect(json.contains(#""identified_models":["clip-quick"]"#))
    #expect(try JSONDecoder().decode(MereRunCapabilityRouting.self, from: Data(json.utf8)) == installed.routing)
}

@Test func selectorRoutedFamiliesCheckTheirOwnModelFlag() {
    enum ReaderFamily: String, MereRunFamilyID { case lighton, infinity }
    let reader = MereRunCommandCapability(
        id: "reader.read", command: ["reader", "read"], title: "Read", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--backend", label: "Backend", kind: .choice,
                                    choices: ["lighton", "infinity"], defaultValue: "lighton"),
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--infinity-model", label: "Infinity model", kind: .string)
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            families: [
                .init(ReaderFamily.lighton, title: "LightOn", models: ["reader-lighton"],
                      selectors: [.init(flag: "--backend", values: ["lighton"])]),
                .init(ReaderFamily.infinity, title: "Infinity", models: ["reader-infinity"],
                      selectors: [.init(flag: "--backend", values: ["infinity"])], modelFlag: "--infinity-model")
            ]
        )
    )
    let read = { (arguments: [String]) in
        reader.resolveFamily(MereRunCommandInvocation(capability: reader, arguments: arguments))
    }
    #expect(read([]) == .family(id: "lighton", model: nil, source: .selector))
    #expect(read(["--backend", "infinity", "--infinity-model", "reader-infinity"])
        == .family(id: "infinity", model: "reader-infinity", source: .selector))
    #expect(read(["--model", "/local/lighton"]) == .family(id: "lighton", model: "/local/lighton", source: .selector))
    #expect(read(["--model", "reader-infinity"]) == .unmatched(
        model: "reader-infinity",
        detail: "reader-infinity runs on Infinity, not LightOn; change the model or the selector flags."
    ))
}

/// A model whose checkpoint depends on what is installed resolves only through `identify`, as an
/// explicit model and as a default; without an answer it stays unidentified for a shell to ask
/// `catalog resolve`.
@Test func identifiedModelsResolveThroughTheIdentifier() throws {
    enum ReelFamily: String, MereRunFamilyID { case draft, full }
    let reel = MereRunCommandCapability(
        id: "reel.render", command: ["reel", "render"], title: "Reel", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--final", label: "Final", kind: .boolean)
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [.init(whenAny: [.init(flag: "--final")], models: ["reel-any"]), .always("reel-draft")],
            families: [
                .init(ReelFamily.draft, title: "Draft", models: ["reel-draft"]),
                .init(ReelFamily.full, title: "Full", models: [])
            ],
            identifiedModels: ["reel-any"]
        )
    )
    let installed: (String) -> MereRunModelIdentification? = { model in
        switch model {
        case "reel-any": .family("full")
        case "Reel-Any": .managedModel("reel-any")
        default: nil
        }
    }
    let resolve = { (arguments: [String], identify: (String) -> MereRunModelIdentification?) in
        reel.resolveFamily(MereRunCommandInvocation(capability: reel, arguments: arguments), identify: identify)
    }
    #expect(resolve(["--model", "reel-any"], installed) == .family(id: "full", model: "reel-any", source: .identified))
    #expect(resolve(["--model", "Reel-Any"], installed) == .family(id: "full", model: "reel-any", source: .identified))
    #expect(resolve(["--final"], installed) == .family(id: "full", model: "reel-any", source: .defaultModel))
    #expect(resolve(["--final"], { _ in nil }) == .unidentified(model: "reel-any"))
    #expect(resolve(["--model", "reel-any"], { _ in nil }) == .unidentified(model: "reel-any"))
    #expect(resolve([], { _ in nil }) == .family(id: "draft", model: "reel-draft", source: .defaultModel))

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let json = String(decoding: try encoder.encode(try #require(reel.routing)), as: UTF8.self)
    #expect(json.contains(#""identified_models":["reel-any"]"#))
    #expect(try JSONDecoder().decode(MereRunCapabilityRouting.self, from: Data(json.utf8)) == reel.routing)
    #expect(!String(decoding: try encoder.encode(try #require(clip.routing)), as: UTF8.self).contains("identified_models"))
}

/// One model in two families split by a flag's absence: the embedded-adapter family without the
/// flag, the adapter family with it.
@Test func anAbsentSelectorSplitsOneModelBetweenTwoFamilies() throws {
    enum TurboFamily: String, MereRunFamilyID { case embedded, adapter }
    let turbo = MereRunCommandCapability(
        id: "turbo.render", command: ["turbo", "render"], title: "Turbo", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--adapter", label: "Adapter", kind: .string),
            MereRunCapabilityOption(flag: "--steps", label: "Steps", kind: .integer)
                .scoped(TurboFamily.rule(.embedded, values: ["5"]))
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [.always("turbo-fast")],
            families: [
                .init(TurboFamily.embedded, title: "Embedded", models: ["turbo-fast"], selectors: [.absent("--adapter")]),
                .init(TurboFamily.adapter, title: "Adapter", models: ["turbo-fast"], selectors: [.init(flag: "--adapter")])
            ]
        )
    )
    let report = { (arguments: [String]) in
        turbo.resolutionReport(MereRunCommandInvocation(capability: turbo, arguments: arguments))
    }
    #expect(report([]).family == "embedded")
    #expect(report(["--model", "turbo-fast"]).family == "embedded")
    #expect(report(["--model", "turbo-fast", "--steps", "9"]).violations
        == ["--steps 9 is not supported by Embedded; it runs 5. Remove --steps or pass 5."])
    let lifted = report(["--model", "turbo-fast", "--adapter", "a.safetensors", "--steps", "9"])
    #expect(lifted.family == "adapter" && lifted.source == .selector && lifted.violations.isEmpty)

    let conditions = try #require(turbo.routing).families.map { try #require($0.selectors.first) }
    #expect(conditions[0].excludes(conditions[1]) && conditions[1].excludes(conditions[0]))
    #expect(!conditions[0].excludes(.init(flag: "--adapter", values: ["a"])), "an omitted value can read as its default")
    #expect(!conditions[0].excludes(.absent("--adapter")))

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let json = String(decoding: try encoder.encode(conditions), as: UTF8.self)
    #expect(json == #"[{"absent":true,"flag":"--adapter"},{"flag":"--adapter"}]"#)
    #expect(try JSONDecoder().decode([MereRunFlagCondition].self, from: Data(json.utf8)) == conditions)
}

/// When the selectors outrank the model, a listed model whose family's selectors fail runs as if
/// no model were named, and the report warns about it however the model is spelled.
@Test func selectorsThatOverrideTheModelReplaceItWithAWarning() throws {
    enum ListenFamily: String, MereRunFamilyID { case fast, deep }
    let listener = MereRunCommandCapability(
        id: "ear.listen", command: ["ear", "listen"], title: "Listen", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", aliases: ["-m"], label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--engine", label: "Engine", kind: .choice,
                                    choices: ["auto", "fast", "deep"], defaultValue: "auto")
                .scoped(ListenFamily.rule(.deep, values: ["auto", "deep"], severity: .warning)),
            MereRunCapabilityOption(flag: "--task", label: "Task", kind: .choice,
                                    choices: ["hear", "explain"], defaultValue: "hear")
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [
                .init(whenAny: [.init(flag: "--task", values: ["explain"]), .init(flag: "--engine", values: ["deep"])],
                      models: ["ear-deep"]),
                .always("ear-fast")
            ],
            families: [
                .init(ListenFamily.fast, title: "Fast", models: ["ear-fast"],
                      selectors: [.init(flag: "--task", values: ["hear"]), .init(flag: "--engine", values: ["auto", "fast"])]),
                .init(ListenFamily.deep, title: "Deep", models: ["ear-deep"],
                      selectors: [.init(flag: "--engine", values: ["auto", "deep"])])
            ],
            selectorsOverrideModel: true
        )
    )
    let identify: (String) -> MereRunModelIdentification? = { $0 == "EAR-FAST" ? .managedModel("ear-fast") : nil }
    let report = { (arguments: [String]) in
        listener.resolutionReport(MereRunCommandInvocation(capability: listener, arguments: arguments), identify: identify)
    }
    let honored = report(["--model", "ear-deep"])
    #expect(honored.family == "deep" && honored.source == .model && honored.warnings.isEmpty)

    let replaced = report(["--model", "ear-fast", "--task", "explain"])
    #expect(replaced.family == "deep" && replaced.model == "ear-deep" && replaced.source == .defaultModel)
    #expect(replaced.violations.isEmpty)
    #expect(replaced.warnings == ["--model ear-fast has no effect: the other options select Deep."])
    #expect(report(["-m", "EAR-FAST", "--task", "explain"]).warnings
        == ["--model EAR-FAST has no effect: the other options select Deep."])

    let named = report(["--model", "ear-deep", "--engine", "fast"])
    #expect(named.family == "fast" && named.model == "ear-fast")
    #expect(named.warnings == ["--model ear-deep has no effect: the other options select Fast."])

    // The default rules decide without rechecking the chosen family's selectors: the task
    // outranks an explicit engine, which then draws the rule's warning.
    let outranked = report(["--engine", "fast", "--task", "explain"])
    #expect(outranked.family == "deep" && outranked.violations.isEmpty)
    #expect(outranked.warnings == ["--engine fast has no effect with Deep; use auto or deep."])
    #expect(report(["--model", "ear-deep", "--engine", "fast", "--task", "explain"]).warnings
        == ["--engine fast has no effect with Deep; use auto or deep."])

    // The command's own router outranks the declared rules; the model follows the routed family.
    let routed = { (arguments: [String], family: String?) in
        listener.resolutionReport(
            MereRunCommandInvocation(capability: listener, arguments: arguments), identify: identify, routedFamily: { family }
        )
    }
    let rerouted = routed(["--model", "ear-fast", "--engine", "fast"], "deep")
    #expect(rerouted.family == "deep" && rerouted.model == "ear-deep" && rerouted.source == .defaultModel)
    #expect(rerouted.warnings == [
        "--model ear-fast has no effect: the other options select Deep.",
        "--engine fast has no effect with Deep; use auto or deep."
    ])
    #expect(routed(["--model", "ear-fast"], "fast") == report(["--model", "ear-fast"]))
    #expect(routed(["--model", "ear-fast"], "unknown") == report(["--model", "ear-fast"]))
    let local = routed(["--model", "/ears/deep"], "deep")
    #expect(local.family == "deep" && local.model == "/ears/deep" && local.source == .identified)
    #expect(routed(["-m", "EAR-FAST"], "deep").warnings == ["--model EAR-FAST has no effect: the other options select Deep."])

    // A router picks among runs; it never turns a model the command refuses into one it runs.
    let excluded = clip.resolveFamily(invocation("--model", "clip-lm"), routedFamily: { "full" })
    #expect(excluded == clip.resolveFamily(invocation("--model", "clip-lm")))
    guard case .excluded = excluded else { Issue.record("clip-lm must stay excluded, got \(excluded)"); return }
    let unmatched = clip.resolveFamily(invocation("--model", "clip-quick", "--backend", "remote"), routedFamily: { "remote" })
    guard case .unmatched = unmatched else { Issue.record("clip-quick on remote must stay unmatched, got \(unmatched)"); return }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let routing = try encoder.encode(try #require(listener.routing))
    #expect(String(decoding: routing, as: UTF8.self).contains(#""selectors_override_model":true"#))
    #expect(try JSONDecoder().decode(MereRunCapabilityRouting.self, from: routing) == listener.routing)
}

@Test func violationsCoverEveryScopeKindWithOneMessage() {
    let messages = { (family: String, arguments: [String]) in
        clip.violations(MereRunCommandInvocation(capability: clip, arguments: arguments), family: family)
            .map { "\($0.severity.rawValue): \($0.message)" }
    }
    #expect(messages("remote", ["--steps", "4"])
        == ["error: --steps is not supported by Remote. It applies to Quick, Full and Wide."])
    #expect(messages("quick", ["--cfg", "3"]) == ["warning: --cfg has no effect with Quick. It applies to Full."])
    #expect(messages("wide", ["--cfg", "3", "--image", "a"]) == ["error: --cfg is not supported by Wide. It applies to Full."])
    #expect(messages("quick", ["-s", "8"])
        == ["error: --steps 8 is not supported by Quick; it runs 4. Remove --steps or pass 4."])
    #expect(messages("quick", ["--steps", "4"]).isEmpty)
    #expect(messages("quick", ["--steps", "4.0"]).isEmpty, "a numeric value matches by number, as the CLI parses it")
    #expect(messages("quick", ["--steps", "04"]).isEmpty, "numbers match by value")
    #expect(messages("full", ["--steps", "70"])
        == ["error: --steps 70 is not supported by Full; use a value from 10 to 60."])
    #expect(messages("wide", []) == ["error: Wide requires --image."])
    #expect(messages("full", ["--image", "a", "--image", "b", "--image", "c"])
        == ["warning: Full takes --image at most 2 times; got 3."])
    #expect(messages("full", ["--mode", "fast"])
        == ["error: --mode fast is not supported by Full; use slow or exact."])
    #expect(messages("quick", ["--mode", "fast", "--steps=4", "--hq"]).isEmpty)
    #expect(messages("quick", ["--strength", "0.50"])
        == ["warning: --strength has no effect with Quick. It applies to Full."])
    #expect(messages("quick", ["--strength", "0.7"])
        == ["error: --strength is not supported by Quick. It applies to Full."])
    #expect(messages("wide", ["--strength", "0.5", "--image", "a"])
        == ["error: --strength is not supported by Wide. It applies to Full."])

    let report = clip.resolutionReport(invocation("--model", "clip-quick", "--cfg", "2", "--steps", "9"))
    #expect(report.family == "quick" && report.familyTitle == "Quick" && report.source == .model)
    #expect(report.violations == ["--steps 9 is not supported by Quick; it runs 4. Remove --steps or pass 4."])
    #expect(report.warnings == ["--cfg has no effect with Quick. It applies to Full."])
}

/// A rule on a family that ignores an option lists the values it lets through with a warning,
/// and choice spellings the CLI accepts resolve like the choice in rules and default conditions.
@Test func ignoredValueRulesAndChoiceSpellingsFollowTheCLI() {
    enum PressFamily: String, MereRunFamilyID { case fine, rough }
    let press = MereRunCommandCapability(
        id: "press.run", command: ["press", "run"], title: "Press", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(
                flag: "--recipe", label: "Recipe", kind: .choice, choices: ["fine-a", "rough-a"],
                choiceSpellings: .init(ignoresCase: true, aliases: ["old-fine": "fine-a"])
            ).scoped(PressFamily.rule(.rough, values: ["rough-a"])),
            MereRunCapabilityOption(flag: "--passes", label: "Passes", kind: .integer)
                .scoped(PressFamily.only(.fine, ignoredBy: [.rough]), .rule(.rough, range: .init(min: 8, max: 8))),
            MereRunCapabilityOption(flag: "--grain", label: "Grain", kind: .number)
                .scoped(PressFamily.only(.fine, ignoredBy: [.rough]))
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [
                .init(whenAny: [.init(flag: "--recipe", values: ["fine-a"])], models: ["press-fine"]),
                .always("press-rough")
            ],
            families: [
                .init(PressFamily.fine, title: "Fine", models: ["press-fine"]),
                .init(PressFamily.rough, title: "Rough", models: ["press-rough"])
            ]
        )
    )
    let report = { (arguments: [String]) in
        press.resolutionReport(MereRunCommandInvocation(capability: press, arguments: arguments))
    }
    for spelling in ["fine-a", "FINE-A", " Old-Fine "] {
        #expect(report(["--recipe", spelling]).family == "fine", "\(spelling)")
    }
    #expect(report(["--recipe", "Rough-A"]).family == "rough")
    #expect(report(["--recipe", "OLD-FINE", "--model", "press-rough"]).violations
        == ["--recipe OLD-FINE is not supported by Rough; it runs rough-a. Remove --recipe or pass rough-a."])
    #expect(report(["--recipe", "ROUGH-A", "--model", "press-rough"]).violations.isEmpty)

    let tolerated = report(["--passes", "8"])
    #expect(tolerated.violations.isEmpty && tolerated.warnings == ["--passes has no effect with Rough. It applies to Fine."])
    #expect(report(["--passes", "3"]).violations == ["--passes is not supported by Rough. It applies to Fine."])
    #expect(report(["--grain", "3"]).warnings == ["--grain has no effect with Rough. It applies to Fine."])
    #expect(!press.options(forFamily: "rough").map(\.flag).contains("--passes"), "still hidden on the ignoring family")
    let fine = report(["--model", "press-fine", "--passes", "3"])
    #expect(fine.violations.isEmpty && fine.warnings.isEmpty)
}

/// A rule that holds only while its conditions do: a full run ignores a preview flag on its
/// source-audio lane and refuses it on the lane it loads without, as `video generate` does with
/// `--skip-stage-2`. The refusal says when the family would take the option.
@Test func aConditionalRuleOnAnIgnoringFamilyRefusesOnlyWhileItHolds() throws {
    enum CutFamily: String, MereRunFamilyID { case draft, full }
    let cut = MereRunCommandCapability(
        id: "cut.render", command: ["cut", "render"], title: "Render", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--audio", label: "Audio", kind: .file, blankReadsAsOmitted: true)
                .scoped(CutFamily.only(.full)),
            MereRunCapabilityOption(flag: "--preview", label: "Preview", kind: .boolean)
                .scoped(CutFamily.only(.draft, ignoredBy: [.full]), .rule(.full, values: ["false"], when: [.absent("--audio")])),
            MereRunCapabilityOption(flag: "--reference", label: "Reference", kind: .string, repeatable: true)
                .scoped(CutFamily.only(.draft, ignoredBy: [.full]), .rule(.full, values: [""], when: [.absent("--audio")]))
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [.always("cut-draft")],
            families: [
                .init(CutFamily.draft, title: "Draft", models: ["cut-draft"]),
                .init(CutFamily.full, title: "Full", models: ["cut-full"])
            ]
        )
    )
    let report = { (arguments: [String]) in
        cut.resolutionReport(MereRunCommandInvocation(capability: cut, arguments: ["--model", "cut-full"] + arguments))
    }
    #expect(report(["--preview"]).violations == ["--preview is not supported by Full without --audio. It applies to Draft."])
    #expect(report(["--reference", "r.mp4", "--reference", "s.mp4"]).violations
        == ["--reference is not supported by Full without --audio. It applies to Draft."])
    #expect(report(["--preview", "--audio", " "]).violations.count == 1, "a blank --audio is not passed")

    let withAudio = report(["--audio", "a.wav", "--preview", "--reference", "r.mp4"])
    #expect(withAudio.violations.isEmpty)
    #expect(withAudio.warnings == [
        "--preview has no effect with Full. It applies to Draft.",
        "--reference has no effect with Full. It applies to Draft."
    ])
    #expect(report(["--reference", ""]).warnings == ["--reference has no effect with Full. It applies to Draft."],
            "an empty text value reads as omitted")
    #expect(!cut.options(forFamily: "full").map(\.flag).contains("--preview"), "still hidden on the ignoring family")

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let preview = try #require(cut.options.first { $0.flag == "--preview" })
    let json = String(decoding: try encoder.encode(preview), as: UTF8.self)
    #expect(json.contains(#""family_rules":[{"family":"full","values":["false"],"when":[{"absent":true,"flag":"--audio"}]}]"#))
    #expect(try JSONDecoder().decode(MereRunCapabilityOption.self, from: Data(json.utf8)) == preview)
    let unconditional = String(decoding: try encoder.encode(MereRunOptionFamilyRule(family: "full", values: ["1"])), as: UTF8.self)
    #expect(!unconditional.contains("when"))
}

@Test func aBooleanSelectorHoldsOnItsPresence() {
    enum ReadFamily: String, MereRunFamilyID { case single, compare }
    let reader = MereRunCommandCapability(
        id: "reader.read", command: ["reader", "read"], title: "Read", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--compare", label: "Compare", kind: .boolean),
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string)
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: [],
            families: [
                .init(ReadFamily.single, title: "Single", models: [], selectors: [.init(flag: "--compare", values: ["false"])]),
                .init(ReadFamily.compare, title: "Compare", models: [], selectors: [.init(flag: "--compare", values: ["true"])])
            ]
        )
    )
    let read = { (arguments: [String]) in
        reader.resolveFamily(MereRunCommandInvocation(capability: reader, arguments: arguments))
    }
    #expect(read([]) == .family(id: "single", model: nil, source: .selector))
    #expect(read(["--compare"]) == .family(id: "compare", model: nil, source: .selector))
    let selectors = reader.routing?.families.flatMap(\.selectors) ?? []
    #expect(selectors.map(reader.arguments(satisfying:)) == [[], ["--compare"]])
    #expect(reader.arguments(satisfying: .init(flag: "--model", values: ["a", "b"])) == ["--model", "a"])
    #expect(reader.arguments(satisfying: .init(flag: "--model")) == ["--model", "value"])
    #expect(reader.arguments(satisfying: .absent("--model")).isEmpty)
}

@Test func anEmptyTextValueOnlyWarns() {
    enum NoteFamily: String, MereRunFamilyID { case plain, noted }
    let note = MereRunCommandCapability(
        id: "note.write", command: ["note", "write"], title: "Write", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--note", label: "Note", kind: .string).scoped(NoteFamily.only(.noted)),
            MereRunCapabilityOption(flag: "--attachment", label: "Attachment", kind: .file).scoped(NoteFamily.only(.noted))
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            families: [
                .init(NoteFamily.plain, title: "Plain", models: ["note-plain"]),
                .init(NoteFamily.noted, title: "Noted", models: ["note-noted"])
            ]
        )
    )
    let messages = { (arguments: [String]) in
        note.violations(MereRunCommandInvocation(capability: note, arguments: arguments), family: "plain")
            .map { "\($0.severity.rawValue): \($0.message)" }
    }
    #expect(messages(["--note", ""]) == ["warning: --note has no effect with Plain. It applies to Noted."])
    #expect(messages(["--note", "x"]) == ["error: --note is not supported by Plain. It applies to Noted."])
    #expect(messages(["--attachment", ""]) == ["error: --attachment is not supported by Plain. It applies to Noted."],
            "an empty file still counts as passed")
}

@Test func optionsForAFamilyApplyItsRules() throws {
    #expect(clip.options(forFamily: nil) == clip.options)
    let remote = clip.options(forFamily: "remote").map(\.flag)
    #expect(remote == ["--model", "--model-root", "--backend", "--hq", "--mode"])
    let quick = clip.options(forFamily: "quick")
    #expect(!quick.map(\.flag).contains("--cfg"), "an ignored option is not part of the family's surface")
    let quickSteps = try #require(quick.first { $0.flag == "--steps" })
    #expect(quickSteps.defaultValue == "4" && quickSteps.familyRules.map(\.values) == [["4"]])
    let full = clip.options(forFamily: "full")
    let mode = try #require(full.first { $0.flag == "--mode" })
    #expect(mode.choices == ["slow", "exact"] && mode.defaultValue == "slow")
    #expect(try #require(full.first { $0.flag == "--steps" }).range == .init(min: 10, max: 60))
    #expect(try #require(clip.options(forFamily: "wide").first { $0.flag == "--image" }).required)
}

@Test func typedScopesSerializeInDeclarationOrder() throws {
    let steps = try #require(clipOptions.first { $0.flag == "--steps" })
    #expect(steps.families == ["quick", "full", "wide"])
    #expect(steps.familyRules.map(\.family) == ["quick", "full"])
    let image = try #require(clipOptions.first { $0.flag == "--image" })
    #expect(image.families == ["full", "wide"])

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let json = String(decoding: try encoder.encode(image), as: UTF8.self)
    #expect(json.contains(#""families":["full","wide"]"#))
    #expect(json.contains(#""family_rules":[{"family":"wide","required":true},{"family":"full","max_count":2,"severity":"warning"}]"#))
    #expect(try JSONDecoder().decode(MereRunCapabilityOption.self, from: Data(json.utf8)) == image)
    let cfg = String(decoding: try encoder.encode(try #require(clipOptions.first { $0.flag == "--cfg" })), as: UTF8.self)
    #expect(cfg.contains(#""ignored_by":["quick"]"#))
}

@Test func routingSerializesAdditively() throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let unrouted = String(decoding: try encoder.encode(plain), as: UTF8.self)
    #expect(!unrouted.contains("routing") && !unrouted.contains("family_rules") && !unrouted.contains("ignored_by"))

    let routing = String(decoding: try encoder.encode(try #require(clip.routing)), as: UTF8.self)
    #expect(routing.contains(#""model_flags":["--model-root","--model"]"#))
    #expect(routing.contains(#""default_models":[{"models":["clip-full"],"when_any":[{"flag":"--hq"}]},{"models":["clip-quick"]}]"#))
    #expect(routing.contains(#""excluded_models":[{"id":"clip-lm""#))
    #expect(routing.contains(#"{"id":"full","models":["clip-full"],"title":"Full"}"#))
    #expect(!routing.contains("selectors_override_model"))
    #expect(try JSONDecoder().decode(MereRunCapabilityRouting.self, from: Data(routing.utf8)) == clip.routing)

    let document = try encoder.encode(MereRunCapabilityCatalog.document)
    #expect(try JSONDecoder().decode(MereRunCapabilityDocument.self, from: document) == MereRunCapabilityCatalog.document)

    let report = MereRunFamilyResolutionReport(
        capability: "clip.render", family: "quick", familyTitle: "Quick", model: nil, source: .defaultModel,
        violations: [], warnings: ["w"]
    )
    let reportJSON = String(decoding: try encoder.encode(report), as: UTF8.self)
    #expect(reportJSON == #"{"capability":"clip.render","family":"quick","family_title":"Quick","source":"default","violations":[],"warnings":["w"]}"#)
}

// MARK: - Reading argv

@Test func invocationReadsArgvTheWayArgumentParserDoes() {
    let read = MereRunCommandInvocation(
        capability: clip,
        arguments: ["in.png", "-m", "clip-full", "--steps=12", "--hq", "--cfg=-1.5", "--image", "a", "--image=b",
                    "--unknown", "stray", "--", "--steps", "9"]
    )
    #expect(read.values == [
        "--model": ["clip-full"], "--steps": ["12"], "--hq": [], "--cfg": ["-1.5"], "--image": ["a", "b"]
    ])
    #expect(read.positionals == ["in.png", "stray", "--steps", "9"])
    #expect(read.undeclared == ["--unknown"])
    #expect(read.contains("--hq") && !read.contains("--mode"))
    #expect(read.value("--image") == "b")
}

/// A minimum holds on the number passed or, when omitted, the default; a blank value of an option
/// the CLI trims to nothing is not passed, for routing and for a family's refusal.
@Test func minimumConditionsAndBlankValuesReadTheWayTheCLIDoes() throws {
    enum ReelFamily: String, MereRunFamilyID { case short, long }
    let reel = MereRunCommandCapability(
        id: "reel.cut", command: ["reel", "cut"], title: "Cut", summary: "A test capability.",
        options: [
            MereRunCapabilityOption(flag: "--model", label: "Model", kind: .string),
            MereRunCapabilityOption(flag: "--keyframes", label: "Keyframes", kind: .integer, defaultValue: "0"),
            MereRunCapabilityOption(flag: "--track", label: "Track", kind: .file, blankReadsAsOmitted: true)
                .scoped(ReelFamily.only(.long)),
            MereRunCapabilityOption(flag: "--cover", label: "Cover", kind: .file).scoped(ReelFamily.only(.long))
        ],
        output: .init(kind: .text),
        routing: MereRunCapabilityRouting(
            modelFlags: ["--model"],
            defaultModels: [
                .init(whenAny: [.atLeast("--keyframes", 1), .init(flag: "--track")], models: ["reel-long"]),
                .always("reel-short")
            ],
            families: [
                .init(ReelFamily.short, title: "Short", models: ["reel-short"]),
                .init(ReelFamily.long, title: "Long", models: ["reel-long"])
            ]
        )
    )
    let family = { (arguments: [String]) in
        reel.resolutionReport(MereRunCommandInvocation(capability: reel, arguments: arguments))
    }
    #expect(family([]).family == "short")
    #expect(family(["--keyframes", "0"]).family == "short")
    for count in ["1", "16", "17", "40", "01"] {
        #expect(family(["--keyframes", count]).family == "long", "\(count)")
    }
    #expect(family(["--track", "a.wav"]).family == "long")
    for blank in ["", "  "] {
        #expect(family(["--track", blank]).family == "short", "\"\(blank)\" routes as no track")
        let onShort = family(["--model", "reel-short", "--track", blank])
        #expect(onShort.violations.isEmpty && onShort.warnings == ["--track has no effect with Short. It applies to Long."])
    }
    #expect(family(["--model", "reel-short", "--cover", ""]).violations == ["--cover is not supported by Short. It applies to Long."])
    let condition = MereRunFlagCondition.atLeast("--keyframes", 1)
    #expect(condition.excludes(.init(flag: "--keyframes", values: ["0"])))
    #expect(!condition.excludes(.init(flag: "--keyframes", values: ["0", "2"])))
    #expect(!condition.excludes(.absent("--keyframes")) && reel.arguments(satisfying: condition) == ["--keyframes", "1"])
    let encoded = try JSONEncoder().encode(condition)
    #expect(try JSONDecoder().decode(MereRunFlagCondition.self, from: encoded) == condition)
    #expect(String(decoding: try JSONEncoder().encode(reel.options[2]), as: UTF8.self).contains(#""blank_reads_as_omitted":true"#))
}

/// ArgumentParser takes a value only from a token that is not option-shaped, keeps the last
/// occurrence of a single-value option, splits single-dash groups, and reads `-f=value`.
@Test func invocationReadsSpellingsTheWayArgumentParserDoes() {
    // `--cfg -1.5` is ArgumentParser's "Missing value": the flag is passed with no value, and
    // `-1.5` is not one.
    let negative = invocation("--cfg", "-1.5", "--steps", "-", "--mode", "")
    #expect(negative.values == ["--cfg": [], "--steps": ["-"], "--mode": [""]])
    #expect(negative.contains("--cfg") && negative.value("--cfg") == nil)
    #expect(negative.undeclared == ["-1.5"])
    let repeated = invocation("--steps", "4", "-s", "40", "--mode", "fast", "--mode=slow", "--image", "a", "--image", "b")
    #expect(repeated.values == ["--steps": ["40"], "--mode": ["slow"], "--image": ["a", "b"]])
    let grouped = invocation("-ms", "clip-full", "12", "-s=30", "-mx", "clip-quick")
    #expect(grouped.values == ["--model": ["clip-quick"], "--steps": ["30"]])
    #expect(grouped.undeclared == ["-x"])
    #expect(grouped.positionals.isEmpty)
}

@Test func commandLinesMatchTheLongestCatalogedPath() throws {
    let face = try #require(MereRunCapabilityCatalog.capability(forCommandLine: ["vision", "face", "detect", "a.png", "-m", "x"]))
    #expect(face.capability.id == "vision.face.detect")
    #expect(face.arguments == ["a.png", "-m", "x"])
    #expect(MereRunCapabilityCatalog.capability(forCommandLine: ["vision"]) == nil)
    #expect(MereRunCapabilityCatalog.capability(forCommandLine: ["nope", "run"]) == nil)
}
