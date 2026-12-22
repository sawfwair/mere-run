import Foundation
import MereRunModelIDs

/// How a capability chooses the code path that runs it. Every capability that loads a model
/// declares one, including single-family ones: the family list is also what model pickers offer
/// and what the managed-model coverage test checks.
public struct MereRunCapabilityRouting: Codable, Equatable, Sendable {
    /// Options whose value names the model, highest precedence first: `["--model-root", "--model"]`
    /// for video generate, `["--model"]` for text chat (`--model-root` there locates weights but
    /// never changes the family). Empty when families are chosen by selectors alone.
    public let modelFlags: [String]
    /// What runs when every model flag is omitted. The first rule whose `whenAny` holds (or that
    /// has none) and whose `platforms` include the platform wins.
    public let defaultModels: [MereRunDefaultModelRule]
    public let families: [MereRunRuntimeFamily]
    /// Managed models that list this command, or that its pickers would otherwise offer, but
    /// that cannot run it. Resolving to one is an error that names `reason`.
    public let excludedModels: [MereRunExcludedModel]
    /// Managed models whose family depends on the checkpoint the command finds installed:
    /// `video-ltx2-distilled-bf16` can run an installed LTX 2.3 Full folder, and `MERERUN_MUSIC_ACESTEP_ROOT`
    /// can hold a different ACE-Step checkpoint than `music-acestep-1.5-turbo`'s own install. The resolver
    /// asks `identify` about them first, as an explicit model, through an alias, and as a default.
    /// Without an answer, a model a family lists resolves to that family, and one no family lists
    /// is unidentified. Shells without an identifier ask `catalog resolve` for these models.
    /// An id that is also excluded is refused unless the identifier finds a checkpoint the command
    /// loads before it ever reads the id (`--checkpoints-root` in place of an ACE-Step language
    /// model).
    public let identifiedModels: [String]
    /// `true` when the selector flags outrank a named model, as they do for speech transcribe: a
    /// listed model whose family's selectors do not hold runs as if no model were named. The
    /// default rules pick the family and model, and the named model draws a warning. The family
    /// selectors then only say when a named model runs, so the default rules are not checked
    /// against them. `false`: such an invocation is `.unmatched`.
    public let selectorsOverrideModel: Bool
    /// `true` when the command's own router picks the family from the whole command line and the
    /// declared rules only approximate it: speech transcribe sends a language Parakeet does not
    /// recognize to Qwen3-ASR. The CLI's gate asks that router; a shell without it asks
    /// `catalog resolve` about the command line.
    public let routedByCommand: Bool
    /// Boolean flags that make the command list something and exit before it reads another option
    /// or resolves a model (`speech listen --list-devices`). With one passed nothing is checked:
    /// the family still resolves for shells that scope their controls, but no option draws a
    /// violation or warning, and a model the command would refuse resolves as `.unrouted`.
    public let listingFlags: [String]

    enum CodingKeys: String, CodingKey {
        case modelFlags = "model_flags"
        case defaultModels = "default_models"
        case families
        case excludedModels = "excluded_models"
        case identifiedModels = "identified_models"
        case selectorsOverrideModel = "selectors_override_model"
        case routedByCommand = "routed_by_command"
        case listingFlags = "listing_flags"
    }

    public init(
        modelFlags: [String],
        defaultModels: [MereRunDefaultModelRule] = [],
        families: [MereRunRuntimeFamily],
        excludedModels: [MereRunExcludedModel] = [],
        identifiedModels: [String] = [],
        selectorsOverrideModel: Bool = false,
        routedByCommand: Bool = false,
        listingFlags: [String] = []
    ) {
        self.modelFlags = modelFlags
        self.defaultModels = defaultModels
        self.families = families
        self.excludedModels = excludedModels
        self.identifiedModels = identifiedModels
        self.selectorsOverrideModel = selectorsOverrideModel
        self.routedByCommand = routedByCommand
        self.listingFlags = listingFlags
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelFlags = try container.decode([String].self, forKey: .modelFlags)
        defaultModels = try container.decode([MereRunDefaultModelRule].self, forKey: .defaultModels)
        families = try container.decode([MereRunRuntimeFamily].self, forKey: .families)
        excludedModels = try container.decode([MereRunExcludedModel].self, forKey: .excludedModels)
        identifiedModels = try container.decodeIfPresent([String].self, forKey: .identifiedModels) ?? []
        selectorsOverrideModel = try container.decodeIfPresent(Bool.self, forKey: .selectorsOverrideModel) ?? false
        routedByCommand = try container.decodeIfPresent(Bool.self, forKey: .routedByCommand) ?? false
        listingFlags = try container.decodeIfPresent([String].self, forKey: .listingFlags) ?? []
    }

    /// `identified_models` and `listing_flags` are written only when non-empty, and
    /// `selectors_override_model` and `routed_by_command` only when true, so other routing
    /// serializes as before.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelFlags, forKey: .modelFlags)
        try container.encode(defaultModels, forKey: .defaultModels)
        try container.encode(families, forKey: .families)
        try container.encode(excludedModels, forKey: .excludedModels)
        if !identifiedModels.isEmpty { try container.encode(identifiedModels, forKey: .identifiedModels) }
        if selectorsOverrideModel { try container.encode(true, forKey: .selectorsOverrideModel) }
        if routedByCommand { try container.encode(true, forKey: .routedByCommand) }
        if !listingFlags.isEmpty { try container.encode(listingFlags, forKey: .listingFlags) }
    }

    public func family(id: String) -> MereRunRuntimeFamily? {
        families.first { $0.id == id }
    }

    package func declaresModel(_ id: String) -> Bool {
        families.contains { $0.models.contains(id) }
            || identifiedModels.contains(id)
            || excludedModels.contains { $0.id == id }
    }

    /// Only rewrite an ID this command lists under its new spelling. An older catalog
    /// may still list the old spelling, and probes for unlisted models need the original input.
    func catalogModelID(_ id: String) -> String {
        let canonical = KnownModelID.canonicalID(id)
        guard canonical != id, !declaresModel(id), declaresModel(canonical) else { return id }
        return canonical
    }

    public func excludedModel(id: String) -> MereRunExcludedModel? {
        let model = catalogModelID(id)
        return excludedModels.first { $0.id == model }
    }

    /// True when a flag's value, not the model, picks the family (vision.ocr `--backend`, or a
    /// capability with no model flag). The model flag of the chosen family is then only checked.
    public var routesBySelectors: Bool {
        modelFlags.isEmpty || families.contains { $0.modelFlag != nil }
    }

    /// Every flag the resolver reads to pick the family: the model flags, the selectors, the
    /// flags default rules test, and the listing flags that stop any family from running. No
    /// other option changes which family runs.
    public var routingFlags: Set<String> {
        Set(
            modelFlags + families.compactMap(\.modelFlag) + families.flatMap(\.selectors).map(\.flag)
                + defaultModels.flatMap(\.whenAny).map(\.flag) + listingFlags
        )
    }
}

/// One code path in the CLI with a fixed option surface.
public struct MereRunRuntimeFamily: Codable, Equatable, Sendable {
    /// Stable kebab-case id, unique within the capability: "ltx25-full", "wan22-ti2v".
    public let id: String
    /// What shells and error messages call it: "LTX-2.5 Full".
    public let title: String
    /// Managed model ids that select this family. Exact ids; upstream-repository aliases are
    /// normalized by the CLI's identifier, never listed here.
    public let models: [String]
    /// Flag values that must all hold for this family (speech.transcribe `--backend qwen`,
    /// speech.synthesize `--mode clone`). Empty: the model alone decides.
    public let selectors: [MereRunFlagCondition]
    /// The option that carries this family's model when it is not one of `routing.modelFlags`
    /// (vision.ocr Infinity takes `--infinity-model`). `nil`: `routing.modelFlags`.
    public let modelFlag: String?
    /// The runtime currently loads explicit local checkpoint folders and has no managed
    /// download. The caller's identifier inspects the folder's config to select this family.
    public let localCheckpointOnly: Bool

    enum CodingKeys: String, CodingKey {
        case id, title, models, selectors
        case modelFlag = "model_flag"
        case localCheckpointOnly = "local_checkpoint_only"
    }

    public init(
        id: String,
        title: String,
        models: [String],
        selectors: [MereRunFlagCondition] = [],
        modelFlag: String? = nil,
        localCheckpointOnly: Bool = false
    ) {
        self.id = id
        self.title = title
        self.models = models
        self.selectors = selectors
        self.modelFlag = modelFlag
        self.localCheckpointOnly = localCheckpointOnly
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        title = try container.decode(String.self, forKey: .title)
        models = try container.decode([String].self, forKey: .models)
        selectors = try container.decodeIfPresent([MereRunFlagCondition].self, forKey: .selectors) ?? []
        modelFlag = try container.decodeIfPresent(String.self, forKey: .modelFlag)
        localCheckpointOnly = try container.decodeIfPresent(Bool.self, forKey: .localCheckpointOnly) ?? false
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(title, forKey: .title)
        try container.encode(models, forKey: .models)
        if !selectors.isEmpty { try container.encode(selectors, forKey: .selectors) }
        try container.encodeIfPresent(modelFlag, forKey: .modelFlag)
        if localCheckpointOnly { try container.encode(true, forKey: .localCheckpointOnly) }
    }
}

/// A condition on one flag of the same capability.
public struct MereRunFlagCondition: Codable, Equatable, Sendable {
    public let flag: String
    /// `nil`: the flag is present (a Boolean is on). Otherwise the flag's value, or its default
    /// when omitted, is one of these, rendered as the CLI parses them. A Boolean's value is
    /// "true" when passed and "false" when omitted, so `["false"]` holds only without the flag.
    public let values: [String]?
    /// The flag's numeric value, or its default when omitted, is at least this: video generate
    /// routes on `--num-generated-keyframes` above zero, whatever the count. `values` is then `nil`.
    public let minimum: Double?
    /// The flag is not passed at all; `values` and `minimum` are then `nil`. FastH3 runs its
    /// embedded adapter only without `--h3-adapter`.
    public let absent: Bool

    enum CodingKeys: String, CodingKey {
        case flag, values, minimum, absent
    }

    public init(flag: String, values: [String]? = nil) {
        self.init(flag: flag, values: values, minimum: nil, absent: false)
    }

    /// Holds when `flag` is not passed.
    public static func absent(_ flag: String) -> Self {
        Self(flag: flag, values: nil, minimum: nil, absent: true)
    }

    /// Holds when `flag`'s number, or its default when omitted, is at least `minimum`.
    public static func atLeast(_ flag: String, _ minimum: Double) -> Self {
        Self(flag: flag, values: nil, minimum: minimum, absent: false)
    }

    private init(flag: String, values: [String]?, minimum: Double?, absent: Bool) {
        self.flag = flag
        self.values = values
        self.minimum = minimum
        self.absent = absent
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        flag = try container.decode(String.self, forKey: .flag)
        values = try container.decodeIfPresent([String].self, forKey: .values)
        minimum = try container.decodeIfPresent(Double.self, forKey: .minimum)
        absent = try container.decodeIfPresent(Bool.self, forKey: .absent) ?? false
    }

    /// `minimum` and `absent` are written only when set, so existing conditions serialize as
    /// before.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(flag, forKey: .flag)
        try container.encodeIfPresent(values, forKey: .values)
        try container.encodeIfPresent(minimum, forKey: .minimum)
        if absent { try container.encode(true, forKey: .absent) }
    }

    /// True when the condition names a value, not only the flag's presence.
    public var testsValue: Bool {
        values != nil || minimum != nil
    }

    /// True when no command line satisfies both conditions: one needs the flag absent and the
    /// other needs it passed, both allow only disjoint values, or every value one allows is
    /// below the other's minimum.
    public func excludes(_ other: Self) -> Bool {
        guard flag == other.flag else { return false }
        if absent || other.absent {
            let present = absent ? other : self
            return !present.absent && !present.testsValue
        }
        if let values, let otherValues = other.values {
            return Set(values).isDisjoint(with: otherValues)
        }
        let (bounded, listed) = minimum != nil ? (self, other) : (other, self)
        guard let minimum = bounded.minimum, let values = listed.values else { return false }
        return values.allSatisfy { Double($0).map { $0 < minimum } ?? true }
    }
}

public struct MereRunDefaultModelRule: Codable, Equatable, Sendable {
    /// Any one of these holding selects the rule; empty means always.
    public let whenAny: [MereRunFlagCondition]
    /// The model, or the candidates the CLI chooses between by machine (text chat picks Gemma 4
    /// 12B 4-bit or Nano by memory). Empty when the default is not a managed model.
    public let models: [String]
    /// The family that runs the default when `models` does not name it: a default the CLI
    /// downloads by repository (vision caption), or candidates that span families. `nil`: the
    /// family whose `models` list every candidate.
    public let family: String?
    /// `nil`: every platform. Otherwise `["macos"]` or `["linux"]`.
    public let platforms: [String]?

    enum CodingKeys: String, CodingKey {
        case whenAny = "when_any", models, family, platforms
    }

    public init(
        whenAny: [MereRunFlagCondition] = [],
        models: [String],
        family: String? = nil,
        platforms: [String]? = nil
    ) {
        self.whenAny = whenAny
        self.models = models
        self.family = family
        self.platforms = platforms
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        whenAny = try container.decodeIfPresent([MereRunFlagCondition].self, forKey: .whenAny) ?? []
        models = try container.decode([String].self, forKey: .models)
        family = try container.decodeIfPresent(String.self, forKey: .family)
        platforms = try container.decodeIfPresent([String].self, forKey: .platforms)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        if !whenAny.isEmpty { try container.encode(whenAny, forKey: .whenAny) }
        try container.encode(models, forKey: .models)
        try container.encodeIfPresent(family, forKey: .family)
        try container.encodeIfPresent(platforms, forKey: .platforms)
    }

    public func applies(on platform: String) -> Bool {
        platforms?.contains(platform) ?? true
    }
}

public struct MereRunExcludedModel: Codable, Equatable, Sendable {
    public let id: String
    /// One sentence naming the command it does run: "Woosh CLAP scores audio; use `sfx clap score`."
    public let reason: String
    /// `.error`: the CLI refuses the model. `.warning`: the CLI accepts it and runs its default
    /// instead (`speech listen --model speech-asr-parakeet-tdt-0.6b-v3` runs Qwen3-ASR), so the named model
    /// has no effect. Pickers offer neither.
    public let severity: MereRunOptionViolation.Severity

    enum CodingKeys: String, CodingKey {
        case id, reason, severity
    }

    public init(id: String, reason: String, severity: MereRunOptionViolation.Severity = .error) {
        self.id = id
        self.reason = reason
        self.severity = severity
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        reason = try container.decode(String.self, forKey: .reason)
        severity = try container.decodeIfPresent(MereRunOptionViolation.Severity.self, forKey: .severity) ?? .error
    }

    /// An `.error` severity is the common case and stays absent.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(reason, forKey: .reason)
        if severity != .error { try container.encode(severity, forKey: .severity) }
    }
}

/// How an option is narrowed for one family that uses it. A rule may also name a family in the
/// option's `ignored_by`, with only `values` or a `range`: that family runs without the option but
/// refuses any value except these, as the CLI's value-based checks let only the value it runs with
/// through (`--vocal-language en` on YuE2, `--sample-steps 8` on Krea 2). A tolerated value warns
/// that the option has no effect; any other fails as if the family rejected the option. Such a
/// rule may hold only `when` other flags say so: LTX-2.3 Full drops `--skip-stage-2` with source
/// `--audio` and fails on it without, so its rule tolerates only `false` when `--audio` is absent.
public struct MereRunOptionFamilyRule: Codable, Equatable, Sendable {
    public let family: String
    /// Allowed values, rendered as the CLI parses them. One value means the family fixes it. For a
    /// `.choice` option this is a subset of `choices`; for a numeric option, the exact values the
    /// family accepts (music separate `--overlap`, FastH3 `--steps 5`).
    public let values: [String]?
    /// What the family runs with when the option is omitted, when that differs from the option's
    /// `default_value` (music `--quality song` on ACE only; `--steps` per family).
    public let defaultValue: String?
    /// The family's own numeric bounds, replacing the option's `range`.
    public let range: MereRunCapabilityRange?
    /// The family cannot run without it (H3 Ref2VA `--reference`, Wan `--image`).
    public let required: Bool
    /// Most occurrences of a repeatable option (Z-Image `--lora` 1, Qwen-Edit `--ref-image` 3).
    public let maxCount: Int?
    /// What a value outside `values` or `range`, or past `maxCount`, does today: `.error` when the
    /// CLI rejects it, `.warning` when the CLI accepts it and runs its own value instead. A
    /// missing required option is always an error.
    public let severity: MereRunOptionViolation.Severity
    /// The rule holds only while every one of these holds; empty means always. Only a rule on an
    /// ignoring family is conditional, so a family that uses the option always reads the same
    /// narrowing. A Boolean reads as `true` when passed, so `values: ["false"]` refuses the flag.
    public let when: [MereRunFlagCondition]

    enum CodingKeys: String, CodingKey {
        case family, values, range, required, severity, when
        case defaultValue = "default_value"
        case maxCount = "max_count"
    }

    public init(
        family: String,
        values: [String]? = nil,
        defaultValue: String? = nil,
        range: MereRunCapabilityRange? = nil,
        required: Bool = false,
        maxCount: Int? = nil,
        severity: MereRunOptionViolation.Severity = .error,
        when: [MereRunFlagCondition] = []
    ) {
        self.family = family
        self.values = values
        self.defaultValue = defaultValue
        self.range = range
        self.required = required
        self.maxCount = maxCount
        self.severity = severity
        self.when = when
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        family = try container.decode(String.self, forKey: .family)
        values = try container.decodeIfPresent([String].self, forKey: .values)
        defaultValue = try container.decodeIfPresent(String.self, forKey: .defaultValue)
        range = try container.decodeIfPresent(MereRunCapabilityRange.self, forKey: .range)
        required = try container.decodeIfPresent(Bool.self, forKey: .required) ?? false
        maxCount = try container.decodeIfPresent(Int.self, forKey: .maxCount)
        severity = try container.decodeIfPresent(MereRunOptionViolation.Severity.self, forKey: .severity) ?? .error
        when = try container.decodeIfPresent([MereRunFlagCondition].self, forKey: .when) ?? []
    }

    /// `required`, an `.error` severity, and an unconditional rule are the common case and stay
    /// absent.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(family, forKey: .family)
        try container.encodeIfPresent(values, forKey: .values)
        try container.encodeIfPresent(defaultValue, forKey: .defaultValue)
        try container.encodeIfPresent(range, forKey: .range)
        if required { try container.encode(true, forKey: .required) }
        try container.encodeIfPresent(maxCount, forKey: .maxCount)
        if severity != .error { try container.encode(severity, forKey: .severity) }
        if !when.isEmpty { try container.encode(when, forKey: .when) }
    }
}

// MARK: - Typed authoring

/// A capability's family ids, declared as an enum per capability so a typo in a scope or rule is
/// a compile error rather than a silent miss.
protocol MereRunFamilyID: RawRepresentable, CaseIterable, Hashable where RawValue == String {}

extension MereRunFamilyID {
    /// Only `used` use the option; `ignoredBy` accept it without effect; the rest reject it.
    static func only(_ used: Self..., ignoredBy: [Self] = []) -> MereRunOptionScope<Self> {
        MereRunOptionScope(families: used, ignoredBy: ignoredBy)
    }

    /// Every family uses the option except `rejecting`, which rejects it, and `ignoredBy`.
    static func except(_ rejecting: Self..., ignoredBy: [Self] = []) -> MereRunOptionScope<Self> {
        let excluded = Set(rejecting).union(ignoredBy)
        return MereRunOptionScope(families: allCases.filter { !excluded.contains($0) }, ignoredBy: ignoredBy)
    }

    static func rule(
        _ family: Self,
        values: [String]? = nil,
        defaultValue: String? = nil,
        range: MereRunCapabilityRange? = nil,
        required: Bool = false,
        maxCount: Int? = nil,
        severity: MereRunOptionViolation.Severity = .error,
        when: [MereRunFlagCondition] = []
    ) -> MereRunOptionRule<Self> {
        .rule(family, values: values, defaultValue: defaultValue, range: range, required: required,
              maxCount: maxCount, severity: severity, when: when)
    }
}

extension MereRunRuntimeFamily {
    init<Family: MereRunFamilyID>(
        _ id: Family,
        title: String,
        models: [String],
        selectors: [MereRunFlagCondition] = [],
        modelFlag: String? = nil,
        localCheckpointOnly: Bool = false
    ) {
        self.init(id: id.rawValue, title: title, models: models, selectors: selectors,
                  modelFlag: modelFlag, localCheckpointOnly: localCheckpointOnly)
    }
}

extension MereRunDefaultModelRule {
    /// The unconditional default: one model, or the candidates the CLI picks between by machine.
    static func always(_ models: String...) -> Self {
        Self(models: models)
    }

    /// A default the CLI downloads by repository rather than by managed id.
    static func unmanaged<Family: MereRunFamilyID>(_ family: Family) -> Self {
        Self(models: [], family: family.rawValue)
    }
}

extension Array where Element == MereRunExcludedModel {
    /// Several models excluded for the same reason: `.models([...], reason: ...).and([...], reason: ...)`;
    /// `severity: .warning` for models the command accepts and replaces with its default.
    static func models(
        _ ids: [String], reason: String, severity: MereRunOptionViolation.Severity = .error
    ) -> Self {
        ids.map { MereRunExcludedModel(id: $0, reason: reason, severity: severity) }
    }

    func and(_ ids: [String], reason: String, severity: MereRunOptionViolation.Severity = .error) -> Self {
        self + .models(ids, reason: reason, severity: severity)
    }
}

/// Which families use an option, and which accept and ignore it. Every other family rejects it.
/// Written from the family enum so the generic resolves: `VideoFamily.only(.wan, .ltx25Full)`.
struct MereRunOptionScope<Family: MereRunFamilyID> {
    let families: [Family]
    let ignoredBy: [Family]
}

/// One family's narrowing of an option. The first rule of a list is written from the family
/// enum (`VideoFamily.rule(.fastH3, values: ["5"])`); the rest can use `.rule(...)`.
struct MereRunOptionRule<Family: MereRunFamilyID> {
    let rule: MereRunOptionFamilyRule

    static func rule(
        _ family: Family,
        values: [String]? = nil,
        defaultValue: String? = nil,
        range: MereRunCapabilityRange? = nil,
        required: Bool = false,
        maxCount: Int? = nil,
        severity: MereRunOptionViolation.Severity = .error,
        when: [MereRunFlagCondition] = []
    ) -> Self {
        Self(rule: MereRunOptionFamilyRule(
            family: family.rawValue, values: values, defaultValue: defaultValue, range: range,
            required: required, maxCount: maxCount, severity: severity, when: when
        ))
    }
}

extension MereRunCapabilityOption {
    /// This option with its family scope and rules: `.scoped(F.only(.wan, .ltx25Full))`,
    /// `.scoped(F.except(.fastH3), .rule(.fastH3, values: ["5"]))`, where `F` is the capability's
    /// family enum.
    func scoped<Family: MereRunFamilyID>(
        _ scope: MereRunOptionScope<Family>,
        _ rules: MereRunOptionRule<Family>...
    ) -> Self {
        // Declaration order keeps the serialized lists stable however a scope was written.
        let sorted = { (families: [Family]) in Family.allCases.filter(families.contains).map(\.rawValue) }
        return with(families: sorted(scope.families), ignoredBy: sorted(scope.ignoredBy), rules: rules.map(\.rule))
    }

    /// This option with rules for families that use it; every family still uses it.
    func scoped<Family: MereRunFamilyID>(_ rules: MereRunOptionRule<Family>...) -> Self {
        with(families: families, ignoredBy: ignoredBy, rules: rules.map(\.rule))
    }

    /// This option with another scope and rules, every other field kept.
    func with(families: [String]?, ignoredBy: [String], rules: [MereRunOptionFamilyRule]) -> Self {
        Self(flag: flag, aliases: aliases, label: label, kind: kind, required: required, repeatable: repeatable,
            choices: choices, defaultValue: defaultValue, group: group, tier: tier, range: range,
            dependsOn: dependsOn, families: families, ignoredBy: ignoredBy, familyRules: rules,
            choiceSpellings: choiceSpellings, blankReadsAsOmitted: blankReadsAsOmitted, listSeparator: listSeparator,
            overriddenBy: overriddenBy)
    }
}
