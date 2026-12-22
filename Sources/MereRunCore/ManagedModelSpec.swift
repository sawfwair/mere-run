import Foundation

public enum ManagedModelCategory: String, CaseIterable, Hashable, Sendable {
    case image = "image"
    case textChat = "text-chat"
    case textCode = "text-code"
    case textEmbed = "text-embed"
    case textAnonymize = "text-anonymize"
    case textDecide = "text-decide"
    case textClassify = "text-classify"
    case textExtract = "text-extract"
    case speechTTS = "speech-tts"
    case speechASR = "speech-asr"
    case speechDiarization = "speech-diarization"
    case visionOCR = "vision-ocr"
    case visionVectorize = "vision-vectorize"
    case visionChat = "vision-chat"
    case omniChat = "omni-chat"
    case visionSegment = "vision-segment"
    case visionGround = "vision-ground"
    case visionFlood = "vision-flood"
    case visionFire = "vision-fire"
    case visionEmbed = "vision-embed"
    case visionFace = "vision-face"
    case visionGeometry = "vision-geometry"
    case visionDepth = "vision-depth"
    case image3D = "image-3d"
    case audio = "audio"
    case music = "music"
    case sfx = "sfx"
    case video = "video"
}

public enum ManagedModelInstallShape: Hashable, Sendable {
    case directoryRoot
    case singleFile(relativePath: String)
    case structuredRoot
}

public struct ManagedModelValidationKind: RawRepresentable, CaseIterable, Hashable, Sendable, CustomStringConvertible {
    package enum Known: String, CaseIterable, Sendable {
        case kandinskyImageSR
        case flux1
        case flux2Klein
        case bonsaiImage
        case zimageTurbo
        case hidreamO1
        case senseNovaU15
        case krea2
        case qwenImage21
        case nemotronImage
        case mingDesignLayer
        case miniMaxH3Image
        case flux3
        case qwenImageEdit
        case ideogram4SDNQ
        case ideogram46
        case gemma4
        case flint
        case nemoChonk
        case inkling2
        case diffusionGemma
        case gemma4Unified
        case sovOmni
        case gemma4MTPAssistant
        case gemma4AcousticProjector
        case laguna
        case lagunaDFlash
        case q35
        case q35MTPAssistant
        case lfm2
        case lfm2DSpark
        case lfm3
        case inkling
        case museGlimmer
        case museGlimmerAssistant
        case nemotronH
        case nemotronBolt
        case nemotronHDSpark
        case nemotronOmni
        case qwen3TTS
        case breezeTTS
        case fishRealtimeATD, fishRealtimeThinker
        case dialogDCN17B, dialogDCN17BSmall
        case haru4B
        case drama3TTS
        case phononTTS
        case qwen3ASR
        case parakeet
        case whistle
        case cohereTranscribe
        case nemotronTranscribe
        case sovTranscribe
        case sovTranscribeDFlash
        case sortformer
        case qwen3Embedding
        case embeddingGemma2
        case embeddingGemma2CoreML
        case pplxEmbedV2
        case qwen3VLEmbedding
        case privacyFilter
        case laya
        case clef
        case clairic
        case d1
        case nemotronDecision
        case gliner25Decide
        case codegenGGUF
        case deepseekV4FlashIMatrixGGUF
        case lightOnOCR
        case unlimitedOCR
        case unlimitedSVG
        case sam31
        case falconPerception
        case terramindFlood
        case terramindFire
        case tessera
        case olmoEarth
        case insightFaceBuffaloL
        case moge2
        case videoDepthAnything
        case depthAnything3
        case marigoldV2
        case tripoSR
        case instantMesh
        case trellis2
        case flito
        case aceStep
        case aceStepLM
        case miniMaxMusic3
        case yue2
        case yue2VAE
        case sheetSage2
        case magentaRT2
        case magentaRT3
        case muScriptor
        case roFormer
        case deformer
        case apBWE
        case univerSR
        case auk
        case aukThinker
        case woosh
        case wooshClap
        case wooshSynchformer
        case mmaudio
        case ltxVideo
        case ltxVideo23MLX
        case ltxVideo23FullMLX
        case ltxVideo23A2VMLX
        case ltxVideo25
        case wan22TI2VMLX
        case miniMaxH3MLX
        case cosmos3EdgeMLX
        case cosmos3SuperTextToImage
        case scail2MLX
        case dreamXCausalMLX
        case hfTextChat
    }

    package let known: Known

    public var rawValue: String { known.rawValue }
    public var description: String { String(describing: known) }

    public init?(rawValue: String) {
        guard let known = Known(rawValue: rawValue) else { return nil }
        self.init(known)
    }

    private init(_ known: Known) {
        self.known = known
    }

    public static let allCases = Known.allCases.map(Self.init)

    public static let kandinskyImageSR = Self(.kandinskyImageSR)
    public static let flux1 = Self(.flux1)
    public static let flux2Klein = Self(.flux2Klein)
    public static let bonsaiImage = Self(.bonsaiImage)
    public static let zimageTurbo = Self(.zimageTurbo)
    public static let hidreamO1 = Self(.hidreamO1)
    public static let senseNovaU15 = Self(.senseNovaU15)
    public static let krea2 = Self(.krea2)
    public static let qwenImage21 = Self(.qwenImage21)
    public static let nemotronImage = Self(.nemotronImage)
    public static let mingDesignLayer = Self(.mingDesignLayer)
    public static let miniMaxH3Image = Self(.miniMaxH3Image)
    public static let flux3 = Self(.flux3)
    public static let qwenImageEdit = Self(.qwenImageEdit)
    public static let ideogram4SDNQ = Self(.ideogram4SDNQ)
    public static let ideogram46 = Self(.ideogram46)
    public static let gemma4 = Self(.gemma4)
    public static let flint = Self(.flint)
    public static let nemoChonk = Self(.nemoChonk)
    public static let inkling2 = Self(.inkling2)
    public static let diffusionGemma = Self(.diffusionGemma)
    public static let gemma4Unified = Self(.gemma4Unified)
    public static let sovOmni = Self(.sovOmni)
    public static let gemma4MTPAssistant = Self(.gemma4MTPAssistant)
    public static let gemma4AcousticProjector = Self(.gemma4AcousticProjector)
    public static let laguna = Self(.laguna)
    public static let lagunaDFlash = Self(.lagunaDFlash)
    public static let q35 = Self(.q35)
    public static let q35MTPAssistant = Self(.q35MTPAssistant)
    public static let lfm2 = Self(.lfm2)
    public static let lfm2DSpark = Self(.lfm2DSpark)
    public static let lfm3 = Self(.lfm3)
    public static let inkling = Self(.inkling)
    public static let museGlimmer = Self(.museGlimmer)
    public static let museGlimmerAssistant = Self(.museGlimmerAssistant)
    public static let nemotronH = Self(.nemotronH)
    public static let nemotronBolt = Self(.nemotronBolt)
    public static let nemotronHDSpark = Self(.nemotronHDSpark)
    public static let nemotronOmni = Self(.nemotronOmni)
    public static let qwen3TTS = Self(.qwen3TTS)
    public static let breezeTTS = Self(.breezeTTS)
    public static let fishRealtimeATD = Self(.fishRealtimeATD)
    public static let fishRealtimeThinker = Self(.fishRealtimeThinker)
    public static let dialogDCN17B = Self(.dialogDCN17B)
    public static let dialogDCN17BSmall = Self(.dialogDCN17BSmall)
    public static let haru4B = Self(.haru4B)
    public static let drama3TTS = Self(.drama3TTS)
    public static let phononTTS = Self(.phononTTS)
    public static let qwen3ASR = Self(.qwen3ASR)
    public static let parakeet = Self(.parakeet)
    public static let whistle = Self(.whistle)
    public static let cohereTranscribe = Self(.cohereTranscribe)
    public static let nemotronTranscribe = Self(.nemotronTranscribe)
    public static let sovTranscribe = Self(.sovTranscribe)
    public static let sovTranscribeDFlash = Self(.sovTranscribeDFlash)
    public static let sortformer = Self(.sortformer)
    public static let qwen3Embedding = Self(.qwen3Embedding)
    public static let embeddingGemma2 = Self(.embeddingGemma2)
    public static let embeddingGemma2CoreML = Self(.embeddingGemma2CoreML)
    public static let pplxEmbedV2 = Self(.pplxEmbedV2)
    public static let qwen3VLEmbedding = Self(.qwen3VLEmbedding)
    public static let privacyFilter = Self(.privacyFilter)
    public static let laya = Self(.laya)
    public static let clef = Self(.clef)
    public static let clairic = Self(.clairic)
    public static let d1 = Self(.d1)
    public static let nemotronDecision = Self(.nemotronDecision)
    public static let gliner25Decide = Self(.gliner25Decide)
    public static let codegenGGUF = Self(.codegenGGUF)
    public static let deepseekV4FlashIMatrixGGUF = Self(.deepseekV4FlashIMatrixGGUF)
    public static let lightOnOCR = Self(.lightOnOCR)
    public static let unlimitedOCR = Self(.unlimitedOCR)
    public static let unlimitedSVG = Self(.unlimitedSVG)
    public static let sam31 = Self(.sam31)
    public static let falconPerception = Self(.falconPerception)
    public static let terramindFlood = Self(.terramindFlood)
    public static let terramindFire = Self(.terramindFire)
    public static let tessera = Self(.tessera)
    public static let olmoEarth = Self(.olmoEarth)
    public static let insightFaceBuffaloL = Self(.insightFaceBuffaloL)
    public static let moge2 = Self(.moge2)
    public static let videoDepthAnything = Self(.videoDepthAnything)
    public static let depthAnything3 = Self(.depthAnything3)
    public static let marigoldV2 = Self(.marigoldV2)
    public static let tripoSR = Self(.tripoSR)
    public static let instantMesh = Self(.instantMesh)
    public static let trellis2 = Self(.trellis2)
    public static let flito = Self(.flito)
    public static let aceStep = Self(.aceStep)
    public static let aceStepLM = Self(.aceStepLM)
    public static let miniMaxMusic3 = Self(.miniMaxMusic3)
    public static let yue2 = Self(.yue2)
    public static let yue2VAE = Self(.yue2VAE)
    public static let sheetSage2 = Self(.sheetSage2)
    public static let magentaRT2 = Self(.magentaRT2)
    public static let magentaRT3 = Self(.magentaRT3)
    public static let muScriptor = Self(.muScriptor)
    public static let roFormer = Self(.roFormer)
    public static let deformer = Self(.deformer)
    public static let apBWE = Self(.apBWE)
    public static let univerSR = Self(.univerSR)
    public static let auk = Self(.auk)
    public static let aukThinker = Self(.aukThinker)
    public static let woosh = Self(.woosh)
    public static let wooshClap = Self(.wooshClap)
    public static let wooshSynchformer = Self(.wooshSynchformer)
    public static let mmaudio = Self(.mmaudio)
    public static let ltxVideo = Self(.ltxVideo)
    public static let ltxVideo23MLX = Self(.ltxVideo23MLX)
    public static let ltxVideo23FullMLX = Self(.ltxVideo23FullMLX)
    public static let ltxVideo23A2VMLX = Self(.ltxVideo23A2VMLX)
    public static let ltxVideo25 = Self(.ltxVideo25)
    public static let wan22TI2VMLX = Self(.wan22TI2VMLX)
    public static let miniMaxH3MLX = Self(.miniMaxH3MLX)
    public static let cosmos3EdgeMLX = Self(.cosmos3EdgeMLX)
    public static let cosmos3SuperTextToImage = Self(.cosmos3SuperTextToImage)
    public static let scail2MLX = Self(.scail2MLX)
    public static let dreamXCausalMLX = Self(.dreamXCausalMLX)
    public static let hfTextChat = Self(.hfTextChat)
}

public enum ManagedModelNormalizationKind: String, Hashable, Sendable {
    case none
    case qwen3ASRNested
    case parakeetNested
    case musicACEStep
    case musicACEStepLM
}

public enum ManagedModelAliasKind: String, Hashable, Sendable {
    case none
    case codegenGGUF
}

/// Whether `api serve` lists and routes a managed model.
public enum ManagedModelAPIAvailability: String, Hashable, Sendable {
    /// Served through its explicit profile or the category's companion profile.
    case served
    /// Runs only through its CLI command; API discovery never lists it and no
    /// companion profile is derived from its category.
    case cliOnly
}

/// Declarative manifest metadata owned by a `ManagedModelSpec`.
///
/// Materialized into a `MereRunModelManifest` by `MereRunModelManifest.template(for:createdAt:)`,
/// keeping a model's download spec, validation kind, capability metadata, and manifest template
/// together in one catalog entry.
public struct ManagedModelManifestTemplate: Hashable, Sendable {
    public enum UpstreamRepoSource: Hashable, Sendable {
        /// Inherit `spec.upstreamRepoId` verbatim.
        case spec
        /// Inherit `spec.upstreamRepoId` with `@<spec.upstreamRevision>` when a revision is pinned.
        case specPinned
        /// Use an explicit upstream string verbatim (or `nil`).
        case explicit(String?)

        func resolve(for spec: ManagedModelSpec) -> String? {
            switch self {
            case .spec:
                spec.upstreamRepoId
            case .specPinned:
                if let repo = spec.upstreamRepoId, let rev = spec.upstreamRevision, !rev.isEmpty {
                    "\(repo)@\(rev)"
                } else {
                    spec.upstreamRepoId
                }
            case .explicit(let value):
                value
            }
        }
    }

    public let engine: MereRunModelManifest.Engine?
    public let family: MereRunModelManifest.Family?
    public let tier: MereRunModelManifest.Tier?
    public let variant: MereRunModelManifest.Variant?
    public let precision: MereRunModelManifest.Precision?
    public let quantization: MereRunModelManifest.Quantization?
    public let defaults: MereRunModelManifest.Defaults?
    public let supports: [MereRunModelManifest.Capability]?
    public let components: MereRunModelManifest.Components?
    public let upstream: UpstreamRepoSource

    public init(
        engine: MereRunModelManifest.Engine? = nil,
        family: MereRunModelManifest.Family? = nil,
        tier: MereRunModelManifest.Tier? = nil,
        variant: MereRunModelManifest.Variant? = nil,
        precision: MereRunModelManifest.Precision? = nil,
        quantization: MereRunModelManifest.Quantization? = nil,
        defaults: MereRunModelManifest.Defaults? = nil,
        supports: [MereRunModelManifest.Capability]? = nil,
        components: MereRunModelManifest.Components? = nil,
        upstream: UpstreamRepoSource = .specPinned
    ) {
        self.engine = engine
        self.family = family
        self.tier = tier
        self.variant = variant
        self.precision = precision
        self.quantization = quantization
        self.defaults = defaults
        self.supports = supports
        self.components = components
        self.upstream = upstream
    }

    public func makeManifest(
        for spec: ManagedModelSpec,
        sources: [MereRunModelManifest.SourceProvenance]?,
        createdAt: Date = Date()
    ) -> MereRunModelManifest {
        MereRunModelManifest(
            id: spec.id,
            engine: engine,
            family: family,
            tier: tier,
            variant: variant,
            precision: precision,
            quantization: quantization,
            defaults: defaults,
            supports: supports,
            components: components,
            upstreamRepoId: upstream.resolve(for: spec),
            sources: sources,
            usageTerms: spec.usageRestriction?.terms,
            createdAt: createdAt
        )
    }
}

/// User-facing title, summary, and unified-memory sizing owned by a `ManagedModelSpec`.
public struct ManagedModelCapabilityMetadata: Hashable, Sendable {
    public let title: String
    public let summary: String
    public let minimumUnifiedMemoryGB: Int
    public let recommendedUnifiedMemoryGB: Int
    public let isRecommendedForSetup: Bool

    public init(
        _ title: String,
        _ summary: String,
        minimum: Int,
        recommended: Int,
        setup: Bool = false
    ) {
        self.title = title
        self.summary = summary
        self.minimumUnifiedMemoryGB = minimum
        self.recommendedUnifiedMemoryGB = recommended
        self.isRecommendedForSetup = setup
    }
}

public struct ManagedModelSpec: Hashable, Sendable {
    public let id: String
    public let category: ManagedModelCategory
    public let installShape: ManagedModelInstallShape
    public let hubFallback: HubFallbackConfig?
    public let mountedHubFallbacks: [MountedHubFallbackConfig]
    public let upstreamRepoId: String?
    public let upstreamRevision: String?
    public let usageRestriction: ManagedModelUsageRestriction?
    public let validationKind: ManagedModelValidationKind
    public let normalizationKind: ManagedModelNormalizationKind
    public let aliasKind: ManagedModelAliasKind
    public let runtimeAutoDownloadAllowed: Bool
    public let resolutionFallbackIDs: [String]
    public let estimatedDownloadBytes: Int64?
    public let defaultCLICommands: [String]
    public let companionModelIDs: [String]
    public let apiAvailability: ManagedModelAPIAvailability
    public let apiProfile: ManagedModelAPIProfile?
    public let manifestTemplate: ManagedModelManifestTemplate?
    public let capability: ManagedModelCapabilityMetadata?

    public init(
        id: String,
        category: ManagedModelCategory,
        installShape: ManagedModelInstallShape,
        hubFallback: HubFallbackConfig? = nil,
        mountedHubFallbacks: [MountedHubFallbackConfig] = [],
        upstreamRepoId: String? = nil,
        upstreamRevision: String? = nil,
        usageRestriction: ManagedModelUsageRestriction? = nil,
        validationKind: ManagedModelValidationKind,
        normalizationKind: ManagedModelNormalizationKind = .none,
        aliasKind: ManagedModelAliasKind = .none,
        runtimeAutoDownloadAllowed: Bool = true,
        resolutionFallbackIDs: [String] = [],
        estimatedDownloadBytes: Int64? = nil,
        defaultCLICommands: [String] = [],
        companionModelIDs: [String] = [],
        apiAvailability: ManagedModelAPIAvailability = .served,
        apiProfile: ManagedModelAPIProfile? = nil,
        manifestTemplate: ManagedModelManifestTemplate? = nil,
        capability: ManagedModelCapabilityMetadata? = nil
    ) {
        self.id = id
        self.category = category
        self.installShape = installShape
        self.hubFallback = hubFallback
        self.mountedHubFallbacks = mountedHubFallbacks
        self.upstreamRepoId = upstreamRepoId
        self.upstreamRevision = upstreamRevision
        self.usageRestriction = usageRestriction
        self.validationKind = validationKind
        self.normalizationKind = normalizationKind
        self.aliasKind = aliasKind
        self.runtimeAutoDownloadAllowed = runtimeAutoDownloadAllowed
        self.resolutionFallbackIDs = resolutionFallbackIDs
        self.estimatedDownloadBytes = estimatedDownloadBytes
        self.defaultCLICommands = defaultCLICommands
        self.companionModelIDs = companionModelIDs
        self.apiAvailability = apiAvailability
        switch apiAvailability {
        case .served:
            self.apiProfile = apiProfile ?? ManagedModelAPIProfile.companion(
                modelID: id,
                category: category
            )
        case .cliOnly:
            self.apiProfile = nil
        }
        self.manifestTemplate = manifestTemplate
        self.capability = capability
    }
}

public extension ManagedModelSpec {
    var modelID: ModelResolver.ModelID? {
        ModelResolver.ModelID(rawValue: id)
    }

    var capabilityDescriptor: ManagedModelCapabilityDescriptor? {
        capability.map {
            ManagedModelCapabilityDescriptor(
                modelID: id,
                title: $0.title,
                summary: $0.summary,
                minimumUnifiedMemoryGB: $0.minimumUnifiedMemoryGB,
                recommendedUnifiedMemoryGB: $0.recommendedUnifiedMemoryGB,
                isRecommendedForSetup: $0.isRecommendedForSetup
            )
        }
    }

    var canBePulledWithoutConfiguration: Bool {
        hubFallback != nil || !mountedHubFallbacks.isEmpty
    }

    func hasAnyManagedDownloadSource() -> Bool {
        canBePulledWithoutConfiguration
    }
}
