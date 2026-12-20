/// A canonical model identity in this version of the SDK.
///
/// Match individual IDs such as `.kleinNano` and include a `default` branch
/// in switches so that new models can be added without changing client code.
public struct ManagedModelID: RawRepresentable, CaseIterable, Hashable, Sendable, CustomStringConvertible {
    private let id: KnownModelID

    public var rawValue: String { id.rawValue }
    public var description: String { String(describing: id) }

    /// Accepts exact current and former IDs. Paths and repository names are resolved separately.
    public init?(rawValue: String) {
        guard let id = KnownModelID(rawValue: Self.canonicalID(rawValue)) else { return nil }
        self.init(id)
    }

    private init(_ id: KnownModelID) {
        self.id = id
    }

    public static let allCases = KnownModelID.allCases.map(Self.init)

    public static let kandinskyImageSR = Self(.kandinskyImageSR)
    public static let mingDesignLayer = Self(.mingDesignLayer)
    public static let nemotronImageQ6 = Self(.nemotronImageQ6)
    public static let nemotronImageQ8 = Self(.nemotronImageQ8)
    public static let nemotronImage = Self(.nemotronImage)
    public static let miniMaxH3Image = Self(.miniMaxH3Image)
    public static let flux3Klein = Self(.flux3Klein)
    public static let kleinNano = Self(.kleinNano)
    public static let kleinMax = Self(.kleinMax)
    public static let klein9B = Self(.klein9B)
    public static let kleinBase9B = Self(.kleinBase9B)
    public static let kleinBase = Self(.kleinBase)
    public static let kleinShared = Self(.kleinShared)
    public static let flux2Dev = Self(.flux2Dev)
    public static let flux1Dev = Self(.flux1Dev)
    public static let bonsaiBinary = Self(.bonsaiBinary)
    public static let bonsaiTernary = Self(.bonsaiTernary)
    public static let zetaNano = Self(.zetaNano)
    public static let zetaMax = Self(.zetaMax)
    public static let zetaBase = Self(.zetaBase)
    public static let hidreamO1 = Self(.hidreamO1)
    public static let hidreamO1Dev = Self(.hidreamO1Dev)
    public static let senseNovaU15 = Self(.senseNovaU15)
    public static let krea2Raw = Self(.krea2Raw)
    public static let krea2Turbo = Self(.krea2Turbo)
    public static let qwenImage21 = Self(.qwenImage21)
    public static let qwenImage21Turbo = Self(.qwenImage21Turbo)
    public static let qwenImageEdit2511 = Self(.qwenImageEdit2511)
    public static let qwenImageEdit2511Lightning = Self(.qwenImageEdit2511Lightning)
    public static let ideogram4SDNQUInt4 = Self(.ideogram4SDNQUInt4)
    public static let ideogram46Dev = Self(.ideogram46Dev)
    public static let ideogram46DevMLX8Bit = Self(.ideogram46DevMLX8Bit)
    public static let mebot = Self(.mebot)
    public static let psiAgent = Self(.psiAgent)
    public static let gemma4 = Self(.gemma4)
    public static let gemma4Nano = Self(.gemma4Nano)
    public static let gemma4Max = Self(.gemma4Max)
    public static let gemma4Turbo = Self(.gemma4Turbo)
    public static let gemma4A4BBF16 = Self(.gemma4A4BBF16)
    public static let nemoChonkNano = Self(.nemoChonkNano)
    public static let flint4Bit = Self(.flint4Bit)
    public static let flintBF16 = Self(.flintBF16)
    public static let diffusionGemma26BOptiQ4Bit = Self(.diffusionGemma26BOptiQ4Bit)
    public static let gemma4TwelveB = Self(.gemma4TwelveB)
    public static let gemma4TwelveB4Bit = Self(.gemma4TwelveB4Bit)
    public static let gemma4VisionTwelveB = Self(.gemma4VisionTwelveB)
    public static let medGemma2E4B = Self(.medGemma2E4B)
    public static let medGemma2A4B = Self(.medGemma2A4B)
    public static let gemma4TwelveBMTP = Self(.gemma4TwelveBMTP)
    public static let gemma4TurboAcousticProjector = Self(.gemma4TurboAcousticProjector)
    public static let lagunaS21 = Self(.lagunaS21)
    public static let lagunaXS21 = Self(.lagunaXS21)
    public static let lagunaS21DFlash = Self(.lagunaS21DFlash)
    public static let inkling2Small = Self(.inkling2Small)
    public static let inkling2Mini = Self(.inkling2Mini)
    public static let inkling2MiniBase = Self(.inkling2MiniBase)
    public static let inkling2MiniOfficial = Self(.inkling2MiniOfficial)
    public static let inkling2MiniQ8Head = Self(.inkling2MiniQ8Head)
    public static let inklingSmall = Self(.inklingSmall)
    public static let museGlimmer15 = Self(.museGlimmer15)
    public static let museGlimmer15DFlash2 = Self(.museGlimmer15DFlash2)
    public static let museGlimmer30B = Self(.museGlimmer30B)
    public static let museGlimmer30BDFlash2 = Self(.museGlimmer30BDFlash2)
    public static let museGlimmer30BAssistant = Self(.museGlimmer30BAssistant)
    public static let nemotron35Bolt24GB = Self(.nemotron35Bolt24GB)
    public static let nemotron35Lightning = Self(.nemotron35Lightning)
    public static let nemotron35LightningDSpark = Self(.nemotron35LightningDSpark)
    public static let nemotron3NanoOmni30BA3BBF16 = Self(.nemotron3NanoOmni30BA3BBF16)
    public static let sovOmniMini = Self(.sovOmniMini)
    public static let sovOmniMiniMixed = Self(.sovOmniMiniMixed)
    public static let ltxGemma3TwelveB4Bit = Self(.ltxGemma3TwelveB4Bit)
    public static let q36Nano = Self(.q36Nano)
    public static let q38TwentySevenB = Self(.q38TwentySevenB)
    public static let q38TwentySevenB4Bit = Self(.q38TwentySevenB4Bit)
    public static let q38FlashNextMixed = Self(.q38FlashNextMixed)
    public static let q38FlashNext3Bit = Self(.q38FlashNext3Bit)
    public static let q38FlashNext3BitNativePLE = Self(.q38FlashNext3BitNativePLE)
    public static let q38FlashNext4Bit = Self(.q38FlashNext4Bit)
    public static let qwen4ThirtyFiveB4Bit = Self(.qwen4ThirtyFiveB4Bit)
    public static let bonsai27B1Bit = Self(.bonsai27B1Bit)
    public static let bonsai27B2Bit = Self(.bonsai27B2Bit)
    public static let bonsai2TwoB = Self(.bonsai2TwoB)
    public static let bonsai2FourB = Self(.bonsai2FourB)
    public static let bonsai2NineB = Self(.bonsai2NineB)
    public static let bonsai2 = Self(.bonsai2)
    public static let bonsai25 = Self(.bonsai25)
    public static let lfm25A1B8Bit = Self(.lfm25A1B8Bit)
    public static let lfm25A2B24BBF16 = Self(.lfm25A2B24BBF16)
    public static let lfm25A1BBF16 = Self(.lfm25A1BBF16)
    public static let lfm25Small1_2BBF16 = Self(.lfm25Small1_2BBF16)
    public static let lfm25Small1_2BQAD4Bit = Self(.lfm25Small1_2BQAD4Bit)
    public static let lfm25Dense2_6B4Bit = Self(.lfm25Dense2_6B4Bit)
    public static let lfm25Dense2_6BBF16 = Self(.lfm25Dense2_6BBF16)
    public static let lfm25Dense2_6BQAD4Bit = Self(.lfm25Dense2_6BQAD4Bit)
    public static let lfm25A1BDSpark = Self(.lfm25A1BDSpark)
    public static let lfm25Small1_2BDSpark = Self(.lfm25Small1_2BDSpark)
    public static let lfm25Dense2_6BDSpark = Self(.lfm25Dense2_6BDSpark)
    public static let lfm25VL3B8Bit = Self(.lfm25VL3B8Bit)
    public static let lfm25VL3BBF16 = Self(.lfm25VL3BBF16)
    public static let lfm25VL3BDSpark = Self(.lfm25VL3BDSpark)
    public static let qwen35Agent9B = Self(.qwen35Agent9B)
    public static let ornith9B = Self(.ornith9B)
    public static let ornith35B = Self(.ornith35B)
    public static let ornith35BMLX4Bit = Self(.ornith35BMLX4Bit)
    public static let ornith35BMLX6Bit = Self(.ornith35BMLX6Bit)
    public static let ornith35BMLX8Bit = Self(.ornith35BMLX8Bit)
    public static let ornith35BMLX = Self(.ornith35BMLX)
    public static let ornith35BVision = Self(.ornith35BVision)
    public static let ornith35BMTP = Self(.ornith35BMTP)
    public static let northMiniCode = Self(.northMiniCode)
    public static let q36NanoGGUF = Self(.q36NanoGGUF)
    public static let deepseekV4Flash = Self(.deepseekV4Flash)
    public static let qwen3TTSNano = Self(.qwen3TTSNano)
    public static let qwen3TTSCustomVoice = Self(.qwen3TTSCustomVoice)
    public static let phonon31m = Self(.phonon31m)
    public static let breezeTTS2 = Self(.breezeTTS2)
    public static let fishRealtimeATD = Self(.fishRealtimeATD)
    public static let fishRealtimeThinker = Self(.fishRealtimeThinker)
    public static let dialogDCN17B = Self(.dialogDCN17B)
    public static let dialogDCN17BSmall = Self(.dialogDCN17BSmall)
    public static let haru4B = Self(.haru4B)
    public static let drama3TTS = Self(.drama3TTS)
    public static let qwen3ASR = Self(.qwen3ASR)
    public static let parakeetASR = Self(.parakeetASR)
    public static let cohereTranscribe2 = Self(.cohereTranscribe2)
    public static let cohereTranscribe2Nano = Self(.cohereTranscribe2Nano)
    public static let sovTranscribeASR = Self(.sovTranscribeASR)
    public static let sovTranscribeDFlash = Self(.sovTranscribeDFlash)
    public static let nemotronTranscribeASR = Self(.nemotronTranscribeASR)
    public static let nemotronTranscribeBF16ASR = Self(.nemotronTranscribeBF16ASR)
    public static let whistleASR = Self(.whistleASR)
    public static let sortformerDiarization = Self(.sortformerDiarization)
    public static let nemotron3Diarization = Self(.nemotron3Diarization)
    public static let qwen3Code = Self(.qwen3Code)
    public static let qwen3Embedding = Self(.qwen3Embedding)
    public static let pplxEmbedV2LateSmall = Self(.pplxEmbedV2LateSmall)
    public static let pplxEmbedV2LateLarge = Self(.pplxEmbedV2LateLarge)
    public static let pplxEmbedV2Context = Self(.pplxEmbedV2Context)
    public static let pplxEmbedV2LateLargeMixed4Bit = Self(.pplxEmbedV2LateLargeMixed4Bit)
    public static let pplxEmbedV2Context8Bit = Self(.pplxEmbedV2Context8Bit)
    public static let embeddingGemma2CoreML = Self(.embeddingGemma2CoreML)
    public static let embeddingGemma2 = Self(.embeddingGemma2)
    public static let privacyFilter = Self(.privacyFilter)
    public static let laya = Self(.laya)
    public static let layaMultilingual = Self(.layaMultilingual)
    public static let layaTypedDecisions = Self(.layaTypedDecisions)
    public static let nemotronDecision8BNVFP4 = Self(.nemotronDecision8BNVFP4)
    public static let d1BF16 = Self(.d1BF16)
    public static let d1OmniFP32 = Self(.d1OmniFP32)
    public static let clef2 = Self(.clef2)
    public static let clef2Q4 = Self(.clef2Q4)
    public static let clef4Bit = Self(.clef4Bit)
    public static let clefFlash4Bit = Self(.clefFlash4Bit)
    public static let clefOmni = Self(.clefOmni)
    public static let clairicBF16 = Self(.clairicBF16)
    public static let clairicFlashBF16 = Self(.clairicFlashBF16)
    public static let gliner25Decide = Self(.gliner25Decide)
    public static let lightOnOCR = Self(.lightOnOCR)
    public static let unlimitedOCR2 = Self(.unlimitedOCR2)
    public static let unlimitedSVG = Self(.unlimitedSVG)
    public static let lightOnOCR3Small = Self(.lightOnOCR3Small)
    public static let lightOnOCR3FourB = Self(.lightOnOCR3FourB)
    public static let infinityParser2Pro = Self(.infinityParser2Pro)
    public static let infinityParser2ProInt8 = Self(.infinityParser2ProInt8)
    public static let visionSegmentSAM31 = Self(.visionSegmentSAM31)
    public static let visionGroundFalconPerception = Self(.visionGroundFalconPerception)
    public static let visionFloodTerraMindBase = Self(.visionFloodTerraMindBase)
    public static let visionFireTerraMindBase = Self(.visionFireTerraMindBase)
    public static let visionEmbedTESSERAV2Nano = Self(.visionEmbedTESSERAV2Nano)
    public static let visionEmbedTESSERAV2Small = Self(.visionEmbedTESSERAV2Small)
    public static let visionEmbedTESSERAV2Medium = Self(.visionEmbedTESSERAV2Medium)
    public static let visionEmbedTESSERAV2Large = Self(.visionEmbedTESSERAV2Large)
    public static let visionEmbedTESSERAV2Teacher = Self(.visionEmbedTESSERAV2Teacher)
    public static let visionEmbedOlmoEarthV12Nano = Self(.visionEmbedOlmoEarthV12Nano)
    public static let visionEmbedOlmoEarthV12Tiny = Self(.visionEmbedOlmoEarthV12Tiny)
    public static let visionEmbedOlmoEarthV12Small = Self(.visionEmbedOlmoEarthV12Small)
    public static let visionEmbedOlmoEarthV12Base = Self(.visionEmbedOlmoEarthV12Base)
    public static let visionEmbedQwen3VL2B = Self(.visionEmbedQwen3VL2B)
    public static let visionFaceBuffaloL = Self(.visionFaceBuffaloL)
    public static let visionGeometryMoGe2Small = Self(.visionGeometryMoGe2Small)
    public static let visionDepthVDASmall = Self(.visionDepthVDASmall)
    public static let visionDepthVDASmallMetric = Self(.visionDepthVDASmallMetric)
    public static let visionGeometryDA3Small = Self(.visionGeometryDA3Small)
    public static let visionDepthMarigoldV2 = Self(.visionDepthMarigoldV2)
    public static let image3DTripoSR = Self(.image3DTripoSR)
    public static let image3DInstantMeshBase = Self(.image3DInstantMeshBase)
    public static let image3DTrellis2 = Self(.image3DTrellis2)
    public static let image3DFLiTo1Step = Self(.image3DFLiTo1Step)
    public static let image3DFLiTo4StepMF = Self(.image3DFLiTo4StepMF)
    public static let image3DFLiTo4StepDMD = Self(.image3DFLiTo4StepDMD)
    public static let aceStep = Self(.aceStep)
    public static let aceStepXLBase = Self(.aceStepXLBase)
    public static let aceStepXLSFT = Self(.aceStepXLSFT)
    public static let aceStepXLTurbo = Self(.aceStepXLTurbo)
    public static let aceStepXLTurboLM4B = Self(.aceStepXLTurboLM4B)
    public static let aceStepLM17B = Self(.aceStepLM17B)
    public static let aceStepLM4B = Self(.aceStepLM4B)
    public static let miniMaxMusic3 = Self(.miniMaxMusic3)
    public static let yue2 = Self(.yue2)
    public static let yue2VAELegacy = Self(.yue2VAELegacy)
    public static let sheetSage2 = Self(.sheetSage2)
    public static let magentaRT2Small = Self(.magentaRT2Small)
    public static let magentaRT3Base = Self(.magentaRT3Base)
    public static let magentaRT2Base = Self(.magentaRT2Base)
    public static let muScriptorSmall = Self(.muScriptorSmall)
    public static let muScriptorMedium = Self(.muScriptorMedium)
    public static let muScriptorLarge = Self(.muScriptorLarge)
    public static let roFormerViperX1297 = Self(.roFormerViperX1297)
    public static let roFormerFourStem = Self(.roFormerFourStem)
    public static let melRoFormerDereverb = Self(.melRoFormerDereverb)
    public static let melRoFormerDenoise = Self(.melRoFormerDenoise)
    public static let deformerSmall = Self(.deformerSmall)
    public static let deformerMedium = Self(.deformerMedium)
    public static let deformerPaper = Self(.deformerPaper)
    public static let deformerPaperAdv = Self(.deformerPaperAdv)
    public static let apBWE16kTo48k = Self(.apBWE16kTo48k)
    public static let aukBase = Self(.aukBase)
    public static let aukFlash = Self(.aukFlash)
    public static let aukThinker = Self(.aukThinker)
    public static let univerSRAudio = Self(.univerSRAudio)
    public static let wooshDFlow = Self(.wooshDFlow)
    public static let wooshFlow = Self(.wooshFlow)
    public static let wooshClap = Self(.wooshClap)
    public static let wooshSynchformer = Self(.wooshSynchformer)
    public static let wooshVFlow8s = Self(.wooshVFlow8s)
    public static let wooshDVFlow8s = Self(.wooshDVFlow8s)
    public static let mmaudioLarge44kV2 = Self(.mmaudioLarge44kV2)
    public static let ltxVideoAV = Self(.ltxVideoAV)
    public static let ltxVideo23AVMLX = Self(.ltxVideo23AVMLX)
    public static let ltxVideo23FullMLX = Self(.ltxVideo23FullMLX)
    public static let ltxVideo23A2VMLX = Self(.ltxVideo23A2VMLX)
    public static let ltxVideo25DistilledBF16 = Self(.ltxVideo25DistilledBF16)
    public static let ltxVideo25FullBF16 = Self(.ltxVideo25FullBF16)
    public static let wan22TI2V5BMLX = Self(.wan22TI2V5BMLX)
    public static let miniMaxH3FL2VAMLX = Self(.miniMaxH3FL2VAMLX)
    public static let miniMaxH3FL2VABF16MLX = Self(.miniMaxH3FL2VABF16MLX)
    public static let miniMaxH3FL2VAQ8MLX = Self(.miniMaxH3FL2VAQ8MLX)
    public static let miniMaxH3FastH3VSADataFreeMLX = Self(.miniMaxH3FastH3VSADataFreeMLX)
    public static let miniMaxH3Ref2VAMLX = Self(.miniMaxH3Ref2VAMLX)
    public static let cosmos3SuperTextToImage = Self(.cosmos3SuperTextToImage)
    public static let cosmos3EdgeMLX = Self(.cosmos3EdgeMLX)
    public static let scail2Video14BMLX = Self(.scail2Video14BMLX)
    public static let dreamXWorld5BARMLX = Self(.dreamXWorld5BARMLX)
}

// Keep the raw strings, their uniqueness check, and iteration order in one place.
private enum KnownModelID: String, CaseIterable, Sendable {
    case kandinskyImageSR = "image-kandinsky-imagesr-2"
    case mingDesignLayer = "image-ming-design-layer"
    case nemotronImageQ6 = "image-nemotron-labs-30b-a3b-q6"
    case nemotronImageQ8 = "image-nemotron-labs-30b-a3b-q8"
    case nemotronImage = "image-nemotron-labs-30b-a3b"
    case miniMaxH3Image = "image-minimax-h3"
    case flux3Klein = "image-flux3-klein"
    case kleinNano = "image-flux2-klein-4b-4bit"
    case kleinMax = "image-flux2-klein-4b-bf16"
    case klein9B = "image-flux2-klein-9b-bf16"
    case kleinBase9B = "image-flux2-klein-base-9b"
    case kleinBase = "image-flux2-klein-base-4b"
    case kleinShared = "image-flux2-klein-shared"
    case flux2Dev = "image-flux2-dev"
    case flux1Dev = "image-flux1-dev"
    case bonsaiBinary = "image-bonsai-binary"
    case bonsaiTernary = "image-bonsai-ternary"
    case zetaNano = "image-zimage-turbo-4bit"
    case zetaMax = "image-zimage-turbo"
    case zetaBase = "image-zimage-base"
    case hidreamO1 = "image-hidream-o1"
    case hidreamO1Dev = "image-hidream-o1-dev"
    case senseNovaU15 = "image-sensenova-u1-5-8b-mot"
    case krea2Raw = "image-krea2-raw"
    case krea2Turbo = "image-krea2-turbo"
    case qwenImage21 = "image-qwen-21"
    case qwenImage21Turbo = "image-qwen-21-turbo"
    case qwenImageEdit2511 = "image-qwen-edit-2511"
    case qwenImageEdit2511Lightning = "image-qwen-edit-2511-lightning"
    case ideogram4SDNQUInt4 = "image-ideogram4-sdnq-uint4"
    case ideogram46Dev = "image-ideogram4-6-dev"
    case ideogram46DevMLX8Bit = "image-ideogram4-6-dev-mlx-8bit"
    case mebot = "text-chat-mebot"
    case psiAgent = "text-chat-glm-4.7-flash"
    case gemma4 = "text-chat-gemma4"
    case gemma4Nano = "text-chat-gemma4-e4b-bf16"
    case gemma4Max = "text-chat-gemma4-31b-bf16"
    case gemma4Turbo = "text-chat-gemma4-26b-a4b-nvfp4"
    case gemma4A4BBF16 = "text-chat-gemma4-26b-a4b-bf16"
    case nemoChonkNano = "vision-chat-nemochonk-nano-95b-a7b"
    case flint4Bit = "text-chat-flint-4bit"
    case flintBF16 = "text-chat-flint-bf16"
    case diffusionGemma26BOptiQ4Bit = "text-chat-diffusiongemma-26b-optiq-4bit"
    case gemma4TwelveB = "text-chat-gemma4-12b"
    case gemma4TwelveB4Bit = "text-chat-gemma4-12b-4bit"
    case gemma4VisionTwelveB = "vision-chat-gemma4-12b"
    case medGemma2E4B = "vision-chat-medgemma-2-e4b-4bit"
    case medGemma2A4B = "vision-chat-medgemma-2-26b-a4b-4bit"
    case gemma4TwelveBMTP = "text-chat-gemma4-12b-mtp"
    case gemma4TurboAcousticProjector = "text-chat-gemma4-26b-a4b-nvfp4-acoustic-projector"
    case lagunaS21 = "text-chat-laguna-s-2-1"
    case lagunaXS21 = "text-chat-laguna-xs-2-1"
    case lagunaS21DFlash = "text-chat-laguna-s-2-1-dflash"
    case inkling2Small = "vision-chat-inkling-2-small"
    case inkling2Mini = "vision-chat-inkling-2-mini"
    case inkling2MiniBase = "vision-chat-inkling-2-mini-base"
    case inkling2MiniOfficial = "vision-chat-inkling-2-mini-official"
    case inkling2MiniQ8Head = "vision-chat-inkling-2-mini-q8-head"
    case inklingSmall = "text-chat-inkling-small"
    case museGlimmer15 = "vision-chat-muse-glimmer-1.5-30b-int4"
    case museGlimmer15DFlash2 = "vision-chat-muse-glimmer-1.5-30b-int4-dflash2"
    case museGlimmer30B = "vision-chat-muse-glimmer-30b"
    case museGlimmer30BDFlash2 = "vision-chat-muse-glimmer-30b-dflash2"
    case museGlimmer30BAssistant = "vision-chat-muse-glimmer-30b-assistant"
    case nemotron35Bolt24GB = "vision-chat-nemotron-35-bolt-24gb"
    case nemotron35Lightning = "text-chat-nemotron-35-lightning"
    case nemotron35LightningDSpark = "text-chat-nemotron-35-lightning-dspark"
    case nemotron3NanoOmni30BA3BBF16 = "omni-chat-nemotron3-nano-30b-a3b-bf16"
    case sovOmniMini = "omni-chat-sov-omni-1-mini"
    case sovOmniMiniMixed = "omni-chat-sov-omni-1-mini-mixed"
    case ltxGemma3TwelveB4Bit = "text-encoder-ltx-gemma3-12b-4bit"
    case q36Nano = "text-chat-qwen36-35b-a3b-optiq-4bit"
    case q38TwentySevenB = "vision-chat-q38-27b"
    case q38TwentySevenB4Bit = "vision-chat-q38-27b-4bit"
    case q38FlashNextMixed = "vision-chat-q38-flash-next-mixed"
    case q38FlashNext3Bit = "vision-chat-q38-flash-next-3bit"
    case q38FlashNext3BitNativePLE = "vision-chat-q38-flash-next-3bit-native-ple"
    case q38FlashNext4Bit = "vision-chat-q38-flash-next-4bit"
    case qwen4ThirtyFiveB4Bit = "vision-chat-qwen4-35b-4bit"
    case bonsai27B1Bit = "text-chat-bonsai-27b-1bit"
    case bonsai27B2Bit = "text-chat-bonsai-27b-2bit"
    case bonsai2TwoB = "text-chat-bonsai-2-2b-2bit"
    case bonsai2FourB = "text-chat-bonsai-2-4b-2bit"
    case bonsai2NineB = "text-chat-bonsai-2-9b-2bit"
    case bonsai2 = "text-chat-bonsai-2-27b-2bit"
    case bonsai25 = "text-chat-bonsai-2-5-27b-2bit"
    case lfm25A1B8Bit = "text-chat-lfm25-a1b-8bit"
    case lfm25A2B24BBF16 = "text-chat-lfm25-24b-a2b-bf16"
    case lfm25A1BBF16 = "text-chat-lfm25-a1b-bf16"
    case lfm25Small1_2BBF16 = "text-chat-lfm25-1.2b-bf16"
    case lfm25Small1_2BQAD4Bit = "text-chat-lfm25-1.2b-qad-4bit"
    case lfm25Dense2_6B4Bit = "text-chat-lfm25-2.6b-4bit"
    case lfm25Dense2_6BBF16 = "text-chat-lfm25-2.6b-bf16"
    case lfm25Dense2_6BQAD4Bit = "text-chat-lfm25-2.6b-qad-4bit"
    case lfm25A1BDSpark = "text-chat-lfm25-a1b-dspark"
    case lfm25Small1_2BDSpark = "text-chat-lfm25-1.2b-dspark"
    case lfm25Dense2_6BDSpark = "text-chat-lfm25-2.6b-dspark"
    case lfm25VL3B8Bit = "vision-chat-lfm25-3b-8bit"
    case lfm25VL3BBF16 = "vision-chat-lfm25-3b-bf16"
    case lfm25VL3BDSpark = "vision-chat-lfm25-3b-dspark"
    case qwen35Agent9B = "text-agent-qwen35-9b"
    case ornith9B = "text-agent-ornith-9b"
    case ornith35B = "text-agent-ornith-35b"
    case ornith35BMLX4Bit = "text-agent-ornith-35b-mlx-4bit"
    case ornith35BMLX6Bit = "text-agent-ornith-35b-mlx-6bit"
    case ornith35BMLX8Bit = "text-agent-ornith-35b-mlx-8bit"
    case ornith35BMLX = "text-agent-ornith-35b-mlx"
    case ornith35BVision = "vision-chat-ornith-35b"
    case ornith35BMTP = "text-agent-ornith-35b-mtp"
    case northMiniCode = "text-code-north-mini"
    case q36NanoGGUF = "text-chat-qwen36-35b-a3b-ud-q4-k-m-gguf"
    case deepseekV4Flash = "text-agent-deepseek-v4-flash"
    case qwen3TTSNano = "speech-tts-qwen3-1.7b-voicedesign"
    case qwen3TTSCustomVoice = "speech-tts-qwen3-1.7b-customvoice"
    case phonon31m = "speech-tts-phonon-31m"
    case breezeTTS2 = "speech-tts-breeze-2"
    case fishRealtimeATD = "speech-fish-realtime1-mini-atd"
    case fishRealtimeThinker = "speech-fish-realtime1-mini-thinker"
    case dialogDCN17B = "speech-dialog-dcn-1-7b-coreml"
    case dialogDCN17BSmall = "speech-dialog-dcn-1-7b-coreml-small"
    case haru4B = "speech-haru-4b"
    case drama3TTS = "speech-tts-drama-3"
    case qwen3ASR = "speech-asr-qwen3-1.7b-8bit"
    case parakeetASR = "speech-asr-parakeet-tdt-0.6b-v3"
    case cohereTranscribe2 = "speech-asr-cohere-transcribe-2"
    case cohereTranscribe2Nano = "speech-asr-cohere-transcribe-2-nano"
    case sovTranscribeASR = "speech-asr-sov-transcribe-1"
    case sovTranscribeDFlash = "speech-asr-sov-transcribe-1-dflash"
    case nemotronTranscribeASR = "speech-asr-nemotron-35-transcribe"
    case nemotronTranscribeBF16ASR = "speech-asr-nemotron-35-transcribe-bf16"
    case whistleASR = "speech-asr-whistle"
    case sortformerDiarization = "speech-diarization-sortformer-4spk-v2.1"
    case nemotron3Diarization = "speech-diarization-nemotron3"
    case qwen3Code = "text-code-qwen3-coder-next-q4-k-m"
    case qwen3Embedding = "text-embed-qwen3-0.6b"
    case pplxEmbedV2LateSmall = "text-embed-pplx-v2-late-0.6b"
    case pplxEmbedV2LateLarge = "text-embed-pplx-v2-late-9b"
    case pplxEmbedV2Context = "text-embed-pplx-v2-context-9b-preview"
    case pplxEmbedV2LateLargeMixed4Bit = "text-embed-pplx-v2-late-9b-mixed-4bit"
    case pplxEmbedV2Context8Bit = "text-embed-pplx-v2-context-9b-preview-8bit"
    case embeddingGemma2CoreML = "text-embed-embeddinggemma2-coreml"
    case embeddingGemma2 = "text-embed-embeddinggemma2"
    case privacyFilter = "text-anonymize-privacy-filter"
    case laya = "text-decide-laya"
    case layaMultilingual = "text-decide-laya-multilingual"
    case layaTypedDecisions = "text-decide-laya-typed-decisions"
    case nemotronDecision8BNVFP4 = "text-decide-nemotron-3.5-8b-nvfp4"
    case d1BF16 = "text-decide-d1-3b-bf16"
    case d1OmniFP32 = "text-decide-d1-omni-600m-fp32"
    case clef2 = "text-decide-clef-2"
    case clef2Q4 = "text-decide-clef-2-4bit"
    case clef4Bit = "text-decide-clef-4bit"
    case clefFlash4Bit = "text-decide-clef-flash-4bit"
    case clefOmni = "text-decide-clef-omni"
    case clairicBF16 = "text-extract-clairic-bf16"
    case clairicFlashBF16 = "text-extract-clairic-flash-bf16"
    case gliner25Decide = "text-classify-gliner25-decide"
    case lightOnOCR = "vision-ocr-lighton-3-1b"
    case unlimitedOCR2 = "vision-ocr-unlimited-2"
    case unlimitedSVG = "vision-vectorize-unlimited-svg"
    case lightOnOCR3Small = "vision-ocr-lighton-3-0.8b"
    case lightOnOCR3FourB = "vision-ocr-lighton-3-4b"
    case infinityParser2Pro = "vision-ocr-infinity-pro"
    case infinityParser2ProInt8 = "vision-ocr-infinity-pro-int8"
    case visionSegmentSAM31 = "vision-segment-sam31"
    case visionGroundFalconPerception = "vision-ground-falcon-perception"
    case visionFloodTerraMindBase = "vision-flood-terramind-base"
    case visionFireTerraMindBase = "vision-fire-terramind-base"
    case visionEmbedTESSERAV2Nano = "vision-embed-tessera-v2-nano"
    case visionEmbedTESSERAV2Small = "vision-embed-tessera-v2-small"
    case visionEmbedTESSERAV2Medium = "vision-embed-tessera-v2-medium"
    case visionEmbedTESSERAV2Large = "vision-embed-tessera-v2-large"
    case visionEmbedTESSERAV2Teacher = "vision-embed-tessera-v2-teacher"
    case visionEmbedOlmoEarthV12Nano = "vision-embed-olmoearth-v12-nano"
    case visionEmbedOlmoEarthV12Tiny = "vision-embed-olmoearth-v12-tiny"
    case visionEmbedOlmoEarthV12Small = "vision-embed-olmoearth-v12-small"
    case visionEmbedOlmoEarthV12Base = "vision-embed-olmoearth-v12-base"
    case visionEmbedQwen3VL2B = "vision-embed-qwen3-vl-2b"
    case visionFaceBuffaloL = "vision-face-buffalo-l"
    case visionGeometryMoGe2Small = "vision-geometry-moge2-small"
    case visionDepthVDASmall = "vision-depth-vda-small"
    case visionDepthVDASmallMetric = "vision-depth-vda-small-metric"
    case visionGeometryDA3Small = "vision-geometry-da3-small"
    case visionDepthMarigoldV2 = "vision-depth-marigold-v2"
    case image3DTripoSR = "image-3d-triposr"
    case image3DInstantMeshBase = "image-3d-instantmesh-base"
    case image3DTrellis2 = "image-3d-trellis2-4b"
    case image3DFLiTo1Step = "image-3d-flito-1step"
    case image3DFLiTo4StepMF = "image-3d-flito-4step-mfinit"
    case image3DFLiTo4StepDMD = "image-3d-flito-4step-dmdinit"
    case aceStep = "music-acestep-1.5-turbo"
    case aceStepXLBase = "music-acestep-xl-base"
    case aceStepXLSFT = "music-acestep-xl-sft"
    case aceStepXLTurbo = "music-acestep-xl-turbo"
    case aceStepXLTurboLM4B = "music-acestep-xl-turbo-lm4b"
    case aceStepLM17B = "music-acestep-lm-1.7b"
    case aceStepLM4B = "music-acestep-lm-4b"
    case miniMaxMusic3 = "music-minimax-music3"
    case yue2 = "music-yue2"
    case yue2VAELegacy = "music-yue2-vae-legacy"
    case sheetSage2 = "music-sheetsage2"
    case magentaRT2Small = "music-magenta-rt2-small"
    case magentaRT3Base = "music-magenta-rt3-base"
    case magentaRT2Base = "music-magenta-rt2-base"
    case muScriptorSmall = "music-muscriptor-small"
    case muScriptorMedium = "music-muscriptor-medium"
    case muScriptorLarge = "music-muscriptor-large"
    case roFormerViperX1297 = "music-separate-bs-roformer-viperx-1297"
    case roFormerFourStem = "music-separate-bs-roformer-4stem"
    case melRoFormerDereverb = "music-separate-mel-roformer-dereverb"
    case melRoFormerDenoise = "music-separate-mel-roformer-denoise"
    case deformerSmall = "music-separate-deformer-s"
    case deformerMedium = "music-separate-deformer-m"
    case deformerPaper = "music-separate-deformer-paper"
    case deformerPaperAdv = "music-separate-deformer-paper-adv"
    case apBWE16kTo48k = "audio-enhance-ap-bwe-16kto48k"
    case aukBase = "audio-auk-base"
    case aukFlash = "audio-auk-flash"
    case aukThinker = "audio-auk-thinker"
    case univerSRAudio = "audio-enhance-universr-audio"
    case wooshDFlow = "sfx-woosh-dflow"
    case wooshFlow = "sfx-woosh-flow"
    case wooshClap = "sfx-woosh-clap"
    case wooshSynchformer = "sfx-woosh-synchformer"
    case wooshVFlow8s = "sfx-woosh-vflow-8s"
    case wooshDVFlow8s = "sfx-woosh-dvflow-8s"
    case mmaudioLarge44kV2 = "sfx-mmaudio-large-44k-v2"
    case ltxVideoAV = "video-ltx2-distilled-bf16"
    case ltxVideo23AVMLX = "video-ltx23-av-mlx"
    case ltxVideo23FullMLX = "video-ltx23-full-mlx"
    case ltxVideo23A2VMLX = "video-ltx23-a2vid-mlx"
    case ltxVideo25DistilledBF16 = "video-ltx25-distilled-bf16"
    case ltxVideo25FullBF16 = "video-ltx25-full-bf16"
    case wan22TI2V5BMLX = "video-wan22-ti2v-5b-mlx"
    case miniMaxH3FL2VAMLX = "video-minimax-h3-fl2va-mlx"
    case miniMaxH3FL2VABF16MLX = "video-minimax-h3-fl2va-bf16-mlx"
    case miniMaxH3FL2VAQ8MLX = "video-minimax-h3-fl2va-8bit-mlx"
    case miniMaxH3FastH3VSADataFreeMLX = "video-minimax-h3-fasth3-vsa-datafree-mlx"
    case miniMaxH3Ref2VAMLX = "video-minimax-h3-ref2va-mlx"
    case cosmos3SuperTextToImage = "image-cosmos3-super-t2i-4step"
    case cosmos3EdgeMLX = "video-cosmos3-edge-mlx"
    case scail2Video14BMLX = "video-scail2-14b-mlx"
    case dreamXWorld5BARMLX = "video-dreamx-world-5b-ar-mlx"
}

extension ManagedModelID {
    /// Old spellings select the same model. They never add entries to allCases.
    public static let legacyAliases: [String: ManagedModelID] = [
        "image-klein-nano": .kleinNano,
        "image-klein-max": .kleinMax,
        "image-klein-9b": .klein9B,
        "image-klein-base": .kleinBase,
        "image-klein-base-9b": .kleinBase9B,
        "image-klein-shared": .kleinShared,
        "image-zimage-nano": .zetaNano,
        "image-zimage-max": .zetaMax,
        "text-chat-psi-agent": .psiAgent,
        "text-chat-gemma4-nano": .gemma4Nano,
        "text-chat-gemma4-max": .gemma4Max,
        "text-chat-gemma4-turbo": .gemma4Turbo,
        "text-chat-gemma4-turbo-acoustic-projector": .gemma4TurboAcousticProjector,
        "text-chat-q36-nano": .q36Nano,
        "text-chat-q36-nano-gguf": .q36NanoGGUF,
        "speech-tts-qwen3-nano": .qwen3TTSNano,
        "speech-tts-qwen3-customvoice": .qwen3TTSCustomVoice,
        "speech-asr-qwen3": .qwen3ASR,
        "speech-asr-parakeet": .parakeetASR,
        "speech-diarization-sortformer": .sortformerDiarization,
        "text-code-qwen3": .qwen3Code,
        "vision-ocr-lighton": .lightOnOCR,
        "music-acestep": .aceStep,
        "video-ltx-av": .ltxVideoAV,
    ]

    private static let aliasesByID = Dictionary(grouping: legacyAliases, by: { $0.value.rawValue })
        .mapValues { $0.map(\.key).sorted() }

    /// Rewrites only a complete former ID. Preserve unknown selectors, paths and repository IDs.
    public static func canonicalID(_ id: String) -> String {
        legacyAliases[id]?.rawValue ?? id
    }

    public var aliases: [String] {
        Self.aliasesByID[rawValue] ?? []
    }

    /// Search the current spelling first within each store, before moving to a lower-priority store.
    public static func storageIDs(for id: String) -> [String] {
        let canonical = canonicalID(id)
        return [canonical] + (aliasesByID[canonical] ?? [])
    }
}
