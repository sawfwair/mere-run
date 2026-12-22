import Foundation

/// A lightweight, human-readable manifest that describes a locally installed model directory.
///
/// This is intentionally independent of external hub cache metadata. For models installed by mere.run
/// (e.g. via canonical managed Hugging Face snapshots), we write this file into the model root so that:
/// - CLI + app can validate a model directory consistently
/// - inference/training code can branch on a single source of truth (engine, variant, defaults)
///
/// As of Phase 11 (strict mode), the manifest is required for all local model roots used by mere.run's
/// image pipelines. This eliminates silent guessing (variant/precision/quantization/components).
public struct MereRunModelManifest: Codable, Hashable, Sendable {
    public static let currentSchemaVersion: Int = 3
    public static let filename: String = "mererun_model.json"

    public struct Engine: RawRepresentable, Codable, CaseIterable, Hashable, Sendable, CustomStringConvertible {
        package enum Known: String, CaseIterable, Sendable {
            case kandinskyImageSR = "kandinsky-imagesr"
            case mingDesignLayer = "ming-design-layer"
            case nemotronImage = "nemotron-image"
            case miniMaxH3Image = "minimax-h3-image"
            case flux3 = "flux3-klein"
            case laya
            case clef
            case clairic
            case d1
            case nemotronDecision = "nemotron-decision"
            case gliner25Decide = "gliner25-decide"
            case flux1 = "flux1"
            case flux2Klein = "flux2-klein"
            case zimageTurbo = "zimage-turbo"
            case hidreamO1 = "hidream-o1"
            case senseNovaU15 = "sensenova-u1.5"
            case krea2 = "krea-2"
            case qwenImage21 = "qwen-image-21"
            case qwenImageEdit = "qwen-image-edit"
            case ideogram4 = "ideogram-4"
            case gemma4 = "gemma-4"
            case lfm2 = "lfm2"
            case lfm3 = "lfm3"
            case flint
            case nemoChonk
            case laguna = "laguna"
            case qwen35HybridMoE = "qwen3.5-hybrid-moe"
            case samSegmentation = "sam-segmentation"
            case falconPerception = "falcon-perception"
            case terramindFlood = "terramind-flood"
            case terramindFire = "terramind-fire"
            case tessera
            case olmoEarth = "olmoearth"
            case insightFace = "insightface"
            case moge2 = "moge-2"
            case videoDepthAnything = "video-depth-anything"
            case depthAnything3 = "depth-anything-3"
            case marigoldV2 = "marigold-v2"
            case tripoSR = "triposr"
            case instantMesh = "instantmesh"
            case trellis2 = "trellis2"
            case flito
            case qwen3TTS = "qwen3-tts"
            case phononTTS = "phonon-tts"
            case breezeTTS = "breeze-tts"
            case fishRealtimeATD = "fish-realtime1-mini-atd"
            case fishRealtimeThinker = "fish-realtime1-mini-thinker"
            case dialogDCNCoreML = "dialog-dcn-coreml"
            case haru = "haru"
            case drama3TTS = "drama3-tts"
            case qwen3ASR = "qwen3-asr"
            case parakeetASR = "parakeet-asr"
            case whistleASR = "whistle-asr"
            case cohereTranscribeASR = "cohere-transcribe-asr"
            case sovTranscribeASR = "sov-transcribe-asr"
            case nemotronTranscribeASR = "nemotron-transcribe-asr"
            case sortformer = "sortformer"
            case qwen3Embedding = "qwen3-embedding"
            case pplxEmbedV2 = "pplx-embed-v2"
            case embeddingGemma2CoreML = "embeddinggemma2-coreml"
            case embeddingGemma2 = "embeddinggemma2"
            case openAIPrivacyFilter = "openai-privacy-filter"
            case qwen3Coder = "qwen3-coder"
            case northMiniCode = "north-mini-code"
            case lightOnOCR = "lighton-ocr"
            case unlimitedOCR = "unlimited-ocr"
            case unlimitedSVG = "unlimited-svg"
            case aceStep = "ace-step"
            case miniMaxMusic3 = "minimax-music3"
            case yue2 = "yue2"
            case sheetSage2 = "sheetsage2"
            case magentaRT2 = "magenta-rt2"
            case magentaRT3 = "magenta-rt3"
            case muScriptor = "muscriptor"
            case roFormer = "bs-roformer"
            case deformer = "deformer"
            case apBWE = "ap-bwe"
            case auk = "auk"
            case univerSR = "universr"
            case woosh = "woosh"
            case mmaudio = "mmaudio"
            case ltxVideo = "ltx-video"
            case wanVideo = "wan-video"
            case miniMaxH3 = "minimax-h3"
            case cosmos3Edge = "cosmos3-edge"
            case cosmos3Super = "cosmos3-super"
            case psiChat = "psi-chat"
            case deepseekV4Flash = "deepseek-v4-flash"
            case inkling2
            case inkling
            case museGlimmer = "muse-glimmer"
            case nemotronH = "nemotron-h"
            case nemotronOmni = "nemotron-omni"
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
        public static let mingDesignLayer = Self(.mingDesignLayer)
        public static let nemotronImage = Self(.nemotronImage)
        public static let miniMaxH3Image = Self(.miniMaxH3Image)
        public static let flux3 = Self(.flux3)
        public static let laya = Self(.laya)
        public static let clef = Self(.clef)
        public static let clairic = Self(.clairic)
        public static let d1 = Self(.d1)
        public static let nemotronDecision = Self(.nemotronDecision)
        public static let gliner25Decide = Self(.gliner25Decide)
        /// FLUX.1 Diffusers family.
        public static let flux1 = Self(.flux1)
        /// MereRun family (FLUX.2 Klein based).
        public static let flux2Klein = Self(.flux2Klein)
        /// Zeta family (Z-Image Turbo based).
        public static let zimageTurbo = Self(.zimageTurbo)
        /// HiDream O1 unified pixel transformer family.
        public static let hidreamO1 = Self(.hidreamO1)
        /// SenseNova U1.5 unified understanding and raw-pixel generation transformer.
        public static let senseNovaU15 = Self(.senseNovaU15)
        /// Krea 2 text-to-image family.
        public static let krea2 = Self(.krea2)
        /// Qwen Image Edit native multi-reference editing family.
        public static let qwenImage21 = Self(.qwenImage21)
        public static let qwenImageEdit = Self(.qwenImageEdit)
        /// Ideogram 4 text-to-image family.
        public static let ideogram4 = Self(.ideogram4)
        /// Gemma 4 family via the native Swift runtime.
        public static let gemma4 = Self(.gemma4)
        /// LiquidAI LFM2 family via the native Swift runtime.
        public static let lfm2 = Self(.lfm2)
        /// LiquidAI LFM3 text and vision via the native Swift runtime.
        public static let lfm3 = Self(.lfm3)
        /// Poolside Laguna family via the native Swift runtime.
        public static let flint = Self(.flint)
        public static let nemoChonk = Self(.nemoChonk)
        public static let laguna = Self(.laguna)
        /// Qwen3.5-family dense or MoE models with hybrid attention.
        public static let qwen35HybridMoE = Self(.qwen35HybridMoE)
        /// SAM image segmentation family.
        public static let samSegmentation = Self(.samSegmentation)
        /// Falcon Perception grounded detection and segmentation family.
        public static let falconPerception = Self(.falconPerception)
        /// IBM/ESA TerraMind temporal flood-segmentation family.
        public static let terramindFlood = Self(.terramindFlood)
        /// IBM/ESA TerraMind temporal fire-segmentation family.
        public static let terramindFire = Self(.terramindFire)
        /// TESSERA v2 Sentinel-1/2 temporal embedding family.
        public static let tessera = Self(.tessera)
        /// Ai2 OlmoEarth multisensor spatial embedding family.
        public static let olmoEarth = Self(.olmoEarth)
        /// InsightFace Buffalo-L face detection and identity-embedding family.
        public static let insightFace = Self(.insightFace)
        /// MoGe-2 metric monocular geometry family.
        public static let moge2 = Self(.moge2)
        /// Video Depth Anything temporal depth family.
        public static let videoDepthAnything = Self(.videoDepthAnything)
        /// Depth Anything 3 multi-view geometry family.
        public static let depthAnything3 = Self(.depthAnything3)
        /// Marigold V2 single-step dense prediction family.
        public static let marigoldV2 = Self(.marigoldV2)
        /// TripoSR single-image object reconstruction family.
        public static let tripoSR = Self(.tripoSR)
        /// InstantMesh multi-view object reconstruction family.
        public static let instantMesh = Self(.instantMesh)
        /// Microsoft TRELLIS.2 image-to-PBR-mesh family.
        public static let trellis2 = Self(.trellis2)
        /// Apple FLiTo image-to-Gaussian generation.
        public static let flito = Self(.flito)
        /// Qwen3 TTS family.
        public static let qwen3TTS = Self(.qwen3TTS)
        public static let phononTTS = Self(.phononTTS)
        public static let breezeTTS = Self(.breezeTTS)
        public static let fishRealtimeATD = Self(.fishRealtimeATD)
        public static let fishRealtimeThinker = Self(.fishRealtimeThinker)
        public static let dialogDCNCoreML = Self(.dialogDCNCoreML)
        public static let haru = Self(.haru)
        public static let drama3TTS = Self(.drama3TTS)
        /// Qwen3 ASR family.
        public static let qwen3ASR = Self(.qwen3ASR)
        /// Parakeet ASR family.
        public static let parakeetASR = Self(.parakeetASR)
        public static let whistleASR = Self(.whistleASR)
        public static let cohereTranscribeASR = Self(.cohereTranscribeASR)
        public static let sovTranscribeASR = Self(.sovTranscribeASR)
        public static let nemotronTranscribeASR = Self(.nemotronTranscribeASR)
        /// NVIDIA Sortformer speaker diarization family.
        public static let sortformer = Self(.sortformer)
        /// Qwen3 embeddings family.
        public static let qwen3Embedding = Self(.qwen3Embedding)
        public static let pplxEmbedV2 = Self(.pplxEmbedV2)
        public static let embeddingGemma2CoreML = Self(.embeddingGemma2CoreML)
        public static let embeddingGemma2 = Self(.embeddingGemma2)
        /// OpenAI Privacy Filter token-classification family.
        public static let openAIPrivacyFilter = Self(.openAIPrivacyFilter)
        /// GGUF code generation family.
        public static let qwen3Coder = Self(.qwen3Coder)
        /// North Mini Code GGUF family via the native llama.cpp runtime.
        public static let northMiniCode = Self(.northMiniCode)
        /// LightOn OCR family.
        public static let lightOnOCR = Self(.lightOnOCR)
        public static let unlimitedOCR = Self(.unlimitedOCR)
        public static let unlimitedSVG = Self(.unlimitedSVG)
        /// ACE-Step music family.
        public static let aceStep = Self(.aceStep)
        /// MiniMax Music 3 autoregressive and flow-matching music family.
        public static let miniMaxMusic3 = Self(.miniMaxMusic3)
        /// YuE2 symbolic planning and acoustic flow-matching music family.
        public static let yue2 = Self(.yue2)
        public static let sheetSage2 = Self(.sheetSage2)
        /// Magenta RealTime 2 streaming music family.
        public static let magentaRT2 = Self(.magentaRT2)
        public static let magentaRT3 = Self(.magentaRT3)
        /// MuScriptor multi-instrument audio transcription family.
        public static let muScriptor = Self(.muScriptor)
        /// Band-split RoFormer music source-separation family.
        public static let roFormer = Self(.roFormer)
        /// Meta DeFormer 12-stem latent music source-separation family.
        public static let deformer = Self(.deformer)
        /// AP-BWE speech bandwidth-extension family.
        public static let apBWE = Self(.apBWE)
        /// UniverSR flow-matching general-audio super-resolution family.
        public static let auk = Self(.auk)
        public static let univerSR = Self(.univerSR)
        /// Sony Research Woosh sound-effect generation family.
        public static let woosh = Self(.woosh)
        /// MMAudio synchronized video-to-audio and text-to-audio family.
        public static let mmaudio = Self(.mmaudio)
        /// LTX video family.
        public static let ltxVideo = Self(.ltxVideo)
        /// Wan2 native video family.
        public static let wanVideo = Self(.wanVideo)
        /// MiniMax-H3 joint video/audio family.
        public static let miniMaxH3 = Self(.miniMaxH3)
        /// NVIDIA Cosmos3-Edge native omnimodal world-model family.
        public static let cosmos3Edge = Self(.cosmos3Edge)
        /// Cosmos3-Super distilled text-to-image family.
        public static let cosmos3Super = Self(.cosmos3Super)
        /// GLM-4.7-Flash chat family.
        public static let psiChat = Self(.psiChat)
        /// DeepSeek V4 Flash family, served by the bundled `ds4-server` subprocess.
        public static let deepseekV4Flash = Self(.deepseekV4Flash)
        /// Thinking Machines Lab Inkling family via the native Swift/MLX runtime.
        public static let inkling2 = Self(.inkling2)
        public static let inkling = Self(.inkling)
        /// Meta Muse Glimmer multimodal agent family via native Swift/MLX.
        public static let museGlimmer = Self(.museGlimmer)
        /// NVIDIA Nemotron-H hybrid Mamba/MoE family via native Swift/MLX.
        public static let nemotronH = Self(.nemotronH)
        /// NVIDIA Nemotron 3 Nano Omni multimodal understanding family.
        public static let nemotronOmni = Self(.nemotronOmni)
    }

    public struct Family: RawRepresentable, Codable, CaseIterable, Hashable, Sendable, CustomStringConvertible {
        private enum Known: String, CaseIterable, Sendable {
            case kandinskyImageSR = "kandinsky-imagesr"
            case mingDesignLayer = "ming-design-layer"
            case nemotronImage = "nemotron-image"
            case h3Image = "h3-image"
            case flux3
            case cosmos
            case laya
            case clef
            case clairic
            case d1
            case nemotronDecision = "nemotron-decision"
            case gliner
            case flux1
            case klein
            case zimage
            case hidream
            case senseNova = "sensenova"
            case krea
            case ideogram
            case gemma
            case liquid
            case flint
            case nemoChonk
            case laguna
            case qwen
            case sam
            case falcon
            case terramind
            case tessera
            case olmoEarth = "olmoearth"
            case face
            case geometry
            case depth
            case threeD = "3d"
            case tts
            case asr
            case embed
            case privacy
            case code
            case ocr
            case vectorization
            case audio
            case music
            case sfx
            case video
            case psi
            case deepseek
            case inkling
            case muse
            case nemotron
        }

        private let known: Known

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
        public static let mingDesignLayer = Self(.mingDesignLayer)
        public static let nemotronImage = Self(.nemotronImage)
        public static let h3Image = Self(.h3Image)
        public static let flux3 = Self(.flux3)
        public static let cosmos = Self(.cosmos)
        public static let laya = Self(.laya)
        public static let clef = Self(.clef)
        public static let clairic = Self(.clairic)
        public static let d1 = Self(.d1)
        public static let nemotronDecision = Self(.nemotronDecision)
        public static let gliner = Self(.gliner)
        public static let flux1 = Self(.flux1)
        public static let klein = Self(.klein)
        public static let zimage = Self(.zimage)
        public static let hidream = Self(.hidream)
        public static let senseNova = Self(.senseNova)
        public static let krea = Self(.krea)
        public static let ideogram = Self(.ideogram)
        public static let gemma = Self(.gemma)
        public static let liquid = Self(.liquid)
        public static let flint = Self(.flint)
        public static let nemoChonk = Self(.nemoChonk)
        public static let laguna = Self(.laguna)
        public static let qwen = Self(.qwen)
        public static let sam = Self(.sam)
        public static let falcon = Self(.falcon)
        public static let terramind = Self(.terramind)
        public static let tessera = Self(.tessera)
        public static let olmoEarth = Self(.olmoEarth)
        public static let face = Self(.face)
        public static let geometry = Self(.geometry)
        public static let depth = Self(.depth)
        public static let threeD = Self(.threeD)
        public static let tts = Self(.tts)
        public static let asr = Self(.asr)
        public static let embed = Self(.embed)
        public static let privacy = Self(.privacy)
        public static let code = Self(.code)
        public static let ocr = Self(.ocr)
        public static let vectorization = Self(.vectorization)
        public static let audio = Self(.audio)
        public static let music = Self(.music)
        public static let sfx = Self(.sfx)
        public static let video = Self(.video)
        public static let psi = Self(.psi)
        public static let deepseek = Self(.deepseek)
        public static let inkling = Self(.inkling)
        public static let muse = Self(.muse)
        public static let nemotron = Self(.nemotron)
    }

    public enum Tier: String, Codable, CaseIterable, Hashable, Sendable {
        case nano
        case tiny
        case small
        case medium
        case large
        case base
        case max
        case latest
        case turbo
    }

    public enum Variant: String, Codable, CaseIterable, Hashable, Sendable {
        /// Distilled / turbo variants (fast, low step count).
        case distilled
        /// Base / undistilled variants (slower, higher diversity; used for training).
        case base
        /// Non-distilled runtime families that do not map onto the image-generation variants.
        case standard
    }

    public enum Precision: String, Codable, CaseIterable, Hashable, Sendable {
        case bf16
        case fp16
        case fp32
        case int1
        case int2
        case int3
        case int8
        case int4
        case int6
        case unknown
    }

    public struct Capability: RawRepresentable, Codable, CaseIterable, Hashable, Sendable, CustomStringConvertible {
        private enum Known: String, CaseIterable, Sendable {
            case layerDecomposition = "layer_decomposition"
            case txt2img = "txt2img"
            case img2img = "img2img"
            case imageSuperResolution = "image_super_resolution"
            case referenceEdit = "reference_edit"
            case subjectPersonalization = "subject_personalization"
            case chat = "chat"
            case codeGeneration = "code_generation"
            case textEmbedding = "text_embedding"
            case multimodalEmbedding = "multimodal_embedding"
            case textAnonymization = "text_anonymization"
            case textDecision = "text_decision"
            case textClassification = "text_classification"
            case textExtraction = "text_extraction"
            case turnDetection = "turn_detection"
            case speechConversation = "speech_conversation"
            case speechSynthesis = "speech_synthesis"
            case speechRecognition = "speech_recognition"
            case speakerDiarization = "speaker_diarization"
            case visionChat = "vision_chat"
            case visionOCR = "vision_ocr"
            case visionVectorization = "vision_vectorization"
            case audioUnderstanding = "audio_understanding"
            case videoUnderstanding = "video_understanding"
            case documentUnderstanding = "document_understanding"
            case musicGeneration = "music_generation"
            case musicAccompaniment = "music_accompaniment"
            case musicTranscription = "music_transcription"
            case musicSeparation = "music_separation"
            case audioEnhancement = "audio_enhancement"
            case videoGeneration = "video_generation"
            case actionGeneration = "action_generation"
            case worldSimulation = "world_simulation"
            case visionReasoning = "vision_reasoning"
            case audioToVideoGeneration = "audio_to_video_generation"
            case loraInference = "lora_inference"
            case loraTraining = "lora_training"
            case visionSegmentation = "vision_segmentation"
            case floodSegmentation = "flood_segmentation"
            case fireSegmentation = "fire_segmentation"
            case earthObservationEmbedding = "earth_observation_embedding"
            case visionTracking = "vision_tracking"
            case visionGrounding = "vision_grounding"
            case visionDetection = "vision_detection"
            case faceDetection = "face_detection"
            case faceLandmarks = "face_landmarks"
            case faceEmbedding = "face_embedding"
            case faceVerification = "face_verification"
            case soundEffectGeneration = "sound_effect_generation"
            case soundEffectEmbedding = "sound_effect_embedding"
            case videoToAudioGeneration = "video_to_audio_generation"
            case metricDepth = "metric_depth"
            case relativeDepth = "relative_depth"
            case temporalDepth = "temporal_depth"
            case surfaceNormals = "surface_normals"
            case pointMap = "point_map"
            case cameraIntrinsics = "camera_intrinsics"
            case cameraExtrinsics = "camera_extrinsics"
            case pointCloud = "point_cloud"
            case imageTo3D = "image_to_3d"
            case multiViewReconstruction = "multi_view_reconstruction"
            case meshGeneration = "mesh_generation"
            case gaussianSplatting = "gaussian_splatting"
        }

        private let known: Known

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

        public static let layerDecomposition = Self(.layerDecomposition)
        public static let txt2img = Self(.txt2img)
        public static let img2img = Self(.img2img)
        public static let imageSuperResolution = Self(.imageSuperResolution)
        public static let referenceEdit = Self(.referenceEdit)
        public static let subjectPersonalization = Self(.subjectPersonalization)
        public static let chat = Self(.chat)
        public static let codeGeneration = Self(.codeGeneration)
        public static let textEmbedding = Self(.textEmbedding)
        public static let multimodalEmbedding = Self(.multimodalEmbedding)
        public static let textAnonymization = Self(.textAnonymization)
        public static let textDecision = Self(.textDecision)
        public static let textClassification = Self(.textClassification)
        public static let textExtraction = Self(.textExtraction)
        public static let turnDetection = Self(.turnDetection)
        public static let speechConversation = Self(.speechConversation)
        public static let speechSynthesis = Self(.speechSynthesis)
        public static let speechRecognition = Self(.speechRecognition)
        public static let speakerDiarization = Self(.speakerDiarization)
        public static let visionChat = Self(.visionChat)
        public static let visionOCR = Self(.visionOCR)
        public static let visionVectorization = Self(.visionVectorization)
        public static let audioUnderstanding = Self(.audioUnderstanding)
        public static let videoUnderstanding = Self(.videoUnderstanding)
        public static let documentUnderstanding = Self(.documentUnderstanding)
        public static let musicGeneration = Self(.musicGeneration)
        public static let musicAccompaniment = Self(.musicAccompaniment)
        public static let musicTranscription = Self(.musicTranscription)
        public static let musicSeparation = Self(.musicSeparation)
        public static let audioEnhancement = Self(.audioEnhancement)
        public static let videoGeneration = Self(.videoGeneration)
        public static let actionGeneration = Self(.actionGeneration)
        public static let worldSimulation = Self(.worldSimulation)
        public static let visionReasoning = Self(.visionReasoning)
        public static let audioToVideoGeneration = Self(.audioToVideoGeneration)
        public static let loraInference = Self(.loraInference)
        public static let loraTraining = Self(.loraTraining)
        public static let visionSegmentation = Self(.visionSegmentation)
        public static let floodSegmentation = Self(.floodSegmentation)
        public static let fireSegmentation = Self(.fireSegmentation)
        public static let earthObservationEmbedding = Self(.earthObservationEmbedding)
        public static let visionTracking = Self(.visionTracking)
        public static let visionGrounding = Self(.visionGrounding)
        public static let visionDetection = Self(.visionDetection)
        public static let faceDetection = Self(.faceDetection)
        public static let faceLandmarks = Self(.faceLandmarks)
        public static let faceEmbedding = Self(.faceEmbedding)
        public static let faceVerification = Self(.faceVerification)
        public static let soundEffectGeneration = Self(.soundEffectGeneration)
        public static let soundEffectEmbedding = Self(.soundEffectEmbedding)
        public static let videoToAudioGeneration = Self(.videoToAudioGeneration)
        public static let metricDepth = Self(.metricDepth)
        public static let relativeDepth = Self(.relativeDepth)
        public static let temporalDepth = Self(.temporalDepth)
        public static let surfaceNormals = Self(.surfaceNormals)
        public static let pointMap = Self(.pointMap)
        public static let cameraIntrinsics = Self(.cameraIntrinsics)
        public static let cameraExtrinsics = Self(.cameraExtrinsics)
        public static let pointCloud = Self(.pointCloud)
        public static let imageTo3D = Self(.imageTo3D)
        public static let multiViewReconstruction = Self(.multiViewReconstruction)
        public static let meshGeneration = Self(.meshGeneration)
        public static let gaussianSplatting = Self(.gaussianSplatting)
    }

    public enum ComponentRef: Codable, Hashable, Sendable {
        case local(path: String)
        case absolute(path: String)
        case model(modelID: String, path: String)
        case remote(id: String, revision: String?, path: String)
        case anyOf([ComponentRef])

        private enum CodingKeys: String, CodingKey {
            case type
            case path
            case modelId
            case id
            case revision
            case candidates
        }

        private enum RefType: String, Codable {
            case local
            case absolute
            case model
            case remote
            case anyOf
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let type = try container.decode(RefType.self, forKey: .type)
            switch type {
            case .local:
                self = .local(path: try container.decode(String.self, forKey: .path))
            case .absolute:
                self = .absolute(path: try container.decode(String.self, forKey: .path))
            case .model:
                self = .model(
                    modelID: try container.decode(String.self, forKey: .modelId),
                    path: try container.decode(String.self, forKey: .path)
                )
            case .remote:
                self = .remote(
                    id: try container.decode(String.self, forKey: .id),
                    revision: try container.decodeIfPresent(String.self, forKey: .revision),
                    path: try container.decode(String.self, forKey: .path)
                )
            case .anyOf:
                self = .anyOf(try container.decode([ComponentRef].self, forKey: .candidates))
            }
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            switch self {
            case .local(let path):
                try container.encode(RefType.local, forKey: .type)
                try container.encode(path, forKey: .path)
            case .absolute(let path):
                try container.encode(RefType.absolute, forKey: .type)
                try container.encode(path, forKey: .path)
            case .model(let modelID, let path):
                try container.encode(RefType.model, forKey: .type)
                try container.encode(modelID, forKey: .modelId)
                try container.encode(path, forKey: .path)
            case .remote(let id, let revision, let path):
                try container.encode(RefType.remote, forKey: .type)
                try container.encode(id, forKey: .id)
                try container.encodeIfPresent(revision, forKey: .revision)
                try container.encode(path, forKey: .path)
            case .anyOf(let candidates):
                try container.encode(RefType.anyOf, forKey: .type)
                try container.encode(candidates, forKey: .candidates)
            }
        }
    }

    public struct Components: Codable, Hashable, Sendable {
        public var tokenizer: ComponentRef?
        public var textEncoder: ComponentRef?
        public var transformer: ComponentRef?
        public var unconditionalTransformer: ComponentRef?
        public var vae: ComponentRef?
        public var scheduler: ComponentRef?

        public init(
            tokenizer: ComponentRef? = nil,
            textEncoder: ComponentRef? = nil,
            transformer: ComponentRef? = nil,
            unconditionalTransformer: ComponentRef? = nil,
            vae: ComponentRef? = nil,
            scheduler: ComponentRef? = nil
        ) {
            self.tokenizer = tokenizer
            self.textEncoder = textEncoder
            self.transformer = transformer
            self.unconditionalTransformer = unconditionalTransformer
            self.vae = vae
            self.scheduler = scheduler
        }

        private enum CodingKeys: String, CodingKey {
            case tokenizer
            case textEncoder = "text_encoder"
            case transformer
            case unconditionalTransformer = "unconditional_transformer"
            case vae
            case scheduler
        }
    }

    public struct Defaults: Codable, Hashable, Sendable {
        public var steps: Int?
        public var cfg: Double?
        public var sigmaShift: Double?

        public init(steps: Int? = nil, cfg: Double? = nil, sigmaShift: Double? = nil) {
            self.steps = steps
            self.cfg = cfg
            self.sigmaShift = sigmaShift
        }

        private enum CodingKeys: String, CodingKey {
            case steps
            case cfg
            case sigmaShift = "sigma_shift"
        }
    }

    public struct Quantization: Codable, Hashable, Sendable {
        public var bits: Int?
        public var groupSize: Int?
        public var scheme: String?
        public var svdResidualRank: Int?
        public var svdTargets: [String]?
        public var svdMaxLayers: Int?

        public init(
            bits: Int? = nil,
            groupSize: Int? = nil,
            scheme: String? = nil,
            svdResidualRank: Int? = nil,
            svdTargets: [String]? = nil,
            svdMaxLayers: Int? = nil
        ) {
            self.bits = bits
            self.groupSize = groupSize
            self.scheme = scheme
            self.svdResidualRank = svdResidualRank
            self.svdTargets = svdTargets
            self.svdMaxLayers = svdMaxLayers
        }
    }

    public struct SourceProvenance: Codable, Hashable, Sendable {
        public var role: String
        public var repository: String
        public var revision: String
        public var destinationPath: String?

        public init(
            role: String,
            repository: String,
            revision: String,
            destinationPath: String? = nil
        ) {
            self.role = role
            self.repository = repository
            self.revision = revision
            self.destinationPath = destinationPath
        }

        private enum CodingKeys: String, CodingKey {
            case role
            case repository
            case revision
            case destinationPath = "destination_path"
        }
    }

    public var schemaVersion: Int
    public var id: String

    public var engine: Engine?
    public var family: Family?
    public var tier: Tier?
    public var variant: Variant?

    public var precision: Precision?
    public var quantization: Quantization?

    public var defaults: Defaults?

    public var supports: [Capability]?
    public var components: Components?

    /// Upstream identifier for the source repository or registry record.
    public var upstreamRepoId: String?

    /// Exact repositories and requested revisions materialized into this managed install.
    public var sources: [SourceProvenance]?

    /// Third-party model/component terms that required explicit acceptance before download.
    public var usageTerms: [ManagedModelUsageTerm]?

    /// True only when the managed installer was invoked with explicit confirmation of acceptance.
    public var usageTermsAcknowledged: Bool?

    /// ISO8601 timestamp; informational only.
    public var createdAt: Date?

    public init(
        schemaVersion: Int = Self.currentSchemaVersion,
        id: String,
        engine: Engine? = nil,
        family: Family? = nil,
        tier: Tier? = nil,
        variant: Variant? = nil,
        precision: Precision? = nil,
        quantization: Quantization? = nil,
        defaults: Defaults? = nil,
        supports: [Capability]? = nil,
        components: Components? = nil,
        upstreamRepoId: String? = nil,
        sources: [SourceProvenance]? = nil,
        usageTerms: [ManagedModelUsageTerm]? = nil,
        usageTermsAcknowledged: Bool? = nil,
        createdAt: Date? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.id = id
        self.engine = engine
        self.family = family
        self.tier = tier
        self.variant = variant
        self.precision = precision
        self.quantization = quantization
        self.defaults = defaults
        self.supports = supports
        self.components = components
        self.upstreamRepoId = upstreamRepoId
        self.sources = sources
        self.usageTerms = usageTerms
        self.usageTermsAcknowledged = usageTermsAcknowledged
        self.createdAt = createdAt
    }

    // MARK: - IO

    public enum ManifestError: LocalizedError, Sendable {
        case missing(URL)

        public var errorDescription: String? {
            switch self {
            case .missing(let modelRoot):
                return "Missing \(MereRunModelManifest.filename) in model directory: \(modelRoot.path)"
            }
        }
    }

    public static func url(in modelRoot: URL) -> URL {
        modelRoot.appendingPathComponent(Self.filename)
    }

    public static func loadIfPresent(from modelRoot: URL, fileManager: FileManager = .default) throws -> MereRunModelManifest? {
        let url = url(in: modelRoot)
        guard fileManager.fileExists(atPath: url.path) else {
            return nil
        }
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var manifest = try decoder.decode(MereRunModelManifest.self, from: data)
        manifest.id = ManagedModelID.canonicalID(manifest.id)
        return manifest
    }

    public static func loadRequired(from modelRoot: URL, fileManager: FileManager = .default) throws -> MereRunModelManifest {
        guard let manifest = try loadIfPresent(from: modelRoot, fileManager: fileManager) else {
            throw ManifestError.missing(modelRoot)
        }
        return manifest
    }

    public func write(to modelRoot: URL) throws {
        let url = Self.url(in: modelRoot)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(self)
        try data.write(to: url, options: [.atomic])
    }

}
