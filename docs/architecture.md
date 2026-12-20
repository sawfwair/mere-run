# Architecture reading map

Start at the CLI surface, and then follow one runtime family at a time. This
map gives you a reading order for the source without explaining every model
detail. For what each directory and target owns, see the
[repository tour](./repository-tour.md).

## Start here

- CLI entry point: `Sources/MereRunCLI/MereRunCLI.swift`
- Shared CLI helpers: `Sources/MereRunCLI/Support`
- [Inference admission](./internals/inference-admission.md): `Sources/MereRunAdmission`
- [Runtime residency](./internals/runtime-residency.md): `Sources/MereRunResidency`
- Model paths and manifests:
  - `Sources/MereRunModelKit/MereRunModelPaths.swift`
  - `Sources/MereRunModelKit/MereRunModelManifest.swift`
  - `Sources/MereRunCore/ModelResolver.swift`

To follow a command end to end, start at its command file, and then open the
family entry point listed on this page.

## Catalogs and contracts

Read [catalog and contract ownership](./internals/catalog-contracts.md) before
changing model discovery, shell capability metadata, or API translation. Model
definitions and profiles stay in Core; capability schemas and definitions stay
in Contract; API transport policy and response construction stay in the CLI.

## Durable operation history

For macOS task state and request preparation, read
[Studio prompt workspace ownership](./internals/studio-prompt-workspace.md).
Studio's prompt controller consumes the CLI contract and submits through the
existing job store.

`MereRunExecution` owns run-directory leases, file fingerprints, atomic record
writes, and terminal states. Core owns image records; AudioCore owns file
transcription records. CLI inspection and listing use one typed operation-record
adapter. See [shared transcription](./internals/speech-transcription-operation.md)
and [shared image generation](./internals/image-generation-operation.md) for
preparation, recovery, and retry responsibilities.

## Shared chat execution

Read [shared chat execution](./internals/chat-execution.md) for request resolution,
native runtime selection, and cleanup. Core owns the common request and
generation path. CLI and API adapters own presentation, tool authorization,
wire compatibility, and admission or model-residency scope.

## Shared text training

Read [shared text training](./internals/text-training-execution.md) for typed
options, dataset preparation, native pipeline dispatch, and manifest publication.
The CLI owns presentation and the optional dashboard; native trainers retain
optimizer and checkpoint behavior.

## Shared autoregressive decoding

Read [shared decode boundaries](./internals/decode-runtime-boundaries.md) before
changing a family decoder. `Sources/MereRunDecode` owns sampling, pipelined
loops, streaming, and logprob capture. `Sources/MereRunKVCache` owns attention
cache implementations, including optional affine quantization. Model runtimes
supply forward callbacks and own prompt preparation and resource cleanup.

## Qwen text and vision-language models

Read [Qwen runtime boundaries](./internals/qwen-runtime-boundaries.md) for the
model library and generator stages. Start at `Sources/MereRunCore/Q35/Q35Generator.swift`
for requests, then follow loading, prefill, and decode extensions. Model math
lives in `Sources/MereRunQwenModel`.

## Gemma text and vision-language models

Read [Gemma runtime boundaries](./internals/gemma-runtime-boundaries.md) for the
model and generator stages. Start at `Sources/MereRunCore/Gemma4/Gemma4Generator.swift`
for requests, then follow its loading, prefill, and decode extensions. Model math
and cache implementations live in `Sources/MereRunGemmaModel`.

## H3 video and Laguna text models

For `video generate`, start with `MereRunCore.VideoGenerationOptions` and
`MereRunVideo.VideoGenerationPlan`. Core depends on `MereRunContract` for the existing
public quality, output-mode, and variant enums. The plans own model selection, option validation,
geometry, seed defaults, and native request construction for LTX, H3, and Wan.
LTX and H3 preparation resolves adapter metadata and compatibility without
loading tensors. CLI preflight uses these same owners. The CLI and video API
call `VideoGenerationOperation` for preparation, native execution, unloading,
and media output. Their adapters retain admission and presentation. See the
[shared video generation operation](./internals/video-generation-operation.md).

Read [H3 and Laguna runtime boundaries](./internals/h3-laguna-runtime-boundaries.md)
for model ownership, generator stages, shared vocoder layers, and validation.
H3 computation lives in `Sources/MereRunH3Model`; Laguna computation lives in
`Sources/MereRunLagunaModel`. Their generator extensions in `MereRunVideo` and `MereRunCore`, respectively, own loading,
request execution, conditioning or batching, and cleanup.

## Single-image geometry

`vision geometry` and its API route use `MereRun3D.MoGe2GenerationOperation` for
validated settings, token-grid planning, execution, and awaited unloading.
The native generator owns immutable input snapshots, pinned weights, model
computation, and geometry export. Read the
[shared single-image geometry operation](./internals/geometry-generation-operation.md)
for caller admission, transport policy, cancellation, and validation boundaries.

## Reconstruction and video depth

TripoSR, InstantMesh, Depth Anything 3, and Video Depth Anything use `MereRun3D`
operations for shared CLI/API settings, preparation, execution, and awaited
cleanup. DA3 also owns scene export. Read the
[shared vision generation operations](./internals/vision-generation-operations.md)
for input snapshots, camera validation, transport policy, and acceptance boundaries.

## Image families

Read the [shared image operation](./internals/image-generation-operation.md)
and the [image model boundaries](./internals/image-runtime-boundaries.md)
before following a family implementation. CLI, API, and preflight adapters use
`ImageGenerationPlan` for resolution and validation, and execution passes the
resolved request to `ImageGenerationOperation`.

Klein image generation:

- CLI: `Sources/MereRunCLI/Commands/ImageGenerateCommand.swift`
- Runtime entry point: `Sources/MereRunCore/Flux2Klein/Flux2KleinGenerator.swift`
- Read next:
  - `Sources/MereRunCore/Flux2Klein/Flux2KleinGenerator+ModelLoading.swift`
  - `Sources/MereRunCore/Flux2Klein/Flux2KleinGenerator+Generation.swift`
  - `Sources/MereRunCore/Flux2Klein/Flux2KleinGenerator+Denoising.swift`
  - `Sources/MereRunCore/Flux2Klein/Flux2KleinGenerator+Output.swift`

FLUX 3 Klein generation and reference editing:

- Runtime entry point: `Sources/MereRunCore/Flux3/Flux3Generator.swift`
- Transformer, latent packing, and sampling: `Sources/MereRunImageModels/Flux3/`
- Text, autoencoder, and reference preprocessing: `Sources/MereRunCore/Flux3/`

ZImage generation:

- Runtime entry point: `Sources/MereRunCore/ZImageTurbo/ZImageTurboGenerator.swift`
- Read next:
  - `Sources/MereRunCore/ZImageTurbo/ZImageTurboGenerator+ModelLoading.swift`
  - `Sources/MereRunCore/ZImageTurbo/ZImageTurboGenerator+Inference.swift`
  - `Sources/MereRunCore/ZImageTurbo/ZImageTurboGenerator+Denoising.swift`
  - `Sources/MereRunCore/ZImageTurbo/ZImageTurboGenerator+Output.swift`

Qwen image editing:

- Runtime entry point: `Sources/MereRunCore/QwenImageEdit/QwenImageEditGenerator.swift`
- Read next:
  - `Sources/MereRunCore/QwenImageEdit/QwenImageEditGenerator+ModelLoading.swift`
  - `Sources/MereRunCore/QwenImageEdit/QwenImageEditGenerator+Encoding.swift`

SenseNova U1.5 generation and editing:

- Runtime entry point: `Sources/MereRunCore/SenseNovaU15/SenseNovaU15Generator.swift`
- Read next:
  - `Sources/MereRunCore/SenseNovaU15/SenseNovaU15Model.swift`
  - `Sources/MereRunCore/SenseNovaU15/SenseNovaU15VisionAndHead.swift`
  - `Sources/MereRunCore/SenseNovaU15/SenseNovaU15Tokenizer.swift`
  - `Sources/MereRunCore/SenseNovaU15/SenseNovaU15Scheduler.swift`
  - `Sources/MereRunCore/SenseNovaU15/SenseNovaU15ImageIO.swift`
  - `Sources/MereRunCore/SenseNovaU15/SenseNovaU15Resources.swift`

Krea 2 generation and LoRA training:

- Runtime entry point: `Sources/MereRunCore/Krea2/Krea2Generator.swift`
- Read next:
  - `Sources/MereRunCore/Krea2/Krea2RawResources.swift`
  - `Sources/MereRunCore/Krea2/Krea2Resources.swift`
  - `Sources/MereRunCore/Krea2/Krea2LoRAInjector.swift`
  - `Sources/MereRunCore/Krea2/Krea2LoRATrainer.swift`
  - `Sources/MereRunCore/Krea2/Krea2Configs.swift`
  - `Sources/MereRunCore/Krea2/Krea2Model.swift`
  - `Sources/MereRunCore/Krea2/Krea2ModelLoader.swift`
  - `Sources/MereRunCore/Krea2/Krea2SampleBuilder.swift`

LFM2.5 text generation and LoRA training:

- Runtime entry point: `Sources/MereRunCore/LFM2/LFM2Generator.swift`
- Read next:
  - `Sources/MereRunCore/LFM2/LFM2Model.swift`
  - `Sources/MereRunCore/LFM2/LFM2TextModelLoader.swift`
  - `Sources/MereRunCore/LFM2/LFM2TextLoRAInjector.swift`
  - `Sources/MereRunCore/LFM2/LFM2TextLoRATrainingPipeline.swift`

Shared text encoder stack used by image models:

- Public entry point:
  `Sources/MereRunTextEncoder/TextEncoder.swift`
- Architecture internals:
  - `Sources/MereRunTextEncoder/TextEncoder+RoPE.swift`
  - `Sources/MereRunTextEncoder/TextEncoder+Blocks.swift`

GLiNER2.5 Decide classification and extraction:

- Native DeBERTa encoder, classifier, count head, and span head: `Sources/MereRunGLiNERModel/`
- Schema formatting, tokenization, chunking, and result decoding: `Sources/MereRunTextUtilities/GLiNER/`
- User guide: [Classify and extract text with GLiNER2.5 Decide](./runtime/gliner25-decide.md)

Laya typed decisions:

- Command: `Sources/MereRunCLI/Commands/TextDecideCommand.swift`
- Shared operation and tokenizer: `Sources/MereRunTextUtilities/Laya/`
- Native ModernBERT encoder and decision heads: `Sources/MereRunLayaModel/`
- [Usage and checkpoint selection](./runtime/laya.md)

## Other text families

Kolibri, Recursive Flint, and Nemotron Bolt follow the same split: Core loads
checkpoints and runs requests, and an owned target holds the model computation.

- Kolibri: `Sources/MereRunCore/Kolibri/KolibriGenerator.swift` and
  `Sources/MereRunKolibriModel/`. See [Native Kolibri-1](./runtime/kolibri.md).
- Recursive Flint: `Sources/MereRunCore/Flint/` and
  `Sources/MereRunFlintModel/`, including learned attention sinks, mixed
  attention, and sigmoid MoE routing. See [Run Recursive Flint](./runtime/flint.md).
- Nemotron Bolt: `Sources/MereRunCore/NemotronBolt/NemotronBoltGenerator.swift`
  and `Sources/MereRunNemotronBoltModel/`. See [Nemotron Bolt](./runtime/nemotron-bolt.md).

## Speech stack

Read [Speech runtime boundaries](./internals/speech-runtime-boundaries.md) for
the dependency map. The speech model libraries build independently of
`MereRunCore`; `AudioSTT` and `AudioTTS` keep compatibility exports.

Speech synthesis command path:

- [Shared synthesis](./internals/speech-synthesis-operation.md): validated plans,
  waveform execution, and WAV publication in `AudioCore`
- Model selection and native adapter: `Sources/AudioTTS/Qwen3TTS/SpeechSynthesisModelSelection.swift`
- CLI: `Sources/MereRunCLI/Commands/SpeechSynthesizeCommand.swift`
- Runtime entry point: `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator.swift`
- Breeze runtime entry point: `Sources/AudioTTS/BreezeTTS/BreezeTTSGenerator.swift`
- Breeze Swift/MLX graph: `Sources/AudioBreezeTTSModel/BreezeTTSModel.swift`
- DRAMA-3 runtime entry point: `Sources/AudioTTS/Drama3/Drama3Generator.swift`,
  with model computation in `Sources/AudioDrama3Model/`
- Phonon 31m runtime entry point: `Sources/AudioTTS/Phonon/PhononGenerator.swift`,
  with model computation in `Sources/AudioPhononModel/`
- Read next:
  - `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator+Loading.swift`
  - `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator+Generation.swift`
  - `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator+PromptPreparation.swift`
  - `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator+TokenGeneration.swift`
  - `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator+StreamingAudio.swift`
  - `Sources/AudioTTS/Qwen3TTS/Qwen3TTSGenerator+Support.swift`

Speech tokenizer internals:

- Speech-token tensor surface:
  `Sources/AudioQwen3TTSModel/Qwen3TTSSpeechTokenizer.swift`
- Decoder stack:
  `Sources/AudioQwen3TTSModel/Qwen3TTSSpeechTokenizer+Decoder.swift`
- Encoder stack:
  `Sources/AudioQwen3TTSModel/Qwen3TTSSpeechTokenizer+Encoder.swift`

Speech transcription:

- [Shared operation](./internals/speech-transcription-operation.md): `Sources/AudioCore/SpeechTranscriptionOperation.swift`
- Model resolution: `Sources/AudioSTT/SpeechTranscriptionResolver.swift`
- CLI: `Sources/MereRunCLI/Commands/SpeechTranscribeCommand.swift`
- Runtime roots:
  - `Sources/AudioSTT/Qwen3ASR/Qwen3ASRGenerator.swift`
  - `Sources/AudioSTT/Parakeet/ParakeetGenerator.swift`
  - `Sources/AudioSTT/Whistle/WhistleGenerator.swift`
  - `Sources/AudioSTT/NemotronTranscribe/NemotronTranscribeGenerator.swift`
- Loading and execution: the adjacent `+Loading.swift`, `+Generation.swift`,
  and `+Decoding.swift` files
- Qwen model layers: `Sources/AudioQwen3ASRModel`
- Parakeet model layers and decoders: `Sources/AudioParakeetModel`
- Whistle encoder and cached decoder: `Sources/AudioWhistleModel`. See
  [Native Whistle](./runtime/whistle.md).
- Nemotron Transcribe encoders, speaker fusion, and hybrid decoder:
  `Sources/AudioNemotronTranscribeModel`. See
  [Nemotron Transcribe](./runtime/nemotron-transcribe.md).
- Shared cache protocol and implementations: `Sources/MereRunKVCache`

Speaker diarization:

- CLI: `Sources/MereRunCLI/Commands/SpeechDiarizeCommand.swift`
- Runtime root: `Sources/AudioSortformer/SortformerDiarizer.swift`
- Model and feature stack: `Sources/AudioSortformer/SortformerModel.swift`

## OCR and vision

OCR:

- CLI: `Sources/MereRunCLI/Commands/VisionOCRCommand.swift`
- Runtime entry point: `Sources/MereRunVision/LightOnOCR/LightOnOCRGenerator.swift`
- Read next:
  - `Sources/MereRunVision/LightOnOCR/LightOnOCRGenerator+Loading.swift`
  - `Sources/MereRunVision/LightOnOCR/LightOnOCRGenerator+Inference.swift`
  - `Sources/MereRunVision/LightOnOCR/LightOnOCRSupport.swift`

Captioning and inspect flows:

- CLI:
  - `Sources/MereRunCLI/Commands/VisionCaptionCommand.swift`
  - `Sources/MereRunCLI/Commands/VisionInspectCommand.swift`
  - `Sources/MereRunCLI/Commands/VisionSegmentCommand.swift`
- Runtime roots:
  - `Sources/MereRunCore/VLM/QwenVLCaptioner.swift`
  - `Sources/MereRunCore/VLM/Qwen3VLAutoCaptioner.swift`
  - `Sources/MereRunCore/VLM/QwenVLEncoder.swift`
  - `Sources/MereRunTextEncoder/Vision/QwenVisionAttention.swift`

Segmentation and tracking runtime:

- CLI:
  - `Sources/MereRunCLI/Commands/VisionSegmentCommand.swift`
  - `Sources/MereRunCLI/Commands/VisionTrackCommand.swift`
  - `Sources/MereRunCLI/Commands/VisionTrackLiveCommand.swift`
- Native runtime:
  - `Sources/MereRunVision/SAM3/SAM31Config.swift`
  - `Sources/MereRunCore/SAM3/SAM31Resources.swift`
  - `Sources/MereRunVision/SAM3/SAM31Tokenizer.swift`
  - `Sources/MereRunVision/SAM3/SAM31Model.swift`
  - `Sources/MereRunVision/SAM3/SAM31InteractiveSAM.swift`
  - `Sources/MereRunVision/SAM3/SAM31Prompts.swift`
  - `Sources/MereRunVision/SAM3/SAM31ImageSegmenter.swift`
  - `Sources/MereRunVision/SAM3/SAM31VideoIO.swift`
  - `Sources/MereRunVision/SAM3/SAM31VideoTracker.swift`
  - `Sources/MereRunVision/SAM3/SAM31CameraCapture.swift`

Native object reconstruction:

- CLI:
  - `Sources/MereRunCLI/Commands/VisionImageTo3DCommand.swift`
  - `Sources/MereRunCLI/Commands/VisionImageTo3DTrellis2Command.swift`
  - `Sources/MereRunCLI/Commands/VisionImageTo3DFLiToCommand.swift`
  - `Sources/MereRunCLI/Commands/ImageReconstruct3DMultiviewCommand.swift`
- Shared mesh contract: `Sources/MereRun3D/Asset3D`
- Native runtimes:
  - `Sources/MereRun3D/TripoSR/TripoSRGenerator.swift`
  - `Sources/MereRun3D/Trellis2/Trellis2Generator.swift`
  - `Sources/MereRun3D/InstantMesh/InstantMeshGenerator.swift`
  - `Sources/MereRun3D/FLiTo/FLiToGenerator.swift`

`MereRunUnlimitedSVGModel` runs Baidu Unlimited-SVG with the SAM and CLIP
encoder shared with Unlimited-OCR-2. The SVG decoder uses causal attention and
one-dimensional RoPE. `MereRunVision/UnlimitedSVG` prepares the raster and
validates the generated XML. [Unlimited-SVG runtime](./runtime/unlimited-svg.md)

## Music, SFX, and video

Music generation:

- CLI: `Sources/MereRunCLI/Commands/MusicGenerateCommand.swift`
- Runtime entry point: `Sources/MereRunMusic/ACEStep/ACEStepPipeline.swift`
- Read next:
  - `Sources/MereRunMusic/ACEStep/ACEStepPipeline+Prompting.swift`
  - `Sources/MereRunMusic/ACEStep/ACEStepPipeline+Generation.swift`

Music source separation:

- CLI: `Sources/MereRunCLI/Commands/MusicSeparateCommand.swift`
- Runtime entry point: `Sources/MereRunMusic/RoFormer/RoFormerSeparator.swift`
- Read next:
  - `Sources/MereRunCore/RoFormer/RoFormerResources.swift`
  - `Sources/MereRunMusic/RoFormer/BSRoFormer.swift`
  - `Sources/MereRunMusic/RoFormer/RoFormerDSP.swift`

Audio bandwidth extension and super-resolution:

- CLI: `Sources/MereRunCLI/Commands/AudioEnhanceCommand.swift`
- Runtime entry point: `Sources/MereRunMusic/APBWE/APBWEEnhancer.swift`
- General-audio entry point: `Sources/MereRunMusic/UniverSR/UniverSREnhancer.swift`
- Read next:
  - `Sources/MereRunCore/APBWE/APBWEResources.swift`
  - `Sources/MereRunMusic/APBWE/APBWEModel.swift`
  - `Sources/MereRunCore/UniverSR/UniverSRResources.swift`
  - `Sources/MereRunMusic/UniverSR/UniverSRModel.swift`
  - `docs/architecture/audio-enhancement-ap-bwe-report.md`
  - `docs/architecture/audio-enhancement-universr-report.md`

Sound-effect generation:

- CLI: `Sources/MereRunCLI/Commands/SFXGenerateCommand.swift`
- Runtime root: `Sources/MereRunMusic/Woosh/WooshGenerator.swift`
- Read next:
  - `Sources/MereRunMusic/Woosh/WooshDiT.swift`
  - `Sources/MereRunMusic/Woosh/WooshRobertaTextEncoder.swift`
  - `Sources/MereRunMusic/Woosh/WooshVocosDecoder.swift`

Video generation:

- CLI:
  - `Sources/MereRunCLI/Commands/VideoCommand.swift` (`VideoGenerate` and `VideoExportLatents`)
- Runtime state: `Sources/MereRunVideo/LTX/LTXUnifiedAVGenerator.swift`
- Loading and generation: `LTXUnifiedAVGenerator+*.swift` in the same directory
- Model computation: `Sources/MereRunLTXModel/`
- Text encoding: `Sources/MereRunVideo/LTX/LTXGemmaTextEncoder.swift`
- Output: `Sources/MereRunVideo/LTX/LTXVideoMP4Writer.swift`

Read the generation options, actor state, loading extensions, and execution
stages before the model layers. The legacy distilled actor has separate loading
and generation extensions. See [LTX runtime boundaries](./internals/ltx-runtime-boundaries.md)
for ownership and validation.

Cosmos3-Edge omnimodal generation and world simulation:

- CLI generation and reasoner:
  `Sources/MereRunCLI/Commands/VideoCosmos3Command.swift`
- Persistent world server:
  `Sources/MereRunCLI/Commands/WorldCommand.swift`
- Runtime entry points:
  - `Sources/MereRunVideo/Cosmos3/Cosmos3EdgeGenerator.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3Reasoner.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3WorldSession.swift`
- Read next:
  - `Sources/MereRunCore/Cosmos3/Cosmos3Resources.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3Action.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3Sequence.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3Transformer.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3ModelLoader.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3Scheduler.swift`
  - `Sources/MereRunVideo/Cosmos3/Cosmos3ReasonerVision.swift`

## Validation and diagnostics

The advanced image validator is separate from generation:

- CLI root: `Sources/MereRunCLI/Commands/ImageValidateCommand.swift`
- Read next:
  - `Sources/MereRunCLI/Commands/ImageValidateCommand+VAE.swift`
  - `Sources/MereRunCLI/Commands/ImageValidateCommand+EncoderTransformer.swift`
  - `Sources/MereRunCLI/Commands/ImageValidateCommand+Pipeline.swift`

## Contributor reading order

1. Start with `Sources/MereRunCLI/MereRunCLI.swift`.
2. Pick one modality and read the matching command file.
3. Jump to that modality's runtime entry point.
4. Follow companion files in order: loading or preparation, then generation,
   then output.
5. For implementation detail, continue to the larger model-definition files.
