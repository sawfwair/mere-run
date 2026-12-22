# Gemma4

Gemma 4 text, vision, and audio runtime, tokenizer, and LoRA training support.

Model configuration, layers, caches, and assistant computation live in
[`MereRunGemmaModel`](../../MereRunGemmaModel/README.md). Core retains loading,
templates, generation, and LoRA orchestration.

- `Gemma4TokenizerAndTemplate.swift`: chat-template and tokenizer boundary.
- `Gemma4CanonicalChatTemplate.swift`: checksum-gated canonical-template overlay
  for known stale Google/MLX model packages. The E4B generation primer remains
  separate from the shared 12B/26B/31B template.
- `Gemma4Generator.swift`: actor state and `ChatGenerator` integration.
  Extensions separate loading, request generation, policies, prefill, prefix
  snapshots, decode, MTP verification, prompt lookup, and batching.
- `Gemma4AssistantDraftModel+Loading.swift`: assistant checkpoint loading.
- `Gemma4UnifiedImageProcessor.swift`: image preprocessing and visual-token
  metadata for unified inference and training.
- `MedGemma2Checkpoint.swift` loads the MedGemma 2 affine checkpoints and
  expands image and audio placeholders. Its full towers and the EmbeddingGemma 2
  media preprocessors share the same Gemma 4 image and audio code.
- `Gemma4ChatAudio.swift`: local audio input and prompt token placement shared
  by SOV-Omni and Gemma 4 Unified.
- `Gemma4UnifiedAudio.swift`: clip preparation and lazy audio projection loading
  for the compact Gemma 4 Unified checkpoint.
- `Gemma4UnifiedModelLoader.swift`: unified-model loading shared by inference
  and VLM training.
- `Gemma4VLMSFTTokenizer.swift`: image-conditioned SFT prompt expansion and
  assistant-only targets.
- `Gemma4VLMLoRATrainingPipeline.swift`: batch-one VLM LoRA orchestration with
  a frozen vision stack and language-attention adapters.
- `Gemma4ToolParser.swift`: tool-call parsing.

Full-precision checkpoints remove the expert modules' quantized scale placeholders
before loading weights. Keep this behavior shared by chat, text LoRA, and unified
loading; quantized checkpoints retain their actual scales and packed expert kernels.

Keep OpenAI-style tool/message adaptation typed before passing into tokenizer
library boundaries.

Chat, preparation, and the background batching loop lease separate execution
contexts while active. `MLXRequestStreams` retains completed contexts across
model unload, serving eviction, and generator replacement. Contexts are grouped
by the selected default device and grow with peak concurrent leases, rather than
request count. Finish submitted work before returning a lease, and do not let
background tasks retain a request's stream after that request ends.
Preparation checks cancellation before config, tokenizer, and weight loading,
and before publishing the complete model state.

Prefix snapshots keep independent array wrappers so later prompts and cancelled
requests cannot overwrite a retained prefix. Token-limited replies report
`length`; replies that stop before the budget report `stop`.

Canonical templates are applied only when the package template has the exact
known-stale SHA-256 and the decoded model profile matches a released Gemma 4
shape. Current or custom package templates remain authoritative.

Messages constrained output uses the shared schema grammar on switchable-thinking
adapters. It retains final-target sampling and bypasses speculative and batched
decoding. Schema instructions enter shared preparation and exact token counting.
