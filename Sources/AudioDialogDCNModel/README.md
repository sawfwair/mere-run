# AudioDialogDCNModel

Native Swift Core ML runtime for PolyAI's **Dialog-DCN-1 1.7B** (`typealias/Dialog-DCN-1-1.7B-CoreML`, Apache 2.0).

Runs entirely on the Apple Neural Engine (`MLComputeUnits.cpuAndNeuralEngine`) on Apple Silicon macOS 15+ with zero Metal GPU contention against MLX models such as Gemma 4 or Parakeet.

## Components
- `DialogDCNTypes.swift` — typed messages, multiple-choice questions, responses, preflight budgets, and Voice Router turn-analysis presets.
- `DialogDCNNpyLoader.swift` — bounds-checked memory-mapped NumPy `.npy` reader for `embed_f16.npy`, `head_f16.npy`, and `mel_filters.npy`.
- `DialogDCNMelSpectrogram.swift` — 128-bin log-mel frontend (reflect-padded 400-sample Hann window, hop 160) using `Accelerate` (`vDSP_mmul`).
- `DialogDCNPrompt.swift` — conversation rendering, shared-prefix multi-question tree-attention mask, and RoPE table builder.
- `DialogDCNModel.swift` — multi-function `.mlmodelc` runner (`audio.mlmodelc` + `lm0..3.mlmodelc`, buckets `len128..len2048`).
