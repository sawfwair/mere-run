# AudioCohereASRModel

This target runs the Cohere Transcribe 2 FastConformer, Transformer decoder,
CTC head, and word boundary head over the original BF16 safetensors. Full and
Nano share the architecture and use the dimensions in their checkpoint configs.
AudioSTT owns audio loading, feature preparation, tokenization, and transcription
results.
