# Parakeet model runtime

Use this library when changing Parakeet tensor computation or decoder behavior.
It depends on MLX, without Core, audio-file decoding, or Core ML frameworks.

- `ParakeetConfig.swift`: typed checkpoint configuration and packaging facts.
- `ParakeetConformer*.swift`: encoder attention, convolution, and subsampling.
- `ParakeetMultiLayerFeatures.swift`: single-pass multi-layer encoder taps and subsampled 80 ms log-mel frame statistics.
- `ParakeetTransducerLayers.swift`: recurrent prediction and joint projection.
- `ParakeetModel.swift`: model composition and the public model factory.
- `ParakeetTDTModel.swift`, `ParakeetRNNTModel.swift`, and `ParakeetCTCModel.swift`:
  token decoding, batched frame readback, and alignment.
- `ParakeetExecution.swift`: interfaces for external encoder and TDT execution.
- `ParakeetAlignment.swift`: aligned tokens, sentences, and overlap merging.
- `ParakeetModelTimings.swift`: decoder timings and the monotonic clock.

Load configuration with `ParakeetModelConfig.load(from:)`, then construct a
native decoder with `ParakeetModelFactory.build(config:)`. The caller loads
weights and supplies mel tensors. The factory does not resolve or download a
checkpoint.

`AudioSTT/Parakeet` owns resource resolution, audio preparation, generators,
Core ML implementations, and conversion to shared ASR results. The package
interfaces let those implementations supply tensors without bringing Core ML
into this library. Provider errors retain their existing types and messages.

The MLX encoder can evaluate the subsampling output and each group of
attention layers to release temporary tensors between groups. Each
layer still attends to the full recording.
The joint network's module wrapper preserves the original
`joint_net.2` weight key and allows the native loader to replace the
projection when its checkpoint carries quantized weights.

Keep recurrent state, batched window order, token timing, and readback cadence
unchanged when splitting decoder code. `SpeechRuntimeTests` exercises these
contracts without importing `AudioSTT` or `MereRunCore`.
