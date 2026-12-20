# NemoChonk chat integration

This directory connects the CLI and API to the
[NemoChonk model runtime](../../MereRunNemoChonkModel/README.md), which owns
the vision encoder, decoder, Metal kernels and recurrent checkpoints.

- `NemoChonkResources` pins the checkpoint and validates the local installation.
- `NemoChonkTokenizer` reads the Tekken vocabulary and encodes UTF-8 bytes.
  A changed suffix can reuse tokens only at a verified piece boundary.
- `NemoChonkPrompt` orders text, image grids and tool messages. Image
  delimiters and the requested output share the context budget with text.
- `NemoChonkGenerator` selects Metal or MLX, manages model lifetime, runs
  the shared sampler and reports prefix reuse. Unloading the model clears
  the stored document and cache statistics.

Use `swift test --filter NemoChonkIntegrationTests` for prompt formatting,
tokenization, backend selection and cache policy. The model runtime README
describes the optional checks that require the installed checkpoint.
