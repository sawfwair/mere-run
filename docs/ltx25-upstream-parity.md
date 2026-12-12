# LTX 2.5 upstream parity

`mere.run` implements the official LTX 2.5 inference family directly in Swift
and MLX. It does not launch Python, PyTorch, a sidecar, or an upstream script.

The initial port and checkpoint packages use these pins. The sampling updates below track a later upstream revision.

- **Original port:** `Lightricks/LTX-2` release `v1.2.0`, commit
  `d151147788a9284cca791edc6ce898007e727fe6`
- **Weights:** `Lightricks/LTX-2.5`, revision
  `dd53cc2cd45bbeaa3563dfb575cba3f49cf44761`
- **Managed distilled distribution:**
  `Sawfwair/LTX-2.5-Distilled-BF16-MLX-Q4-Text`, revision
  `cf8a174746cd14796c81ca2b54e035dc32e69bd8`
- **Managed full distribution:** `Sawfwair/LTX-2.5-Full-BF16-MLX`, revision
  `ac74d124f7211fc3cb8b32f418a08d8e71655c8d`
- **DFR detailer:** `Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`,
  revision `74c4e68ee7dd99f3997d5a1bb1a3784941822222`

When `--width` and `--height` are omitted, recipe-native geometry is preserved:
1536 x 1024 for standard two-stage, keyframe interpolation, and DFR;
1920 x 1088 for HQ; and 768 x 512 for dev one-stage. Explicit dimensions take
precedence.

## Which recipe runs

The sampling reference is [Lightricks/LTX-2 at c3a7efb](https://github.com/Lightricks/LTX-2/tree/c3a7efb18256cba2d76cc32f5b47811d7c9ad642).
The [upstream changelog](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/CHANGELOG.md)
records the switch to a standalone distilled DFR checkpoint and the later
change to ancestral sampling in both stages. Expect different output for old seeds.

| Entry point | First stage | Refinement | Default decode |
| --- | --- | --- | --- |
| 2.5 Distilled (CLI default or `--quality draft`) | 8 ancestral Euler steps | 3 ancestral Euler steps, joint audio and video | Convolutional VAE |
| 2.5 Full (Studio default or `--quality final`) | 30 guided Euler steps, scheduler default of 4096 tokens | Distilled LoRA at 1, clean stage-one audio as conditioning | DiffVAE |
| Full with `--ltx-preset hq` | 15 Res2s steps, latent-dependent shift, LoRA at 0.25 | Res2s with LoRA at 0.5, keeps stage-one audio for export | DiffVAE |
| Full with `--dfr` | Standalone distilled transformer, seam keyframes, 8 ancestral Euler steps | 3 ancestral Euler steps with x2 IC-LoRA at 0.5, keeps stage-one audio for export | DiffVAE |

The [Distilled](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-pipelines/src/ltx_pipelines/distilled.py)
and [DFR](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-pipelines/src/ltx_pipelines/dfr_pipeline.py)
passes share a seeded stream for initial noise. Ancestral steps use independent
streams at seed + 10000 and seed + 20000, with eta 1. Optional temporal tiles
use eta 0.5 and condition on frozen audio. The transformer keeps the schedule
in FP32 through sinusoidal embedding. BF16 rounding before the 1000× scale
would change the phase of the embedding.

The managed Distilled package differs from the upstream quick start in two
places worth isolating in a quality comparison. It uses a Q4 Gemma 4 language
tower and a convolutional decoder. The upstream example uses BF16 Gemma and
the diffusion decoder. Both mere.run packages keep the video transformer in
BF16. The [Phosphene model registry](https://github.com/mrbizarro/Phosphene/blob/b1182776168075528cc6707fbda1a2e42b7becf8/mlx_ltx_panel.py#L1295-L1360)
pairs Q4 Gemma with Q4 or Q8 transformer packs and a separate dev/HQ add-on.
That comparison alone cannot isolate a source of visual degradation.

## Decode and export

Full and Distilled read the per-channel mean and standard deviation from
the video VAE checkpoint. The spatial upsampler needs these statistics even
when DiffVAE handles the final decode. Image conditioning and A2V use the
same latent scale. For official 2.5 weights the keys start with
`per_channel_statistics.` directly, without a `vae.` prefix.

At 1536 × 1024 and 121 frames, the diffusion decoder's final hidden state has
over three billion elements. The native decoder splits each diffusion block
along time before applying its projections. Every output frame reads the full
shifted 11-frame neighborhood from the previous block, using the original
temporal positions for rotary embeddings. This internal split needs no blending
and is independent of the generation pipeline's temporal tiling.

The streaming SDR writer converts BGRA frames to limited-range BT.709 and
records the matrix in the MP4. Keep the original files for player comparisons.
An untagged older export can appear different across players.

## Visual qualification

Use the same prompt, reference image, frame count, canvas, playback rate and
seed list on both engines. Start with 121 frames at 24 fps, 1536 × 1024 and
seeds 10, 11 and 12. Keep prompt enhancement, TeaCache and temporal upsampling
off. Record the actual decoder, text tower, checkpoint revisions and adapter
strengths. MLX and PyTorch draw different random tensors from the same integer
seed. Compare multiple clips blind, or inject identical noise for numerical tests.

1. Check camera motion and subject continuity with a slow pan past a foreground
   object. Check fine texture and flicker on fabric, hair or foliage.
2. Reuse one first-frame image at strengths 1 and 0.75. Check the opening frame,
   identity after occlusion and whether motion starts naturally.
3. Compare Full with and without `--video-decoder convolutional` at a fixed seed
   to isolate decoding. Compare DFR with zero and one temporal round separately.
   Inspect seam frames and verify audio alignment at the start and end.
4. Keep the preflight JSON, timings, full clips and review notes. A passing
   sampler fixture or a playable MP4 establishes no visual parity by itself.

The optional higher-resolution upstream spatial epilogue and chunked generation
are outside this comparison. The native temporal tiler uses its own overlap
layout. No pixel-equivalence or visual-quality score is implied by this matrix.

## Install

The public self-contained managed distilled bundle is about 53.9 GB. The
managed Full BF16 bundle is about 119.7 GB and adds the dev transformer,
distilled LoRA, DiffVAE, temporal upsampler, and duration head. Both packages
ship transformers directly in mere.run's native module-key layout, without a
second source checkpoint or post-install re-keying step.

```bash
mere.run model pull video-ltx25-distilled-bf16 --accept-model-license
mere.run model pull video-ltx25-full-bf16 --accept-model-license
```

The managed distilled model is ungated. The managed full/dev model and DFR
detailer are separately gated on Hugging Face; accepting either one does not
accept the other.

```bash
mere.run adapter pull ltx25-pixel-spatial-upscaler-x2 --accept-license
```

Instead of pulling, you can bind an existing checkpoint from any registered
model-catalog location. Pulls verify immutable file sizes and hashes; a catalog entry alone
does not prove that every checkpoint file is installed.

## Pipeline matrix

| Official pipeline | Native `mere.run` surface | Coverage |
| --- | --- | --- |
| Distilled two-stage | `video generate --model video-ltx25-distilled-bf16` | Ancestral distilled schedule, x2 latent upsampling, generated AV or video-only |
| Dev plus distilled-LoRA two-stage | `video generate --model video-ltx25-full-bf16` | Guided dev stage, runtime LoRA fusion, distilled refinement |
| HQ two-stage | `video generate --model video-ltx25-full-bf16 --ltx-preset hq` | Res2s, official seeds, schedules, guidance, and LoRA strengths |
| Dev one-stage | `video generate --model video-ltx25-full-bf16 --ltx-pipeline dev-one-stage` | Target-resolution guided generation without distilled LoRA |
| IC-LoRA | repeat `--lora` and `--video-conditioning` | Stacked LoRAs, reference spatial/temporal metadata, masks, strengths, optional stage-one output |
| Keyframe interpolation | `--ltx-pipeline keyframe-interpolation` plus repeat `--image-conditioning` | Exact append-only guiding-token semantics at every pixel frame, including frame zero; strengths and checkpoint CRF |
| Generated keyframes | `--num-generated-keyframes` or repeat `--generated-keyframe` | Absolute-position keyframe slots, including DFR-owned seam slots |
| A2Vid | `video generate --audio` | Frozen source-audio latents, audio windowing, original soundtrack mux, arbitrary image guides |
| DFR | `video generate --dfr` | Generated seam layout, spatial detailing, zero to two temporal x2 refinement rounds |
| Retake | `video retake` | Timed video/audio masks, SDR containers and scene-linear EXR sequences, modality preservation controls |
| HDR IC-LoRA | `video generate --hdr ... --video-conditioning ... --lora ...` | ACEScct/LogC3 transforms, precomputed contexts, HQ frame doubling, DiffVAE, EXR plus HLG master |
| Dub-It | `video dub-it` | Reference video identity plus clean negative-time reference audio, original fractional FPS |
| Text-to-audio | `audio generate` | Audio-only denoising and decode with CFG/STG, LoRA, custom sigma, and DurationHead controls |

Generated keyframes are an independently testable checkpoint feature shared
by multiple pipelines.

## Shared controls

The native surface includes the model-affecting upstream controls:

- Arbitrary finite LoRA strengths, including zero and negative weights.
- Explicit descending sigma schedules, Euler ancestral sampling, HQ Res2s,
  Bong math controls, and independent random streams.
- Video and audio CFG, STG, rescale, modality guidance, block selection, and skip
  intervals.
- Native Gemma 4 prompt enhancement and precomputed text contexts.
- DurationHead prediction. Omitting `--num-frames` on supported LTX 2.5
  generation uses the official 1–20 second range; an explicit frame count takes
  precedence.
- Fractional frame rates. The same value drives temporal RoPE, audio length,
  retake masks, and the encoded MP4 clock.
- Convolutional or diffusion video VAE decode, explicit spatial tiling, HDR
  transfer, half-float EXR output, and BT.2020/HLG Main10 masters.

`--image` and `--end-image` remain convenient first/last-frame aliases. Use
repeatable `--image-conditioning PIXEL_FRAME:PATH[:STRENGTH[:CRF]]` for the
complete upstream conditioning surface.

## Native acceleration controls

The acceleration surface remains native Swift, MLX, and Metal:

- `video session` keeps the LTX 2.5 transformer, decoders, and LoRA adapters
  resident. Its exact-key bounded prompt cache retains materialized Gemma 4
  connector outputs; repeat prompts avoid text-encoder reload and execution.
- The eager 2.5 transformer shares the positive pass with spatiotemporal
  guidance up to the first block where either stream changes. The negative
  prompt and isolated modalities still run independently. This state lives
  for one denoiser evaluation, including a separate lifetime for each Res2s
  midpoint. Diagnostic parity captures and TeaCache bypass this path.
- For large BF16 video tensors on Metal, the eager path reuses rotary
  frequencies, applies fused RMS normalization and split rotations, and
  looks up MLX's GELU result for each BF16 input bit pattern. Uniform video
  timesteps share a projection across tokens. Masks with different timesteps
  retain their individual projections. These changes keep the sampling
  schedule, guidance weights, attention windows and decoder selection intact.
- `--ltx-transformer-execution compiled` reuses one compiled MLX graph across
  all 48 V2 transformer blocks by rebinding each block's parameters. Eager is
  the compatibility default because fusion order can change floating-point
  results slightly. Generation with runtime LoRAs, including DFR and HQ, uses
  eager blocks so adapter contributions execute. Permanently fused weights
  remain compatible with the compiled runner.
- `--ltx-guidance-projection-cache automatic|enabled` materializes the positive
  prompt's per-block text K/V projections once per denoising evaluation and
  reuses them across STG and modality-guidance passes. It has an explicit
  unified-memory reserve and falls back rather than overcommitting memory.
- `--ltx-teacache` enables calibrated block-residual reuse for the full
  two-stage Euler and HQ Res2s paths. First and last steps always compute;
  conditioned, unconditional, perturbed, and isolated guidance branches reuse
  their own residuals under one synchronized guidance-group decision. Res2s
  primary and midpoint evaluations keep separate state. TeaCache is opt-in and
  requires eager execution. `--ltx-teacache-threshold` makes the speed/quality
  tradeoff explicit, while
  `--ltx-teacache-calibration-output` records full-compute drift data without
  skipping any block. Five corrected-checkpoint trajectories fit the maximum
  drift across each synchronized guidance group; defaults are `0.235` for
  Euler and `0.39` for Res2s. This is a deterministic approximate mode, not a
  pixel-identical acceleration, and remains disabled unless requested.
- DiffVAE neighborhood attention routes to a fused three-dimensional Metal
  online-softmax kernel on supported Apple GPUs. The bounded MLX SDPA tiling
  path remains the automatic compatibility fallback. The BF16 decoder also
  rotates each temporal and spatial pair directly in Metal, with separate
  Float32 products to preserve the MLX rounding order.
- The public, immutable managed Distilled and Full distributions store their
  transformers directly in mere.run's native module-key namespace. Tensor
  payload bytes and BF16 precision are unchanged; no source transformer is
  retained beside a generated cache. Distilled uses MLX affine Q4/group-64 for
  eligible Gemma language weights while retaining the LTX projection and
  tokenizer assets in BF16/raw form. Full retains the official BF16 text tower.
  `mere.run model optimize` remains available for compatible official or
  offline roots and treats a managed pre-keyed package as already optimized.
- Prompt tensors are evaluated and cached before the Gemma tower is unloaded.
  Image/reference latents are likewise evaluated before the video VAE encoder
  is released. Neither encoder remains resident during denoising; a later
  session request reloads it only when its prompt or conditioning is not cached.
  Set `MERERUN_LTX_MEMORY_TRACE=1` to print MLX active, cache, and peak memory at
  the duration, text, image-conditioning, and denoising phase boundaries.

TeaCache and guidance-projection caching are not stacked: enabling TeaCache
uses the exact projection path against which its drift calibration was
measured. Timing JSON reports cache builds/reuses/fallbacks, TeaCache decisions,
and computed versus reused transformer stacks.

The residual-reuse policy follows the
[TeaCache paper](https://arxiv.org/abs/2411.19108) and
[official implementation](https://github.com/ali-vilab/TeaCache), with calibrated
coefficients measured against the pinned LTX 2.5 checkpoint and this native
transformer rather than copied from an older LTX release.

## Hardware-specific upstream options

The following upstream switches are CUDA/PyTorch execution strategies, not
model capabilities, so they have no one-for-one Apple Silicon switch:

| Upstream option | Native disposition |
| --- | --- |
| CPU/disk offload | Swift loaders stream large safetensors and release phases under unified-memory admission |
| FP8 and NVFP4 policies | Transformer inference stays on the pinned BF16 checkpoint; the optional source-bound text-tower cache is explicit MLX Q4 |
| `torch.compile` | `--ltx-transformer-execution compiled` provides shared compiled MLX block execution; eager remains the exact-default path |
| DiffVAE CUDA optimization presets | Apple GPUs use the native fused 3D Metal neighborhood-attention kernel with an MLX fallback; CUTLASS/CuTe remain CUDA-only |
| `max_batch_size` | `--ltx-guidance-projection-cache` removes repeated positive-context projections without CUDA transfer batching and preserves a unified-memory reserve |
| prompt-enhancer static KV cache | Resident `video session` prompt embeddings provide exact reuse after the first materialization |
| multi-GPU runners | Apple Silicon uses one unified-memory device |

The upstream HDR command also accepts a directory for batch convenience.
`mere.run` exposes the full single-item model workflow through CLI, Studio, and
the local API; shell or graph workflows provide batching without a second
inference implementation.

## API and Studio integration

`POST /v1/videos/generations` accepts the same flags through its `options`
object, so additional model controls do not require a parallel Python schema. The
macOS Studio exposes primary LTX 2.5 controls directly and retains an extra
arguments field for the complete CLI surface. Capabilities advertise native
LTX 2.5, source/reference media, audio-video output, HDR, Retake, Dub-It, and
text-to-audio support.

## Validation boundary

`./scripts/check.sh` verifies formatting, build, unit/integration tests, every
command help surface, and repository hygiene. Loader and recipe tests use
typed synthetic fixtures. A real-checkpoint smoke is a separate hardware
qualification step and should record the exact model root, output, media
tracks, frame geometry, duration, and command revision.

Two opt-in tests validate the installed official tensor layouts without making
the 123.8 GB checkpoint a normal CI dependency:

```bash
MERERUN_TEST_LTX25_ROOT=/path/to/LTX-2.5 \
  swift test --filter \
  LTXAudioToVideoSupportTests/testInstalledLTX25AudioEncoderCheckpointWhenAvailable

MERERUN_LTX25_DIFFVAE_WEIGHTS=/path/to/LTX-2.5/vae/ltx-2.5-video-vae-bf16.safetensors \
  swift test --filter \
  LTXDiffusionVideoDecoderTests/testInstalledOfficialCheckpointMetadataCoversEveryNativeParameter
```

To isolate decoder quality, set `MERERUN_VIDEO_LTX_DEBUG_DECODER_PREFIX=/tmp/ltx`
on a Full DiffVAE generation. This captures `/tmp/ltx_input.npy` before decoding.
Use the decoder prefix alone for capture. The broader debug save prefix records
per-forward tensors and can consume over 100 GB during generation.

Replay the saved scene through both BF16 decoders without rerunning the transformer.
The optional MP4 exports use 24 fps and the diffusion decoder uses seed 10.

```bash
MERERUN_TEST_MLX_DEVICE=gpu MERERUN_TEST_LTX25_ROOT=/path/to/LTX-2.5 \
  MERERUN_TEST_LTX25_LATENTS=/tmp/ltx_input.npy \
  MERERUN_VIDEO_LTX_DEBUG_SAVE_PREFIX=/tmp/replay \
  swift test --filter LTXDiffusionVideoDecoderTests/testInstalledStudioDecoderReplay
```

Compare `/tmp/replay_convolutional.mp4` and `/tmp/replay_diffusion.mp4` at
matched frame numbers, especially around occlusions and fine moving textures.
The debug prefix also saves pre-encode RGB frames and the diffusion noise
as NumPy files for cross-runtime comparisons.

The release qualification set covers video-only two-stage generation,
generated synchronized audio-video, source-audio A2Vid with soundtrack
readback, arbitrary timed keyframe interpolation, Retake with preserved audio,
and text-to-audio. `model info --components` also verifies the complete packed
full-model layout. An explicit external binding gets catalog-derived model info
without writing a manifest into its read-only checkpoint directory.

DFR requires the separately gated detailer. A managed pull requires access to
its repository. An existing file can also be supplied with `--detailing-lora`.
