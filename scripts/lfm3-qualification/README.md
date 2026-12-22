# LFM3 DFlash2 benchmark reproduction

This adapter supplies the same prompt IDs and sampler settings to Liquid's
Metal executable or to the release build of `MereRunLFM3Model`. It runs
locally on an Apple GPU that supports the Metal 4 tensor operations used by
both engines. Run one GPU job at a time, on AC power with a fixed power
mode. Keep downloads, builds, and other GPU work outside the timed run.

## Inputs

Use a scratch directory outside the repository. You need two revisions of
[Liquid's repository](https://github.com/Liquid4All/lfm3-metal).

- Set `METAL` to the path of [the engine and frequency table](https://github.com/Liquid4All/lfm3-metal/tree/18ba8fc8eec73050854254702af37084de235d28).
- Set `ARCHIVE` to [the checkout that contains the drivers and prompt packs](https://github.com/Liquid4All/lfm3-metal/tree/d281fd9dc549313a01cc20923a027bd9743a9082).
  Preserve the directory structure so the drivers can find their adjacent files.
- Set `MMSPEC` to the `dataset/MMSpec` directory of
  [MMSpec](https://github.com/killthefullmoon/MMSpec/tree/290486861eabd746075ca776adb66175636c1fc0).
  Only `test/mmspec.jsonl` and its 600 JPEGs in `test/images/` are used.
- Set `TEXT` and `VISION` to the absolute paths of your installed
  `text-chat-lfm3-1.7b-qad-4bit` and `vision-chat-lfm3-2b-qad-4bit` bundles.
  Review the [LFM Open License](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
  before obtaining weights. Each bundle needs its target, drafter, tokenizer
  and configuration. Vision also needs its processor and projector.
- Set `OUT` to a new scratch output directory. The JSONL files contain
  model output, including reasoning. Keep them private.

Use trusted local checkouts. The adapter checks both drivers, the rendered
prompt IDs, the image manifest and the original JPEGs against pinned hashes.
It also checks `token_freq_mix.npy` and the actual vocabulary IDs in Liquid's
converted drafter. Supply the complete image dataset even for a limited
vision run. The Swift adapter supplies the table directly to
the model loader and verifies the active ranking and shortlist size.
The installation stays unchanged.

## Build

From the mere.run repository root on macOS with Xcode and SwiftPM,
build the release binary and adapter, then prepare the Python environment.

```sh
Q=scripts/lfm3-qualification
zsh "$Q/build.sh"
mkdir -p "$OUT"
uv venv --python 3.12 "$OUT/venv"
PY="$OUT/venv/bin/python"
uv pip install --python "$PY" transformers==5.27.1 tokenizers==0.23.3 \
  jinja2==3.1.6 pillow==13.0.0 numpy==2.5.5 huggingface_hub==2.8.0 gguf==0.19.0
```

For the Liquid comparator, build `lfm` and prepare the Q4_0 targets,
Q4_0 drafters and FP16 tower with the pinned engine's converter. If you
already have these `.bin` files under `$METAL/models`, verify their source
weights before reusing them. The converter caches files by name.
The following preparation step downloads model files if needed.

```sh
(cd "$METAL" && make && "$PY" -c 'import lfm; lfm.prepare("text"); lfm.prepare("vision")')
```

Check that the Swift loader selects precisely the same rows as
Liquid's `lfm.py` for both models. This hashes every shortlisted token ID.

```sh
MERERUN_TEST_LFM3_FREQUENCY_TABLE="$METAL/token_freq_mix.npy" \
  swift test --filter LFM3BundleTests/testLiquidFrequencyShortlistsMatchReference
```

Use the current Q4_0 drafters listed in the engine's README. The older
benchmark README describes a separate experiment with a BF16 source drafter.

## Run

From the repository root, run each engine in turn. To check the setup first,
add `--quick` to the text command or `--limit 1` to the vision command
and use distinct output paths. For a long run, use the text driver's
`--slice i/n` option with a different output file for each slice, starting
at zero. Pass all slices of one engine together to `report.py`.

```sh
for engine in liquid mere; do
  "$PY" "$Q/benchmark.py" --engine "$engine" --runtime "$METAL" \
    --driver "$ARCHIVE/bench/run.py" --checkpoint "$TEXT" \
    --out "$OUT/$engine-text.jsonl"
  "$PY" "$Q/benchmark.py" --engine "$engine" --runtime "$METAL" \
    --driver "$ARCHIVE/runtimes/apple-m5-max/lfm3-vl/experiments/tools/mmbench.py" \
    --checkpoint "$VISION" --mmspec "$MMSPEC" --out "$OUT/$engine-vision.jsonl"
done

for suite in text vision; do
  "$PY" "$Q/report.py" --full "$OUT/liquid-$suite.jsonl"
  "$PY" "$Q/report.py" --full --require-equal "$OUT/mere-$suite.jsonl"
done
```

For a matched partial comparison, add `--slice 0/16` to **both** text
runs without `--quick` or `--limit`. Use `report.py` without `--full`.
The slice starts at the first case of each set and takes every 16th case.
Both reports should contain 148 prompts and the same `caseKeysSHA256`,
`207192cf31a6cfca03da1d549dd21fde7276f337be72c0f4b87b039e80bd78f6`.
That digest covers the sorted group, ID and turn keys. The prompt digest
below checks the full input pack before slicing.

The full text driver should print the prompt IDs digest
`4875ece6fa4816b5735c74d79c7d307b957150a1d9c39493b32e20773a89322d`.
MMSpec runs 723 turns over 600 images. Each setup gets its own conversation
history. The adapter maps the archived driver's paths, two image helper
signatures and sampler flags to the current Metal interface. The Swift
path uses the original RGB image, checks the resized grid, and runs the
native vision encoder.

## Read the results

The three setups correspond to sampled target-only, greedy DFlash2 and
sampled DFlash2. All use thinking. Both sampled paths use temperature 0.1,
top-k 50, repetition penalty 1.1 and seed 1. Text allows 8,192 output tokens,
vision 1,024 per turn. The first generated token is charged to prefill.

`macro` averages the rates of the five text sets or six vision topics equally,
as in [Liquid's article](https://www.liquid.ai/blog/lfm3-dflash2).
`pooled` divides totals across the corpus. `tokensPerVerify` counts all decoded
tokens per verification, including the target token. `equalSampled` compares
sampled target and drafted output IDs for text and the driver's response
hashes for vision. The Swift routes reuse one sampling stream. Liquid's
sampler uses different random draws in the two routes, so equality at the
same seed is specific to the Swift comparison. `capped` counts replies
that exhausted the token budget without EOS. `unclosedThinkingAtLimit`
counts the subset that never closed their reasoning block. Both remain
in the throughput calculations.

These are decoder rates. The Swift adapter holds the release model resident,
limits MLX's unused buffer cache to 2 GiB, and measures its own decode
clock, including the cache handoff. Liquid's
drivers invoke a fresh process per response and read the engine's internal
timer. Both exclude chat formatting and streaming. Use the ordinary CLI
benchmarks to measure the end-to-end user experience.

Run the adapter tests without weights using
`python3 -B -m unittest discover -s scripts/tests -p test_lfm3_qualification.py`.
