# Troubleshoot mere.run on Mac

Start with the symptom you see. These checks work on an Apple Silicon Mac
with Studio or a source build. To test a checkout, replace `mere.run` in the
examples with `.build/debug/mere.run` from the repository root.

## The shell can't find a command

```bash
type -a mere.run
mere.run --version
mere.run --help
```

- If `type` finds nothing, open Studio and choose **Settings > Advanced >
  Install CLI**. Check that the destination directory is on your `PATH`,
  then open a new terminal.
- If it finds several copies, run the intended executable by its full
  path. Studio can use its own bundled CLI while your terminal runs a
  different build.
- If a subcommand or option is missing, check its parent's help, such as
  `mere.run speech --help`. These docs track the source tree. Check the
  [available builds](https://mere.run/releases) or [build from source](./getting-started.md#build-the-package)
  if you need a command that hasn't shipped in your installed build.

## A model ID is unknown

```bash
mere.run model list
mere.run model capabilities --all --json
```

`model list` includes auxiliary components. The capability report describes
the primary models and explains hardware restrictions. If an older CLI
doesn't recognize an ID from these docs, check the [previous IDs](./runtime/model-management.md#model-id-aliases).
Leave existing directories in place. Some commands require a local
checkpoint path instead of a managed ID. Check the command's `--help` and
[model sources](./model-sources.md).

## A download is blocked

Replace the sample ID with the model you need. Preflight checks the download
plan without fetching weights.

```bash
mere.run model pull speech-tts-phonon-31m --preflight --json
mere.run model capabilities --recommended
```

Read the diagnostics before retrying.

- **Terms or repository access**. Review the [download restrictions](./model-sources.md#restricted-model-downloads).
  Some publishers also require access approval on Hugging Face. Set up the
  [credentials](./configuration.md) for the terminal or Studio you use.
- **Memory**. Check the minimum and recommended memory for the specific
  checkpoint. Choose a smaller variant when the model exceeds your Mac's
  memory budget. Freeing disk space won't increase unified memory.
- **Disk space**. Check the model store, download cache, and any external
  volume. `mere.run model storage` reports shared storage. `mere.run model gc`
  previews unreferenced data without deleting anything.

## Downloaded weights look missing

```bash
mere.run model location list
mere.run model info speech-tts-phonon-31m --components
```

Use the ID of a model you installed. Compare the resolved paths with the
model store in Studio. Check `MERERUN_MODELS_DIR` and any `--models-root`
override in the terminal. If a component points to an external volume,
mount it before retrying.

For an existing collection, [register its location](./runtime/model-management.md#registered-catalog-locations).
If the files are in the configured Hub cache, `mere.run model list --restore-cache`
can recreate eligible missing entries in the writable store. It skips
incomplete snapshots and models you explicitly removed.

## The server is down or the client can't connect

```bash
mere.run status --host 127.0.0.1 --port 8080
```

Use the same host and port as the server. Direct CLI generation works with
the server stopped. For an API client, start [the API server](./runtime/api-server.md)
and keep that process running. If the health check succeeds but model
discovery requires authentication, supply the same `MERERUN_API_KEY` in the
client's environment. See [API troubleshooting](./runtime/api-server.md#troubleshooting)
for wrong-model and port conflicts.

## A source build fails

Use the [Mac build instructions](./getting-started.md#build-the-package).
Check the selected Xcode and Metal tools before rebuilding. See the
[testing guide](./testing.md#troubleshooting) for build and test failures,
or [plugin diagnostics](./plugins.md#diagnose-an-installation) for a
separately installed executable.

## Report a reproducible problem

Include the Mac model, unified memory, macOS and CLI versions, model ID,
and the smallest command that reproduces the error. Include the commit
for a source build. Keep the error from standard error separate from any
JSON on standard output. Review logs for keys, account details, private
paths, and input content before sharing them. Use the repository's
[security reporting instructions](https://github.com/sawfwair/mere-run/blob/main/SECURITY.md)
for a security issue.
