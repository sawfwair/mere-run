# Companion plugins

Use [official plugins](https://plugins.mere.run/) to add tools and workflow
nodes. Each plugin runs as a separate executable outside the Swift package.
It communicates with mere.run through a fixed protocol. A plugin manifest
can't insert a shell command into your workflow bundle.

For task-based setup, see [Business use cases](./business/index.md). The guides
cover research and records, editable media, local adapter training, geospatial
examples, and customer support. Start with
[Set up companion workflows](./business/plugin-workflows.md) for installation
and readiness checks.

## Discover plugins

[See a document plugin in a graph](https://mere.run/workflow/#plugin). The example passes text from an RTF file to two built-in nodes.

List the plugins in the public catalog or inspect one by name. Add `--json`
to use the results in a script.

```bash
mere.run plugin list
mere.run plugin list --json
mere.run plugin info mere-runpod
mere.run plugin info mere-runpod --json
```

`plugin info` shows one entry's description, capabilities, channel, install
command, and any setup step. To develop or review a catalog change, pass
`--catalog-url` with a local JSON file. The default catalog is the public
release source.

`plugin list --json` preserves the catalog fields and adds local inspection
state for each entry: whether the entrypoint is installed, whether its manifest
verified, the installed version and path, any verification error, and the
default-channel install command. Thin clients use this output as their source
of truth instead of keeping a second plugin registry.

## macOS Studio

To manage plugins in the app, open the **Plugins** domain in the Studio
sidebar (**Go ▸ Plugins**). The page offers catalog search, installed and
verified status, channel selection, repository links, copyable install
commands, confirmed install or update, rollback to a retained signed bundle,
and the plugin doctor check. For development, you can point it at a custom
catalog URL or local JSON path.

The page calls the same `plugin list`, `plugin install`, and `plugin doctor`
commands that this guide documents. Plugins stay separate executables, and the
app process never loads plugin code.

## Install safely

`plugin install` is a dry run unless you pass `--yes`. Inspect the exact
package-manager command first, then run it:

```bash
mere.run plugin install mere-runpod
mere.run plugin install mere-runpod --yes
```

Catalog channels that install from source use
[pipx](https://pipx.pypa.io/), so install pipx first (for example,
`brew install pipx`). After installation, `mere.run` verifies the plugin
manifest and entrypoint. A plugin that declares a graph provider is registered
only after that manifest passes validation.

A catalog channel can declare `setup: true` for a plugin whose verified
entrypoint installs a separate local prerequisite. `plugin info` and every
`plugin install` dry run show the setup step next to the install step. With
`--yes`, installation invokes the entrypoint's fixed `setup --yes` verb after
the installed plugin is verified, whether it came from pipx or a signed bundle.
For a signed bundle, the step runs through the managed entrypoint, shown as
`mere.run plugin run ENTRYPOINT -- setup --yes`. A graph provider is registered
before setup runs, so a failed setup leaves the plugin installed and
registered; the error prints the setup command to retry. Setup does not run on
`plugin rollback` or `plugin run`.

The `mere-computer-use` plugin uses this step to install the signed,
checksum-verified Cua Driver macOS app. You still grant Accessibility and
Screen Recording access yourself in macOS System Settings.

Use `--channel` to select a non-default catalog channel and `--force` only when
you intentionally want to forward a forced reinstall to the package manager.

### Switch a managed package to pipx

On a supported Mac, the catalog install uses the signed bundle. To choose
pipx for a fresh install, add `--source` to `mere.run plugin install`.
To switch an active bundle to pipx, review and confirm removal first.

```bash
mere.run plugin uninstall mere-workflow-tools
mere.run plugin uninstall mere-workflow-tools --yes
mere.run plugin install mere-doc-tools --source --yes
```

Removal affects every plugin in the named package and its retained versions.
Studio offers the same action under **Remove bundle** in the Plugins view.

### Update or repair a plugin

To replace a plugin with the selected catalog version, preview the command and
then confirm it:

```bash
mere.run plugin install mere-doc-tools --force
mere.run plugin install mere-doc-tools --yes --force
```

If the plugin uses a pipx environment managed by uv, forced reinstalls require
pipx 1.16.0 or later. `mere.run` checks that environment's recorded backend and
the pipx version before starting the reinstall. An affected version produces
upgrade instructions and leaves the plugin unchanged. This check does not
require you to switch backends, and it does not block fresh installations or
environments managed by pip.

If you installed pipx with Homebrew, update it and retry:

```bash
brew upgrade pipx
mere.run plugin install mere-doc-tools --yes --force
```

For other installation methods, update pipx with the installer you used to
install it. See the [pipx installation guide](https://pipx.pypa.io/latest/how-to/install-pipx.html).
Pipx 1.16.0 includes the fix for
[forced reinstalls in uv environments](https://github.com/pypa/pipx/issues/1924).

## Diagnose an installation

To check an installed plugin, run its doctor:

```bash
mere.run plugin doctor mere-runpod
```

The doctor command resolves the catalog entry, verifies the installed plugin
manifest, and invokes the plugin's `doctor` command. It can launch managed
bundles and source installs on `PATH`. Plugin commands started through
`mere.run` can find the invoking Core executable even when its directory is
outside the caller's `PATH`.
If the entrypoint cannot start, `mere.run` diagnoses the installation before
delegating. A stale editable `pipx` install reports its missing source path and
the exact forced-reinstall command instead of exposing only a Python traceback.
Plugin stdout and exit status remain owned by a verified executable.

## Workflow-provider boundary

A graph-provider plugin exposes a versioned manifest and only three graph
verbs: catalog, preflight, and execute. The core runtime validates typed
requests and events.

See [Portable workflows](./workflows.md#graph-v2-runtime-and-v1-contract) for
the graph ABI and [CLI reference](./cli.md) for every plugin option.

## Source boundary

- The core repo owns catalog discovery, installation verification, and the
  typed plugin protocol.
- Plugin packages and their implementation dependencies live in the separate
  `mere-run-plugins` repository.
- Hosted-service, billing, and private deployment behavior do not belong in
  this public package.

## Signed bundle pilot

The signed bundle installer supports official Apple Silicon releases on
macOS 15 or later. As of October 29, 2026, every public catalog channel still
installs through pipx; channels switch to bundles after verified bundle
artifacts and a compatible CLI release are published.

When a channel advertises a bundle, `plugin install` verifies the publisher
signature, exact download hash, Developer ID, and notarization. It checks the
plugin manifests and graph providers before switching the active version.
Installation does not require pipx, uv, Homebrew, a user-installed Python, or
Xcode. The CLI verifies the app with macOS's built-in `codesign`,
`syspolicy_check`, and Gatekeeper tools.

```bash
mere.run plugin install mere-doc-tools --yes
mere.run plugin run mere-doc-tools -- process --input source.csv --output-dir output --extractor anydoc --no-redact
mere.run plugin rollback mere-doc-tools --yes
```

Bundles are stored in the MereRun application support directory. A package's
entrypoints share one private runtime. Installing a bundle doesn't remove or
rewrite existing pipx environments or `PATH` commands. Use `plugin run` or native graph
workflows to select the managed bundle; a bare PATH command can still refer
to an existing pipx installation. Rollback affects all plugins in the shared
package and revalidates the retained version before activation.

To select source installation explicitly, use `--source`. A signature,
notarization, compatibility, or download failure never falls back to pipx.
`--force` does not bypass bundle verification or permit a downloaded downgrade.
No unsigned bundle mode is provided.

While a signed bundle is active, `plugin install --source` refuses to replace
it. Its existing pipx entrypoints are still available directly on PATH. This
pilot supports rollback between retained bundles, not automatic migration
back to pipx.

For an offline release review, supply the catalog, signed envelope, and DMG:

```bash
mere.run plugin install mere-doc-tools --catalog-url CATALOG_JSON \
  --bundle-manifest RELEASE_JSON --bundle-archive BUNDLE_DMG --yes
```

These options do not change trust: the CLI still requires a known publisher
key, a matching artifact hash, and valid macOS signatures and notarization.
The catalog cannot introduce a new trusted key. Release metadata expires for
new installations; existing installations continue to work offline. Signing
proves publisher identity and integrity, not sandboxing or code safety.
