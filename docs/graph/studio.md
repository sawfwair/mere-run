# Graph Studio

Build a workflow on the [Graph Studio canvas](https://studio.mere.run/).
You can use the web app or install the Tauri 2 desktop app on macOS, Windows,
or Linux.

Graph Studio edits workflows and monitors runs. The Graph v2 runtime executes
them. You can run the same workflow from the CLI without opening Studio.
The CLI validates the graph and inputs, then runs the job bundle on this
machine, over SSH, or through Relay.

## Graph v2 versus `schema_version: 1`

Two version labels describe different layers:

| Label | Meaning |
| --- | --- |
| Graph v2 | The runtime generation: catalog-driven nodes, immutable bundles, preflight, parallel and resumable execution, providers, Relay placement, and typed artifacts. |
| `schema_version: 1` | The stable serialized `mere.run/workflow-graph` ABI consumed by every supported executor. |

Do not change a workflow to `schema_version: 2`. Graph v2 intentionally keeps
the version-1 document contract so the CLI, desktop Studio, hosted Studio,
Relay, and paired Nodes execute the same immutable bundle bytes.

## Choose a Studio surface

### Hosted Studio

[Open Graph Studio](https://studio.mere.run/app) in a modern browser and sign in
with Mere World. Projects are private to the signed-in account. The site loads
the live node catalog that your paired fleet reports, runs placement
preflight, creates an immutable job, and submits it through Relay.

The hosted site does not run models. Relay owns admission, scheduling, leases,
retry state, and artifact delivery; the paired Node owns model execution. A
stale worker cannot settle a newer attempt.

Hosted execution accepts only graphs whose inputs are JSON values. For
workflows that bind local files or directories, use the desktop app. Browser
asset upload is a separate transport boundary, and the hosted site doesn't
infer it from a machine-local path.

### Desktop Studio

The desktop app packages the React/XYFlow editor in a Rust and Tauri 2 shell.
Use the desktop app for these tasks:

- Install a native app on macOS, Windows, or Linux.
- Bind local file and directory inputs.
- Run workflows locally, over SSH, or through Relay.
- Author workflows and run them locally while offline.
- Manage native project and run workspaces.

Desktop Studio requires a compatible `mere.run` executable for local execution.
Optional workflow tools add templates, programs, and a limited ComfyUI prompt
import; core graph authoring works without them.

The desktop product has one native backend: the frontend invokes Rust through
Tauri IPC, and Rust invokes the installed CLI. It does not ship a Python
runtime, browser compatibility server, or loopback HTTP API.

Each platform has native packaging. [studio.mere.run](https://studio.mere.run/)
publishes an installer link only after that platform's artifact passes its
signing and package-verification gate. The hosted app works without a desktop
install.

## Authentication boundary

Local Studio does not require Mere World sign-in. When the required CLI and
model assets are already installed, launch, authoring, project save and load,
catalog discovery, validation, preflight, and local execution work without an
account or a network connection.

Studio asks for identity only when it crosses an account or fleet boundary:

| Surface | Authentication |
| --- | --- |
| Desktop local | None. Tauri IPC stays on the machine. |
| Desktop SSH | The configured SSH credentials for that target. |
| Desktop Relay | Relay credentials, requested only after Relay is selected. |
| Hosted Studio | Mere World OAuth Authorization Code with PKCE. |
| Mere Node joining Relay | OAuth device grant completed by the operator at `mere.world/device`. |

The Node device flow does not open a browser callback or local web server. The
Node requests a device code, shows the verification URL and user code, polls
Relay for completion, stores the resulting rotating credentials in its
platform configuration directory, and authenticates its Relay WebSocket with
a bearer token. Desktop local mode does none of this.

## The project model

[Download the Night Jazz project](https://mere.run/workflow/#graph)
to compare a saved canvas with its JSON graph. To run it in desktop Studio,
select `request.rtf` for the `booking` input. The
[setup instructions](https://mere.run/workflow/#run) cover the
document plugin and model downloads. You can also run the exported graph
with the CLI.

Studio keeps editor state outside the executable graph:

```text
workflow graph   typed nodes, references, execution policy, outputs
inputs           values supplied to declared graph inputs
editor sidecar   node positions, groups, notes, selections, view state
program          optional higher-level map and branch authoring document
```

Studio import and export use a `.meregraph.json` project package to carry those
documents together. Execution still materializes the canonical
`mere.run/job-bundle.v1` files described in
[Portable workflows](../workflows.md).

## Run from the CLI

A Studio-authored workflow remains a normal CLI workflow:

```bash
mere.run graph validate workflow.json --inputs-json inputs.json --json
mere.run graph preflight workflow.json --inputs-json inputs.json --executor local --json
mere.run graph run workflow.json --inputs-json inputs.json --run-dir ./runs/studio --json
```

For a paired fleet, select the Relay executor in Studio, or export the bundle
and submit it with `mere.run graph submit-job`. Run reports, events, and
artifact hashes use the same contract in either client. For executor setup, see
[Portable workflows](../workflows.md#executor-profiles).

## Compatibility and drift prevention

Studio doesn't keep a private, hard-coded execution schema. Desktop Studio
reads `mere.run graph catalog --json`; hosted Studio reads catalogs reported by
connected Nodes through Relay. The catalog carries node fields, requirements,
provider versions, and provider catalog digests, so an unavailable or outdated
node is rejected during authoring or preflight instead of failing after it is queued.

The `mere.run` repository keeps its CLI and documentation synchronized through
`DocumentationContractTests`. Graph Studio, Relay, and Node maintain shared
contract fixtures and run their own local gates before release. Studio's gate
also rejects a returning Python host, browser proxy, or authentication
dependency in the native runtime.
