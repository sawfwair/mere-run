# MereRunModelKit

Model identities, manifests, configured storage paths, registered locations,
artifact fingerprints, and installed-only lookup without inference dependencies.
The target imports Foundation, Crypto and the package's `MereRunModelIDs` registry.

When adding a model, declare its canonical string in
[`KnownModelID`](../MereRunModelIDs/KnownModelID.swift) and expose the matching
`ManagedModelID` static constant. The enum supplies canonical lookup and
`allCases` order. When renaming an ID, keep its Swift constant, register the
previous spelling in `KnownModelID.legacyAliases`, and
update the [alias table](../../docs/runtime/model-management.md#model-id-aliases).
Both `ManagedModelID.legacyAliases` and contract routing use that registry.
`rawValue` always returns the canonical ID.

Manifest engines, families and capabilities follow the same pattern. Extend
the nested `Known` enum and expose a matching static constant on the public
struct. This preserves string encoding and lets clients handle new cases
with a `default` branch.

`InstalledModelResolver` owns candidate ordering, manifest identity checks,
usage-term acknowledgement, and explicit fallback selection. Callers supply an
`InstalledModelDescriptor` from their catalog and a required runtime validator.
A directory's metadata alone never establishes that its checkpoint is runnable.

`FileManager+SymlinkTraversal.swift` supplies directory traversal for registered
model-store paths. It resolves the requested root while preserving the caller's
control over nested symlinks.

`MereRunCore.ModelResolver` delegates lookup here and supplies existing catalog
facts and family validators. Core re-exports these types for source compatibility.
Runtime-dependent manifest templates, catalog assembly, downloads, and tensor
loading remain in Core.
