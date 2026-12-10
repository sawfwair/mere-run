#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for runtime in magentart:mrt2 magentart3:mrt3; do
  name="${runtime%:*}"
  header="${runtime#*:}_c_api.h"
  framework="${1:-${repo_root}/vendor/${name}.xcframework/macos-arm64}/${name}.framework"
  if [[ ! -x "$framework/$name" || ! -r "$framework/Headers/$header" ]]; then
    echo "The Magenta runtime is missing from $framework." >&2
    exit 1
  fi

  for library in default.metallib mlx.metallib; do
    resource="$framework/Resources/$library"
    if [[ ! -r "$resource" || "$(head -c 4 "$resource")" != MTLB ]]; then
      echo "Magenta Metal library is missing or invalid: $resource. Hydrate the source checkout's Git LFS assets before publishing the runtime." >&2
      exit 1
    fi
  done
done
