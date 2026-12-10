#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${MAGENTART3_OUTPUT_DIR:-${ROOT_DIR}/vendor}/magentart3.xcframework"
MAGENTART3_URL="${MAGENTART3_URL:-https://github.com/magenta/magenta-realtime.git}"
MAGENTART3_COMMIT="${MAGENTART3_COMMIT:-adac8156e32696298a608349cbe8e8232fcef6c1}"
CMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "[magentart3-xcframework] error: Magenta native runtime must be built on Apple Silicon macOS." >&2
  exit 1
fi

for tool in git cmake xcodebuild install_name_tool codesign; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "[magentart3-xcframework] error: missing required tool: $tool" >&2
    exit 1
  fi
done

tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/magentart-xcframework.XXXXXX")"
cleanup() {
  rm -rf "$tmpdir"
}
trap cleanup EXIT

src_dir="$tmpdir/magenta-realtime"
shim_dir="$tmpdir/magentart-shim"
build_dir="$tmpdir/build"
framework_root="$tmpdir/framework"
framework_dir="$framework_root/magentart3.framework"

echo "[magentart3-xcframework] cloning ${MAGENTART3_URL}"
git clone --filter=blob:none --recurse-submodules "$MAGENTART3_URL" "$src_dir"
git -C "$src_dir" checkout "$MAGENTART3_COMMIT"
git -C "$src_dir" submodule update --init --recursive

python3 - "$src_dir" <<'PYTHON'
from pathlib import Path
import sys

src = Path(sys.argv[1])
# Build the inference library without the signing and deployment targets for the examples.
cmake = src / "CMakeLists.txt"
dependencies, marker, _ = cmake.read_text().partition("# --- Host-shared settings")
if not marker:
    raise SystemExit("Expected Magenta CMake dependency section")
cmake.write_text(dependencies + "\nadd_subdirectory(core)\n")

header = src / "core/include/magentart/mlx_engine.h"
impl = src / "core/src/mlx_engine.cpp"
header.write_text(header.read_text().replace(
    "  bool encode_audio_embedding(",
    "  bool encode_text_embedding(const std::string &prompt, float *out_embedding);\n"
    "  bool encode_audio_embedding(",
))
impl.write_text(impl.read_text().replace(
    "bool MLXEngine::encode_audio_embedding(",
    "bool MLXEngine::encode_text_embedding(const std::string &prompt, float *out_embedding) {\n"
    "  return impl_->encode_single_prompt(prompt, out_embedding);\n"
    "}\n"
    "bool MLXEngine::encode_audio_embedding(",
))
PYTHON

mkdir -p "$shim_dir"
cat >"$shim_dir/CMakeLists.txt" <<CMAKE
cmake_minimum_required(VERSION 3.27)
project(MereRunMagentaRT3 LANGUAGES C CXX OBJCXX)

set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment version" FORCE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_subdirectory("${src_dir}" magenta-realtime)

add_library(magentart3 SHARED "${ROOT_DIR}/scripts/magentart/mrt3_c_api.cpp")
target_include_directories(magentart3 PRIVATE "${ROOT_DIR}/Sources/CMereRunMagenta/include")
target_link_libraries(magentart3 PRIVATE magentart::core)
target_compile_options(magentart3 PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
target_link_options(magentart3 PRIVATE "LINKER:-exported_symbol,_mrt3_*")
set_target_properties(magentart3 PROPERTIES
  OUTPUT_NAME magentart3
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
)
CMAKE

echo "[magentart3-xcframework] configuring"
cmake -S "$shim_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_OSX_ARCHITECTURES=arm64

echo "[magentart3-xcframework] building"
cmake --build "$build_dir" --config "$CMAKE_BUILD_TYPE" --target magentart3 --parallel "$(sysctl -n hw.ncpu)"

mkdir -p "$framework_dir/Headers" "$framework_dir/Modules" "$framework_dir/Resources"
cp "$build_dir/libmagentart3.dylib" "$framework_dir/magentart3"
install_name_tool -id "@rpath/magentart3.framework/magentart3" "$framework_dir/magentart3"
cp "$ROOT_DIR/Sources/CMereRunMagenta/include/mrt3_c_api.h" "$framework_dir/Headers/"
mlx_metallib="$(find "$build_dir" -name 'mlx.metallib' -type f -print -quit)"
if [[ -z "$mlx_metallib" ]]; then
  echo "[magentart3-xcframework] error: mlx.metallib was not produced by the MLX build." >&2
  exit 1
fi
cp "$mlx_metallib" "$framework_dir/Resources/mlx.metallib"
cp "$mlx_metallib" "$framework_dir/Resources/default.metallib"
cat >"$framework_dir/Modules/module.modulemap" <<'MODULEMAP'
framework module magentart3 {
  header "mrt3_c_api.h"
  export *
}
MODULEMAP
cat >"$framework_dir/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>magentart3</string>
  <key>CFBundleIdentifier</key>
  <string>run.mere.magentart3</string>
  <key>CFBundleName</key>
  <string>magentart3</string>
  <key>CFBundlePackageType</key>
  <string>FMWK</string>
  <key>CFBundleShortVersionString</key>
  <string>0.0.2</string>
  <key>CFBundleVersion</key>
  <string>0.0.2</string>
  <key>MinimumOSVersion</key>
  <string>15.0</string>
</dict>
</plist>
PLIST

codesign --force --sign - "$framework_dir"
staged_framework="$tmpdir/magentart3.xcframework"
xcodebuild -create-xcframework -framework "$framework_dir" -output "$staged_framework"
echo "[magentart3-xcframework] installing ${OUTPUT_DIR}"
mkdir -p "$(dirname "$OUTPUT_DIR")"
rm -rf "$OUTPUT_DIR"
mv "$staged_framework" "$OUTPUT_DIR"
echo "[magentart3-xcframework] done"
