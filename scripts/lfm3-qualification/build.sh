#!/bin/zsh
# Link the existing SwiftPM release objects. This adapter is a test tool,
# outside the shipped packages and the public command tree.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
swift build -c release --product mere.run >&2
out="$PWD/.build/release"
if [[ ! -f "$out/mlx.metallib" ]]; then
    cp "$PWD/vendor/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$out/mlx.metallib"
fi
maps="$PWD/.build/out/Intermediates.noindex/GeneratedModuleMaps"
swiftc -O -swift-version 6 -package-name mere_run -target arm64-apple-macos15.0 \
    -cxx-interoperability-mode=default -Xcc -std=c++20 \
    -I "$out" -I "$PWD/.build/checkouts/swift-numerics/Sources/_NumericsShims/include" \
    -I "$PWD/.build/checkouts/mlx-swift/Source/Cmlx/include" \
    -Xcc "-fmodule-map-file=$maps/cLogSupport.modulemap" \
    -Xcc "-fmodule-map-file=$maps/CMereRunJPEG.modulemap" \
    "$here/main.swift" "$out"/{MereRunLFM3Model,MereRunDecode,MereRunTensor,MereRunEnvironment,MereRunModelIDs,MereRunModelKit,MereRunContract}.o \
    "$out"/{MLX,MLXFast,MLXFFT,MLXNN,MLXRandom,ComplexModule,RealModule,Numerics,Cmlx,cLogSupport,Logging,MediaIO,CMereRunJPEG}.o \
    -Xlinker -dead_strip -lc++ -framework Metal -framework MetalPerformanceShaders \
    -framework Accelerate -framework MetalPerformanceShadersGraph -o "$out/lfm3-decode"
echo "$out/lfm3-decode"
