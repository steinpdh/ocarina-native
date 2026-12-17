#!/bin/zsh
# Builds libocn_unpack (unpack/README.md: the ZBIC and LZ4 decoders the packing app loads through dm/android/ondevice/py) with the Android NDK, or for the
# Mac's tests ("mac"). Zstandard v1.5.7 is downloaded and unpacked beforehand: https://codeload.github.com/facebook/zstd/tar.gz/refs/tags/v1.5.7
# (SHA-256 37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3), into <zstd dir> = the unpacked zstd-1.5.7.
# Usage: build_unpack.sh <zstd dir> <output dir> [android|mac]   (exit 1 on error)
#   android (default): <output dir>/lib/libocn_unpack.so; mac: <output dir>/mac/lib/libocn_unpack.dylib
# NDK and CMake: $ANDROID_NDK_HOME, else the newest under $ANDROID_HOME (or ~/Library/Android/sdk) ndk/ and cmake/.
set -e
Z=${1:?usage: build_unpack.sh <zstd dir> <output dir> [android|mac]}; O=${2:?usage: build_unpack.sh <zstd dir> <output dir> [android|mac]}; FOR=${3:-android}
SDK=${ANDROID_HOME:-~/Library/Android/sdk}
NDK=${ANDROID_NDK_HOME:-$(ls -d $SDK/ndk/* 2>/dev/null | sort -V | tail -1)}
CM=$(ls -d $SDK/cmake/*/bin 2>/dev/null | sort -V | tail -1)
[ -x "$CM/cmake" ] || { echo "[RED] build_unpack.sh: no CMake in the Android SDK (sdkmanager 'cmake;3.22.1')"; exit 1; }
mkdir -p "$O"; O=${O:A}; Z=${Z:A}
[ -f "$Z/lib/zstd.h" ] && grep -q 'ZSTD_VERSION_RELEASE  7' "$Z/lib/zstd.h" && grep -q 'ZSTD_VERSION_MINOR    5' "$Z/lib/zstd.h" || { echo "[RED] build_unpack.sh: $Z is not Zstandard v1.5.7"; exit 1; }
if [[ $FOR == mac ]]; then mkdir -p "$O/mac/lib"
  "$CM/cmake" -S "${0:A:h}/unpack" -B "$O/mac/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$CM/ninja" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DZSTD_DIR="$Z/lib" > "$O/mac/configure.log"
  "$CM/cmake" --build "$O/mac/build" > "$O/mac/build.log"
  # removed first, not copied over: macOS keeps a file's code signature, and kills a process that loads new code under the old one (exit 137)
  rm -f "$O/mac/lib/libocn_unpack.dylib"; cp "$O/mac/build/libocn_unpack.dylib" "$O/mac/lib/"; file "$O/mac/lib/libocn_unpack.dylib"; exit 0
fi
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || { echo "[RED] build_unpack.sh: no Android NDK"; exit 1; }
"$CM/cmake" -S "${0:A:h}/unpack" -B "$O/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$CM/ninja" -DZSTD_DIR="$Z/lib" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release > "$O/configure.log"
"$CM/cmake" --build "$O/build" > "$O/build.log"
mkdir -p "$O/lib"; cp "$O/build/libocn_unpack.so" "$O/lib/"
"$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$O/lib/libocn_unpack.so"
file "$O/lib/libocn_unpack.so"
