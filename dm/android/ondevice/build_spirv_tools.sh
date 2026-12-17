#!/bin/zsh
# Builds SPIRV-Tools for the phone with the Android NDK (spirv/CMakeLists.txt): libocn_spirv.so (spirv/ocn_spirv.cpp: the optimizer and the validator as calls,
# which the packing app makes through dm/android/tools/spirv_lib.py) and the programs spirv-opt and spirv-val (adb tests). "mac" builds libocn_spirv.dylib for
# the Mac's tests instead.
# The version must be the one the Mac's packs were made with (Homebrew's spirv-opt --version), so the phone's modules are byte for byte the Mac's: v2026.4 with
# SPIRV-Headers 496543121ce6 (its DEPS). The sources are downloaded beforehand into <sources dir> (KhronosGroup's GitHub archives, unpacked):
#   <sources dir>/SPIRV-Tools-2026.4, <sources dir>/SPIRV-Headers-496543121ce6419f23d6fa5d7194ba66c36212d2
# Usage: build_spirv_tools.sh <sources dir> <output dir> [android|mac]   (exit 1 on error)
#   android (default): <output dir>/bin/spirv-opt, spirv-val, <output dir>/lib/libocn_spirv.so; mac: <output dir>/mac/lib/libocn_spirv.dylib
# NDK and CMake: $ANDROID_NDK_HOME, else the newest under $ANDROID_HOME (or ~/Library/Android/sdk) ndk/ and cmake/.
set -e
S=${1:?usage: build_spirv_tools.sh <sources dir> <output dir> [android|mac]}; O=${2:?usage: build_spirv_tools.sh <sources dir> <output dir> [android|mac]}; FOR=${3:-android}
SDK=${ANDROID_HOME:-~/Library/Android/sdk}
NDK=${ANDROID_NDK_HOME:-$(ls -d $SDK/ndk/* 2>/dev/null | sort -V | tail -1)}
CM=$(ls -d $SDK/cmake/*/bin 2>/dev/null | sort -V | tail -1)
[ -x "$CM/cmake" ] || { echo "[RED] build_spirv_tools.sh: no CMake in the Android SDK (sdkmanager 'cmake;3.22.1')"; exit 1; }
mkdir -p "$O"; O=${O:A}; S=${S:A}
SRC=(-DSPIRV_TOOLS_DIR="$S/SPIRV-Tools-2026.4" -DSPIRV_HEADERS_DIR="$S/SPIRV-Headers-496543121ce6419f23d6fa5d7194ba66c36212d2")
if [[ $FOR == mac ]]; then mkdir -p "$O/mac"
  "$CM/cmake" -S "${0:A:h}/spirv" -B "$O/mac/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$CM/ninja" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 $SRC > "$O/mac/configure.log"
  "$CM/cmake" --build "$O/mac/build" --target ocn_spirv > "$O/mac/build.log"
  # removed first, not copied over: macOS keeps a file's code signature, and kills a process that loads new code under the old one (exit 137)
  mkdir -p "$O/mac/lib"; rm -f "$O/mac/lib/libocn_spirv.dylib"; cp "$O/mac/build/libocn_spirv.dylib" "$O/mac/lib/"; file "$O/mac/lib/libocn_spirv.dylib"; exit 0
fi
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || { echo "[RED] build_spirv_tools.sh: no Android NDK"; exit 1; }
"$CM/cmake" -S "${0:A:h}/spirv" -B "$O/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$CM/ninja" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release $SRC > "$O/configure.log"
"$CM/cmake" --build "$O/build" --target spirv-opt spirv-val ocn_spirv > "$O/build.log"
mkdir -p "$O/bin" "$O/lib"; cp "$O/build/spirv-opt" "$O/build/spirv-val" "$O/bin/"; cp "$O/build/libocn_spirv.so" "$O/lib/"
"$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$O/bin/spirv-opt" "$O/bin/spirv-val" "$O/lib/libocn_spirv.so"
file "$O/bin/spirv-opt" "$O/bin/spirv-val" "$O/lib/libocn_spirv.so"
