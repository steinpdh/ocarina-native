#!/bin/zsh
# Builds Capstone for the phone with the Android NDK: the disassembler the rewriter (dm/tools/patch_nso.py) runs on the game's code. The version must be the
# Mac's (the venv's capstone 5.0.9), so the phone's rewrite is byte for byte the Mac's: the source package from PyPI, downloaded beforehand and unpacked,
# https://pypi.org/project/capstone/5.0.9/ (capstone-5.0.9.tar.gz; BSD licence, its LICENSE.TXT). Only ARM64 is built in: the rewriter reads nothing else.
# Usage: build_capstone.sh <capstone dir> <output dir>   (exit 1 on error)
#   <output dir>/lib/libcapstone.so (for the app's native libraries; the binding finds it through LIBCAPSTONE_PATH) and <output dir>/py/capstone (the binding,
#   pure Python, for the app's Python)
# NDK and CMake: $ANDROID_NDK_HOME, else the newest under $ANDROID_HOME (or ~/Library/Android/sdk) ndk/ and cmake/.
set -e
C=${1:?usage: build_capstone.sh <capstone dir> <output dir>}; O=${2:?usage: build_capstone.sh <capstone dir> <output dir>}
SDK=${ANDROID_HOME:-~/Library/Android/sdk}
NDK=${ANDROID_NDK_HOME:-$(ls -d $SDK/ndk/* 2>/dev/null | sort -V | tail -1)}
CM=$(ls -d $SDK/cmake/*/bin 2>/dev/null | sort -V | tail -1)
[ -x "$CM/cmake" ] || { echo "[RED] build_capstone.sh: no CMake in the Android SDK (sdkmanager 'cmake;3.22.1')"; exit 1; }
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || { echo "[RED] build_capstone.sh: no Android NDK"; exit 1; }
mkdir -p "$O"; O=${O:A}; C=${C:A}
grep -q 'define CS_VERSION_EXTRA 9' "$C/src/include/capstone/capstone.h" && grep -q 'define CS_API_MAJOR 5' "$C/src/include/capstone/capstone.h" || { echo "[RED] build_capstone.sh: $C is not Capstone 5.0.9"; exit 1; }
"$CM/cmake" -S "$C/src" -B "$O/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$CM/ninja" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF -DCAPSTONE_ARCHITECTURE_DEFAULT=OFF -DCAPSTONE_ARM64_SUPPORT=ON -DCAPSTONE_BUILD_TESTS=OFF \
  -DCAPSTONE_BUILD_CSTOOL=OFF -DCAPSTONE_INSTALL=OFF -DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384" > "$O/configure.log"
"$CM/cmake" --build "$O/build" > "$O/build.log"
mkdir -p "$O/lib" "$O/py"; cp "$O/build/libcapstone.so" "$O/lib/"
"$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$O/lib/libcapstone.so"
rm -rf "$O/py/capstone"; cp -R "$C/capstone" "$O/py/"; rm -rf "$O/py/capstone/lib" "$O/py/capstone/include" "$O/py/capstone/__pycache__"
cp "$C/LICENSE.TXT" "$O/py/capstone/LICENSE.TXT"
file "$O/lib/libcapstone.so"
