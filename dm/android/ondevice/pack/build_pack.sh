#!/bin/sh
# Builds libocn_pack.so (pack_jni.c: the packing app's entry into python.org's Android Python) with the Android NDK.
# Usage: build_pack.sh <Python prefix (python.org's Android build: include/python3.14, lib/libpython3.14.so)> <out dir>   → <out>/lib/libocn_pack.so
# NDK: $ANDROID_NDK_HOME, else the newest under $ANDROID_HOME (or ~/Library/Android/sdk) ndk/.
set -e
P=$1; O=$2
[ -n "$P" ] && [ -n "$O" ] || { echo "usage: build_pack.sh <python prefix> <out dir>"; exit 2; }
[ -f "$P/include/python3.14/Python.h" ] && [ -f "$P/lib/libpython3.14.so" ] || { echo "[RED] build_pack.sh: $P is not python.org's Android Python 3.14"; exit 1; }
SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}
NDK=${ANDROID_NDK_HOME:-$(ls -d $SDK/ndk/* 2>/dev/null | sort -V | tail -1)}
BIN=$(ls -d "$NDK"/toolchains/llvm/prebuilt/*/bin 2>/dev/null | head -1)
[ -x "$BIN/clang" ] || { echo "[RED] build_pack.sh: no Android NDK"; exit 1; }
mkdir -p "$O/lib"
"$BIN/clang" --target=aarch64-linux-android31 -shared -fPIC -O2 -Wall -Werror -fvisibility=hidden -I"$P/include/python3.14" \
  "$(dirname "$0")/pack_jni.c" -L"$P/lib" -lpython3.14 -Wl,-z,max-page-size=16384 -Wl,--no-undefined -o "$O/lib/libocn_pack.so"
"$BIN/llvm-strip" --strip-unneeded "$O/lib/libocn_pack.so"
echo "$O/lib/libocn_pack.so"
