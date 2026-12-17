#!/bin/sh
# Builds vkc (vkc.c) for arm64 Android with the NDK's clang: ANDROID_HOME, or ANDROID_NDK for a given NDK. Writes vkc beside this script
set -e
here=$(cd "$(dirname "$0")" && pwd)
ndk=${ANDROID_NDK:-$(ls -d "${ANDROID_HOME:?set ANDROID_HOME or ANDROID_NDK}"/ndk/* | sort | tail -1)}
cc=$(ls "$ndk"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android31-clang | head -1)
"$cc" -O2 -Wall -o "$here/vkc" "$here/vkc.c" -lvulkan
echo "built $here/vkc"
