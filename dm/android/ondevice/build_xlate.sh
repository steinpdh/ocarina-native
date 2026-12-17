#!/bin/zsh
# Builds the phone's shader translator (xlate/xlate_android.csproj: Program.cs with .NET NativeAOT for linux-bionic-arm64) on the Mac.
# Needs the .NET SDK (it fetches the .NET 10 NativeAOT packs from NuGet the first time) and the Android NDK, whose clang links NativeAOT's output for bionic.
# Usage: build_xlate.sh <output dir> [exe|lib|mac|all]   (default all; exit 1 on error)
#   exe: <output dir>/exe/dmsh_xlate, an executable for adb shell tests
#   lib: <output dir>/lib/libdmsh_xlate.so, the library the packing app calls (Entry.cs: ocn_xlate_main; dm/android/tools/xlate_lib.py)
#   mac: <output dir>/mac/libdmsh_xlate.dylib, the same library for the Mac, to test that form there
# NDK: $ANDROID_NDK_HOME, else the newest under $ANDROID_HOME/ndk or ~/Library/Android/sdk/ndk. Intermediate files: <output dir>/artifacts.
set -e
O=${1:?usage: build_xlate.sh <output dir> [exe|lib|mac|all]}; WHAT=${2:-all}; HERE=${0:A:h}
NDK=${ANDROID_NDK_HOME:-$(ls -d ${ANDROID_HOME:-~/Library/Android/sdk}/ndk/* 2>/dev/null | sort -V | tail -1)}
[ -d "$NDK/toolchains/llvm/prebuilt" ] || { echo "[RED] build_xlate.sh: no Android NDK (set ANDROID_NDK_HOME)"; exit 1; }
mkdir -p "$O"; O=${O:A}
pub() {   # pub <form dir> <artifacts dir> [msbuild arguments...]
  local f=$1 art=$2; shift 2
  dotnet publish "$HERE/xlate/xlate_android.csproj" -c Release -nologo -v minimal --artifacts-path "$O/$art" -o "$O/$f" "$@" | grep -E "error|warning IL|->" || true
}
if [[ $WHAT == exe || $WHAT == lib || $WHAT == all ]]; then (   # (the NDK's clang first on PATH for these two only)
  export PATH="$(ls -d $NDK/toolchains/llvm/prebuilt/*/bin | head -1):$PATH"
  [[ $WHAT == exe || $WHAT == all ]] && { pub exe artifacts; file "$O/exe/dmsh_xlate"; }
  [[ $WHAT == lib || $WHAT == all ]] && { pub lib artifacts-lib -p:NativeLib=Shared -p:OutputType=Library; mv -f "$O/lib/dmsh_xlate.so" "$O/lib/libdmsh_xlate.so"; file "$O/lib/libdmsh_xlate.so"; }
) fi
if [[ $WHAT == mac || $WHAT == all ]]; then   # (Apple's clang)
  pub mac artifacts-mac -r osx-arm64 -p:NativeLib=Shared -p:OutputType=Library; mv -f "$O/mac/dmsh_xlate.dylib" "$O/mac/libdmsh_xlate.dylib"; file "$O/mac/libdmsh_xlate.dylib"
fi
