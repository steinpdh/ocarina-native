#!/bin/zsh
# Builds the Turnip Vulkan driver (Mesa's freedreno, for Adreno GPUs) that the APK carries for the phones its profile names (DM_VK_DRIVER@<device>, the launcher's
# GPU driver section): Mesa at the commit below, fetched alone from Mesa's repository (git checks every object against it), with this directory's patches/*.patch
# in name order, built for Android's KGSL kernel interface with the NDK, stripped, and its notice written from the license lines of every file the library was
# built from (notice.py). A commit of Mesa's main branch, not a release: on the Odin 2 Portal (Adreno 740) the field's GPU time was 38.1 ms with it against 39.2 with
# the 26.3.2 release, and its memory 0.3 GB less (2026-12-19, three runs each; the game note's Odin 2 section)
#   build.sh <work dir> [out dir]: the source and the build in <work dir> (game work folder, not the repository), libvulkan_freedreno.so and NOTICE.txt in out dir
#   (default <work dir>/turnip-out), with meta.json, which makes the three an AdrenoTools package (dm/android/tools/build_apk.py --driver puts them in assets/driver/;
#   LauncherDriver.java installs them as the built-in package). Needs meson, ninja, bison 3 (Homebrew's), flex, python3, and the NDK (ANDROID_HOME); Mesa's generators
#   need Mako, put into a venv in <work dir> from PyPI when the python3 found has none
set -euo pipefail
MESA_REPO=https://gitlab.freedesktop.org/mesa/mesa.git
MESA_COMMIT=7b0e7e5b94295ce3b1831df05526e629f87802c5   # main, 2026-12-19 (27.0.0-devel)
API=30   # the oldest Android the APK runs on
HERE=${0:A:h}; W=${1:?work dir}; OUT=${2:-$W/turnip-out}
mkdir -p "$W" "$OUT"; W=${W:A}; OUT=${OUT:A}
S="$W/turnip-src"   # a checkout of MESA_COMMIT alone, made again for every build (the patches go on a clean tree)
[ -d "$S/.git" ] || { rm -rf "$S"; git init -q "$S"; }
git -C "$S" cat-file -e "$MESA_COMMIT^{commit}" 2>/dev/null || git -C "$S" fetch -q --depth 1 "$MESA_REPO" "$MESA_COMMIT"
git -C "$S" checkout -q -f --detach "$MESA_COMMIT" && git -C "$S" clean -q -fdx
[ "$(git -C "$S" rev-parse HEAD)" = "$MESA_COMMIT" ] || { echo "$S: not Mesa $MESA_COMMIT" >&2; exit 1; }
MESA_VERSION="$(cat "$S/VERSION") at ${MESA_COMMIT:0:11}"
for p in "$HERE"/patches/*.patch(N); do echo "patch: ${p:t}"; patch -d "$S" -p1 --quiet --forward < "$p"; done
# the NDK it was tested with (the same NDK, commit and patches give the same library: the sources are named as ../turnip-src/..., wherever <work dir> is)
NDK_VERSION=28.2.13676358; NDK="${ANDROID_HOME:?}/ndk/$NDK_VERSION"
[ -d "$NDK" ] || { NDK=$(ls -d "$ANDROID_HOME"/ndk/*(/) | sort -V | tail -1); echo "NDK $NDK_VERSION not installed: built with ${NDK:t}, a library not the tested one" >&2; }
TB=$(ls -d "$NDK"/toolchains/llvm/prebuilt/*/bin | head -1)
cat > "$W/turnip-cross.ini" <<X
[constants]
tb = '$TB'
[binaries]
ar = tb / 'llvm-ar'
c = [tb / 'aarch64-linux-android$API-clang']
cpp = [tb / 'aarch64-linux-android$API-clang++', '-fno-exceptions', '-fno-unwind-tables', '-fno-asynchronous-unwind-tables', '--start-no-unused-arguments', '-static-libstdc++', '--end-no-unused-arguments']
c_ld = 'lld'
cpp_ld = 'lld'
strip = tb / 'llvm-strip'
[host_machine]
system = 'android'
cpu_family = 'aarch64'
cpu = 'armv8'
endian = 'little'
X
[ -d /opt/homebrew/opt/bison/bin ] && export PATH="/opt/homebrew/opt/bison/bin:$PATH"   # macOS's own bison is 2.3; Mesa needs 3
bison --version | head -1 | grep -q ' 3\.' || { echo "bison 3 is needed (brew install bison)" >&2; exit 1; }
if ! python3 -c 'import mako' 2>/dev/null; then   # Mesa's generators: Mako (and PyYAML, packaging), pinned
  [ -x "$W/venv/bin/python3" ] || python3 -m venv "$W/venv"
  "$W/venv/bin/python3" -c 'import mako' 2>/dev/null || "$W/venv/bin/pip" install -q mako==1.4.3 pyyaml==6.0.5 packaging==26.4
  export PATH="$W/venv/bin:$PATH"
fi
B="$W/turnip-build"; rm -rf "$B"
# Turnip alone, for KGSL (Android's Adreno kernel driver); no subproject is fetched (--wrap-mode=nofallback): expat, zstd and the decode tools' libraries are left out
meson setup "$B" "$S" --wrap-mode=nofallback --cross-file "$W/turnip-cross.ini" -Dbuildtype=release -Db_ndebug=true -Dplatforms=android -Dplatform-sdk-version=$API \
  -Dandroid-stub=true -Dandroid-libbacktrace=disabled -Degl=disabled -Dgallium-drivers= -Dvulkan-drivers=freedreno -Dfreedreno-kmds=kgsl -Dllvm=disabled \
  -Dexpat=disabled -Dzstd=disabled >/dev/null
ninja -C "$B" src/freedreno/vulkan/libvulkan_freedreno.so
"$TB/llvm-strip" --strip-unneeded -o "$OUT/libvulkan_freedreno.so" "$B/src/freedreno/vulkan/libvulkan_freedreno.so"
python3 "$HERE/notice.py" "$B" "$S" "commit $MESA_COMMIT of $MESA_REPO (Mesa $(cat "$S/VERSION"))" "$HERE/patches" > "$OUT/NOTICE.txt"
# packageVersion: the library's hash, which the launcher compares with the installed package's to install it again
H=$(shasum -a 256 "$OUT/libvulkan_freedreno.so" | cut -c1-16)
cat > "$OUT/meta.json" <<X
{"schemaVersion": 1, "name": "Turnip (built in)", "description": "Mesa's Turnip, Mesa $MESA_VERSION, built by Ocarina Native (dm/third_party/turnip)", "author": "The Mesa authors",
 "packageVersion": "$H", "vendor": "Mesa", "driverVersion": "Mesa $MESA_VERSION", "minApi": $API, "libraryName": "libvulkan_freedreno.so"}
X
echo "built: $OUT/libvulkan_freedreno.so ($(stat -f %z "$OUT/libvulkan_freedreno.so") bytes, $H), NOTICE.txt and meta.json"
