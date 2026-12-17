#!/bin/zsh
# The app's stand-ins for the console's shared fonts, which the Prepare puts in the game folder's font/ (phone_pack.py launcher_files; the host maps them,
# hle_sdk16.c): standard.ttf is DejaVu Sans (hinted TrueType: an unhinted font crashes Super Smash Bros. Ultimate at boot), and
# nintendo_ext.ttf the button icons that dm/tools/make_ext_font.py draws, with DejaVu Sans Bold's letters. DejaVu's licence (Bitstream Vera's, with its
# changes in the public domain) lets the APK carry both. The source is the release archive, downloaded beforehand and unpacked: the version and checksum
# that dm/android/linux/stage.sh pins (dejavu-fonts-ttf-2.37.tar.bz2, SHA-256 fa9ca4d1...e17d7, from github.com/dejavu-fonts/dejavu-fonts/releases).
# Usage: make_fonts.sh <dejavu-fonts-ttf-2.37 dir> <output dir>   (exit 1 on error)
#   <output dir>/standard.ttf, nintendo_ext.ttf (stage_pack.py --fonts) and LICENSE-DejaVu.txt (stage_pack.py --notice)
# Needs fontTools (the tool venv's Python: $OCN_PY, else python3).
set -e
S=${1:?usage: make_fonts.sh <dejavu-fonts-ttf-2.37 dir> <output dir>}; O=${2:?usage: make_fonts.sh <dejavu-fonts-ttf-2.37 dir> <output dir>}
PY=${OCN_PY:-python3}
REPO=${0:A:h:h:h:h}
for f in ttf/DejaVuSans.ttf ttf/DejaVuSans-Bold.ttf LICENSE; do [ -f "$S/$f" ] || { echo "[RED] make_fonts.sh: no $f in $S"; exit 1; }; done
grep -q 'DejaVu' "$S/LICENSE" || { echo "[RED] make_fonts.sh: $S/LICENSE is not DejaVu's"; exit 1; }
mkdir -p "$O"
rm -f "$O/standard.ttf" "$O/nintendo_ext.ttf"
cp "$S/ttf/DejaVuSans.ttf" "$O/standard.ttf"
"$PY" "$REPO/dm/tools/make_ext_font.py" "$O/nintendo_ext.ttf" "$S/ttf/DejaVuSans-Bold.ttf"
cp "$S/LICENSE" "$O/LICENSE-DejaVu.txt"
ls -l "$O"
