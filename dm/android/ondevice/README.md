# Packing on the phone

The goal is one APK that does everything on the phone. The player brings only their own Ocarina of Time `.nup` (0400486024DEC000, v131072). They pick it in the app,
and the phone makes what the Mac's `scripts/build_android_from_nsp.py` makes today: the rewritten code, the translated shaders and their pack. The Mac stays a
development tool.

This is for one game and one build, so nothing here guesses a profile or reads other formats. The phone runs the same tools as the Mac, so its output must be the Mac's
byte for byte. The APK can carry a list of hashes of the Mac's output (hashes only, nothing from the game) to check every file the phone makes.

How others do it, read as references only (their code is not run or copied):
- **Asterwake** (Android, many games) embeds python.org's CPython in a `:pack` process and runs its Python tools unchanged. Its translator is built with NativeAOT.
  It reads the `.nup` in place, and its Prepare runs as a foreground service with Pause and per-shader resume.
- **Longshot** (Windows, this same build) checks the code's build ID in the `.nup`, reads the RomFS in place through an index, and translates every shader on the
  player's PC.

## The parts

| Step on the Mac | On the phone | Status |
|---|---|---|
| `pack_nup.py`: ExeFS and the RomFS image from the `.nup` | ExeFS out of the `.nup`; the RomFS read in place by the host: `RomFS.nup.img` (DMROMFS2, `dm/host/romfs_image.h`), every file's SHA-256 checked | **runs** |
| `patch_nso.py` (Python, Capstone, zbic) | the same, on embedded Python; Capstone 5.0.9 (`build_capstone.sh`) and our own ZBIC and LZ4 decoders (`unpack/`, `py/`) | **runs, Mac's bytes** |
| `shader_split.py` (Python) | the same, on embedded Python, with interpreter pools | **runs, Mac's bytes** |
| `dmsh_xlate` (C#, Ryujinx's translator) | a library: the same Program.cs with NativeAOT for bionic (`xlate/`, `build_xlate.sh`), called through `dm/android/tools/xlate_lib.py` | **runs, Mac's bytes** |
| `spv_android.py` post-pass (Python, spirv-opt, spirv-val) | the same on python.org's Android Python 3.14.10 with interpreter workers; SPIRV-Tools v2026.4 as a library (`spirv/ocn_spirv.cpp`, `build_spirv_tools.sh`) through `spirv_lib.py` | **runs, Mac's bytes** |
| `spv_build.py` (the two above, the integer-input pass) | the same, all in one process (`spv_android.in_app`) | **runs, Mac's bytes** |
| NPU parts, `spv.pack`, `spv.over` | the same | open |
| button-icon and standard fonts (from macOS fonts) | open-licensed fonts shipped in the APK | runs: DejaVu Sans 2.37 (`make_fonts.sh`) |
| the launcher's game folder, `defaults.txt`, `game.json` | `phone_pack.py prepare`, all steps in order, each stamped and resumable | open |

## What the app may not do, and what follows

An app may not start programs from its data folder, so the packing runs in one process (`spv_android.in_app`: on Android, or `DM_SPV_POOL=interp` on any host for
tests):
- the translator is a shared library: the same project with `NativeLib=Shared`, and `xlate/Entry.cs` exports `ocn_xlate_main`, which calls `Main` with each call's
  console lines in files of its own. `spv_build.py` calls it from its threads when `--xlate` names a `.so` or `.dylib`;
- `spirv-opt` and `spirv-val` are calls into `libocn_spirv` (`SPIRV_LIB`), which take the tools' flags as the programs do and refuse others;
- the pools are interpreters of the process (`interp_pool.py`), and `spv_build.py` runs the post-pass in its own process;
- Python is embedded through the app's own JNI entry (`pack/pack_jni.c`, `libocn_pack.so`). `pyrun.c` is for adb tests only.

## The app

- **The launcher** (`LauncherPrepare.java`): with no game on the phone, "Pick your game's .nup" opens Android's file picker (`ACTION_OPEN_DOCUMENT`). The app checks the
  file's mark (`NUP`, version 1), keeps a lasting read grant and the file's URI (`<files>/prepare/nup.uri`), and starts the Prepare. Its screen lists the seven steps,
  the running one with its own count (bytes, modules, shaders), the time so far, and Pause or Go on. While a Prepare is unfinished, the launcher shows it instead of
  the games. Before Play, a game made from a `.nup` checks that the file still opens; if not, the player is asked to pick it again. After an app update whose
  packing tools differ (`assets/pack/version.txt` against the copy the service unpacked), the launcher prepares the game again before it lists it: a new app's
  host may read other code or shaders than the old tools made. That Prepare says so, and takes a few minutes (below).
- **The service** (`PackService.java`): a foreground service in a process of its own (`:pack`). Python starts once per process, so the process ends with each run
  and with Pause. It unpacks Python's library and the tools from the APK's assets the first time and after an app update (`version.txt`). It opens the `.nup`
  through the grant and runs `phone_pack.py prepare fd:<n> ...` with the environment the tools need. Its notification follows `status.json`.
- **The steps** (`dm/android/tools/phone_pack.py prepare`): the RomFS index over the `.nup`, the rewritten code, the shader split, the translation, the NPU
  parts, the shader pack, then the launcher's files. Each step is stamped with the `.nup`'s TOC hash and a hash of the tools, so an app update or another `.nup`
  runs it again. The translation keeps every shader it made, so a paused run goes on from there. A stamp counts only beside its step's output, and once the
  game is ready the work folder keeps only its stamps and logs (about 4 GB of Ocarina's go, most of it the translations `spv.pack` holds); a finished run whose
  game folder is whole is ready. `status.json` and `prepare.log` are in `<external files>/prepare/<title ID>` (adb and the player can read them); the work is in
  the app's own storage.
- **The game** (`GameActivity.java`, `front_android.c`): when the game folder holds `RomFS.nup.img`, the game's process opens the `.nup` through the grant and gives
  it to the host as `DM_ROMFS_BASE=fd:<n>:0:<size>`.
- **What the APK carries** (`stage_pack.py`, then `build_apk.py --pack`: 34 MB staged, a 23 MB APK): Python 3.14's libraries (`libpython3.14.so`, OpenSSL, SQLite), its
  library without tests (`python.zip`, 4.9 MB), the tools as the repository lays them out (`tools.zip`, 3.2 MB), Capstone, `libocn_unpack`, `libocn_spirv`,
  `libdmsh_xlate`, `libocn_pack`, the fonts (`make_fonts.sh`: DejaVu Sans as `standard.ttf`, hinted as an unhinted font must not be, and `nintendo_ext.ttf` with
  its bold letters), and `NOTICES.txt`. `dm/tools/tests/test_ondevice.py` `Stage` checks that every module the Prepare can import is in `tools.zip`.

## Tools here

- `stage_pack.py`: stages what the APK carries for `build_apk.py --pack` (`build_android_from_nsp.py` passes it when `<data>/pack` holds a stage).
- `make_fonts.sh <dejavu-fonts-ttf-2.37 dir> <out>`: the fonts and DejaVu's licence for `stage_pack.py --fonts` and `--notice`, from the release archive that
  `dm/android/linux/stage.sh` pins.
- `pack/build_pack.sh <python prefix> <out>`: `libocn_pack.so`, the app's entry into Python.
- `build_unpack.sh <zstd dir> <out> [android|mac]` and `build_capstone.sh <capstone dir> <out>`: the decoders and the disassembler for the phone
  ([unpack/README.md](unpack/README.md) has the decoders' parts and licences).
- `build_xlate.sh <out> [exe|lib|mac|all]`: the translator for the phone (`<out>/exe/dmsh_xlate` for adb tests, `<out>/lib/libdmsh_xlate.so`), and the library for
  the Mac's tests (`<out>/mac/libdmsh_xlate.dylib`). Needs the .NET SDK (the .NET 10 bionic packs come from NuGet) and the NDK.
- `build_spirv_tools.sh <sources> <out> [android|mac]`: `libocn_spirv.so` with `spirv-opt` and `spirv-val` for the phone, or `libocn_spirv.dylib` for the Mac's
  tests, from SPIRV-Tools v2026.4 and SPIRV-Headers 496543121ce6 through `spirv/CMakeLists.txt`. SPIRV-Tools leaves its tools out of Android builds.
- `pyrun.c`: a command-line Python over python.org's `libpython3.14.so`, for adb tests.
- `xlate_compare.py`: makes a sample package or translator jobs from a shader package, and compares two output folders byte for byte.
- In `dm/android/tools`: `spirv_lib.py`, `xlate_lib.py` and `interp_pool.py`, which the tools use in the app; `dm/tools/tests/test_ondevice.py` tests them (with
  `SPIRV_LIB` and `DM_XLATE_LIB` set to the Mac's libraries, against the programs).
