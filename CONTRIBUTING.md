# Contributing

Ocarina Native runs one game, The Legend of Zelda: Ocarina of Time for Switch 2 (title `0400486024DEC000`, version 1.1.1), natively on Android: the game's own
code runs on the phone's CPU, and its NVN graphics are replayed on Vulkan. This page has what you need to change it: where the code is, how to build and test
it, and what a change must keep. Players start at the [README](README.md); the app's screens and settings are in [docs/android.md](docs/android.md).

## Where things are

| Part | Where | What it does |
|---|---|---|
| Rewriter | `dm/tools/patch_nso.py` | Rewrites the game's code modules (`main`, `subsdk0`, `sdk`) only where Android needs it: `x18`, TLS and system registers, SVCs, counter reads. Cuts for one build are keyed by its build ID, in the profile's `patches.py` (the game's modules) or `dm/tools/sdk_patches.py` (Nintendo's `sdk` module) |
| Host | `dm/host` | Stands in for the Horizon kernel and the system services the game calls: threads, memory, the file system with transactional saves, HID, audio, movies, the software keyboard, lifecycle |
| Graphics | `dm/gfx/nvn`, `dm/android/gfx_vk.c` | `hle_nvn.c` takes over every NVN call and records it; the Vulkan replay (`gfx_vk.c` and its `gfx_vk_*.inc`) runs the records on the phone's GPU. Texture formats and deswizzling are in `dm/gfx/tex` ([its README](dm/gfx/tex/README.md)) |
| Shaders | `dm/gfx/tools`, `dm/android/tools` | Found in the game's files by `shader_split.py`, translated to SPIR-V by Ryujinx's translator (`dm/gfx/tools/dmsh_xlate`, over `dm/third_party/ryujinx`), made fit for Vulkan by `spv_android.py` |
| App | `dm/android` | The front end (`front_android.c`: window, input, overlay, logs), the loader (`loader.c`), the platform layer and the Java launcher (`dm/android/java`: settings, the Prepare, saves, drivers, the NPU) |
| Packing on the phone | `dm/android/ondevice` | How the app prepares the game from the player's `.nup`, with no computer ([its README](dm/android/ondevice/README.md)) |
| Profile | `dm/games/0400486024DEC000` | The game's constants (`game.tsv`), shader tables, rewriter patches and a new player's settings (`android_defaults.txt`); the keys are in [dm/games/README.md](dm/games/README.md) |

## Setting up

- **Python 3.14** with the modules in `.github/requirements/tools.txt`, in a venv: `python3 -m venv <dir> && <dir>/bin/pip install -r .github/requirements/tools.txt`.
  The system Python lacks them, and a tool run with it stops at its first import.
- **The Android SDK** with the NDK, CMake 3.22 and build-tools, a JDK and adb.
- **A SPIRV-Tools newer than the NDK's** on PATH (Homebrew's or Ubuntu's `spirv-tools`) for the shader post-pass on a computer and its tests: the NDK's spirv-opt (v2022.4)
  lacks `--preserve-interface`, so the post-pass takes it only for spirv-val and spirv-as.
- **.NET 10** for the shader translator (the prebuilt `dm/gfx/tools/dmsh_xlate_bin/dmsh_xlate`, whose fingerprints are in `dm/gfx/tools/dmsh_chain.lock`) and the
  extractor (`dm/tools/nx_extract`, built on first use).
- **Your own copy of the game** as a `.nup`, kept outside the repository. Nothing from the game or from Nintendo may enter the repository: no game files, keys,
  extracted data or screenshots.

## Building

- **The host:** `cmake -G Ninja -S dm/android -B <build dir> -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a
  -DANDROID_PLATFORM=android-29 -DGAME=0400486024DEC000`, then `ninja -C <build dir> dmhost_app nxloader ocn_cdsp_on`.
- **The app:** [Building the app](docs/android.md#building-the-app). `scripts/build_android_from_nsp.py <folder with your .nup>` builds the app and, on a computer,
  the game's files the phone would otherwise prepare itself.

## Testing

- **Tool tests:** `cd dm/tools/tests && python3 -m unittest <module>`, each module on its own, with the venv's Python.
- **Host and graphics unit tests** (on a Mac): `make -C dm/host/tests GAME=0400486024DEC000 run`, `make -C dm/gfx/tests GAME=0400486024DEC000 run` and
  `make -C dm/gfx/tex/tests run`. `make -C dm/host/tests GAME=0400486024DEC000 asan tsan-threads` runs them under the sanitizers; exceptions are listed in `dm/sanitizers`.
- **Fuzzing:** the parsers of the files a player brings have harnesses, `dm/tools/fuzz/fuzz_<parser>.py --time 300`; a finding goes into `dm/tools/fuzz/corpus`.
- **CI** (`.github/workflows/android.yml`, on every pull request) builds the host with the NDK and runs the tool tests that need neither the game, a Mac nor a phone.
- **On a phone:** install the APK with `adb install`; `files/env.txt` holds a run's switches, and `files/log.txt` and `adb logcat -s OcarinaNative` the log
  ([Logs and diagnostics](docs/android.md#logs-and-diagnostics)).

A change says where in the game it was run, for how long and with what result (frame times, the overlay's numbers), with the launcher settings it ran with, the
device, its GPU driver and its Android version, and what was not run.

## What a change keeps

- **Fix the cause, not the symptom.** Find the faulting instruction, the value that went wrong and who wrote it, or the Horizon, NVN, Vulkan or Android rule the
  host gets wrong, and fix it there. A stub, a skipped call, a clamp, a retry or a longer timeout is a workaround: only when the cause lies where it cannot be
  fixed (the game's own code, a driver), and said so in the comment.
- **General before special.** A rule that follows the platform's semantics or what the binary shows comes before a profile key, a rewriter cut or a build-ID gate.
  The game's values go in its profile, not in the code. Fixed addresses run only on the build they were found in.
- **The game as made.** A setting may change how the game is drawn or paced, never what is in it.
- **No regressions.** A default never gets worse; a gain that costs something elsewhere becomes a setting, off by default.
- **No prebuilt drivers, and none of Qualcomm's:** the app carries only the Turnip it builds from Mesa's source (`dm/third_party/turnip`); players bring any other.
- **English everywhere.** A log line that says something is wrong or unimplemented starts with `[RED] `.
- **Commits** open with `area/component: summary`, then prose wrapped at about 72 columns.

## Where it comes from

Ocarina Native began as [droidplay-core](https://github.com/enjoyerofslop/droidplay-core), the Android port of [nxnative](https://github.com/seedds/nxnative),
and has gone its own way since: the other games, the Mac and iOS players and the desktop apps are gone, so neither is merged any more. A fix there is read and
written here. Their code keeps its MIT license ([LICENSE](LICENSE)); third-party code keeps its own (`dm/third_party`).
