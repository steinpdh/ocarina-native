# Ocarina Native on Android

The [README](../README.md) has the short path: pick your `.nup`, let the phone prepare the game, press Play. This page has the rest: every screen of the app, the
settings, the NPU, another graphics driver, saves, logs, and building the app.

The app is **Ocarina Native**, package `dev.ocarinanative`. Its files on the phone are in `Android/data/dev.ocarinanative/files/` (the log, `env.txt`, the game's
folder `games/0400486024DEC000/`, the Prepare's reports); its save, the shaders' cache and the Prepare's work are in its own storage, which only the app reads.

## The launcher

- **No game yet:** the launcher says so and offers **Pick your game's .nup**, which opens Android's file picker ([Preparing the game](#preparing-the-game)).
- **The game:** its card shows its name and the space it takes. Tapping it opens its screen: the settings, grouped into Game, NPU, GPU driver and Controls, then **Play**, the
  save rows and **Remove game**. Lines like `DM_RENDER_ROWS=720` in `files/env.txt` win over the screen (those settings show greyed out): they are for tests.
- **While the game runs**, **Play** on its screen goes back to it.
- **Under the game's name**, the screen says whether this device is **Supported** (the AYN Odin 3 and Odin 3 Portal: tested, their defaults measured there,
  each release checked there against the last), **Experimental** (AYN's Snapdragon 8 Gen 2 handhelds, the Odin 2, Odin 2 Mini, Odin 2 Portal and Thor: the
  game runs, slower, on defaults of their own) or **Not tested** (it may still play). A tap gives the details.

## Preparing the game

The phone makes from your `.nup` what the game needs on Android: an index of the game's files in the `.nup` (the game reads them from it, so it is not copied),
the game's code rewritten for Android, its 42,848 shaders split out and translated for Vulkan, the parts of its upscaler network for the NPU, the shaders' pack,
and the launcher's files. It runs the same tools as a computer would, and makes the same files byte for byte ([dm/android/ondevice](../dm/android/ondevice/README.md)).

- **Its screen** lists the seven steps, the one running with its count and the time so far, and **Pause** or **Go on**. Rewriting the game's code counts in
  percent: its three parts run at once, and the main one (about 2 minutes on an Odin 3) says how far each of its stages is. A notification follows it while you use
  other apps. On an Odin 3 it takes about 40 minutes, most of it the shaders' translation; the phone gets warm meanwhile.
- **Pause, or leave:** each step is kept when done, and the translation keeps every shader it made, so a Prepare paused or stopped goes on from where it was.
- **Keep the `.nup` where it is.** The game reads its files from it at every start. If it was moved or deleted, **Play** says so and asks you to pick it again.
- **After an app update** whose packing tools changed, the app prepares the game again before it lists it, since the new app may need other code or shaders.
  That Prepare keeps the shaders it can and takes a few minutes (3.4 minutes on an Odin 3, 4.8 on an Odin 2 Portal).
- **Space:** about 10 GB besides the `.nup` while it runs; once the game is ready, its work is deleted, and about 4 GB stay (most of it the shaders' pack).
- `prepare.log` and `status.json` in `files/prepare/0400486024DEC000/` say what it did, for a report.

## The first start

The game's first start compiles its shaders for the phone's graphics driver into the driver's cache: 13,792 pipelines, the ones the game uses most, listed in its
profile. That runs before the game starts, on the game's start screen: "Preparing the game for this phone's GPU", with a bar, the count, the minutes so far and an
estimate. About 14 minutes on an Odin 3 and about 25 on a Snapdragon 8 Gen 2 with the built-in Turnip, the CPU at its limit meanwhile. You can leave and come back: what is done is kept, and it goes on from there. Then the game
plays without stopping to compile, and later starts take a few seconds. It happens again after another graphics driver is chosen, and after some app updates.

**Play now** on that screen (A, Start or a tap) starts the game at once: the rest compiles beside play, as it did before 2026-12-16, on half the CPU's cores at
a background priority. The game then stops for a moment at places it reaches before their shaders are done, and the phone stays warmer until the list is through
(about 18 minutes beside play on an Odin 3). The performance overlay's PREP row shows how far it is.
Why it runs before the game, and what it measured: the entry.

## Settings

The settings screen says what each setting does and what it costs. The defaults are the ones a new player starts with; a setting you change is kept, also when
a later app has other defaults, and **Reset to tested defaults** goes back to them. The in-game menu changes most of them while the game runs ([In the game](#in-the-game)).

**Changing settings while the game runs:** **Launcher** in the in-game menu leaves the game running behind the launcher. A setting changed there reaches the game
when you go back to it (Play or Resume), as the in-game menu would set it: the 3D resolution, the frame rate, the upscaler, the game's sharpening, anti-aliasing, the performance
overlay, the NPU, the GPU clock, the fast CPU cores and the face buttons. The game reads the shadow resolution, the language, the GPU driver and the rumble only at
its start: when one of those changed, Play asks whether to restart the game (progress since the last save is lost) or go back to it without them.

- **3D resolution:** the size the 3D scene is drawn at, before the game's upscaler takes it to the screen's 1080 rows. **1440 x 810** is the game's own handheld
  size (Original, the default); 1707 x 960 is sharper and slower; 1280 x 720 and 960 x 540 are faster and softer. **Dynamic** walks the game's own eight
  handheld sizes, 810 down to 480 rows, frame by frame, to hold the frame rate.
- **Frame rate:** **30 fps** by default: every frame shown for the same time. The other fixed rates are those the screen's refresh shows evenly (60, 40, 30, 24 and
  20 on a 120 Hz screen); a screen that shows 30 unevenly (144 Hz) starts at the nearest rate it lists. **Unlocked** shows each frame as soon as it is ready.
- **Shadow quality:** the size of the sun's shadow maps. **Medium**, the default, draws them 1600 px a side, as a docked Switch 2; **Low** 1000 px, its handheld
  size, with thin shadows that change shape as the camera moves; **High** 3072 px, the sharpest. Measured on an Odin 3, Low and Medium cost the same GPU time, and
  High about 0.3 ms more at the castle.
- **Upscaler** and **Anti-aliasing:** the game's own upscaler network by default, as on the Switch 2; Bicubic, Snapdragon GSR, AMD FSR 1 and ScaleForce are faster scales.
  ScaleForce draws edges crisply without sharpening the rest, so the steps of the 3D picture's edges show too. Original + FXAA smooths edges after the upscaler.
- **Game's sharpening:** the game's own upscaler ends with a sharpening step. 100 % (the default) is as the game made it; less makes the picture softer, without the thin bright and
  dark rims sharpening leaves along edges, and 0 % turns it off. It has no effect with the other upscalers, which take the whole network's place.
- **Performance overlay:** off by default; Frame rate shows the frame rate alone, Full adds a frame-time graph, the GPU's time and clock, the CPU, the temperature,
  the battery, the memory and the graphics driver with its version. **Overlay transparency** lets the game show through its background: 0 % (the default) a solid block, 100 % the numbers alone,
  with a dark halo that keeps them readable.
- **Keep the GPU clock up** (Adreno): off by default, the GPU's clock left to the phone. On holds it at its highest clock: faster in some places, warmer, more battery.
- **Fast CPU cores for rendering** (phones whose cores differ in speed): on by default. The game's two rendering threads run on the fastest cores: about 5 % more
  frames on an Odin 3, for about a fifth more power. Off keeps the phone cooler.
- **Game language:** the language of the game's text, one of the 15 the game has; American English by default.
- **Start with the game:** off by default. On, a tap on the app's icon starts the game at once with the settings as they are, and closing the game goes back to the home screen. What
  Play would ask first (a first start's shaders, a missing `.nup`) is still asked. The launcher is one step away: **Launcher** in the in-game menu, or hold the app's icon and tap
  **Settings**. When the game ended within a minute of its last start, the launcher stays open once, so a setting it cannot start with can be changed back.
- **Controls:** the controller's face buttons by position (an Xbox-style controller), by label (one with Nintendo's letters) or **Custom**, each button on its own; and rumble and its
  strength. Custom starts from the buttons as they were, and choosing a button for one gives its old one to the button that had it, so just X and Y swapped is one choice.
  The Odin 2s start by position, the Thor by label.
- **On AYN's Snapdragon 8 Gen 2 handhelds** a new game starts at 1280 x 720 with AMD FSR 1, FXAA and the frame rate unlocked, on the built-in Turnip driver
  ([Another graphics driver](#another-graphics-driver)): the game's upscaler network takes a larger share of that GPU's frame. In Hyrule Field that is about
  24 fps; the game's upscaler with its middle on the NPU, at 960 x 540, about the same and sharper.

Not offered (2026-12-16): **Fewer plants**, which left out the forest's ferns, flowers and tree canopies (nothing may take from the game as it
was made); **Game timing**, which held the music to the game's frames for Mario Wonder's music-timed levels and only adds silent gaps in Ocarina of Time; **CPU/GPU
AutoTDP**, kept in the code for a fresh look later; and the touch controls' size, inset and height, kept in the code for phones without built-in controllers.

### Settings in env.txt

A line in `files/env.txt` sets a setting from the file: the game's screen shows it greyed out, and the file wins over the screen and the game's defaults
([Logs and diagnostics](#logs-and-diagnostics)). The game reads the file at its start. The settings' variables:

| Setting | Variable | Values |
|---|---|---|
| 3D resolution | `DM_RENDER_ROWS` | the scene's rows: `960`, `810` (the game's own), `720`, `540`, or any other for tests; `dynamic` the game's own eight sizes, 810 to 480 rows |
| Frame rate | `DM_FPS_CAP` | a rate in fps (`60`, `40`, `30`, `24`, `20`), `0` unlocked; both on the unlocked frame step, `DM_FPS_UNLOCK=1`, which the game's defaults set |
| Shadow quality | `DM_SHADOW_TIER` | `0` Low, `1` Medium, `2` High |
| Upscaler | `DM_VK_UPSCALER` | `game`, `bicubic`, `sgsr`, `fsr`, `scaleforce` |
| Game's sharpening | `DM_VK_UPSCALER_GAME_SHARP` | `0` to `1`, the share of the game's own |
| Anti-aliasing | `DM_ANTIALIAS` | `game`, `fxaa` |
| Performance overlay | `DM_HUD` | `0` off, `fps` the frame rate alone, `1` full |
| Overlay transparency | `DM_HUD_TRANSPARENCY` | `0` to `1` |
| Game language | `DM_LANG` | a language code the game has, such as `ja` (the row shows only for a game with more than one) |
| Keep the GPU clock up (Adreno) | `DM_VK_GPU_FLOOR` | `100` the highest clock, `0` off; `2` to `99` a floor at that share of it on a GPU whose GMU takes one |
| Fast CPU cores for rendering | `DM_FAST_CORES` | `1`, `0` |
| Game's upscaler on the NPU | `DM_VK_NPU` | `npu`, `0`; `gpu` runs the network's three parts on the GPU, a check of the split |
| GPU driver | `DM_VK_DRIVER` | a driver file in `files/`, for tests ([Another graphics driver](#another-graphics-driver)) |
| Controller face buttons | `DM_PAD_ABXY` | `position`, `label`, or the game's buttons for the controller's A, B, X and Y as four letters (`BAYX` is by position, `ABXY` by label, `BAXY` by position with X and Y swapped) |
| Game rumble | `DM_RUMBLE` | `1`, `0` |
| Rumble strength | `DM_RUMBLE_GAIN` | `0` to `3` |

The rows that are not offered still take their variables here: `DM_AUDIO_PACE=game` (Game timing), `DM_AUTOTDP=1`
(AutoTDP, on AYN handhelds), and `DM_PAD_SCALE` (`0.6` to `1.4`), `DM_PAD_INSET` and `DM_PAD_RAISE` (`0` to `1`) for the touch controls. The game's own defaults,
with why each is set, are in its profile's `android_defaults.txt` (`dm/games/0400486024DEC000/`); the others are test and diagnostic switches, each read where the code names it. Fewer plants' switch, `DM_VK_MESH_LEAVE_OUT`, went from the code too.

## The NPU

On a phone with a Snapdragon 8 Elite or 8 Gen 2, the NPU can do the matrix work of the game's upscaler network instead of the GPU: the same picture (it differs
only in half-precision rounding), with 2 to 2.5 ms of the GPU's time a frame freed for the rest of the game. On an Odin 3: Zora's Fountain 24 to 29 fps, Hyrule Field
29 to 33, at every 3D resolution. On an Odin 2 Portal at 960 x 540: Hyrule Field 24.5 fps, against 20.2 with the network on the GPU alone. Some
handhelds' NPUs make errors, which show as white dots all over the picture. So the first start with the NPU on checks it before the game, once, in about two
seconds: a calculation of the network's kind and size, against the exact result. An NPU that does not pass is not used, the game's upscaler runs on the GPU, and the
NPU section says so; turning the NPU off and on there has it checked again, as an update of the phone's system does. On a Snapdragon 8 Gen 2 each size of the network
is also checked against the GPU's own result the first time it runs in a session, and the NPU is offered only with the game's upscaler chosen (its default there is
AMD FSR 1). It needs:

1. **Two runtimes the app may not carry:** Microsoft's ONNX Runtime 1.21.0 (MIT) and Qualcomm's AI runtime 2.53.0 (Qualcomm's AI Stack License). The app
   downloads them from Maven Central into its own storage (91 MB, about 140 MB on the phone) and checks each file against the checksum it was built with. The
   button that starts the download says that tapping it accepts Qualcomm's license; **Read the license** beside it shows the license from Qualcomm's archive
   itself, fetched alone (about 200 KB) and checked against the checksum the app was built with, the same text the download installs. Nothing else is sent or
   received. Once installed, **Qualcomm's license** shows it again, and **Remove…** deletes the runtimes.
2. **The toggle** Game's upscaler on the NPU, which shows once the runtimes are there.
3. **On an AYN Odin 3 or Snapdragon 8 Gen 2 handheld, the NPU switched on:** its bootloader leaves the NPU off at every start. The app switches it on until the
   next restart with a small kernel module of its own (7 KB, in the app, a build for each of the two kernels), loaded as root through AYN's root helper (the one OdinHub uses). The module changes nothing a restart keeps, and
   on another phone or kernel it refuses to load. After a restart the app does it again when you press Play. **Stop…** takes your word back.

**The first Play offers all of it at once** on a phone that can run it: **Accept and set up** accepts Qualcomm's license, opens the game's NPU section and starts
the download there; once installed, the toggle goes on and, on an AYN handheld, the NPU is switched on. **Not now** starts the game, and the NPU section keeps it for later. The
app asks once. Without the runtimes, or with the NPU off, the game's upscaler runs on the GPU.

## Another graphics driver

On a phone with an Adreno GPU, the game can run on a Vulkan driver you bring instead of the phone's own, as in Switch emulators. The game's screen has a **GPU
driver** section: **Add…** takes a driver package as downloaded, an AdrenoTools `.zip` with a `meta.json` and the driver's libraries, such as those of
StevenMXZ's [Adreno-Tools-Drivers](https://github.com/StevenMXZ/Adreno-Tools-Drivers/releases) (Qualcomm's drivers repacked from newer phones' firmware, and
Turnip builds). The **GPU driver** choice then lists each package beside **The phone's own**, with its last start; **Remove…** deletes a package, the shaders'
cache made with it and its start record. Only `meta.json` and 64-bit ARM `.so` files are taken from a package.

The app carries one driver of its own, **Turnip (built in)**: Mesa's open-source Vulkan driver for Adreno GPUs, built from one commit of Mesa's source with four
small patches ([dm/third_party/turnip](../dm/third_party/turnip/README.md)); the GPU driver section shows its licenses. It is the default on AYN's Snapdragon
8 Gen 2 handhelds, where Qualcomm's driver gives each pipeline that spills registers a scratch block of its own and runs out of memory as the game enters Hyrule
Field, and it is offered on that chip alone. Besides it, the app carries only what loads a driver (libadrenotools, and a hook that lets a Qualcomm driver built for
Android 16 run on Android 15).

- **Each driver has its own shaders' cache**, so the first start on a new driver compiles the game's shaders again ([The first start](#the-first-start)).
- **A driver that can't run** gets a `[RED] [vk] DM_VK_DRIVER …` line in the log saying why, and the game runs on the phone's driver. When a start with the driver
  crashes in its code, loses the GPU or ends in its first 30 seconds, the next start runs on the phone's driver once, and its start screen says why.
- **On an Odin 3 on Android 15**, Qualcomm's 512.891.17 from StevenMXZ's repository needs 4 to 8 % less of the GPU than the phone's own 512.800.72 in Hyrule Field,
  Kakariko, the Deku Tree and at Zora's Fountain, and about the same in Castle Town's market (2026-12-24, 810 rows, the frame rate unlocked). With it, an unlocked frame rate steps down to the next
  even one when it only just misses its own (40 fps in Kakariko instead of 54 uneven ones). Pictures can flash while the screen is recorded with it; none did
  otherwise. Turnip Gen8 V41 ran well below the phone's own driver (2026-12-15).
- For tests, `DM_VK_DRIVER=<file>.so` in `env.txt` names a driver file in `files/` instead.

## In the game

- **Touch controls** are drawn over the picture; touches no control takes go to the game's touch screen. A physical controller works as player 1 and hides them;
  rumble goes to the controller or the phone. Where the game aims by motion (its Motion-control aiming option), tilting the phone aims.
- **Back** (the controller's or the phone's), or a controller's Mode or Menu key where Android passes it on, slides the in-game menu in from the right. The game
  keeps running under it and takes no input. Its choices apply at once and are kept for the next start: the 3D resolution, the upscaler, the game's sharpening, anti-aliasing, the
  performance overlay and its transparency, the frame rate, the NPU, the GPU clock, the fast CPU cores and the controller's face buttons. **Export or import the save** opens the game's screen in the
  launcher, **Launcher** goes there while the game keeps running behind it, and **Close game** ends the game after asking once: progress since the last save is lost.

## Saves

The save stays in the app's own storage (`saves/0400486024DEC000`), so updating the app keeps it. Uninstalling the app deletes it, so export it first. At the
bottom of the game's screen, under **Save**:

- **Export save** writes the save as a zip wherever you pick: Downloads, a cloud drive, an SD card. Inside, `saves/0400486024DEC000/` is the save as the game sees
  it. For an emulator, copy the files inside that folder into its save folder for the game.
- **Import save** takes a save from a zip or a folder you pick and puts it in place of the game's save. It recognises an export or backup from this app (or
  DroidPlay); a yuzu-family emulator's save folder (yuzu, Citron, Eden, Sudachi…: `nand/user/save/0000000000000000/<user>/<title ID>/`) and Ryujinx's
  (`bis/user/save/<number>/`), the game's folder or one higher up; JKSV, EdiZon and Checkpoint backups; and any folder that is the save itself. It shows what it
  found and asks first, and warns when the files look like another game's. RAR and 7z archives, and zips Windows packed with Deflate64, can't be opened on a
  phone: unpack them first, then import the folder. Play the game once before importing, until it saves: the import then checks the new files against that save.
- **Earlier saves** puts back a save kept before an import, or one from **Back up saves** (the game's Save section). Before an import, the game's save is kept in
  `files/backups/<time>-0400486024DEC000/`. A save from a later version of the game than 1.1.1 may not load.

## Removing the game

**Remove game**, at the bottom of the game's screen, deletes the prepared game from the phone after saying how much space that frees: its folder (code, shaders)
and its shaders' cache. The `.nup` stays where it is, and so do the save and the settings. To play again, pick the `.nup` again: the phone prepares the game anew.

## Free space

- **On the phone:** about 10 GB besides the `.nup` while the game is prepared, about 4 GB once it is ready, and about half a gigabyte for the shaders' cache after
  the first start (each graphics driver has its own).
- **On a computer that packs a game** ([Building the app](#building-the-app)): the build keeps its files in a `<title ID>_build` folder beside the game's: the
  extracted game (its RomFS image is as large as the game), the game's shaders as one package and the shaders translated for Vulkan. The translated shaders take
  about 7 times the package's size, and the translation needs about 12 times it for a while. Ocarina of Time's 42,848 shaders: a 0.54 GB package, 3.7 GB
  translated, about 8.6 GB needed free while they translate, on top of the extracted game. The build checks the drive before it translates, and stops with
  `[RED] spv_build: not enough free space to translate … shaders` when it can't hold them; the shaders translated so far are kept.

## Logs and diagnostics

- **The log** is `files/log.txt` (each line timed from the start; the start before is kept as `log.prev.txt`), and logcat's tag is `OcarinaNative`
  (`adb logcat -s OcarinaNative`). Lines starting with `[RED]` name something missing or wrong.
  Every start also writes `files/games/0400486024DEC000/vk_start.txt`: the driver and GPU it ran on, and the pipelines the driver refused.
- **`env.txt`** in `files/` holds switches for tests, `KEY=VALUE` a line (`#` comments). They win over the settings screen. The settings' own switches are the names in the game folder's `launcher.txt`; the others are read where the code names them.
- **Asking the running game:** these files in `files/` are checked every 30 frames and removed when taken (`adb shell touch <path>` makes one):
  - `shot_now`: the next frame as a PNG in `dump/`.
  - `threads_now`: every game thread's state, what it waits on and its backtrace, in the log (for a game that stops moving on).
  - `dump_now`: every render target of one frame, after each pass, in `dump/`, with each draw's state in the log. It takes several gigabytes of memory: on an
    Odin 3 Portal it once had the game ended for memory.

## Building the app

[Releases](https://github.com/steinpdh/ocarina-native/releases) carry the APK, signed with the project's release key. To build it yourself: the app is built on a computer, a Mac so far, from this repository and your own copy of the game: the game's host is built against its
code, and the Mac's tools are the ones the phone runs. What it needs: the Android SDK with an NDK, CMake 3.22 and build-tools, the .NET SDK 10, a JDK, adb, and a
Python with lz4, capstone, fonttools and zbic (`scripts/build_android_from_nsp.py --check` lists what is missing).

1. **The host and the app:** `python scripts/build_android_from_nsp.py <folder with the .nup> --no-push` rewrites the game's code, translates its shaders,
   builds the host and packs an APK, signed with a key made on first use (`~/.android/`); every later build must use the same key to update the app. A release is signed again with the release key (`apksigner sign --ks <release key> --out <release APK> <built APK>`, which asks for its password), so a released app updates only from another release. Without
   `--no-push` it also installs the app and copies the game to a phone over adb: the Mac's way to prepare it, for development.
2. **The parts that prepare the game on the phone:** Python for Android, the translator as a library, SPIRV-Tools, Capstone, the decoders and the fonts, each
   built by a script in `dm/android/ondevice`, then staged by `stage_pack.py` into the build's data folder (`<data>/pack`); the next APK carries them
   ([the tools](../dm/android/ondevice/README.md#tools-here)). With them, the APK prepares the game from a `.nup` itself.
3. **Later builds:** `python scripts/build_android_from_nsp.py --apk-only` builds the app again from this checkout and installs it, without game files, once
   the host was built.

Setting up, building and testing are in [CONTRIBUTING.md](../CONTRIBUTING.md). An untracked `local.env` can hold the paths (the work folder beside the `.nup`,
the Python, the signing key, a test package such as `dev.ocarinanative.debug`). The host's internals are in
[dm/android](../dm/android/README.md).

## What the app does not use

This repository forks [nxnative](https://github.com/seedds/nxnative) (the Mac and the iPhone, on Metal) and
[droidplay-core](https://github.com/enjoyerofslop/droidplay-core) (its port to Android for many games, with desktop apps). Their other games, their Mac and iOS
players and their desktop apps were removed here on 2026-12-16; their guides are upstream
([droidplay-core's Android page](https://github.com/enjoyerofslop/droidplay-core/blob/main/docs/android.md), [nxnative's docs](https://github.com/seedds/nxnative/tree/main/docs)).
