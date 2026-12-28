# dm/android — the host on Android

Ocarina Native's game code runs natively on an Android handheld: the rewriter, host and NVN interface layer of nxnative, built for Android (bionic, arm64-v8a)
with stand-ins for the Darwin interfaces they call. The Vulkan NVN replay draws (shaders translated to SPIR-V when the game is prepared) and runs compute and
transform feedback. One game, one app: the player brings their own Ocarina of Time `.nup`, and the app's Prepare makes everything else on the phone
(`tools/phone_pack.py`, [ondevice/README.md](ondevice/README.md)); `scripts/build_android_from_nsp.py` is the developer's way to the same files from a Mac.

## Status

| Part | State |
|---|---|
| Rewriter | `DM_TARGET=android dm/tools/patch_nso.py`: guest thread slots through x18 (below); the outputs carry `# TARGET android` and the loader refuses a module rewritten for the other target |
| Host | All of `dm/host` builds unchanged in logic: Darwin interfaces come from `compat/` (force-included `dm_android.h` and headers named as Apple's) and `plat_android.c` |
| Audio and movies | AudioToolbox's output AudioUnit on AAudio (`coreaudio_aaudio.c`); a stream whose data callbacks ask for more than 5 ms is fed by a 5 ms pacer through a ring (`au_pace.h`, Android: a device that asks for 20 ms at once), and a callback the ring cannot fill takes the rest from the game's queue (a late data callback or pacer tick); `DM_AUDIO_DUMP` writes each stream's device side (`au_dump.h`). Movies' AV1 on MediaCodec (`av1_android.c`), its pictures through an AImageReader (YUV 4:2:0 with plane strides); no H.264 or AAC decoder (`apple_stubs.c`: the game's movies are AV1 alone) |
| Graphics | `gfx_vk.c`, the NVN replay on Vulkan, stage 1: textures (one image per serial; packaged and CPU-written textures deswizzled and uploaded, re-uploaded after writes through the dirty-page tracker; BC decoded on the CPU with `dm/third_party/bcdec` where the GPU lacks BC), buffer/texture copies, CPU texel reads, render-target and texture clears (full ones), presents to the window. Draws (`gfx_vk_draw.inc`, stage 2): the shaders translated when the game is packed (below), one descriptor set per stage, pipelines cached by their state, render passes on the bound targets, vertex / index / uniform / storage data copied from guest memory per draw, NVN's driver constant banks made from the bound state, textures and samplers resolved through the pools the game registers. Compute dispatches (direct and indirect; c0 + 0x200 the group counts, + 0x210 the uniform buffer table). Indirect and multi-draw-indirect draws (the arguments read on the CPU once earlier GPU writes have landed). Images (storage images in the format the shader declares, the textures made mutable for it; buffer images as storage texel buffers), buffer textures (uniform texel buffers over copies; in a 2D slot read by wrapped 1D fetches, or with its handle in a uniform buffer, an image of 16,384-texel rows uploaded from guest memory, as the Mac's row wrap: `tbuf_rows.h`), multisample textures, with stand-ins of the right kind for unbound slots (a draw whose binding cannot be valid is skipped, never bound wrong). Textures shared by storage as `nvn_mtl.m` shares them (pool, offset and description: a render target made anew on another object each frame, or read through another object, is the same image); texture views in their own format (the images of uncompressed colour formats are mutable); whole texture arrays; vertex streams stepping per N instances (`VK_EXT_vertex_attribute_divisor`, or the KHR one, from instance 0 where its driver cannot start past it); vertex attributes matched to the shader's input types (res.json `vin`; integer-only inputs translated again as uint, as `dmsh_build.py` does): a format of another kind, or one the GPU takes as no vertex format (all scaled ones on the Adreno 619: `tests/t_vkfmt.c`), becomes on the CPU the 32-bit registers Maxwell's fetch would give, in a binding of its own; CPU-written linear textures (LINEAR, LINEAR_RENDER_TARGET: a game's glyph cache) uploaded from guest memory and again after CPU writes. Clears limited by the scissor (`vkCmdClearAttachments`) and with a channel or stencil mask (a draw: `shaders/clear.*`). Submissions are asynchronous: chunks of commands with their own staging, arena, descriptor pools and write-backs, completed in order by a thread that writes back to guest memory only the bytes the GPU changed, then signals events and the NVN fence. Not done: tessellation (the Mac / iOS backend has none either: `SetPatchSize` is not even recorded, and the Adreno binds only 4 descriptor sets) Transform feedback without `VK_EXT_transform_feedback` (the Adreno 619 has none): a vertex shader with a feedback layout gets a `.tf.spv` variant that stores its captured outputs into storage buffers, drawn as points with rasterization off and copied back to the game's buffers (the limits of `nvn_mtl.m` tf_draw: not indexed, instanced, fans or quads); rasterizer discard draws nothing else |
| Shaders | `tools/spv_build.py`: the package `dm/gfx/tools/shader_split.py` makes (as for iOS) translated by the repository's `dmsh_xlate` to Vulkan SPIR-V, then `tools/spv_android.py` (pure Python, in one process per CPU, or `spv_build.py -j N`; each shader's files are those one process makes): a descriptor set per stage, fragment shader interlock removed, a `.z.spv` variant of each vertex shader for NVN's -1..1 depth. The app reads them from `game/spv` (`DM_SPV_DIR`), or from `spv.pack` beside it when it is there: a launcher install copies the folder as that one file (`build_android_from_nsp.py pack_spv_store`, read by `spv_pack.h`), since every new file adb's shell makes in a folder through the phone's shared-storage FUSE daemon costs more the more the folder holds (30 ms each into a folder of 48,000 on the Odin3 Portal), and Ocarina of Time's 103,567 shader files never finished copying. A translation that left nothing to do leaves a stamp in the output folder (`spv_build.py` `STAMP`), so the next build skips checking each shader again (11.5 minutes for 42,848 on a USB hard disk). Vertex shaders whose inputs are only used as integers are translated again with those inputs uint (`int_inputs` on the SPIR-V). Each constant buffer's extent, the bytes the shader can read of it, goes into res.json (`cbufs[].ext`, `cb_extents`: computed indices too, a loop's counter run through its trip count). Then a vertex shader's position can read the constant buffer rows it is made of through a run-time index (`pos_rows`), behind a specialization constant the replay sets on Qualcomm's Adreno 7xx driver for the vertex shaders a game's profile names (`vk_pos_rows`, `gfx_vk_posrows.inc`): that driver's binning copy of FF's flame shader lost those rows. Outputs carry the Android chain version (`android` in res.json); older ones are translated again, except chain 3's, which only lacked the extents and get them from their SPIR-V. Two-part vertex shaders (VertexA + VertexB) are merged first, as `dmsh_build.py` does; compute shaders without facts take their thread group from the control section |
| Front end | `front_android.c`: `GameActivity` (a NativeActivity that keeps the system bars off the screen), Vulkan window with a status screen (black while the game loads: the compile before the game, the self test and a crash show words), a physical controller as player 1, lifecycle, log to logcat (tag `DroidPlay`) and `files/log.txt`, each line there after the seconds since the app's start (`[  83.712] `; `DM_LOG_TIME=0`: without), and every start's log kept as `files/logs/<date>-<time>.txt`, the newest 30. The performance overlay (`DM_HUD=1`, the settings screen's Performance overlay; `java/org/nxnative/android/Hud.java`, laid out as peanuts-native's overlay table, with its `FrameStats`, `SocZones` and `SocTemp` in `java/org/nxnative/android/hud/`) is drawn into a bitmap twice a second and blended by the present over each image it shows (`front_android.c` `hud_draw`, its background as transparent as `DM_HUD_TRANSPARENCY`), not shown as an Android view over the game, which cost a GPU-bound game frames in peanuts-native. The Java side (`java/`, in the APK's `classes.dex`): the virtual gamepad (hidden while a controller is connected; shaking the phone shakes the controller), drawn in a PopupWindow over the activity. Game vibration (`haptics_android.c`): player 1's motors on the controller's vibrator, else the phone's, as a game vibration (`USAGE_GAME`), its level changed at most once in 40 ms except for an onset, a hit or a stop (`rumble_rule.h`: each new vibration restarts the motor); `DM_RUMBLE` / `DM_RUMBLE_GAIN`. The phone's accelerometer and gyroscope (`motion_android.c`) drive player 1's six-axis sensor in the picture's frame while the game reads it (`DM_PHONE_MOTION`, `DM_MOTION`). The driver's pipeline cache is kept in the app's files (`DM_PIPELINE_CACHE`), written when the app pauses |
| Packing | On the phone: the launcher's Prepare (`tools/phone_pack.py prepare`, run by `PackService.java`) from the player's `.nup`. On a Mac: `scripts/build_android_from_nsp.py`, the same files made there and pushed over adb |

Played on an AYN Odin 3 and an Odin3 Portal (Qualcomm's Adreno 830 and its own driver); the host unit tests below pass over adb.

## The launcher

The app's launcher (`java/org/nxnative/android/Launcher.java`) shows the game once its files are in `Android/data/<package>/files/games/<title ID>/` (name
and version from their `control.nacp`), and the Prepare screen until then; a tap opens the game's settings screen, and Play starts it. The app's icon
is the adaptive icon in `apk/res` (a cartoon ocarina on cream, with a one-colour layer for themed icons and the notifications), which `tools/build_apk.py` links
unless `--icon` names another; the game shows the same ocarina in its cover frame, whether or not its `.nup` carries an icon.

- **The host.** The game's host is `lib/arm64-v8a/libdmhost_<title ID>.so`. The NativeActivity's library is `libnxloader.so` (`loader.c`): it reads the intent
  extra `game` (the title ID) and forwards `ANativeActivity_onCreate` to the game's host. At start the host logs `versions: the app <versionName>, this game's host
  <commit (version)>`, with `: one build` when they match (`app_version.h`). On a Snapdragon 8 Gen 2 the loader starts a host of that chip's own instead,
  `libdmhost8g2_<title ID>.so`, built from this source with a patch over it ([gen2](gen2/README.md)); every other phone's host has nothing of it in.
- **A process of its own.** The game runs in `:game` (`apk/AndroidManifest.xml`): a host is loaded once per process, so a start ends what is left of an earlier one
  and starts a fresh process.
- **Per-game paths** (`front_android.c`): the game's files in `files/games/<id>/`, its settings in `files/games/<id>/launcher.txt` (and `env.txt`, for every game, in `files/`);
  in internal storage its save in `saves/<id>` (`DM_SAVE`; a device save beside it as `saves/<id>_device`) and the driver's pipeline cache in `cache/<id>/pipeline.cache`.
- **Backups.** **Back up saves** in the game's Save section (the app opens on the game's screen; a games list only when no game is prepared yet) backs every internal save up to `files/backups/<time>/` (xattrs, the guest names of case collisions, go to its `xattrs.tsv`: external
  storage does not keep them); a backup pushed to `files/backups/restore/` is copied back into internal storage at the next start, after a backup of what is there,
  a game at a time (a game the backup has no save of keeps its own).
- **A game's save in and out** (the settings screen's Save rows, `LauncherSaves.java`; the logic, plain Java that `dm/tools/tests/test_android_saves.py` runs on a JVM, in
  `Saves.java`). Export writes `saves/<id>/` (and `saves/<id>_device/`) as a ZIP laid out as a backup, through Android's file picker. Import takes a ZIP or a folder from the
  picker, staged in internal `files/import-staging/`, and finds the save in the layouts other tools write (a DroidPlay export or backup; yuzu and its successors,
  `nand/user/save/0000000000000000/<user>/<title ID>/`; Ryujinx, `bis/user/save/<save ID>/0/` with the title ID in `ExtraData0`; JKSV with `.nx_save_meta.bin`; EdiZon
  with `edizon_save_metadata.json`; Checkpoint's `0x<title ID> <name>/`), else takes the folder as the save itself, matched by file names against the game's save on the
  phone when there is one. It keeps the game's save as a backup (`files/backups/<time>-<id>/`) before swapping the new one in by renames through `<save>.swap`, the
  host's own convention (`plat_android.c`), and never while the game runs. Earlier saves lists the backups that hold the game's save, and puts one back the same way.
  A save from the computer (`build_android_from_nsp.py --import-save` / `--restore-backup`) is pushed to
  `files/import/<id>/`, opened to the app, and taken by the launcher when it comes to the front, through the same find, dialogs and swap (`LauncherSaves.incoming`).
  Only `user.*` extended attributes travel with a save: a backup's `security.selinux` rows name its own phone's labels.
- **Removing a game** (the settings screen's Remove game row, and a tap on a game the APK has no host for: `LauncherRemove.java`; the logic, plain Java that
  `dm/tools/tests/test_android_remove.py` runs on a JVM, in `Removal.java`). It deletes what the install put there: `files/games/<id>/` and the internal `cache/<id>/`. Saves,
  backups and the game's settings stay. The prompt gives the size first (added up off the UI thread) and offers Export save; the game is closed first, after asking.
  The folder is renamed to `games/.removing-<id>` before it is deleted, so the list skips a removal cut short, and the launcher finishes one at its next start.
  Links are deleted, not followed.
- **A driver package the player brings** (the settings screen's GPU driver section, `LauncherDriver.java`; its zip, ELF and folder checks are plain static Java that
  `dm/tools/tests/test_android_driver.py` runs on a JVM). **Add…** opens the system's file picker for a `.zip`. Only `meta.json` and the `.so` files are copied out, by
  their names alone (no folders), 512 MB at most in all, and the library that `meta.json` names must be a 64-bit ARM ELF. The package goes to
  `files/drivers/<vendor>-<name>/` on the external storage and is chosen (`DM_VK_DRIVER=drivers/<folder>/<library>` in the game's settings). **Remove…** deletes that
  folder, `vk_driver/<folder>/` (the host's copy) and the pipeline caches built for it (`cache/<id>/*.<folder>.*`) and its start record (`vk_driver_state/<folder>.*.json`), and goes back to the phone's own driver if it was the choice. No driver is in the APK
  ([why](../../docs/android.md#another-graphics-driver)).
- **Updates keep the saves.** Every APK is signed with the same key (`~/.android/ocarinanative-debug.jks`, `NXNATIVE_ANDROID_KEYSTORE`) and installed with `adb install -r`; the scripts never uninstall.

## Settings screen

The launcher's screens have the app's version in the lower left corner (`Launcher.screen`). The game's settings screen shows the app's ocarina, the game's name and the settings the host reads (`Launcher.java`, its `Setting`
rows): game language (`DM_LANG`, the game's own languages), 3D resolution (`DM_RENDER_ROWS`), frame rate (`DM_FPS_CAP`), shadow
quality (`DM_SHADOW_TIER`), upscaler, the game's own sharpening and anti-aliasing (`DM_VK_UPSCALER`, `DM_VK_UPSCALER_GAME_SHARP`, `DM_ANTIALIAS`), the performance overlay (`DM_HUD`: off, `fps` the frame rate alone, `1` all
of it; `Hud.java`, blended over the presented images at the top left, its background as transparent as `DM_HUD_TRANSPARENCY` asks), Keep the GPU clock up
(`DM_VK_GPU_FLOOR=100`, `gfx_vk_floor.inc`: a KGSL power constraint on the Vulkan device's own contexts, offered on a phone with `/dev/kgsl-3d0`), Fast CPU cores for
rendering (`DM_FAST_CORES=1`, `plat_android.c` with its rule `cpus_rule.h`: the replay and the recorder on the fastest CPUs, offered on a phone whose CPUs are not all as
fast), Start with the game (`SKIP_LAUNCHER`, the launcher's own and not in `launcher.txt`: `Launcher.skips`), the controller's face buttons (`DM_PAD_ABXY`: by position, by label, or
Custom, a map of four letters), and game rumble and its strength (`DM_RUMBLE`, `DM_RUMBLE_GAIN`). Kept in the code but not offered
(`AUTOTDP_ROW`, `TOUCH_ROWS`): CPU/GPU AutoTDP for AYN devices (`DM_AUTOTDP`, `autotdp.c`) and the touch controls' size, inset and height.

Defaults come from the game's `defaults.txt`: the language, and the switches the profile lists in `dm/games/<id>/android_defaults.txt` (KEY=VALUE per line), which
the host takes after `launcher.txt` without overriding it or `env.txt`. The host takes the profile's switches from its own library (`front_android.c` `env_profile`),
the launcher from `assets/profile/<title ID>.txt`, which `build_apk.py` `profile_text` reads out of that library (`Launcher.profileKeys`). Play writes the game's
`launcher.txt` and starts `GameActivity`, which reads it after `env.txt` without overriding it; a key `env.txt` sets is shown greyed out.

## In-game menu

Back (a controller's or the phone's) or a controller's Mode or Menu key slides the in-game menu in from the right (`GameMenu.java`), a Material 3 modal side sheet in the
phone's own dark colours (Material You's system palettes from Android 12, else Material 3's baseline scheme). Of the settings screen's choices it has those that can change
as the game runs, each where the game and the phone have it:

| Row | Switch | Changed as the game runs by |
|---|---|---|
| 3D resolution | `DM_RENDER_ROWS` | the state page the render-scale stubs read every frame (`loader.c` `dm_render_rows_live`): Ocarina of Time's level stub walks its dynamic resolution to the size, its view-size stubs compute the sizes again above the game's own. Dynamic (`dynamic`, where the profile lists the game's levels, `DM_RENDER_LEVELS`): the host picks one of them every frame for the frame rate chosen (`dm/gfx/nvn/dyn_rows.h`, `hle_nvn.c` `dyn_tick`) |
| Upscaler, Anti-aliasing | `DM_VK_UPSCALER`, `DM_ANTIALIAS` | `gfx_vk_upsq.inc` `vk_upscaler`, `vk_antialias` |
| Game's sharpening | `DM_VK_UPSCALER_GAME_SHARP` | `gfx_vk_upsq.inc` `vk_sharpness` (a slider, 10 % steps): the network's push constants are bound as a copy with its sharpening's strength scaled (`up_sharp_bank`), at 100 % as they are |
| Controller face buttons | `DM_PAD_ABXY` | `front_android.c` `abxy_live` (`n_live` 7), from the next key press; Custom's four rows show under it |
| Performance overlay | `DM_HUD` | `Gamepad.hudSet`: off, the frame rate alone, or all of it |
| Overlay transparency | `DM_HUD_TRANSPARENCY` | `Hud.transparency`: the background's alpha at the overlay's next drawing (a slider, 5 % steps); the host keeps it for panel.txt (`n_live` 8) |
| Frame rate | `DM_FPS_CAP` | `hle_nvn.c` `dm_fps_fixed_set`, on the unlocked frame step |
| Upscaler on the NPU | `DM_VK_NPU` | the mode in effect (`gfx_vk_npu.inc` `vk_npu_live`); turned on later, the next dispatch reads the weights and the NPU thread makes the graph, as at a start |
| Keep the GPU clock up | `DM_VK_GPU_FLOOR` | the device's KGSL contexts, found with the setting off too, get the floor or are freed of it at the next present (`gfx_vk_floor.inc`); not while AutoTDP holds the clocks |
| Fast CPU cores | `DM_FAST_CORES` | the replay's and the recorder's threads moved at once (`plat_android.c` `dm_android_fast_cores_live`) |

Not in it: the shadow resolution (the game reads its tier in its graphics mode setup, at its start), AutoTDP (a worker that starts with the game), the console mode, the
language, the game timing and the touch controls. Then **Export or import the save** (the launcher's screen of the game), and at the sheet's foot **Close game** (asked once more in
its place; `Gamepad.quit` ends the activity and its task, so the host saves its pipeline cache at the pause and leaves), **Launcher** (the game
goes on behind it) and **Resume**. Every choice is written with the others to the game folder's `panel.txt` (`front_android.c` `panel_write`, `n_live`), which the next
start reads over `launcher.txt` and the settings screen takes in, when it opens and when it comes back to the front (`Launcher.menuChoices`).

It is Android's own views in a focusable window of its own, so a controller moves through it as through any Android screen: up and down from row to row (and out of the
list to the close button and the foot's buttons), A opens a row's drop-down or turns its switch (Android's key maps fall A back to DPAD_CENTER and B to BACK), left and
right step a drop-down's choice in place, B or Back closes the drop-down, then the menu; a tap beside the sheet closes it too. The drop-downs are its own (a
`ListPopupWindow` under the row's value box, opened on the choice in use), not a `Spinner`'s: on a tap a Spinner's long-press forwarding opened its own small list over
it. The game goes on drawing under it, so a choice shows at the next frame, and takes no input while it is open; the menu's window taking the focus is not reported to
the game as a focus change (`front_android.c` `g_side`). The performance overlay sits at the top left, beside it.
It replaced two menus on 2026-12-13: a pause menu drawn over the held game, which the **≡** touch button opened (gone with it: Ocarina Native is for handhelds), and a
side menu whose up and down took every row they passed, so a controller could reach the anti-aliasing only through the last upscaler.

Write watches (`DM_PROBE_WATCH`, `dm/host/probe.c`) work here too: `heap+<offset>` names a guest-heap address (the guest address space moves between runs on Android), the page is made
writable for each emulated store (no second mapping), and STXR / STLXR are carried out as plain stores that succeed. One run with that last change showed a black picture: use the
watch for finding a writer, not for playing.

## Thread slots through x18

On Apple the rewritten code finds its four thread slots (the guest's x18, tpidr_el0 and tpidrro_el0, and the host gate) at `tpidrro_el0 + 8 * key`,
the pthread TSD. Linux arm64 gives user code no such register, but it preserves x18, which Apple's kernel does not. So on Android each guest thread
gets a block (`plat_android.c` `dm_slots_thread_init`): a page whose last 32 bytes are the slots, then 16 KiB of shadow call stack, and x18 points at
the start of the shadow call stack. The rewriter emits `mov xN, x18` where it emitted `mrs xN, tpidrro_el0` (`dm/tools/nso_asm.py`), and the key page
holds each slot's offset from x18 (-32, -24, -16, -8). The guest never changes x18: every guest use of x18 is rewritten to slot K18. System code built
with ShadowCallStack pushes return addresses at [x18] and finds a stack there. The host is built with x18 reserved, and gives x18 back to bionic's
value before a thread returns into bionic or exits (`dm_slots_x18_restore`).

## Building

With the Android SDK (NDK, CMake 3.22, build-tools), a JDK (keytool) and Python with lz4, capstone and fonttools:

```sh
cmake -G Ninja -S dm/android -B <build> -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a \
      -DANDROID_PLATFORM=android-29 -DGAME=<base game title ID> [-DDM_TESTS=ON]
ninja -C <build> dmhost_app nxloader ocn_cdsp_on   # libdmhost_<id>.so (the game's host in the app), libnxloader.so and the NPU module
python dm/android/tests/selftest_nso.py <ndk clang> <ndk llvm-objcopy> <dir>/main.nso
DM_TARGET=android DM_GAME=<id> python dm/tools/patch_nso.py <dir>/main.nso <dir>/patched main
python dm/android/tools/build_apk.py --sdk <sdk> --loader <build>/libnxloader.so --so <build>/libdmhost_<id>.so --selftest <dir>/patched \
      --keystore ~/.android/ocarinanative-debug.jks -o ocarina-native.apk
```

`scripts/build_android_from_nsp.py <folder | .nup>` does it all on a Mac for a game you own (its header lists the steps and options): extraction, the
Android rewrite, the game's host (kept in a library, `~/.local/share/nxnative/android` or `NXNATIVE_ANDROID_DATA`), the APK, then installs it and copies the modules,
the RomFS, the button-icon font, the translated shaders (`spv.pack`) and a `game.json` to `Android/data/<package>/files/games/<id>/`. `--push-only` installs and
copies a game built before without building; `--apk-only` packs and installs the app alone; both build the host again from this checkout first, unless
`--keep-hosts`. The shell makes the folders `drwxrws---` for itself, which an Android 15 phone kept the app out of, so the script opens the copied tree to everyone at
the end (`chmod 0777` folders, `0666` files; `Android/data/<package>` is reachable only by the app and the shell).

A phone adb loses on the way (a Wi-Fi phone that slept, a cable pulled) stops the step it was on with `PhoneLost`; the install and the copies then wait up to
`--reconnect-wait` seconds (180) for the phone to come back, and the large copies go on from what the phone holds.

## Checks

- The app without a game also runs `nvn_demo.c`: the NVN calls a game makes to clear its window texture and present it, 600 frames of changing colour on screen,
  and with `--demo` given to `build_apk.py` (the output of `tests/synth_shaders.py` translated: `dmsh_xlate` on its `jobs.json`, then `tools/spv_android.py`, plus its
  `*.code` / `*.ctl`) a triangle drawn by synthetic Maxwell shaders over it. It logs
  pixels read back: on the Adreno 619 the centre is `ffccbbba` (red and green interpolated, blue and alpha from the uniform buffer) and the orientation is NVN's lower-left origin.
  The demo's last frame also draws through DrawArraysIndirect, clears two corners through the scissor (one red only), and dispatches a compute shader that writes
  a storage buffer (checked after, with a word the CPU wrote meanwhile beside it, which must stay); with `vstf.*` it draws the triangle once more with
  rasterization off and transform feedback on, and checks the captured outputs.
  The last frame reads the triangle's colour as RGBA16_UI2F from a stream of its own. The texture probe after the frames also clears a target through one texture object and reads it through another over the same storage.
  `DM_NVN_DEMO_MODE=llf` culls front faces (the triangle goes), `ul` sets what most games set (upper-left origin, depth 0..1) with back faces culled (the triangle
  stays, its rows flipped), `ulf` culls front faces there (it goes): all four pass on the Adreno 619.
- The app without a game: the self test (`tests/selftest_nso.py`: x18 slots, TLS, TLR, gates, an import, a second guest thread) and the sandbox checks
  (a write fault reaching the host's hook past ART, the save transaction's tree copy with xattrs and `renameat2(RENAME_EXCHANGE)`, an unmapped read).
- In the app without a game, with switches in `env.txt`: `DM_PAD_TEST=1` sends made-up touches to the virtual gamepad (not to the screen) and checks every
  key, the D-pad, both sticks, two fingers and the game's touch screen (`gamepad check: 44 checks, 0 failed`); `DM_RUMBLE_TEST=1` vibrates half a second (`dumpsys vibrator_manager` shows it).
- `tests/t_audio`: the AAudio output at real time (a 440 Hz tone for two seconds: the frames rendered, the underruns), Stop and Start again; then with 960-frame data callbacks (`DM_DBG_AU_FRAMES`), through the pacer (240-frame render calls, no short data callback) and with `DM_AAUDIO_RING=0` (960 frames rendered straight); last on AAudio's legacy path (`DM_DBG_AAUDIO_PERF=none`) with a data callback 30 ms late every half second (`DM_DBG_AAUDIO_STALL`): what the ring lacks is taken from the render callback, nothing padded.
- `-DDM_TESTS=ON`: `t_thread_leak`, `t_condvar`, `t_fs`, `t_fs_commit_list`, `t_svc_memory` (with and without the map limit), `t_hid`,
  `t_preempt` (both modes) pass on the device. `t_nvn` passes 154 of 154 on `gfx_vk.c` (two of its checks time the GPU right after a submit and can miss on a
  fast run); before asynchronous submissions three of them failed: they expect the GPU to be
  still busy right after a submit.

## Frame dumps

Switches in the game's `env.txt`; the files go to `files/dump/` (`DM_DUMP_DIR`), and a number is a present: the game's frames since the start, its title and movies included
(Ocarina of Time's play starts near present 3,400 with the mac1122 save):

- `DM_VK_DUMP=<present>`: every pass's targets of that present in full, as raw texels and PNG, after a wait for the GPU; `DM_VK_DUMP_N=<n>` that present and the n - 1
  after it. A file `dump_now` beside `dump/` dumps the present two after it is seen.
- `DM_VK_DUMP_PASSES=<first>-<last>`: only those passes of the dumped frame (a frame's whole dump runs out of allocations for its copies before its last passes; the log
  says how many were left out). A file `dump_clear` beside `dump/` removes every file in it (the app's own, which adb's shell can't remove).
- `DM_VK_RDUMP=<first>,<presents>,<x0>,<y0>,<x1>,<y1>`: a window (fractions of each target) of every pass's colour targets over consecutive presents, into one staging
  buffer, without waits, so what changes from frame to frame shows as in play; `rdump.bin` and `rdump.txt` (a line a target: present, pass, attachment, size, format,
  serial, window, offset, the pass's draws and first shaders) five presents after the last. `DM_VK_RDUMP_DEPTH=<w>x<h>`: depth targets of that size whole too
  (attachment 8). Each task / mesh draw in those presents is logged with its shaders and count.
- A file `prof_now` beside `dump/`: the GPU times of one frame's passes and dispatches (`[prof]` lines); `prof_now_odd` profiles the frame after that one, for a game
  that works on alternate frames.
- `DM_VK_DBIAS_LOG=1`: each distinct polygon offset a draw runs with (enable bits, mode, units, factor, clamp, its pass), once.
- A file `smaps_now` beside `dump/`: the game process's own `/proc/self/smaps` and `status` copied to `dump/smaps.txt` and `status.txt` (checked every 30 presents),
  for its memory by mapping: a shell can't read them (the app isn't debuggable, so `run-as` refuses) and `dumpsys meminfo` names no mappings. The guest's ranges are
  in the log's `guest AS ... heap ... alias ...` line.

## GPU page faults

A GPU read at an address no allocation has is a page fault in Qualcomm's kernel driver: a line in the kernel log (its address and the allocations near it), which an app
can't read and the phone overwrites within minutes, and a count in `/sys/class/kgsl/kgsl-3d0/pagefaults`, which it can. The replay reads that count (`gfx_vk.c`
`fault_watch`, `DM_VK_FAULT_WATCH`): every 10 ms, and after every chunk for 30 s once it rose. Each rise is put on the chunk whose fence came before the read, the one before it (a fault late in
a chunk can be counted after its fence) and the next, and every 10 s a red line names what those chunks recorded against all chunks: `GPU page faults (KGSL's count, …): <faults> in <events> over <chunks> watched; in the
chunks they came in, against all: pass 128 x 128 (39 of 39 events, 1.0 % of chunks); draw <vertex>/<fragment> …`. A pass and its draws in one chunk tie: they are named
together, and what draws them is the lead (the shaders, the pass size). The same lines go to `files/gpu_faults.txt`, kept across starts (1 MB, then
`gpu_faults.prev.txt`), with the time, the build and the present: real play names the faults of every place it reaches, without a test save there.
`adb pull` fetches the file. `DM_VK_FAULT_WATCH=2` checks every chunk from the start, for a fault that comes once a run.

## Slow places

Where the game misses 30 fps in real play, and what held it, without a save or a route for each place (`gfx_vk_slow.inc`, `DM_VK_SLOW_WATCH`, on by
default). Each frame of the unlocked frame rate (`hle_nvn.c` `ul_tick`) gives its time on screen and each stage's busy time: the game's thread, the replay's and the recorder's CPU,
the GPU. Every 10 s on screen is a window; a window with a tenth of its frames shown longer than 37.5 ms (below 30 fps), or under 28.5 fps in all, is slow. The lines go to
`files/slow_places.txt`, kept across starts (1 MB, then `slow_places.prev.txt`), with the time and the build; `adb pull` fetches
the file, and the log has each as a `[slow]` line:

- **A slow stretch** (slow windows in a row in one place), when it ends and each minute while it lasts: its frame rate, its share of frames below 30 fps and of 250 ms or
  more, the pacer's hold (its median), the stage with the largest 90th percentile and all three, the GPU's median, its clock and the thermal state, and how long after a
  load it began when that was under 30 s (the place's load, or a frame of a second or more: the GPU's clock climbs back after it idled). A hold above every stage's 90th percentile means the stages ran one after
  another, or the hold had not come down yet.
- **A profiled frame** at a place's first slow window, again after 10 minutes there, at most one a minute: the GPU's time in its passes and dispatches, its idle between
  them, and the costliest passes (size, draws, the largest draw's shaders) and dispatches (the shader, its groups). It is `prof_now`'s profile without its wait for the
  GPU: the timestamps are read once their chunks have completed, so the frame is not held.
- **A visit**, when the game loads another place and every 5 minutes on screen: minutes played, frame rate, share below 30 fps, the hold, the stages' 90th percentiles, the slow stretches.
  Places that were played and are fine show here too.
- **When the app goes to the background** (`dm_slow_flush`, from `front_android.c`'s pause), the open window is judged, an open stretch is written ("so far"), and the visit
  gets a "so far" line if it grew by 20 s since its last: a player who leaves the app may close it there, and the first player journal (2026-12-07) lost its last two and a
  half minutes so.

The place is the newest file the game opened whose name ends in one of the profile's `place_files` (Ocarina of Time: its stages' `GameBancParam` and
`SceneLayerConfig` files, such as `Graveyard_Child` or `HyruleField_Adult`; interiors may belong to their area's stage), taken at the load's first frame of 250 ms or more;
the loading screen's frames between count for no place. Before the first place (the title, its menus and the start-up list's pipeline builds) only the visit line is written. Frames of a second or more (a load, the game in the background) count for nothing. A game paced by the frame
step instead of the unlocked frame rate is not measured.

## What the GPU backend needs from this device

The front end logs the Vulkan device's capabilities at start. The Adreno 619's driver (Vulkan 1.1.128) has no BC texture compression (every packaged
Switch texture is BC: they need decoding), no descriptor indexing (NVN's texture and sampler pools are bindless), no transform feedback, no custom
border colors and no extended dynamic state; it has geometry and tessellation shaders, buffer device addresses and push descriptors.

The replay has shaders of its own too, for what Vulkan has no command for: `dm/android/shaders/` (a depth-stencil copy that scales or changes format, drawn by
`gfx_vk_dscopy.inc`), compiled at build time by the NDK's `glslc` (`shader-tools/`). The copy writes the stencil from its shader where the device has
`VK_EXT_shader_stencil_export` (the Adreno 740 and 830), and a bit at a time where it has not (the Adreno 650).

## Another Vulkan driver: DM_VK_DRIVER

The host does not link `libvulkan.so`. Every `vk*` function the replay and the front end call is a pointer (`gfx_vk.h`, `VK_NO_PROTOTYPES` with the list in
`VKB_FNS`), filled by `vk_driver.c` when `vkb()` makes the device: from the system's `libvulkan.so`, opened then, by default; with `DM_VK_DRIVER=<file>`, from a
driver the player put beside `env.txt` (a Turnip build, as for Switch emulators, or RADV for Xclipse: [Another Vulkan driver](../../docs/android.md#another-graphics-driver)).

- The file is copied into the internal files (`vk_driver/<name>`, read-only, again when its size or time changes): Android maps no code from shared storage.
- It is opened through libadrenotools ([dm/third_party/libadrenotools](../third_party/libadrenotools/README.md)): `adrenotools_open_libvulkan` loads a second copy of
  the system's `libvulkan.so` in a linker namespace of its own, whose hook (`libmain_hook.so`, `libhook_impl.so`) loads the player's driver where that loader would load
  the vendor's. The loader still makes the window surface and the swapchain (Turnip on Android has no WSI of its own). The hooks are found in the app's extracted native
  library folder (the manifest sets `extractNativeLibs`), and `libadrenotools.so` is opened only when `DM_VK_DRIVER` is set: its liblinkernsbypass constructor changes
  the protection of the linker's `dlopen` page as it loads.
- A driver is used only once it offers a GPU on an instance made to ask, and once its file is mapped in the process (by device and inode in `/proc/self/maps`): when the
  hook fails, libadrenotools loads the vendor's driver in its place and says so only in logcat (`hook_impl`). Anything short of that is one `[RED] [vk] DM_VK_DRIVER`
  line, and the system's driver runs.
- Past that probe, the driver can still fail to make the instance, to offer a graphics queue or the window extensions (`VK_KHR_android_surface`, `VK_KHR_swapchain`),
  or to make the device. Before, the game then ran with no picture: the front end had no device. Now `vk_create` destroys what the try made and tries again on the
  system's driver (`vk_try`, `vk_driver_fallback`), with one line: `[RED] [vk] DM_VK_DRIVER <file>: no Vulkan device (vkCreateDevice: VK_ERROR_…); the system's
  driver instead`. The driver's library stays loaded beside the system's, each in its own linker namespace. `DM_VK_DRIVER_FAIL=<step>` (`instance`, `gpu`,
  `queue`, `extensions`, `device`, `swapchain`) fails that step on the player's driver, to try the fallback on a phone whose driver works.
- The first window's surface and swapchain (`front_android.c` `vk_window_first`) come before the host starts, so the front end's are the only Vulkan objects then. When
  one of them fails on the player's driver, the front end destroys what it made, `vkb_fallback` destroys the device and the instance, and both are made again on the
  system's driver, in the same process (`vkb()` is made under a mutex, not a `pthread_once`, for this). A later window (after the app comes back) can't: the game's
  textures and pipelines are on the device by then.
- Start records and the crash guard (`vk_driver.c`): a driver that crashes or hangs the game would do it at every start. Before the driver opens, the host writes
  `{"state": "trying", …}` to `<external files>/vk_driver_state/<driver>.json` (`<folder>.<file>` for a package), and the same state to the game's `games/<title ID>/vk_driver_result.txt`
  (`driver=`, `result=`, `reason=`, `time=` lines, for the launcher). Then: `ok` after 120 presented frames or 30 s of the game (a first
  start's pipeline compile takes longer), or once the self test's picture check has drawn; `fell back` (any fallback above); `crashed` (crash.c's
  `crash_set_pc_hook`: the crashing thread's pc, lr or a return address in its first 16 frames lies in the driver's mapping, from `/proc/self/maps`); `crashed
  elsewhere` (a crash with the driver running, in the host's or the game's code, with the module and offset); `device lost` (`gpu_fault_log`). A start that finds
  `crashed`, `device lost` or `trying` (a start that ended before `ok`) runs the system's driver once and writes `skipped`, with a `[RED]` line and a line on the
  status screen, which also names the driver in use or why it isn't; the next start tries the driver again. `crashed elsewhere` doesn't skip (a game that crashes at
  boot in its own code would otherwise change drivers at every start); the next start says it in the log and on the status screen. A hang in the driver after `ok`
  isn't caught: the records can't tell a hang past 30 s from a long first compile, as the plan accepts. A start without `DM_VK_DRIVER` removes the game's result file; on a phone with neither GPU (below) the result is
  `not used`. The host's crash handler goes in as the host starts (`main.c`), after the device and the first window, so a crash in the driver before then is
  left as `trying`, which skips the driver once too. `DM_VK_DRIVER_FAIL=crash` crashes in the driver's code (a `vkCreateSampler` with no create info) at the
  replay's first use of the device, to try the guard; `crash_host` crashes in the host's code there, for `crashed elsewhere`.
- The start record (`vk_start.c`), whatever driver runs: `games/<title ID>/vk_start.txt`, with `driver=` (`system`, or the `DM_VK_DRIVER` file), `driver_id=`
  (`VkDriverId`: 8 Qualcomm's own, 18 Turnip), `gpu=`, `pipelines_failed=` (pipelines the game needed that the driver refused, graphics and compute, each once),
  `failed_shaders=` (the first 4 distinct shader sets: vertex+fragment keys, or the compute shader's), `device_lost=` and `time=`. The front end removes the last start's when the game's
  folder is known; the host writes it when the device is made, within 2 s of a change (`vk_start_tick`, from the front end's loop, not under the replay's lock), and at
  once when the GPU is lost. A refused pipeline drops its draws: Ocarina of Time's characters on an Odin 2's Adreno 740 (the log names only the first 16 of each kind).
- `DM_VK_DRIVER` is opened only on a GPU another driver can run on, told by its kernel GPU driver: an Adreno (`/dev/kgsl-3d0`, Qualcomm's KGSL, which Turnip drives)
  or a Samsung Xclipse (a DRM render node whose driver name is `amdgpu`, as RADV tells its GPU: Samsung's sgpu, AMD's amdgpu adapted). libadrenotools' custom-driver
  load is the same for any vendor: the hook swaps the file the system's loader opens as `vulkan.<ro.hardware.vulkan>.so` (`vulkan.samsung.so` on an Xclipse,
  through `android_load_sphal_library`). Elsewhere (a Mali) it isn't opened, with one plain `[vk] DM_VK_DRIVER` line, and `libadrenotools.so` is not loaded, so its
  constructor doesn't patch the linker. Which GPU let it try is logged (`trying it on this Xclipse GPU`), and the driver line after it names the driver that ran.
- Each driver keeps its own pipeline cache: `DM_PIPELINE_CACHE` with `.<driver file name>` after it (`gfx_vk_draw.inc` `pcache`).
- The pipelines a session makes are listed for the next start, which makes them again before play meets them (`gfx_vk_draw.inc` `prewarm_thread`): the graphics ones in
  `<DM_PIPELINE_CACHE>.keys4` (the same file for every driver), the compute ones as shader keys in `.ckeys1`. Behind this device's lists come the game profile's seeds,
  `pipelines.keys4` and `pipelines_cs.txt`, which the install copies beside the game's files (`DM_VK_PREWARM_SEED`, `DM_VK_PREWARM_CS_SEED`). The compute pipelines go first,
  on several workers (`DM_VK_PREWARM_THREADS`, default half the CPUs, at most 6; those after the first wait while MemAvailable is under 2 GiB plus 512 MiB for each before
  them), each with its own crash marker (`.making4`, `.making4.<n>`). A compile of a quarter second or more asks for the cache file to be written soon (`t_lm_ns`), so a
  first start stopped by force keeps it. Ocarina of Time on the Odin3 Portal, Qualcomm's driver, a first start with an empty cache: entering the save's scene compiled for
  about 135 s with no frame (large shaders, built on the replay thread as `apipe_rule.h` keeps them); with the seeds (741 graphics, 86 compute) the four workers made them
  in 50 s during the title and menus, and no frame of the entry took a second.
- This device's own list is made and kept (its first `DM_VK_PREWARM`, 3000). The seeds' entries beyond it are compiled into the driver's cache and let go, so a draw or
  dispatch makes them from the cache in a few milliseconds; once they have gone through, `<cache file>.csseed1` and `.gseed1` hold the seeds' counts and the host build, and
  later starts of that build with that cache skip them (removed with a cache the driver refused; another build runs them again, mostly cache hits). Ocarina of Time's seeds list every compute shader of the shader map but three development ones (4,122) and the graphics pipelines of
  play sessions and two runs at Lake Hylia (3,606): on the Odin 3 about 6.5 and 3 minutes of background work at the first start, shown as the `PREP` row of the
  performance overlay (alone when the overlay is off; `Hud.java`, `nativePrewarm`). The row shows only while a seed compiles (`vk_prewarm_fresh`): every start makes
  this device's own list again from the driver's cache (3,200 pipelines in about 35 s at the title on the Odin 3), which compiles nothing new and is not shown. Task / mesh pipelines in a list from a driver with mesh shaders (Turnip) are left out
  on one without, counted apart. From Android's CRITICAL thermal status the workers but the first wait (`DM_VK_PREWARM_THERMAL=0`: they don't). An entry whose compile
  failed is written to `<DM_PIPELINE_CACHE>.lfail1` and left out of the list at later starts with the same driver and host build (play still tries it).
- `build_android_from_nsp.py` builds the three libraries with the host and packs them into the app (`build_apk.py --lib`).
- Turnip on Qualcomm's GPUs: the arena takes a cached memory type, since Turnip lists a write-combined one first and the completion thread read storage-buffer
  write-backs from it. Player-brought drivers and their
  results: [docs/android.md](../../docs/android.md#another-graphics-driver).
