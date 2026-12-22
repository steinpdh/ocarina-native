# turnip

The Vulkan driver the Android app carries: Mesa's Turnip (Mesa's freedreno Vulkan driver for Qualcomm Adreno GPUs, <https://mesa3d.org>), built for Android's KGSL
kernel interface. No Mesa source is kept here: `build.sh` fetches one commit of Mesa's repository (pinned in the script; git checks every object against it),
applies `patches/*.patch` in name order (below) and builds the library alone with the NDK, `-Dvulkan-drivers=freedreno -Dfreedreno-kmds=kgsl`, nothing
else of Mesa and no subproject. The same commit, patches and NDK give the same library byte for byte, wherever it is built.

- `build.sh <work dir> [out dir]`: Mesa main at `7b0e7e5b942` (2026-12-19, 27.0.0-devel), NDK 28.2.13676358, Android API 30. A commit of main, not a release: on
  the Odin 2 Portal it drew Hyrule Field in 38.1 ms of GPU time a frame against 39.2 with the 26.3.2 release and 38.5 with BioSensor MK-V, with 0.2-0.3 GB less
  memory (three runs each, 2026-12-19). Writes `libvulkan_freedreno.so` (stripped), `NOTICE.txt` and `meta.json`, which together
  are an AdrenoTools driver package. `scripts/build_android_from_nsp.py` builds it into its library once (`turnip_driver`) and again when this folder's scripts or
  patches change; `dm/android/tools/build_apk.py --driver` puts the three files in `assets/driver/`.
- `notice.py`: the notice that goes with the library, written from the files it was built from (ninja's inputs and dependencies of the library): each license with
  the copyright lines of its files. Most of it is MIT; Berkeley SoftFloat (BSD 3-clause), xxHash (BSD 2-clause), BLAKE3 (CC0 1.0 or Apache-2.0), headers of the
  Android Open Source Project and the Khronos Group (Apache-2.0), one Khronos OpenGL ES header (SGI Free Software License B 2.0) and the kernel's KGSL interface
  header (GPL-2.0 with the Linux syscall note) are the rest. A file under a license it does not know stops the build.
- `LICENSE`: Mesa's MIT license (Mesa's `licenses/MIT`), for the patches here, which are changes to Mesa's files.

In the app, `LauncherDriver.java` installs the package into the drivers folder as "Turnip (built in)" (`BUILTIN`), which the GPU driver section lists with its
licenses; the host opens it as it opens a driver the player adds (`dm/android/vk_driver.c`, through libadrenotools). It is the default only where the game profile's
device lines say so (`DM_VK_DRIVER@<device>` in `dm/games/<id>/android_defaults.txt`): Ocarina of Time's names the Snapdragon 8 Gen 2 handhelds (`ayn.kalama`),
where Qualcomm's driver gives each pipeline whose shaders spill registers a scratch block of its own and runs out of memory at Hyrule Field's entry, and Turnip, whose
scratch is one buffer for the device, ran the field at 23.8 fps there.

## Patches

- `0001-vulkan-pipeline-cache-application-storage.patch`: Mesa's pipeline cache (`src/vulkan/runtime/vk_pipeline_cache.c`) takes
  `VK_PIPELINE_CACHE_CREATE_USE_APPLICATION_STORAGE_BIT`, Vulkan SC's bit 2, with Vulkan SC's meaning: the application keeps the initial data, unchanged, for the
  cache's life. The load then neither copies an entry nor deserializes it; each stays a raw data object over the application's bytes until a create first looks it
  up, which deserializes it as Mesa already does for an entry of a type the driver does not import. Without the bit the load is Mesa's. Turnip imports its shaders
  at the load, so a cache made every shader it held, with its code in GPU memory, used or not. The host maps the cache's files and passes the bit on Mesa's drivers
  (`dm/android/gfx_vk_draw.inc` `pc_borrow`); a Turnip without the patch ignores it and copies, as before. Measured with Ocarina of Time on the AYN Odin 2
  Portal and Thor (2026-12-20): the 641-673 MB cache loaded in 58-229 ms instead of 744-999 ms, and the game held about 400 MB less anonymous memory at a busy
  place (3.90 against 4.30 GB), with the same GPU memory.
- `0002-turnip-kgsl-power-constraint-on-submissions.patch`: Turnip makes its KGSL contexts (`src/freedreno/vulkan/tu_knl_kgsl.cc`, `kgsl_submitqueue_new`)
  with `KGSL_CONTEXT_PWR_CONSTRAINT` as well. KGSL keeps a power constraint an application puts on a context (`KGSL_PROP_PWR_CONSTRAINT`) but applies it to a
  submission only when the context has that flag or the submission carries `KGSL_CMDBATCH_PWR_CONSTRAINT`; Turnip set neither, so the launcher's **Keep the
  GPU clock up** (`DM_VK_GPU_FLOOR`, `dm/android/gfx_vk_floor.inc`) was taken and did nothing. A context with no constraint is submitted as before. Measured with
  Ocarina of Time (2026-12-20, Kokiri Forest, the frame rate unlocked, the bundled driver on a filled cache, runs with the setting off, on, on, off): it holds the
  clock at 680 MHz (671-680 on average over each run, against 242-505 without it); the frame rate stays the same, on the AYN Thor (540 rows, SGSR) 28.13 fps on
  against 28.02 off, on the Odin 2 Portal (720 rows, FSR) 25.76 and 25.65 against 27.1 and 25.06 as the handheld warmed. There the governor already raises the
  clock to 612-666 MHz while the GPU is busy; the setting is for a governor that does not.
- `0003-turnip-a740-wait-between-spilling-and-other-draws.patch`: on the Adreno 740 (chip id `0x43050a01`, the Snapdragon 8 Gen 2's) `CP_WAIT_FOR_IDLE` goes
  between a draw whose vertex shader spills registers to private memory and one whose does not, whichever comes first (`src/freedreno/vulkan/tu_cmd_buffer.cc`,
  `tu6_draw_common`). A workaround for a hang of the GPU, not a fault of Turnip's: with two such draws in the shader processors together and a third being loaded,
  the vertex pipeline now and then stopped for good, the GPU's hang detection fired after 0.32 s and the kernel skipped the submission, one frame of a third of a
  second. Why the pipeline stops is not known, and Qualcomm's driver has the same hang. Its first form gave every spilling draw the pipeline to itself: 0 hangs in
  5 runs of 470 s in Ocarina of Time's Kokiri Forest on the AYN Odin 2 Portal and 0 in 5 on the Thor, against 0 to 15 a run (the middle one 5) and 0 to 3 without
  it (2026-12-21), at 3.6 % of the frame rate in the Market, whose spilling draws come in rows (20.8 fps against 21.5 without; this form 21.4).
  This form: 0 hangs in 6 such runs on the Odin 2 Portal and 0 in 3 on the Thor (2026-12-22), at 0.7 % of the frame rate in the Market, inside the runs' spread.
  Other GPUs are drawn on as before.
- `0004-turnip-a7xx-rb-registers-from-br-alone.patch`: the RB's registers outside the draw context (0x8e00-0x8eff: `RB_CCU_CNTL` and those of `magic_raw`) are
  set at the start of a command buffer by the render thread (BR) alone (`src/freedreno/vulkan/tu_cmd_buffer.cc`, `tu6_init_static_regs`). Turnip had both command
  threads write them, and the binning thread (BV) may not: each command buffer raised an AHB bus error, a line in the kernel's log and a GPU interrupt, 110 a second
  at Ocarina of Time's title and up to 1,050 in Kokiri Forest. The values are the ones BR wrote before. Measured on the AYN Thor (2026-12-22): 1,782 errors in 16 s
  at the title before, 0 after; 475 GPU interrupts a second in the Deku Tree before, 0 after; the same picture. For every Adreno 7xx; tested on the 740.
