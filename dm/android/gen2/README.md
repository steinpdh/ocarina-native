# The Snapdragon 8 Gen 2's own host

AYN's Snapdragon 8 Gen 2 handhelds (board platform `kalama`: the Odin 2, Odin 2 Mini, Odin 2 Portal and Thor) run a build of the host of their own,
`libdmhost8g2_<title ID>.so`. It is this repository's host with `host.patch` over it. Every other phone runs `libdmhost_<title ID>.so`, built from the repository
as it is, so nothing made for the 8 Gen 2 can change how the game runs on the Snapdragon 8 Elite.

## What the patch changes

- **Memory:** the GPU pools are given back and filled in smaller steps, and the page cache is let go as a place loads, on phones with little memory free
  (`mem_press.h`, `gfx_vk_mpress.inc`, `gfx_vk_fileback.inc`, `gfx_vk_iheap.inc`, `hle_fs.c`).
- **Shaders:** the game's raw memory accesses take fewer registers and branches on this GPU (`spv_gmbase.h`, `spv_taboff.h`, `spv_bcptr.h`, `spv_gmpage.h`, `spv_shlds.h`).
- **NPU:** the Hexagon V73 runtime and its hand-over (`npu_rt.c`, `gfx_vk_npu.inc`).
- **Defaults:** the profile's `@ayn.kalama` lines (`android_defaults.txt`).

The frame pacing (`dm/gfx/nvn/hle_nvn.c`, `ul_tick` and `fstep_tick`) is the repository's own; `dm/tools/tests/test_gen2_host.py` checks it.

## What is shared, and asks for the chip first

- `loader.c` starts the second host on `kalama` alone.
- The launcher reads that host's profile there (`assets/profile8g2/`), installs the built-in Turnip driver (`dm/third_party/turnip`) and copies the chip's own NPU module and
  script (`npu/npu_on_kalama.sh`).
- `GameActivity` runs `RamOnline` and `KeepTop` there.

## Building and changing it

`scripts/build_android_from_nsp.py` builds both hosts: it copies `dm/` to `gen2_src` in the build folder, applies the patch there and builds the copy
(`gen2_tree`, `build_host_gen2`). To change the patch, make such a copy, commit it before applying the patch, apply and edit, then write `git diff` back to `host.patch`.
The patch brings the tests of what it adds: apply it to a copy of the whole repository and run `python3 -m unittest discover -s dm/tools/tests` there (`test_gen2_host.py` is for
the unpatched one).

A change to a file the patch touches may stop it from applying: `test_gen2_host.py` fails then, and the build stops.
