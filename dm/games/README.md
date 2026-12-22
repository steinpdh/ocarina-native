# Game profiles

A game's constants and shader tables form its profile, a folder `dm/games/<id>/` named after the base game's title ID. This fork has one: The Legend of Zelda: Ocarina of Time, `0400486024DEC000`. The other games' profiles, the iOS and Mac keys and the steps for adding a game went on 2026-12-16; they are upstream, in [nxnative's games page](https://github.com/seedds/nxnative/blob/main/dm/games/README.md).

The folder holds:

- **`game.tsv`**: the game's constants, one `key<TAB>value` row each, with comments on their own lines ([Keys](#keys)).
- **`README.md`**: the game note: what its profile needs and why, what was found on it, what is open. Listed in [Games](#games).
- **`android_defaults.txt`**: the switches this game gets on Android, one `KEY=VALUE` line each with comments. `game.py` puts them into the profile header (`DM_GAME_ANDROID_DEFAULTS`) and `scripts/build_android_from_nsp.py` writes them into the game's `defaults.txt`; the launcher's settings and `env.txt` still win ([Settings in env.txt](../../docs/android.md#settings-in-envtxt)). A `KEY@<device>=VALUE` line is the launcher's alone (the host passes over it): `<device>` is the maker and board platform Android reports, in lower case (`ayn.sun`), the platform alone, or with a third part found in the model, lower case without spaces (`ayn.kalama.thor`); the most specific line wins. `DM_SUPPORT@<device>` (`supported` or `experimental`; a device no line names is not tested), `DM_SUPPORT_NAME@` and `DM_SUPPORT_NOTE@` give what the game screen says of the device, and any other key that device's default for the setting (`LauncherSupport.java`).
- **The shader tables** that `dm/gfx/tools/shader_split.py` writes: `shader_map.tsv` (+ `.conflicts.tsv`), `shader_facts.tsv`, `shader_pairs.tsv` and `pso_pairs.tsv`. The pack (`scripts/build_android_from_nsp.py`, and on the phone `dm/android/tools/phone_pack.py`) reads them; `dm/android/tools/spv_build.py` takes `shader_facts.tsv` for the translator.
- **`pipelines.keys4`** and **`pipelines_cs.txt`**: the start-up lists, the pipelines and compute shaders the Android replay compiles before the game starts (`DM_VK_PREWARM_SEED`, `DM_VK_PREWARM_CS_SEED`, set by `front_android.c` when the files are in the game folder). The packing script and `phone_pack.py` copy them into the game folder.
- **`patches.py`**: the rewriter's patches of the game's own builds (`main`), keyed by NSO build ID: `CUTS` (byte cuts, each original asserted), `OBS` (observation gates) and `FRAME_STEP` (frame-step stubs). `dm/tools/patch_nso.py` loads it and applies those of a module's build; Nintendo's `sdk` module has its own in `dm/tools/sdk_patches.py`.
- **`pso_manifest.tsv`** and **`shader_seen.tsv`** (removed 2026-12-16; upstream in [nxnative](https://github.com/seedds/nxnative)): upstream's prewarm seed list for the Metal replay and the shader keys its Mac runs asked for. No tool of this fork read them.

Optional tables the shader tools still read, none of which Ocarina's profile has: `shader_facts_manual.tsv` (hand-written facts in `shader_facts.tsv`'s row format, merged over the generated row by `shader_split.py`), `bf_want.tsv`, `dual_want.tsv` and `geo_mesh.tsv` (`dmsh_build.py`).

The chain version is not in the profile: one version serves every profile (`dm/gfx/nvn/dmsh_chain.h`, written by `dmsh_chain.py --header`). Upstream's `dmsh_build.py` wrote two more tables beside the profile from its Mac outputs, `c1_full.tsv` and `cb_extent.tsv` (git ignores them). The Android chain does not read them: `spv_android.py` works out each shader's constant-buffer extents itself (`cb_extents`, written into the shader's `res.json`).

Everything game-specific belongs here. Code reads the profile; it does not hard-code a game.

| Who | Picks the profile with | Reads |
|---|---|---|
| Shader tools (`shader_split.py`, `dmsh_chain.py`, `dmsh_facts.py`, `phone_pack.py`) | `DM_GAME=<id>` | the tables, the `shader_*` keys |
| The host: `dm/android/CMakeLists.txt`, `dm/host/tests`, `dm/gfx/tests` | `-DGAME=<id>` / `GAME=<id>` | `gen/<id>/game_profile.h`, generated from `game.tsv` and `android_defaults.txt` by `game.py header` |
| `scripts/build_android_from_nsp.py` | the title ID of the game it packs | everything above; it passes `DM_GAME` to the tools it runs |

None of them has a default game: without one they stop and list the profiles. A profile folder outside `dm/games` is found through `DM_GAMES_DIR`. To query a profile:
- `python3 dm/games/game.py list` lists the profiles.
- `python3 dm/games/game.py <id> <key>` prints one key.
- `python3 dm/games/game.py header <id> <file>` writes the profile header.

## Games

One row per profile; the notes are each profile's `README.md`. The other games' profiles went on 2026-12-16 (they are upstream, in [nxnative's profiles](https://github.com/seedds/nxnative/tree/main/dm/games)).

| Game | Title ID | Build | SDK | Engine | Graphics |
|---|---|---|---|---|---|
| The Legend of Zelda: Ocarina of Time | `0400486024DEC000` | v131072 (Switch 2) | 22.2.8 (Ounce) | Nintendo EPD's sead, agl, gsys, Havok, CRIWARE | NVN2 |

## Keys

The keys `game.py` turns into the profile header (`DM_GAME_*` macros) or that the tools read. A key the profile leaves out takes its default.

| Key | Meaning |
|---|---|
| `title_id`, `program_id` | Identity. `program_id` is what `svcGetInfo(ProgramId)` reports |
| `name` | The game's name: a label for `game.py list`, error messages and the first line of the Android log |
| `build <ver> <display version> <module>=<build ID>…` | One row per version the game was brought up on. The host reports the display version by `main`'s build ID; per-build cuts and host fixes reach only the builds named here |
| `package` | The version the profile's tables, start-up lists and notes were made on |
| `shader_versions` | Versions whose union the shader tables are (base game first) |
| `modules` | Code modules rewritten and loaded, in load order. `rtld` is replaced by the host. A `build` row may name its own modules; the host loads those of the row of `main`'s build (`main.c` `profile_modules`), all of `modules` for a build with no row |
| `romfs_marker` | A path that must exist in the RomFS, which the extraction checks |
| `mem_reserve`, `mem_alias`, `mem_stack`, `app_pool` | Guest address-space partition and application pool (`hle_svc.c`; Guest memory SVCs) |
| `mem_used` | Memory `GetInfo(UsedMemorySize)` reports beside the heap (default `0x4000000`, 64 MB). `SetHeapSize` checks a request against the real size of the loaded modules, so a game that sizes its heap as total − used and has more than 64 MB of modules needs at least their size here |
| `sys_resource` | The system resource size the NPDM declares (main.npdm META +0x14), which `GetInfo(TotalSystemResourceSize)` reports (`hle_svc.c`); the SDK's `IsVirtualAddressMemoryEnabled` is "that size is not 0". Default 32 MB |
| `mem_map_limit` | `on` / `off` (the default): `MapPhysicalMemory` fails with ResultLimitReached when it would take the process past the application pool (the pool less the used memory `GetInfo` reports), as on Horizon (`hle_svc.c`) |
| `stdalloc_cap` | With virtual address memory, the address space `StandardAllocator::Initialize(nullptr, size)` gets when `size` is more than the alias region has room for (`hle_svc.c`). Default `0`: the room the alias region has left. A request that fits is never changed |
| `game_args` | Arguments the game gets when the command line gives none, split at spaces (`main.c`) |
| `game_env` | `KEY=VALUE` pairs, separated by spaces, that the game's `getenv` returns (`hle_os.c`); any other name goes to the SDK's own `getenv`, whose environment is empty as on Horizon. `DM_GAME_ENV` overrides it |
| `present_interval` | `game` (the default): frames are paced by the present interval the game sets, as on the Switch. `display`: one frame per display tick whatever the game asks, only right for a game whose logic does not count frames. `DM_PRESENT_INTERVAL` overrides it |
| `fps_target` | Frame rate cap of the rewriter's frame step: stubs in the game's `main` (`FRAME_STEP`, or `MATCH_FRAME_STEP` matched by function in the profile's `patches.py`) step the game by the host's whole vsyncs, read from the frame step state page (`loader.c` `dm_fps_state`). `0` (the default): the game's own step. `30` / `60`: the host decides each frame's step in whole vsyncs and keeps the frame on screen that long (`hle_nvn.c` `fstep_tick`, `nvn_fstep.h`). `DM_FPS_TARGET` overrides it; the log line `frame step: game time … of real time` checks the game's speed. Upstream's engine frame limits the host wrote into game memory (`hle_fpslock.c`) went with the other games. Ocarina sets `60` |
| `fps_max` | `60` (the default) or `120`: the highest rate `fps_target` and the player's frame rate take (120 fps follows the frame step) |
| `fps_hold` | `on` (the default): with `fps_target`, three late frames in a row raise the hold above the cap's vsyncs, and steady frames that fit try the lower hold again. `off`: frames are never held longer than the cap's vsyncs. `DM_FPS_HOLD` overrides it |
| `place_files` | File name endings, separated by spaces, of the files the game reads when it loads a place: a file opened whose name ends in one names the place (`hle_fs.c` `place_check`). Android's slow-places journal ([dm/android/README.md](../android/README.md#slow-places)) names its lines by it. Ocarina of Time: its stages' `GameBancParam` and `SceneLayerConfig` files |
| `core_preempt` | `on` / `off` (the default): additionally check higher-priority runnable threads pinned to the caller's core after every thread SVC (`hle_thread.c`). `DM_PREEMPT=0` / `1` overrides it (Same-core wake handoffs) |
| `alloc_big_align` | `on` / `off` (the default): `nn::mem::StandardAllocator::Allocate` aligns blocks of 64 KB or more to 64 KB (`hle_os.c`) |
| `net_loopback` | `on` / `off` (the default): AF_INET datagram sockets between the game's own sockets on 127.0.0.1, carried inside the host (`hle_loopback.c`); `DM_NET_LOOPBACK=0` / `1` overrides it (Loopback UDP needs no network) |
| `shared_font` | Optional, decided by the SDK version and `main`'s imports without it: what the shared-font address points at, `bfttf` (the 8-byte BFTTF header, then the TTF) or `ttf` (the TTF itself) (`hle_sdk16.c`) |
| `device_api` | Optional, decided by the SDK version without it: the NVN API version `major.minor` that `nvnDeviceGetInteger` reports (`hle_nvn.c`). `DM_NVN_API` overrides it |
| `render_base` | The 3D views' base size, docked then handheld (Ocarina: `1536x864 1440x810`). The host takes its rows (`DM_GAME_RENDER_ROWS_DOCKED`, `DM_GAME_RENDER_ROWS_HANDHELD`, `loader.c`): `DM_RENDER_ROWS` is counted from them, and refused without the key |
| `op_mode` | The operation mode the game sees at start: `console` (the default, docked) or `handheld` (`hle_oe.c`). `DM_OPMODE=0` / `1` overrides it; Ocarina's `android_defaults.txt` sets `DM_OPMODE=0` |
| `perf_mode` | `follow` (the default): the performance mode follows the operation mode (Boost docked, Normal handheld); `boost`: Boost whatever the operation mode (`hle_oe.c`) |
| `pad_layout` | The on-screen gamepad's layout on first start: `simple` (the default, 2D), `full` (3D: adds a D-pad, a right stick and L3 / R3) or `touch` (every touch goes to the game's touch screen). `front_android.c` hands it to `Gamepad.java`. Ocarina sets `full` |
| `tex_flush_upload` | `on` / `off` (the default): a texture the game fills from the CPU in place and publishes with `nvnMemoryPoolFlushMappedRange` is uploaded from guest memory like a packaged one, and again when its pages change (`hle_nvn.c` `ft_add`) |
| `tex_dirty_upload` | `on` / `off` (the default), needs `tex_flush_upload`: a registered texture whose pages the CPU writes after `nvnTextureInitialize` without any NVN flush is uploaded as well (its pages are write-protected at registration; `hle_nvn.c` `nvn_ft_written`). Ocarina writes its terrain tiles' height, blend and hole maps this way, and without the two keys has holes in the ground |
| `render_cond` | `on` / `off` (the default): `SetRenderEnableConditional` / `SetRenderEnable` are recorded and evaluated at replay (`OP_RENDER_COND`; `gfx_vk.c`), and a timestamp report's counter field is 0 as on the GPU |
| `vk_pos_rows` | Vertex shader keys (16 hex digits), joined by commas, whose position reads its constant-buffer rows at run time on Qualcomm's own driver for an Adreno 7xx, which bins with a position-only copy of the shader that lost the rows (`spv_android.py` `pos_rows`, turned on by a specialization constant in `gfx_vk_posrows.inc`). `DM_VK_POS_ROWS=1` turns it on in every vertex shader, `0` in none |
| `vk_pool_ids` | The texture IDs the game's pools number when it makes its first shader that reads the texture pool by ID (the log's `texture pool by ID on: … (the game's texture pools number N IDs)` line). The start-up list's compile before the game sizes the pool set with it (`gfx_vk_draw.inc` `vk_prewarm_first`, `gfx_vk_pool.inc` `pool_init`); a profile without it compiles the list beside play. Ocarina: `33280` |
| `shader_key_skip` | `<offset>+<length>` (none by default): control-section bytes every shader key hashes as zeros, in `shader_split.py` (`key_ctl`) and the host (`hle_nvn.c` `keys_hash`), for an engine that shares one control section among shaders that differ only there. It must stay clear of `+0x700..+0x75f`, which the tools read. A shader chain input |
| `shader_groups`, `shader_note` | `shader_split.py` source groups and the map header note. Both are shader inputs: changing either one, even by a word, builds every shader of the game again |
