// Whether a shard of the driver's pipeline cache is rebuilt beside (gfx_vk_pcx.inc), apart from the files so that dm/tools/tests/test_pcx_rule.py can drive it.
// A shard's file only grows: a pipeline whose module the host makes otherwise (a build's rewrite, a switch such as DM_VK_RO_ANY) is compiled again and kept beside its old
// copy, which nothing asks for any more, and the driver keeps the whole file in memory. What the start-up list makes (this device's lists and the seeds) is what is live, so
// the bytes past the list's are estimated from the shard's size when it was last known to hold only the list (its lean record), scaled by the list's growth since.
#pragma once
#include <stdint.h>

enum { PCX_NONE = 0, PCX_PENDING = 1, PCX_LEAN = 2 };   // a shard's lean record: none (a file from before the records), pending (started empty in this generation, its first
                                                        // start-up list not done yet), lean (lean_b bytes when the list held lean_n pipelines)
enum { PCX_NEVER = 0, PCX_ALWAYS = 1, PCX_RULE = 2 };   // DM_VK_PC_COMPACT: 0, 1, unset
#define PCX_MIN_DEAD (64ll << 20)        // bytes past the list's worth a rebuild: at least this and a quarter of the file
#define PCX_MIN_DEAD_OVER (32ll << 20)   // ... or this, for a file past DM_VK_PC_MAX_MB

// size: the shard's bytes as loaded; n_now: the start-up list's pipelines now (graphics and compute, this device's and the seeds'); max: DM_VK_PC_MAX_MB in bytes.
// → 1: rebuild it beside; *dead: the bytes estimated past the list's (0 when it has none)
static inline int pcx_want(int64_t size, int st, int64_t lean_b, int64_t lean_n, int64_t n_now, int64_t max, int mode, int64_t *dead) {
    int64_t live = st == PCX_LEAN && lean_n > 0 && n_now > 0 ? lean_b * n_now / lean_n : st == PCX_PENDING ? size : 0;
    int64_t d = size > live ? size - live : 0; *dead = d;
    if (size <= 0 || mode == PCX_NEVER) return 0;
    if (mode == PCX_ALWAYS) return 1;
    int64_t q = size / 4; if (q < PCX_MIN_DEAD) q = PCX_MIN_DEAD;
    return d > q || (size > max && d > PCX_MIN_DEAD_OVER);
}

// A lean copy takes its shard's place only when it made what its list held: made, the entries it compiled or found (this shard's), against miss, those it could not
// make (no such shader here, or a failed build). A list that names pipelines this start cannot make is not what the shard holds: on 2026-12-16 the launcher's self test
// (no game shaders, and its own short list) built copies of both of Ocarina of Time's shards from 971 entries it made none of, and they took the shards' places at 0 MB
// instead of 253 and 245. → 1: take its place
static inline int pcx_take(int64_t made, int64_t miss) { return made > 0 && made >= miss; }

// The seeds' markers say the seeds are in the cache. A shard whose lean record was made from a list of fewer pipelines than the graphics seed alone holds was rebuilt
// without them (the self test's copies above: lean with 971 in the list, against a seed of about 8,000), so the markers no longer say what the cache holds.
// st, lean_n: the shard's lean record; gseed: the graphics seed's pipelines this start reads (0: none). → 1: the markers are stale
static inline int pcx_seed_stale(int st, int64_t lean_n, int64_t gseed) { return st == PCX_LEAN && gseed > 0 && lean_n < gseed; }
