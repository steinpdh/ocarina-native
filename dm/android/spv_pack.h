// The translated shaders as one file: <DM_SPV_DIR>.pack holds the spv folder's files (scripts/build_android_from_nsp.py pack_spv_store), and the renderer reads
// them from it when it is there (gfx_vk_draw.inc spv_file), the folder otherwise.
//   Why: adb's shell reaches the app's folder only through the phone's shared-storage FUSE daemon, where each new file costs more the more files its folder holds.
//   On the Odin3 Portal (Android 15) a file made in a folder of 48,000 took 30 ms, and 2,000 shaders unpacked in 3 s into an empty folder took 134 s into that one:
//   Ocarina of Time's 103,567 shader files never finished copying. Reading them is not slowed (the app reads its own folder past FUSE), and one file copies at the
//   cable's speed.
//   Layout (little-endian): "OCNSPVP1", u32 version (1), u32 count, u64 the index's offset, 32 bytes of the folder's digest (so that a changed folder makes a pack
//   whose first bytes differ: the install's same-file check reads the first and last MiB). At the index, count entries of 48 bytes, sorted by their names' bytes:
//   name[32] (NUL-padded), u64 offset, u32 length, u32 stored (the bytes in the pack; equal to length, as no entry is compressed yet).
// Pure C on POSIX, so dm/tools/tests/test_spv_pack.py builds it on the Mac against the script's packs.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define SPK_MAGIC "OCNSPVP1"
#define SPK_NAME 32
typedef struct { char name[SPK_NAME]; uint64_t off; uint32_t len, stored; } spk_ent;
typedef struct { char magic[8]; uint32_t ver, n; uint64_t idx; uint8_t digest[32]; } spk_head;
_Static_assert(sizeof(spk_ent) == 48, "spv.pack index entry");
_Static_assert(sizeof(spk_head) == 56, "spv.pack header");
typedef struct { int fd; uint32_t n; const spk_ent *ent; void *map; size_t mapn; uint64_t bytes; } spk;

// path → 1 with k open (its index mapped, file-backed: clean pages the kernel can drop), 0 when there is no such file, -1 when it is not a pack this reads (why says
// what is wrong)
static int spk_open(spk *k, const char *path, char *why, size_t whyn) {
    memset(k, 0, sizeof *k); k->fd = -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC); if (fd < 0) return 0;
    spk_head h; struct stat st; const char *bad = NULL;
    if (fstat(fd, &st) || pread(fd, &h, sizeof h, 0) != (ssize_t)sizeof h) bad = "shorter than its header";
    else if (memcmp(h.magic, SPK_MAGIC, 8)) bad = "not a shader pack (no OCNSPVP1 at its start)";
    else if (h.ver != 1) bad = "a pack of another version than 1";
    else if (h.idx < sizeof h || h.idx > (uint64_t)st.st_size || (uint64_t)h.n * sizeof(spk_ent) > (uint64_t)st.st_size - h.idx) bad = "cut short (its index runs past its end)";
    if (bad) { snprintf(why, whyn, "%s", bad); close(fd); return -1; }
    long pg = sysconf(_SC_PAGESIZE); uint64_t a = h.idx & ~(uint64_t)(pg > 0 ? pg - 1 : 4095);   // a mapping starts on a page (16 KiB on some Android 15 phones)
    size_t mn = (size_t)(h.idx - a) + (size_t)h.n * sizeof(spk_ent);
    void *m = h.n ? mmap(NULL, mn, PROT_READ, MAP_SHARED, fd, (off_t)a) : NULL;
    if (m == MAP_FAILED) { snprintf(why, whyn, "its index can't be mapped"); close(fd); return -1; }
    k->fd = fd; k->n = h.n; k->map = m; k->mapn = mn; k->bytes = (uint64_t)st.st_size;
    k->ent = m ? (const spk_ent *)((const char *)m + (h.idx - a)) : NULL;
    return 1;
}

static int spk_cmp(const void *key, const void *e) { return strncmp((const char *)key, ((const spk_ent *)e)->name, SPK_NAME); }

static const spk_ent *spk_find(const spk *k, const char *name) {   // the entry named name, or NULL
    if (!k->ent || strlen(name) >= SPK_NAME) return NULL;
    return (const spk_ent *)bsearch(name, k->ent, k->n, sizeof *k->ent, spk_cmp);
}

// entry e's bytes with a NUL after them (res.json is read as text), malloc'd; *n their count. NULL when it can't be read whole, or is stored in a form this does not read
static char *spk_read(const spk *k, const spk_ent *e, size_t *n) {
    if (e->stored != e->len || e->off > k->bytes || e->len > k->bytes - e->off) return NULL;
    char *b = (char *)malloc((size_t)e->len + 4); if (!b) return NULL;
    size_t got = 0;
    while (got < e->len) { ssize_t r = pread(k->fd, b + got, e->len - got, (off_t)(e->off + got)); if (r <= 0) break; got += (size_t)r; }
    if (got != e->len) { free(b); return NULL; }
    b[e->len] = 0; *n = e->len; return b;
}
