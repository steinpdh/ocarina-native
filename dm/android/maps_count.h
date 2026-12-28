// The process's memory mappings by kind, against the most the kernel lets one process have (vm.max_map_count, 65,530), for a crash dump (gfx_vk_maps.inc). At that count every
// mmap, mprotect or munmap that would make one more fails with ENOMEM (errno 12), however much memory is free, and the game ends wherever the next such call was: in the guest's
// memory calls, in the driver, in malloc. Three crashes of Ocarina of Time on an Ayn Odin 3 Max ended so after 16 to 31 minutes with 3 GB free (issue #12), and their logs could not
// say what had used the mappings up. What is at each: the game's memory region (pages the game mapped and gave back, and the write tracking's read-only ones), the driver's (kgsl,
// dmabuf), malloc's blocks over 64 KB (scudo:secondary, with closed guard pages beside each). The limit is each process's own: no other app counts against it.
// Only open, read and close, on the caller's memory (static in a crash handler, which may call it: 20 KB). Plain POSIX, for dm/tools/tests/test_maps_count.py.
#pragma once
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

enum { MC_LIMIT = 65530, MC_ROOM = 1024, MC_NAMES = 64, MC_NAME = 40, MC_TOP = 10 };   // the kernel's default where the limit can't be read; at most this far under the limit counts as reached (other threads free some while the crash is handled)
typedef struct {
    int total, limit;   // total -1: /proc/self/maps could not be read
    int game[4], rest[2];   // the game's memory region: closed, open, read-only, shared (the driver's memory placed there); its other memory: private, shared
    int n, more; struct { char s[MC_NAME]; int c; } name[MC_NAMES];   // everything outside, by name; more: names past MC_NAMES
    char b[16384], line[1024];   // the file as it is read
} mc_t;

static uint64_t mc_hex(const char **p) { uint64_t v = 0; for (;; (*p)++) { char c = **p; int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; if (d < 0) return v; v = v << 4 | (uint64_t)d; } }

// One line of /proc/<pid>/maps, "lo-hi perms offset dev inode   name", without its newline. [rl, rh): the game's memory region; [gl, gh): all of its memory
static void mc_line(mc_t *m, const char *l, uint64_t rl, uint64_t rh, uint64_t gl, uint64_t gh) {
    const char *p = l; uint64_t lo = mc_hex(&p); if (*p != '-') return;
    p++; mc_hex(&p); if (*p != ' ') return;
    const char *pm = ++p; if (strnlen(pm, 4) < 4) return;
    if (strstr(p, "[page size compat]")) return;   // no mapping: a line Android adds where a library built for 16 KB pages leaves a hole; the kernel's count is without them (552 on an Odin 3)
    int shared = pm[3] == 's', r = pm[0] == 'r', w = pm[1] == 'w', closed = pm[0] == '-' && !w && pm[2] == '-';
    m->total++;
    if (lo >= rl && lo < rh) { m->game[shared ? 3 : closed ? 0 : r && !w ? 2 : 1]++; return; }
    if (lo >= gl && lo < gh) { m->rest[shared]++; return; }
    for (int f = 0; f < 4 && *p; f++) { while (*p && *p != ' ') p++; while (*p == ' ') p++; }   // past perms, offset, dev and inode
    char s[MC_NAME]; size_t k = 0;
    if (!*p) snprintf(s, sizeof s, closed ? "closed without a name" : "open without a name");
    else {
        if (!strncmp(p, "/dev/", 5) && p[5] != '_') p += 5;   // the driver's: kgsl-3d0
        else if (!strncmp(p, "/dmabuf", 7)) p = "dmabuf";   // (each buffer has a name of its own)
        else if (!strncmp(p, "/memfd:", 7)) p = "memfd";
        else if (*p == '/') p = "files";   // libraries, fonts, the pack: thousands of pieces of hundreds of files, none of which grow
        else if (!strncmp(p, "[anon:dalvik-", 13)) p = "anon:dalvik";   // the Java runtime's
        for (; *p && k < sizeof s - 1; p++) s[k++] = *p;
        while (k && s[k - 1] == ']') k--;
        size_t d = k; while (d && s[d - 1] >= '0' && s[d - 1] <= '9') d--;
        if (d && d < k && s[d - 1] == ':') k = d - 1;   // "[anon:stack_and_tls:1234]": every thread's under one name
        s[k] = 0; if (s[0] == '[') memmove(s, s + 1, k);
    }
    int i = 0; for (; i < m->n; i++) if (!strcmp(m->name[i].s, s)) break;
    if (i == m->n) { if (m->n == MC_NAMES) { m->more++; return; } memcpy(m->name[i].s, s, sizeof s); m->name[i].c = 0; m->n++; }
    m->name[i].c++;
}

static void mc_read(mc_t *m, const char *maps, const char *limit, uint64_t rl, uint64_t rh, uint64_t gl, uint64_t gh) {
    char *b = m->b, *line = m->line; size_t ll = 0; memset(m, 0, sizeof *m); m->limit = MC_LIMIT; m->total = -1;
    int fd = open(limit, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) { ssize_t k = read(fd, b, 31); close(fd); int v = 0; for (ssize_t i = 0; i < k && b[i] >= '0' && b[i] <= '9' && v < 100000000; i++) v = v * 10 + (b[i] - '0'); if (v > 0) m->limit = v; }
    if ((fd = open(maps, O_RDONLY | O_CLOEXEC)) < 0) return;
    m->total = 0;
    for (ssize_t k; (k = read(fd, b, sizeof m->b)) > 0; ) for (ssize_t i = 0; i < k; i++) {
        if (b[i] != '\n') { if (ll < sizeof m->line - 1) line[ll++] = b[i]; continue; }
        line[ll] = 0; ll = 0; mc_line(m, line, rl, rh, gl, gh); }
    close(fd);
}

// Whether the process has used its mappings up
static int mc_full(const mc_t *m) { return m->total >= 0 && m->total >= m->limit - MC_ROOM; }

// The crash dump's text, without a newline
static void mc_text(mc_t *m, char *s, size_t cap) {
    if (m->total < 0) { snprintf(s, cap, "memory mappings: not readable"); return; }
    size_t n = (size_t)snprintf(s, cap, "memory mappings: %d, and the kernel lets a process have %d (vm.max_map_count). The game's memory region: closed %d, open %d, read-only %d, shared %d; its other memory: "
        "private %d, shared %d; outside it:", m->total, m->limit, m->game[0], m->game[1], m->game[2], m->game[3], m->rest[0], m->rest[1]);
    int left = m->more; for (int i = 0; i < m->n; i++) left += m->name[i].c;
    for (int t = 0; t < MC_TOP && n < cap; t++) {
        int b = -1; for (int i = 0; i < m->n; i++) if (m->name[i].c > 0 && (b < 0 || m->name[i].c > m->name[b].c)) b = i;
        if (b < 0) break;
        n += (size_t)snprintf(s + n, cap - n, "%s %s %d", t ? "," : "", m->name[b].s, m->name[b].c); left -= m->name[b].c; m->name[b].c = 0; }
    if (left && n < cap) snprintf(s + n, cap - n, ", others %d", left);
}
