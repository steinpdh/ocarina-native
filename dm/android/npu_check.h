// The check of a phone's NPU before the game's upscaler runs on it: does it calculate correctly? Some handhelds' NPUs do not (a test of 26 AYN Thors found wrong results on
// 17: github.com/daniel-h-0/thor-npu-kit; steinpdh/ocarina-native issue 6: white dots all over the picture on an Odin 3), and QNN reports nothing: every run succeeds.
// It asks for nothing of the game's: a network of the upscaler's shape and size (three stages, 1450x826 to 1920x1088) with random weights, on a random picture, its exact
// result worked out on the CPU (npu_ck_reference). The picture repeats at the network's step (its patches 6 pixels apart: 1440 pixels across, 816 down), so the same
// picture moved by whole steps, wrapping round, has the same results moved with it: each of NPU_CK_SHIFTS places puts every value in another part of the NPU's work with
// one reference for all. At each place NPU_CK_REPS runs, every one against the reference (npu_ck_compare). Not against one another: a healthy NPU rounds a fifth of its
// results otherwise from run to run, in turns of three (an Odin 3, 2026-12-27: by a last bit or two, every run within 0.002 of the exact result).
// Self-contained (dm/tools/tests/test_npu_check.py builds it alone); npu_rt.c npu_rt_check runs it, gfx_vk_npu.inc says when
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { NPU_CK_VER = 1,   // of the check: another one makes every phone check again
       NPU_CK_STEP = 6, NPU_CK_BLK = 8, NPU_CK_PW = 240, NPU_CK_PH = 136, NPU_CK_W = NPU_CK_PW * NPU_CK_STEP, NPU_CK_H = NPU_CK_PH * NPU_CK_STEP,
       NPU_CK_IW = NPU_CK_W + 16 - NPU_CK_STEP, NPU_CK_IH = NPU_CK_H + 16 - NPU_CK_STEP, NPU_CK_OW = NPU_CK_PW * NPU_CK_BLK, NPU_CK_OH = NPU_CK_PH * NPU_CK_BLK,
       NPU_CK_N = NPU_CK_OW * NPU_CK_OH, NPU_CK_WORDS = 1536, NPU_CK_SHIFTS = 8, NPU_CK_REPS = 12 };
// A result further than this from the exact one is wrong: five times what half precision's rounding comes to on a healthy NPU (the largest of 200 million: 0.0019), and
// two and a half steps of a screen's 255
#define NPU_CK_TOL 0.01f

static uint64_t npu_ck_rand(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ull); z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static float npu_ck_unit(uint64_t *s) { return (float)(npu_ck_rand(s) >> 40) / 16777216.f; }   // 0 to under 1
static uint32_t npu_ck_half(float f) { _Float16 h = (_Float16)f; uint16_t b; memcpy(&b, &h, 2); return b; }
// The weights, as the network's storage buffer holds them: halves within -0.5..0.5, the last stage's within half of that, which keeps every stage's sums at a few units
static void npu_ck_weights(uint32_t w[NPU_CK_WORDS]) {
    uint64_t s = 0x4f434e2d4e5055ull;
    for (int i = 0; i < NPU_CK_WORDS; i++) { float k = i >= NPU_CK_WORDS / 3 * 2 ? 0.5f : 1.f; uint32_t a = npu_ck_half((npu_ck_unit(&s) - 0.5f) * k); w[i] = a | npu_ck_half((npu_ck_unit(&s) - 0.5f) * k) << 16; }
}
// The picture, NPU_CK_H rows of NPU_CK_W: squares of 48 pixels of full noise, dark noise, bright noise or a slope, as a game's luma has them, beside one another
static void npu_ck_picture(_Float16 *p) {
    uint64_t s = 0x70696374757265ull; static uint8_t kind[NPU_CK_H / 48][NPU_CK_W / 48];
    for (int y = 0; y < NPU_CK_H / 48; y++) for (int x = 0; x < NPU_CK_W / 48; x++) kind[y][x] = (uint8_t)(npu_ck_rand(&s) & 3);
    for (int y = 0; y < NPU_CK_H; y++) for (int x = 0; x < NPU_CK_W; x++) {
        float r = npu_ck_unit(&s); int k = kind[y / 48][x / 48];
        p[(size_t)y * NPU_CK_W + x] = (_Float16)(k == 0 ? r : k == 1 ? r * 0.06f : k == 2 ? 1.f - r * 0.1f : (float)(x % 48 + y % 48) / 94.f); }
}
static void npu_ck_place(int i, int *a, int *b) { *a = i * 61 % NPU_CK_PH; *b = i * 97 % NPU_CK_PW; }   // place i: steps down, steps across (0: as it is)
static void npu_ck_input(const _Float16 *p, int a, int b, _Float16 *in) {   // the picture moved by a and b steps, NPU_CK_IH rows of NPU_CK_IW
    for (int y = 0; y < NPU_CK_IH; y++) { const _Float16 *r = p + (size_t)((y + a * NPU_CK_STEP) % NPU_CK_H) * NPU_CK_W;
        for (int x = 0; x < NPU_CK_IW; x++) in[(size_t)y * NPU_CK_IW + x] = r[(x + b * NPU_CK_STEP) % NPU_CK_W]; }
}
// The exact results: patch by patch (NPU_CK_PH rows of NPU_CK_PW), each its 8x8 block. k1 [256][16][16], k2 [256][256], k3 [64][256]: npu_rt.c kernels()'s, out by in.
// In float, whose rounding is 8,000 times finer than a half's. 0: no memory
static int npu_ck_reference(const _Float16 *k1, const _Float16 *k2, const _Float16 *k3, const _Float16 *p, float *ref) {
    enum { B = NPU_CK_BLK * NPU_CK_BLK };
    float (*t1)[256] = malloc(256 * sizeof *t1), (*t2)[256] = malloc(256 * sizeof *t2), (*t3)[B] = malloc(256 * sizeof *t3);   // in by out: each input's share added to every output at once
    if (!t1 || !t2 || !t3) { free(t1); free(t2); free(t3); return 0; }
    for (int i = 0; i < 256; i++) { for (int o = 0; o < 256; o++) t1[i][o] = (float)k1[o * 256 + i], t2[i][o] = (float)k2[o * 256 + i]; for (int o = 0; o < B; o++) t3[i][o] = (float)k3[o * 256 + i]; }
    for (int r = 0; r < NPU_CK_PH; r++) for (int c = 0; c < NPU_CK_PW; c++) {
        float y1[256] = {0}, y2[256] = {0}, y3[B] = {0};
        for (int i = 0; i < 256; i++) { float v = (float)p[(size_t)((r * NPU_CK_STEP + i / 16) % NPU_CK_H) * NPU_CK_W + (c * NPU_CK_STEP + i % 16) % NPU_CK_W]; const float *t = t1[i]; for (int o = 0; o < 256; o++) y1[o] += t[o] * v; }
        for (int i = 0; i < 256; i++) if (y1[i] > 0) { const float v = y1[i], *t = t2[i]; for (int o = 0; o < 256; o++) y2[o] += t[o] * v; }
        for (int i = 0; i < 256; i++) if (y2[i] > 0) { const float v = y2[i], *t = t3[i]; for (int o = 0; o < B; o++) y3[o] += t[o] * v; }
        memcpy(ref + (size_t)(r * NPU_CK_PW + c) * B, y3, sizeof y3);
    }
    free(t1); free(t2); free(t3); return 1;
}
typedef struct { int runs, bad; long wrong; float largest; int at[2]; } npu_ck_res;   // bad: runs with a wrong result; wrong: results past NPU_CK_TOL or not numbers; largest: difference; at: the first wrong one's column and row (from 1; 0: none)
static void npu_ck_compare(const _Float16 *out, const float *ref, int a, int b, npu_ck_res *q) {
    enum { B = NPU_CK_BLK }; const long had = q->wrong;
    for (int r = 0; r < NPU_CK_PH; r++) for (int c = 0; c < NPU_CK_PW; c++) {
        const float *f = ref + (size_t)((r + a) % NPU_CK_PH * NPU_CK_PW + (c + b) % NPU_CK_PW) * B * B;
        for (int u = 0; u < B; u++) { const _Float16 *o = out + (size_t)(r * B + u) * NPU_CK_OW + c * B;
            for (int v = 0; v < B; v++) { float d = fabsf((float)o[v] - f[u * B + v]);
                if (!(d <= NPU_CK_TOL)) { if (!q->at[0]) { q->at[0] = c * B + v + 1; q->at[1] = r * B + u + 1; } q->wrong++; }   // (a NaN is no less)
                if (d > q->largest) q->largest = d; } }
    }
    q->bad += q->wrong > had; q->runs++;
}
static int npu_ck_ok(const npu_ck_res *q) { return q->runs == NPU_CK_SHIFTS * NPU_CK_REPS && !q->wrong; }

// ---- The verdict, kept in <files>/npu/check.txt (the launcher's Remove deletes it with the runtime; LauncherNpu.java reads it). First line: the word, the check's version,
// the tries so far; second: the system it was made on, whose update checks again; third: the numbers. "started" is written before a check: the app ending in it (a crash of
// the NPU's driver, or the player leaving) lets the next start try once more, and a second time counts as not passed
enum { NPU_CK_NONE, NPU_CK_PASS, NPU_CK_FAIL };
static int npu_ck_write(const char *path, const char *word, int tries, const char *sys, const char *detail) {
    char tmp[720]; snprintf(tmp, sizeof tmp, "%s.part", path); FILE *f = fopen(tmp, "w"); if (!f) return 0;
    fprintf(f, "%s %d %d\n%s\n%s\n", word, NPU_CK_VER, tries, sys, detail); int ok = !ferror(f) && !fflush(f) && !fsync(fileno(f)); if (fclose(f)) ok = 0;
    if (!ok || rename(tmp, path)) { unlink(tmp); return 0; }
    return 1;
}
static int npu_ck_read(const char *path, const char *sys, int *tries) {   // tries: checks started and not finished on this system
    char w[16] = "", l[400] = ""; int ver = 0, n = 0, r = NPU_CK_NONE; *tries = 0;
    FILE *f = fopen(path, "r"); if (!f) return r;
    if (fgets(l, sizeof l, f) && sscanf(l, "%15s %d %d", w, &ver, &n) == 3 && ver == NPU_CK_VER && fgets(l, sizeof l, f)) {
        l[strcspn(l, "\n")] = 0;
        if (!strcmp(l, sys)) { if (!strcmp(w, "pass")) r = NPU_CK_PASS; else if (!strcmp(w, "fail")) r = NPU_CK_FAIL; else if (!strcmp(w, "started")) *tries = n; } }
    fclose(f); return r;
}
