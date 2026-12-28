// ---------------- An upscaler network's matrix work on the NPU (ONNX Runtime's QNN execution provider, Qualcomm's HTP backend) ----------------
// gfx_vk_npu.inc runs the network in three parts and hands this file the middle: each frame's tiles as the in-part dumped them, the result tiles back for the out-part.
// Nothing of the NPU's runtime is in the repository or the APK: ONNX Runtime 1.21.0 (onnxruntime-android-qnn, QNN built in; 1.22 dropped it) and Qualcomm's QNN runtime
// 2.53.0 (qnn-runtime) are what the player downloads from Maven Central in the launcher's NPU section into <files>/npu, each library checked against the SHA-256 pinned
// below; and the network is built here from the game's own weights, which the in-part copies off the GPU at the first dispatch.
// - The graph, on the frame layout of the NDSR networks (spv_npu_split.py: the in-part lays its tile's luma where it lies in the frame, so the tiles meet where they
//   overlap; the out-part reads its result block from a frame of them): a 16x16 convolution, stride npu_shape.stride, 1 -> 256 channels (stage 1: its two branches of
//   (A X^T) B as one kernel); then per later stage a ReLU and a 1x1 convolution, 256 -> 256, the last 256 -> block x block; depth to space by block (each patch's
//   block). The kernels come from the weights' matrix fragments (the m16n8k16 A and B layouts, as the shader reads them), stage s's A at bytes 2048 s and + 1024, its B
//   at + 512 and + 1536. Ocarina of Time's networks: fa3033d05c0a41d6 (1440x810) three stages, stride 6, 8x8 blocks of the last stage's 8 rows of A and one 16x8 B,
//   transposed; 8df148d58b7cbe8e (1707x960), aad7ea7e5c02f41d (1280x720) and 04135bb812a0d66e (960x540) six stages, strides 10, 8 and 6, each patch's 16x16 cropped to
//   its top-left 12x12, not transposed. The work folder's tile_check.py and frame_check.py proved this on the game's own buffers (DM_VK_NPU_SAVE): the GPU's result
//   against this model in float64 to fp16 rounding (fa3033d05c0a41d6 at the lake: correlation 0.99998, largest difference 0.002; at Kokiri 04135bb812a0d66e 0.99999 and
//   0.002, aad7ea7e5c02f41d 0.99999 and 0.0016, 8df148d58b7cbe8e 0.9988 and 0.016, mean 0.0001: that network's own fp16 noise, as large between an fp16 form of the
//   model and the model; transposed the correlation is 0.09-0.14)
// - Compiled for the HTP in fp16 at first use (0.3-1 s, on the caller's worker thread) and kept as a context binary, <dir>/ctx_<key>_<groups>_<hash>.onnx (the hash of the
//   model, which holds the weights and the frame's size), which the next start loads in about 0.1 s
#include "npu_rt.h"
#include "npu_check.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <CommonCrypto/CommonDigest.h>
#include "../third_party/onnxruntime/onnxruntime_c_api.h"

#define NLOG(...) do { flockfile(stderr); fprintf(stderr, "[dm] " __VA_ARGS__); fputc('\n', stderr); funlockfile(stderr); } while (0)   // dm.h's LOG

// The runtime's files: name, size, SHA-256 (the launcher's download pins the same; the archives' own: onnxruntime-android-qnn-1.21.0.aar, qnn-runtime-2.53.0.aar).
// In loading order: ONNX Runtime's QNN provider loads the HTP backend by its path (backend_path), which loads the V79 stub (and through it the DSP's skel, which the DSP's
// loader reads from ADSP_LIBRARY_PATH) and the graph preparer by name: found among the libraries already loaded
static const struct { const char *name; long size; const char *sha; } k_npu_files[] = {
    {"libQnnSystem.so", 4319464, "edb7a38e50fb1351aa45a21150bf7b21f04ee9ff1276d4e420c23d5462141de3"},
    {"libQnnHtpV79Stub.so", 816224, "857c2ee1ffc341c92284a4247f0259b1a6179fd6cc62d680266368c49589ed7e"},
    {"libQnnHtpPrepare.so", 91626448, "76c4c6aebd2a8b2d1b124c883204fec671eb3b8294a9efe95f47b60198a54757"},
    {"libQnnHtp.so", 5124472, "327c4d8d0fde344f179e01a45d5f1a87ceb8b2781dc832ee40a16b00ad6354a3"},
    {"libonnxruntime.so", 19011816, "d8a6a6a0a3557ea0c443b485da8832eefe4f00032025f051128e6ae693ab0995"},
    {"libQnnHtpV79Skel.so", 20689620, "d367934aa9342ac617e2b7d835be60fd24c5742d8a33dca4e5405260577600d4"},   // the DSP's: read by its loader, not loaded here
};
#define NPU_NFILES (sizeof k_npu_files / sizeof *k_npu_files)
#define NPU_NLOAD 5

static void why_set(char *why, size_t n, const char *fmt, ...) { if (!why || !n) return; va_list a; va_start(a, fmt); vsnprintf(why, n, fmt, a); va_end(a); }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

// ---- the files: a copy in ext (a tester's adb push) taken into dir when its SHA-256 is the pinned one; in dir, a file of the pinned size counts (only the app writes there)
static int file_size_is(const char *p, long size) { struct stat st; return !stat(p, &st) && S_ISREG(st.st_mode) && st.st_size == size; }
static int copy_checked(const char *from, const char *to, const char *sha) {   // 1: copied and its hash the pinned one
    int in = open(from, O_RDONLY | O_CLOEXEC); if (in < 0) return 0;
    char tmp[700]; snprintf(tmp, sizeof tmp, "%s.part", to);
    int out = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600); if (out < 0) { close(in); return 0; }
    CC_SHA256_CTX c; CC_SHA256_Init(&c); static unsigned char buf[1 << 20]; ssize_t r; int ok = 1;
    while ((r = read(in, buf, sizeof buf)) > 0) { CC_SHA256_Update(&c, buf, (CC_LONG)r); if (write(out, buf, (size_t)r) != r) { ok = 0; break; } }
    if (r < 0) ok = 0;
    close(in); if (close(out)) ok = 0;
    unsigned char md[32]; CC_SHA256_Final(md, &c); char hex[65]; for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", md[i]);
    if (ok && strcmp(hex, sha)) { NLOG("[RED] [npu] %s: its SHA-256 is %s, not the pinned %s: not taken", from, hex, sha); ok = 0; }
    if (ok && rename(tmp, to)) ok = 0;
    if (!ok) unlink(tmp);
    return ok;
}

static const OrtApi *g_ort;
static OrtEnv *g_env;
static char g_dir[512];
static int ort_err(OrtStatus *s, char *why, size_t n, const char *what) {   // 1: no error
    if (!s) return 1;
    why_set(why, n, "%s: %s", what, g_ort->GetErrorMessage(s)); g_ort->ReleaseStatus(s); return 0;
}

int npu_rt_load(const char *dir, const char *ext, char *why, size_t nwhy) {
    static int state; static char said[200];   // 1 loaded, -1 failed (said why)
    if (state) { if (state < 0) why_set(why, nwhy, "%s", said); return state > 0; }
    state = -1;
    if (access("/dev/fastrpc-cdsp", R_OK | W_OK)) {   // the compute DSP's FastRPC device: an Odin 3 has none until root switches the NPU on (it is off after every restart)
        why_set(said, sizeof said, "no NPU device (/dev/fastrpc-cdsp: %s): the NPU is off", strerror(errno)); why_set(why, nwhy, "%s", said); return 0; }
    mkdir(dir, 0700);
    char p[700], q[700];
    for (size_t i = 0; i < NPU_NFILES; i++) {
        snprintf(p, sizeof p, "%s/%s", dir, k_npu_files[i].name);
        if (file_size_is(p, k_npu_files[i].size)) continue;
        if (ext) { snprintf(q, sizeof q, "%s/%s", ext, k_npu_files[i].name);
            if (file_size_is(q, k_npu_files[i].size) && copy_checked(q, p, k_npu_files[i].sha)) { NLOG("[npu] %s taken from %s (its SHA-256 the pinned one)", k_npu_files[i].name, ext); continue; } }
        why_set(said, sizeof said, "%s is not in %s (the launcher's NPU section downloads it)", k_npu_files[i].name, dir); why_set(why, nwhy, "%s", said); return 0;
    }
    // the DSP's loader reads the skel from the folders in ADSP_LIBRARY_PATH (FastRPC's apps_std), which front_android.c sets at the start (no setenv beside other threads)
    const char *alp = getenv("ADSP_LIBRARY_PATH");
    if (!alp || strncmp(alp, dir, strlen(dir))) NLOG("[RED] [npu] ADSP_LIBRARY_PATH is %s, not %s first: the DSP may not find libQnnHtpV79Skel.so", alp ? alp : "unset", dir);
    void *h = NULL;
    for (int i = 0; i < NPU_NLOAD; i++) {
        snprintf(p, sizeof p, "%s/%s", dir, k_npu_files[i].name);
        h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
        if (!h) { const char *e = dlerror(); why_set(said, sizeof said, "dlopen %s: %s", k_npu_files[i].name, e ? e : "?"); why_set(why, nwhy, "%s", said); return 0; }
    }
    const OrtApiBase *(*base)(void) = (const OrtApiBase *(*)(void))dlsym(h, "OrtGetApiBase");
    g_ort = base ? base()->GetApi(ORT_API_VERSION) : NULL;
    if (!g_ort) { why_set(said, sizeof said, "libonnxruntime.so has no API version %d", ORT_API_VERSION); why_set(why, nwhy, "%s", said); return 0; }
    if (!ort_err(g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "dm_npu", &g_env), said, sizeof said, "CreateEnv")) { why_set(why, nwhy, "%s", said); return 0; }
    snprintf(g_dir, sizeof g_dir, "%s", dir);
    NLOG("[npu] ONNX Runtime %s and QNN's HTP backend loaded from %s", base()->GetVersionString(), dir);
    state = 1; return 1;
}

// ---- A protobuf writer, for the ONNX model (onnx.proto's field numbers)
typedef struct { uint8_t *p; size_t n, cap; int bad; } pb;
static void pb_put(pb *b, const void *d, size_t n) {
    if (b->bad) return;
    if (b->n + n > b->cap) { size_t c = b->cap ? b->cap : 256; while (c < b->n + n) c *= 2; uint8_t *q = realloc(b->p, c); if (!q) { b->bad = 1; return; } b->p = q; b->cap = c; }
    memcpy(b->p + b->n, d, n); b->n += n;
}
static void pb_var(pb *b, uint64_t v) { uint8_t t[10]; int k = 0; do { t[k++] = (uint8_t)((v & 0x7f) | (v > 0x7f ? 0x80 : 0)); v >>= 7; } while (v); pb_put(b, t, (size_t)k); }
static void pb_key(pb *b, int f, int wt) { pb_var(b, (uint64_t)f << 3 | (unsigned)wt); }
static void pb_i(pb *b, int f, int64_t v) { pb_key(b, f, 0); pb_var(b, (uint64_t)v); }
static void pb_raw(pb *b, int f, const void *d, size_t n) { pb_key(b, f, 2); pb_var(b, n); pb_put(b, d, n); }
static void pb_s(pb *b, int f, const char *s) { pb_raw(b, f, s, strlen(s)); }
static void pb_m(pb *b, int f, pb *m) { if (m->bad) b->bad = 1; pb_raw(b, f, m->p, m->n); free(m->p); memset(m, 0, sizeof *m); }
enum { T_FLOAT16 = 10, T_INT64 = 7 };
static void ox_init(pb *g, const char *name, int dt, const int64_t *dims, int nd, const void *data, size_t bytes) {   // GraphProto.initializer: a TensorProto
    pb t = {0}; for (int i = 0; i < nd; i++) pb_i(&t, 1, dims[i]);
    pb_i(&t, 2, dt); pb_s(&t, 8, name); pb_raw(&t, 9, data, bytes); pb_m(g, 5, &t);
}
static void ox_i64(pb *g, const char *name, const int64_t *v, int n) { int64_t d = n; ox_init(g, name, T_INT64, &d, 1, v, (size_t)n * 8); }
static void ox_value(pb *g, int field, const char *name, int dt, const int64_t *dims, int nd) {   // GraphProto.input (11) / output (12): a ValueInfoProto
    pb sh = {0}; for (int i = 0; i < nd; i++) { pb d = {0}; pb_i(&d, 1, dims[i]); pb_m(&sh, 1, &d); }
    pb tt = {0}; pb_i(&tt, 1, dt); pb_m(&tt, 2, &sh);
    pb ty = {0}; pb_m(&ty, 1, &tt);
    pb v = {0}; pb_s(&v, 1, name); pb_m(&v, 2, &ty); pb_m(g, field, &v);
}
typedef struct { const char *name; int type; int64_t i; const int64_t *ints; int n; const char *s; } ox_attr;   // type: 2 INT, 3 STRING, 7 INTS (AttributeProto.AttributeType)
static void ox_node(pb *g, const char *op, const char *in0, const char *in1, const char *in2, const char *in3, const char *out, const ox_attr *at, int nat) {
    pb n = {0}; const char *in[4] = {in0, in1, in2, in3};
    for (int i = 0; i < 4 && in[i]; i++) pb_s(&n, 1, in[i]);
    pb_s(&n, 2, out); pb_s(&n, 3, out); pb_s(&n, 4, op);
    for (int i = 0; i < nat; i++) {
        pb a = {0}; pb_s(&a, 1, at[i].name); pb_i(&a, 20, at[i].type);
        if (at[i].type == 2) pb_i(&a, 3, at[i].i); else if (at[i].type == 3) pb_s(&a, 4, at[i].s); else for (int k = 0; k < at[i].n; k++) pb_i(&a, 8, at[i].ints[k]);
        pb_m(&n, 5, &a);
    }
    pb_m(g, 1, &n);
}

// ---- The network's kernels from its weights: the matrix fragments as the shader reads them (m16n8k16: an A tile is 4 words a lane, a B tile 2), stages of two
// branches, Y = (A1 X^T) B1 + (A2 X^T) B2 per 16x16 patch X (the input's luma, then the last stage's ReLU), the last one block x block of it
static double half_of(uint32_t w, int hi) { uint16_t h = (uint16_t)(hi ? w >> 16 : w); _Float16 f; memcpy(&f, &h, 2); return (double)f; }
static void tile_a(const uint32_t *W, uint32_t o, double M[16][16]) {   // o: byte offset
    for (int lane = 0; lane < 32; lane++) { int G = lane >> 2, T = lane & 3; uint32_t wd = (uint32_t)(lane * 16 + o) / 4;
        for (int e = 0; e < 2; e++) { M[G][2*T+e] = half_of(W[wd], e); M[G+8][2*T+e] = half_of(W[wd+1], e); M[G][2*T+8+e] = half_of(W[wd+2], e); M[G+8][2*T+8+e] = half_of(W[wd+3], e); } }
}
static void tile_b(const uint32_t *W, uint32_t o, double M[16][16], int col0) {   // a 16x8 B tile into columns col0..col0+7
    for (int lane = 0; lane < 32; lane++) { int G = lane >> 2, T = lane & 3; uint32_t wd = (uint32_t)(lane * 16 + o) / 4;
        for (int e = 0; e < 2; e++) { M[2*T+e][col0+G] = half_of(W[wd], e); M[2*T+8+e][col0+G] = half_of(W[wd+1], e); } }
}
#define NPU_STAGES_MAX 6
static int weight_words(const npu_shape *sh) { return 512 * sh->stages; }   // the last fragment read: stage S-1's second B at byte 2048 (S-1) + 1536 (+ 8), lane 31
// k1 [256][16][16] (stage 1), km [stages - 2][256][256] (the stages between), kl [block * block][256] (the last: channel u * block + v, the block's row u, column v)
static void kernels(const uint32_t *W, const npu_shape *sh, _Float16 *k1, _Float16 *km, _Float16 *kl) {
    static double A[NPU_STAGES_MAX][2][16][16], B[NPU_STAGES_MAX][2][16][16];
    memset(A, 0, sizeof A); memset(B, 0, sizeof B);
    const int S = sh->stages, blk = sh->block;
    for (int s = 0; s < S; s++) for (int b = 0; b < 2; b++) {
        uint32_t ao = 2048u * (uint32_t)s + 1024u * (uint32_t)b, bo = ao + 512;
        tile_a(W, ao, A[s][b]); tile_b(W, bo, B[s][b], 0);
        if (s < S - 1 || blk > 8) tile_b(W, bo + 8, B[s][b], 8);   // (the 3-stage network's last B is 16x8)
    }
    // stage 1: out channel m*16+q, at patch row r, column x: sum_b A1[b][m][x] B1[b][r][q]
    for (int m = 0; m < 16; m++) for (int q = 0; q < 16; q++) for (int r = 0; r < 16; r++) for (int x = 0; x < 16; x++)
        k1[((m * 16 + q) * 16 + r) * 16 + x] = (_Float16)(A[0][0][m][x] * B[0][0][r][q] + A[0][1][m][x] * B[0][1][r][q]);
    // the stages between: out i*16+l from in m*16+q: sum_b A[b][i][q] B[b][m][l]
    for (int s = 1; s < S - 1; s++) { _Float16 *k = km + (size_t)(s - 1) * 256 * 256;
        for (int i = 0; i < 16; i++) for (int l = 0; l < 16; l++) for (int m = 0; m < 16; m++) for (int q = 0; q < 16; q++)
            k[(i * 16 + l) * 256 + m * 16 + q] = (_Float16)(A[s][0][i][q] * B[s][0][m][l] + A[s][1][i][q] * B[s][1][m][l]); }
    // the last: Y[a][c] = sum_b A[b][a][l] R[i][l] B[b][i][c] at the block's row u, column v: (a, c) = (u, v), or (v, u) transposed
    for (int u = 0; u < blk; u++) for (int v = 0; v < blk; v++) { int a = sh->transposed ? v : u, c = sh->transposed ? u : v;
        for (int i = 0; i < 16; i++) for (int l = 0; l < 16; l++)
            kl[(u * blk + v) * 256 + i * 16 + l] = (_Float16)(A[S - 1][0][a][l] * B[S - 1][0][i][c] + A[S - 1][1][a][l] * B[S - 1][1][i][c]); }
}
// The model on the frame layout: input x [1, 1, ih, iw] fp16 (the luma the in-part wrote, its tiles laid where they overlap), output y [1, 1, oh, ow] fp16 (the result
// frame the out-part reads): no slicing or padding, so QNN tiles the convolutions across the picture. (The tiles one by one, as a batch of 1020, did not compile: QNN
// keeps a batch whole, and the first convolution then wanted 0x1fe0000 bytes of the HTP's 8 MB of TCM, "A single op ... requires ... greater than the TCM size".)
// NULL when out of memory or the sizes do not fit the network's step (stride input rows a patch, block output rows). A picture may be up to stride - 1 halves wider or
// taller than its patches reach: the convolution, with no padding, leaves them out (ONNX's floor). The networks of an odd stride have one more half a row than they read
// (b106afba1a18faa9: 1130 at 40 groups across, its 160 patches 7 apart reaching 1129; 7c511cc23ff85d14: 872, 871), the last word's second half being the next tile's,
// and their graphs were refused for it (2026-12-15)
static uint8_t *model(const uint32_t *W, const npu_shape *sh, uint32_t ih, uint32_t iw, uint32_t oh, uint32_t ow, size_t *n) {
    const int S = sh->stages, st = sh->stride, blk = sh->block;
    if (S < 2 || S > NPU_STAGES_MAX || st < 1 || blk < 1 || blk > 16) return NULL;
    if (ih < 16 || iw < 16 || oh != ((ih - 16) / st + 1) * blk || ow != ((iw - 16) / st + 1) * blk) return NULL;
    size_t nm = (size_t)(S - 2) * 256 * 256, nl = (size_t)blk * blk * 256;
    _Float16 *k1 = malloc(256 * 256 * 2), *km = malloc(nm ? nm * 2 : 2), *kl = malloc(nl * 2);
    if (!k1 || !km || !kl) { free(k1); free(km); free(kl); return NULL; }
    kernels(W, sh, k1, km, kl);
    pb gr = {0}; char kn[8], yn[8], rn[8], prev[8];
    { int64_t d[4] = {256, 1, 16, 16}; ox_init(&gr, "k1", T_FLOAT16, d, 4, k1, 256 * 256 * 2); }
    for (int s = 2; s < S; s++) { int64_t d[4] = {256, 256, 1, 1}; snprintf(kn, sizeof kn, "k%d", s); ox_init(&gr, kn, T_FLOAT16, d, 4, km + (size_t)(s - 2) * 256 * 256, 256 * 256 * 2); }
    { int64_t d[4] = {blk * blk, 256, 1, 1}; snprintf(kn, sizeof kn, "k%d", S); ox_init(&gr, kn, T_FLOAT16, d, 4, kl, nl * 2); }
    free(k1); free(km); free(kl);
    const int64_t ss[2] = {st, st}, k16[2] = {16, 16}, k1x1[2] = {1, 1}, xs[4] = {1, 1, ih, iw}, ys[4] = {1, 1, oh, ow};
    { ox_attr a[2] = {{"kernel_shape", 7, 0, k16, 2, NULL}, {"strides", 7, 0, ss, 2, NULL}}; ox_node(&gr, "Conv", "x", "k1", NULL, NULL, "y1", a, 2); }   // [1, 256, oh/block, ow/block]: one channel a (m, q)
    snprintf(prev, sizeof prev, "y1");
    for (int s = 2; s <= S; s++) {   // ReLU, then the stage's 1x1 convolution (the last: [1, block * block, oh/block, ow/block])
        snprintf(rn, sizeof rn, "r%d", s - 1); snprintf(kn, sizeof kn, "k%d", s); snprintf(yn, sizeof yn, "y%d", s);
        ox_node(&gr, "Relu", prev, NULL, NULL, NULL, rn, NULL, 0);
        ox_attr a[1] = {{"kernel_shape", 7, 0, k1x1, 2, NULL}}; ox_node(&gr, "Conv", rn, kn, NULL, NULL, yn, a, 1);
        snprintf(prev, sizeof prev, "%s", yn);
    }
    { ox_attr a[2] = {{"blocksize", 2, blk, NULL, 0, NULL}, {"mode", 3, 0, NULL, 0, "DCR"}}; ox_node(&gr, "DepthToSpace", prev, NULL, NULL, NULL, "y", a, 2); }   // each patch's block
    ox_value(&gr, 11, "x", T_FLOAT16, xs, 4); ox_value(&gr, 12, "y", T_FLOAT16, ys, 4);
    pb_s(&gr, 2, "dm_npu_middle");
    pb m = {0}; pb_i(&m, 1, 8); pb_s(&m, 2, "dm_npu");   // IR version 8
    pb_m(&m, 7, &gr);
    { pb os = {0}; pb_s(&os, 1, ""); pb_i(&os, 2, 17); pb_m(&m, 8, &os); }   // the default domain, opset 17
    if (m.bad) { free(m.p); return NULL; }
    *n = m.n; return m.p;
}
static uint64_t fnv64(const uint8_t *p, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; } return h; }

struct npu_sess { OrtSession *s; OrtMemoryInfo *mi; int64_t xd[4], yd[4]; size_t xb, yb; };
static OrtSessionOptions *sess_opts(const char *ctx_out, char *why, size_t nwhy) {   // ctx_out: the file to keep the compiled form in, or NULL
    OrtSessionOptions *so = NULL;
    if (!ort_err(g_ort->CreateSessionOptions(&so), why, nwhy, "CreateSessionOptions")) return NULL;
    char be[600]; snprintf(be, sizeof be, "%s/libQnnHtp.so", g_dir);
    const char *k[4] = {"backend_path", "htp_performance_mode", "enable_htp_fp16_precision", "htp_graph_finalization_optimization_mode"};
    const char *v[4] = {be, "burst", "1", "3"};
    int ok = ort_err(g_ort->SetIntraOpNumThreads(so, 1), why, nwhy, "SetIntraOpNumThreads")
          && ort_err(g_ort->AddSessionConfigEntry(so, "session.disable_cpu_ep_fallback", "1"), why, nwhy, "disable_cpu_ep_fallback");   // all of it on the NPU, or no session
    if (ok && ctx_out) ok = ort_err(g_ort->AddSessionConfigEntry(so, "ep.context_enable", "1"), why, nwhy, "ep.context_enable")
                         && ort_err(g_ort->AddSessionConfigEntry(so, "ep.context_embed_mode", "1"), why, nwhy, "ep.context_embed_mode")
                         && ort_err(g_ort->AddSessionConfigEntry(so, "ep.context_file_path", ctx_out), why, nwhy, "ep.context_file_path");
    ok = ok && ort_err(g_ort->SessionOptionsAppendExecutionProvider(so, "QNN", k, v, 4), why, nwhy, "the QNN provider");
    if (!ok) { g_ort->ReleaseSessionOptions(so); return NULL; }
    return so;
}

npu_sess *npu_rt_make(const char *dir, const char *key, const uint32_t *w, size_t nw, const npu_shape *sh, uint32_t ih, uint32_t iw, uint32_t oh, uint32_t ow, char *why, size_t nwhy) {
    if (!g_ort || !g_env) { why_set(why, nwhy, "the runtime is not loaded"); return NULL; }
    if (sh->stages < 2 || sh->stages > NPU_STAGES_MAX) { why_set(why, nwhy, "a network of %d stages (2 to %d are built)", sh->stages, NPU_STAGES_MAX); return NULL; }
    if (nw < (size_t)weight_words(sh)) { why_set(why, nwhy, "%zu words of weights, not %d", nw, weight_words(sh)); return NULL; }
    size_t mn = 0; uint8_t *m = model(w, sh, ih, iw, oh, ow, &mn);
    if (!m) { why_set(why, nwhy, "no model for %ux%u -> %ux%u (not the network's step: %d stages, stride %d, %dx%d blocks; or out of memory)", iw, ih, ow, oh, sh->stages, sh->stride, sh->block, sh->block); return NULL; }
    const int keep = key != NULL; if (!keep) key = "of the check";
    char ctx[700]; snprintf(ctx, sizeof ctx, "%s/ctx_%.16s_%ux%u_%016llx.onnx", dir, key, iw, ih, (unsigned long long)fnv64(m, mn));
    OrtSession *s = NULL; double t0 = now_ms(); const char *how = NULL;
    if (keep && !access(ctx, R_OK)) {   // the compiled form from an earlier start
        OrtSessionOptions *so = sess_opts(NULL, why, nwhy);
        if (so) { OrtStatus *st = g_ort->CreateSession(g_env, ctx, so, &s); g_ort->ReleaseSessionOptions(so);
            if (st) { NLOG("[RED] [npu] %s: kept compiled form not loaded (%s): compiled again", ctx, g_ort->GetErrorMessage(st)); g_ort->ReleaseStatus(st); s = NULL; unlink(ctx); }
            else how = "its compiled form loaded"; }
    }
    if (!s) {
        OrtSessionOptions *so = sess_opts(keep ? ctx : NULL, why, nwhy); if (!so) { free(m); return NULL; }
        OrtStatus *st = g_ort->CreateSessionFromArray(g_env, m, mn, so, &s); g_ort->ReleaseSessionOptions(so);
        if (!ort_err(st, why, nwhy, "compiling the graph for the NPU")) { free(m); if (keep) unlink(ctx); return NULL; }
        how = !keep ? "compiled" : access(ctx, R_OK) ? "compiled (its compiled form not kept)" : "compiled and kept";
    }
    free(m);
    npu_sess *r = calloc(1, sizeof *r); if (!r) { g_ort->ReleaseSession(s); why_set(why, nwhy, "out of memory"); return NULL; }
    r->s = s; r->xd[0] = r->xd[1] = r->yd[0] = r->yd[1] = 1; r->xd[2] = ih; r->xd[3] = iw; r->yd[2] = oh; r->yd[3] = ow;
    r->xb = (size_t)ih * iw * 2; r->yb = (size_t)oh * ow * 2;
    if (!ort_err(g_ort->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &r->mi), why, nwhy, "CreateCpuMemoryInfo")) { npu_rt_free(r); return NULL; }
    NLOG("[npu] network %.16s, %ux%u to %ux%u: %s in %.0f ms (%s)", key, iw, ih, ow, oh, how, now_ms() - t0, keep ? ctx : "not kept");
    return r;
}

int npu_rt_run(npu_sess *s, const void *in, void *out, char *why, size_t nwhy) {
    OrtValue *vi = NULL, *vo = NULL; int ok;
    ok = ort_err(g_ort->CreateTensorWithDataAsOrtValue(s->mi, (void *)in, s->xb, s->xd, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &vi), why, nwhy, "input tensor")
      && ort_err(g_ort->CreateTensorWithDataAsOrtValue(s->mi, out, s->yb, s->yd, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &vo), why, nwhy, "output tensor");
    const char *ins[1] = {"x"}, *outs[1] = {"y"};
    if (ok) ok = ort_err(g_ort->Run(s->s, NULL, ins, (const OrtValue *const *)&vi, 1, outs, 1, &vo), why, nwhy, "Run");
    if (vi) g_ort->ReleaseValue(vi);
    if (vo) g_ort->ReleaseValue(vo);
    return ok;
}

void npu_rt_free(npu_sess *s) {
    if (!s) return;
    if (s->mi) g_ort->ReleaseMemoryInfo(s->mi);
    if (s->s) g_ort->ReleaseSession(s->s);
    free(s);
}

// See npu_check.h
int npu_rt_check(const char *dir, char *detail, size_t nd, char *why, size_t nwhy) {
    static const npu_shape sh = {3, NPU_CK_STEP, NPU_CK_BLK, 1}; const double t0 = now_ms(); int r = -1; npu_ck_res q = {0}; npu_sess *ss = NULL;
    uint32_t *w = malloc(NPU_CK_WORDS * 4); _Float16 *k1 = malloc(256 * 256 * 2), *k2 = malloc(256 * 256 * 2), *k3 = malloc(NPU_CK_BLK * NPU_CK_BLK * 256 * 2);
    _Float16 *p = malloc((size_t)NPU_CK_W * NPU_CK_H * 2), *in = malloc((size_t)NPU_CK_IW * NPU_CK_IH * 2), *out = malloc((size_t)NPU_CK_N * 2); float *ref = malloc((size_t)NPU_CK_N * 4);
    if (!w || !k1 || !k2 || !k3 || !p || !in || !out || !ref) { why_set(why, nwhy, "out of memory"); goto done; }
    npu_ck_weights(w); kernels(w, &sh, k1, k2, k3); npu_ck_picture(p);
    if (!npu_ck_reference(k1, k2, k3, p, ref)) { why_set(why, nwhy, "out of memory"); goto done; }
    const double t1 = now_ms();
    if (!(ss = npu_rt_make(dir, NULL, w, NPU_CK_WORDS, &sh, NPU_CK_IH, NPU_CK_IW, NPU_CK_OH, NPU_CK_OW, why, nwhy))) goto done;
    const double t2 = now_ms(); double ms = 0;
    for (int i = 0; i < NPU_CK_SHIFTS; i++) {
        int a, b; npu_ck_place(i, &a, &b); npu_ck_input(p, a, b, in);
        for (int k = 0; k < NPU_CK_REPS; k++) {
            memset(out, 0xFF, (size_t)NPU_CK_N * 2);   // (NaN: a run that leaves a result unwritten shows)
            double t = now_ms(); if (!npu_rt_run(ss, in, out, why, nwhy)) { r = -1; goto done; }   // (no result to judge: another start may have one)
            ms += now_ms() - t; npu_ck_compare(out, ref, a, b, &q);
        }
    }
    r = npu_ck_ok(&q);
    { int n = snprintf(detail, nd, "%ld of %ld results wrong, in %d of %d runs of %.2f ms; the largest difference %.4f (%.2f is let through)", q.wrong, (long)NPU_CK_N * q.runs, q.bad, q.runs, q.runs ? ms / q.runs : 0, (double)q.largest, (double)NPU_CK_TOL);
      if (n > 0 && (size_t)n < nd && q.at[0]) snprintf(detail + n, nd - (size_t)n, "; the first at %d, %d", q.at[0] - 1, q.at[1] - 1); }
    NLOG("%s[npu] the NPU's check: %s: %s (the exact results on the CPU %.0f ms, the graph %.0f, all of it %.0f)", r ? "" : "[RED] ", r ? "passed" : "NOT PASSED", detail, t1 - t0, t2 - t1, now_ms() - t0);
done:
    npu_rt_free(ss); free(w); free(k1); free(k2); free(k3); free(p); free(in); free(out); free(ref);
    return r;
}
