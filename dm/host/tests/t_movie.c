// The movie path without a decoder or game files: the frame step's movie signal (hle_movie.c dm_movie_hz) from pictures' times, and the pictures nn::codec hands
// the game (hle_codec_video.c): a decoder's NV12 kept as I420, read back as NV12 or RGBA, padded or cropped to the size asked for. Synthetic pictures only.
#include "../hle.h"
#undef HLE_FORCE
#define HLE_FORCE(mangled, why, ret, cname, ...) __attribute__((unused)) static ret cname(__VA_ARGS__)
#include "../hle_movie.c"
#include "../hle_codec_video.c"
#include <assert.h>

static uint64_t test_now = 1000000000ull;
uint64_t now_ns(void) { return test_now; }
// What the decoder paths name; none runs here (the picture conversion and the rate need none of it)
mav1 *mav1_new(void) { abort(); }
void mav1_free(mav1 *a) { (void)a; abort(); }
void mav1_reset(mav1 *a) { (void)a; abort(); }
int mav1_decode(mav1 *a, const uint8_t *d, size_t n, int64_t ts, mav1_picture *o) { (void)a; (void)d; (void)n; (void)ts; (void)o; abort(); }
int mav1_next(mav1 *a, int w, mav1_picture *o) { (void)a; (void)w; (void)o; abort(); }
const char *mav1_backend(const mav1 *a) { (void)a; abort(); }

// The frame step's movie signal: the fastest rate of the decoders that handed out a picture in the last MD_PLAYING_NS, from their pictures' times (ns)
static void rate(void) {
    static int video, other;
    assert(!dm_movie_hz() && !dm_movie_playing());
    dm_movie_picture(&video, "nn::codec", 0); assert(!dm_movie_hz());   // one picture gives no rate yet
    test_now += 33000000; dm_movie_picture(&video, "nn::codec", 33333333); assert(dm_movie_hz() == 30 && dm_movie_playing());   // 33.3 ms apart: 30 a second
    test_now += MD_PLAYING_NS - 1; assert(dm_movie_hz() == 30);
    test_now += 1; assert(!dm_movie_hz());   // nothing handed out for MD_PLAYING_NS: no movie
    dm_movie_picture(&video, "nn::codec", 2000000000); assert(dm_movie_hz() == 30);   // after a pause the decoder keeps its rate
    dm_movie_picture(&other, "nn::codec", 0); test_now += 16000000; dm_movie_picture(&other, "nn::codec", 16666667); assert(dm_movie_hz() == 60);   // two decoders: the faster one's rate
    dm_movie_stopped(&other); assert(dm_movie_hz() == 30);   // a stopped decoder leaves at once
    dm_movie_stopped(&video); assert(!dm_movie_hz());
    for (int k = 0; k < 20; k++) {   // whole milliseconds (Ocarina of Time's times), 16 and 17 apart: 60 over the window
        test_now += 16666667; dm_movie_picture(&other, "nn::codec", (int64_t)k * 16667 / 1000 * 1000000);
        if (k >= MD_RATE_PICS) assert(dm_movie_hz() == 60);
    }
    dm_movie_stopped(&other);
    for (int k = 0; k < 5; k++) { test_now += 16666667; dm_movie_picture(&video, "nn::codec", 0); assert(!dm_movie_hz()); }   // times that give no rate give none
    dm_movie_stopped(&video);
}

// A w x h NV12 picture of one colour as a decoder gives it: rows at strides wider than the picture
static mav1_picture nv12(int w, int h, uint8_t y, uint8_t u, uint8_t v, int matrix, int full, uint8_t *buf) {
    size_t ys = (size_t)w + 32, uvs = (size_t)w + 48; uint8_t *py = buf, *puv = buf + ys * (size_t)h;
    memset(buf, 0xEE, ys * (size_t)h + uvs * (size_t)((h + 1) / 2));   // the rows' padding, which must not come through
    for (int r = 0; r < h; r++) memset(py + r * ys, y, (size_t)w);
    for (int r = 0; r < (h + 1) / 2; r++) for (int x = 0; x < (w + 1) / 2; x++) { puv[r * uvs + 2 * x] = u; puv[r * uvs + 2 * x + 1] = v; }
    return (mav1_picture){ .y = py, .uv = puv, .ystride = ys, .uvstride = uvs, .w = w, .h = h, .matrix = matrix, .full_range = full };
}
static void pictures(void) {
    static uint8_t buf[1 << 16], out[1 << 16];
    // BT.601 studio-range red (Y 81, Cb 90, Cr 240), an odd size: chroma rows and columns round up
    mav1_picture p = nv12(15, 9, 81, 90, 240, 1, 0, buf);
    cv_img *c = av1_to_i420(&p);
    assert(c && c->w == 15 && c->h == 9 && !c->b709 && !c->full && c->stride[0] == 15 && c->stride[1] == 8);
    for (int r = 0; r < 9; r++) for (int x = 0; x < 15; x++) assert(c->planes[0][r * 15 + x] == 81);
    for (int r = 0; r < 5; r++) for (int x = 0; x < 8; x++) assert(c->planes[1][r * 8 + x] == 90 && c->planes[2][r * 8 + x] == 240);
    md_rgba(c, out, 15, 9);
    for (int i = 0; i < 15 * 9; i++) assert(out[4 * i] >= 250 && out[4 * i + 1] <= 5 && out[4 * i + 2] <= 5 && out[4 * i + 3] == 255);
    md_nv12(c, out, 14, 8);   // cropped: the first 14 x 8 of the picture
    for (int i = 0; i < 14 * 8; i++) assert(out[i] == 81);
    for (int i = 0; i < 14 * 4; i += 2) assert(out[14 * 8 + i] == 90 && out[14 * 8 + i + 1] == 240);
    md_nv12(c, out, 32, 16);   // padded: the picture at the top left, black around it
    for (int r = 0; r < 16; r++) for (int x = 0; x < 32; x++) assert(out[r * 32 + x] == (r < 9 && x < 15 ? 81 : 16));
    for (int r = 0; r < 8; r++) for (int x = 0; x < 16; x++) assert(out[512 + r * 32 + 2 * x] == (r < 5 && x < 8 ? 90 : 128));
    md_rgba(c, out, 32, 16);
    assert(out[0] >= 250 && out[(16 * 4) * 4 + 4 * 4] >= 250 && !out[(32 * 15 + 31) * 4] && out[(32 * 15 + 31) * 4 + 3] == 255);   // black and opaque around it
    free(c);
    // BT.709 full-range white and the matrix the decoder declares
    p = nv12(16, 16, 255, 128, 128, 2, 1, buf); c = av1_to_i420(&p);
    assert(c->b709 && c->full);
    md_rgba(c, out, 16, 16);
    for (int i = 0; i < 16 * 16 * 4; i++) assert(out[i] == 255);
    free(c);
    // BT.709 studio-range blue (Y 32, Cb 240, Cr 118): its coefficients, not BT.601's (whose blue would be 245)
    p = nv12(16, 16, 32, 240, 118, 2, 0, buf); c = av1_to_i420(&p);
    md_rgba(c, out, 16, 16);
    assert(out[0] <= 5 && out[1] <= 5 && out[2] >= 250);
    free(c);
}

int main(void) {
    rate();
    pictures();
    puts("t_movie: PASS");
    return 0;
}
