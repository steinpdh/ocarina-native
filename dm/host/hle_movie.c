// The movie signal of the frame step: the picture rate of the video decoders that hand out pictures (hle_codec_video.c, the nn::codec decoders Ocarina of Time's movie module uses).
// nxnative also took over the SDK's movie library here (movie::Decoder: VP8 / VP9 with libvpx, H.264 with VideoToolbox, Vorbis with stb_vorbis, AAC with AudioConverter), which
// Engage, Link's Awakening and Breath of the Wild call; Ocarina of Time's modules name none of its entry points (its movie module, subsdk0, decodes through nn::codec)
#include "hle.h"
#include <pthread.h>
#include <stdlib.h>

// The movie signal of the frame step (hle_nvn.c fps_step_cap and high_cap_tick). The players of the games it steps take one picture per game frame rather than by the picture's time,
// so the step must follow the movie's picture rate, whatever the cap: Breath of the Wild's movies (VP9 1080p, 30 pictures a second, nn::movie) went at twice their speed at 60 and left
// their sound behind (GitHub issue #636: 3,507 pictures in about 3,300 presents); Ocarina of Time's title and opening movies (AV1, 60 a second, nn::codec in hle_codec_video.c) went at
// half speed at a 30 fps cap (PR #2622: 2 s of movie in 4 s). Each video decoder handing out pictures has a slot with its rate, from its pictures' times; the movie's rate is the fastest
// of the decoders that handed out a picture in the last MD_PLAYING_NS (a 30 fps movie gives one every 33 ms). Stopping or destroying a decoder ends its part at once. A decoder whose
// times give no rate gives none (nxnative counted nn::movie's pictures as 30 then; nn::codec's, the only decoders here, never were).
// Every MD_PACE_PICS pictures a decoder's line says how much of its stream it handed out in how much time: a movie at the wrong speed shows there
#define MD_PLAYING_NS 500000000ull
#define MD_SLOTS 8
#define MD_PACE_PICS 600
#define MD_RATE_PICS 8   // the rate is taken over the last 8 pictures: Ocarina of Time's times are whole milliseconds, 16 and 17 apart, 63 and 59 a picture alone
typedef struct { const void *dec; const char *lib; uint64_t ns, base_ns; int64_t ts, base_ts, win[MD_RATE_PICS]; int hz, logged_hz, nwin; uint32_t n, pace_n; } md_slot;
static md_slot g_md_slots[MD_SLOTS];
static pthread_mutex_t g_md_slots_mu = PTHREAD_MUTEX_INITIALIZER;
static int md_slot_hz(const md_slot *s, uint64_t now) { return !s->dec || now - s->ns >= MD_PLAYING_NS ? 0 : s->hz; }
void dm_movie_picture(const void *dec, const char *lib, int64_t ts_ns) {
    uint64_t now = now_ns();
    pthread_mutex_lock(&g_md_slots_mu);
    md_slot *s = NULL, *spare = &g_md_slots[0];   // spare: a free slot, else one whose decoder handed out nothing for MD_PLAYING_NS, else the one idle longest
    for (int i = 0; i < MD_SLOTS && !s; i++) {
        md_slot *e = &g_md_slots[i];
        if (e->dec == dec) s = e;
        else if (spare->dec && (!e->dec || e->ns < spare->ns)) spare = e;
    }
    if (!s) { s = spare; *s = (md_slot){ .dec = dec, .lib = lib }; }
    int64_t dt = s->n ? ts_ns - s->ts : 0;
    if (dt > 4000000 && dt < 200000000) {   // 250 to 5 pictures a second; a seek, a loop or a pause starts the window again and leaves the rate as it was
        if (!s->nwin) s->win[s->nwin++] = s->ts;
        if (s->nwin == MD_RATE_PICS) memmove(s->win, s->win + 1, sizeof s->win[0] * --s->nwin);
        s->win[s->nwin++] = ts_ns;
        int64_t span = ts_ns - s->win[0], gaps = s->nwin - 1; s->hz = (int)((gaps * 1000000000 + span / 2) / span);
    } else s->nwin = 0;
    if (!s->n || dt < 0 || dt > 1000000000) { s->base_ts = ts_ns; s->base_ns = now; s->pace_n = 0; }   // the pace line counts from here
    else if (++s->pace_n >= MD_PACE_PICS) {
        LOG("[movie] %s decoder %p: %.2f s of pictures in %.2f s (%d pictures a second)", lib, dec, (double)(ts_ns - s->base_ts) / 1e9, (double)(now - s->base_ns) / 1e9, s->hz);
        s->base_ts = ts_ns; s->base_ns = now; s->pace_n = 0;
    }
    if (s->nwin == MD_RATE_PICS && abs(s->hz - s->logged_hz) > 1) { LOG("[movie] %s decoder %p: %d pictures a second", lib, dec, s->hz); s->logged_hz = s->hz; }
    s->ts = ts_ns; s->ns = now; s->n++;
    pthread_mutex_unlock(&g_md_slots_mu);
}
void dm_movie_stopped(const void *dec) {
    pthread_mutex_lock(&g_md_slots_mu);
    for (int i = 0; i < MD_SLOTS; i++) if (g_md_slots[i].dec == dec) g_md_slots[i] = (md_slot){0};
    pthread_mutex_unlock(&g_md_slots_mu);
}
int dm_movie_hz(void) {
    uint64_t now = now_ns(); int hz = 0;
    pthread_mutex_lock(&g_md_slots_mu);
    for (int i = 0; i < MD_SLOTS; i++) { int h = md_slot_hz(&g_md_slots[i], now); if (h > hz) hz = h; }
    pthread_mutex_unlock(&g_md_slots_mu);
    return hz;
}
int dm_movie_playing(void) { return dm_movie_hz() != 0; }   // the frame step's movie flag (state +4), as before the rate
