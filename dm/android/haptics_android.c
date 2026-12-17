// Game vibration (hle_haptics.h) on Android: player 1's motors mixed into one level (dm_haptics_level, as the iPhone mixes them for its one engine) and played by
// the connected controller's vibrator, else the phone's (Gamepad.java rumble: a one-shot of a second at that amplitude, made again while it lasts, cancelled at 0).
// Android cannot change a playing vibration's amplitude, and each new one restarts the motor: rumble_rule.h decides when a new level is worth a new vibration
// (a window of the game's levels, an onset, a hit, a stop), so the motor plays the game's effect instead of a restart at every value.
// The sink runs on the game's thread under the haptics lock: it only feeds the rule; a thread of its own calls Java. DM_RUMBLE=0 turns it off,
// DM_RUMBLE_GAIN scales it (env.txt), as on Apple; DM_RUMBLE_LOG=1 logs, once a second while it plays, the vibrations made and the levels played.
#include <jni.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>
#include "dm.h"
#include "hle_haptics.h"
#include "rumble_rule.h"

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_cv;
static rr_state g_rr; static float g_gain = 1; static int g_log;
static JavaVM *g_vm; static jclass g_cls; static jmethodID g_rumble;
static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void sink(dm_haptic_state s) {
    if (s.player != 0) return;   // the phone or controller is player 1
    float level = dm_haptics_level(s.motor, 2, g_gain).intensity;
    pthread_mutex_lock(&g_mu);
    if (rr_input(&g_rr, level, mono_ns())) pthread_cond_signal(&g_cv);
    pthread_mutex_unlock(&g_mu);
}
#define RENEW_NS 800000000ull   // the one-shot lasts a second: made again while the level lasts
static void *worker(void *arg) {
    (void)arg; JNIEnv *e; if ((*g_vm)->AttachCurrentThread(g_vm, &e, NULL)) return NULL;
    float sent = 0, peak = 0; uint64_t sent_t = 0, log_t = 0; unsigned made0 = 0, renewed = 0;
    pthread_mutex_lock(&g_mu);
    for (;;) {
        uint64_t now = mono_ns(), next; float level;
        int change = rr_poll(&g_rr, now, &level, &next);
        int renew = !change && sent > 0 && now - sent_t >= RENEW_NS;
        if (!change && !renew) {
            uint64_t until = now + 500000000ull;   // idle: the sink's onset wakes it
            if (next && next < until) until = next;
            if (sent > 0 && sent_t + RENEW_NS < until) until = sent_t + RENEW_NS;
            struct timespec ts = {(time_t)(until / 1000000000ull), (long)(until % 1000000000ull)};
            pthread_cond_timedwait(&g_cv, &g_mu, &ts);   // g_cv waits on CLOCK_MONOTONIC
            continue;
        }
        unsigned made = g_rr.made;
        pthread_mutex_unlock(&g_mu);
        (*e)->CallStaticVoidMethod(e, g_cls, g_rumble, (jfloat)level);
        if ((*e)->ExceptionCheck(e)) (*e)->ExceptionClear(e);
        renewed += (unsigned)renew; if (level > peak) peak = level;
        sent = level; sent_t = now;
        if (g_log && now - log_t >= 1000000000ull) {
            LOG("rumble (Android): %u vibrations made or stopped, %u renewed, peak level %.2f, now %.2f", made - made0, renewed, peak, level);
            made0 = made; renewed = 0; peak = 0; log_t = now;
        }
        pthread_mutex_lock(&g_mu);
    }
    return NULL;
}
// front_android.c, once the Java side is loaded (cls: org.nxnative.android.Gamepad, a global reference)
void dm_haptics_android_init(JavaVM *vm, jclass cls, JNIEnv *e) {
    const char *on = getenv("DM_RUMBLE"), *gain = getenv("DM_RUMBLE_GAIN"), *log = getenv("DM_RUMBLE_LOG");
    if (gain) { float v = strtof(gain, NULL); if (isfinite(v)) g_gain = fmaxf(0, fminf(3, v)); }   // 0..3, 0 silent, as on Apple (haptics_apple.m); 0 played at 1 before
    g_log = log && atoi(log);
    g_vm = vm; g_cls = cls; g_rumble = (*e)->GetStaticMethodID(e, cls, "rumble", "(F)V");
    if (!g_rumble) { (*e)->ExceptionClear(e); LOG("[RED] haptics: no Gamepad.rumble: vibration off"); return; }
    pthread_condattr_t ca; pthread_condattr_init(&ca); pthread_condattr_setclock(&ca, CLOCK_MONOTONIC); pthread_cond_init(&g_cv, &ca); pthread_condattr_destroy(&ca);
    pthread_t t; if (pthread_create(&t, NULL, worker, NULL)) return;
    pthread_detach(t);
    dm_haptics_init(sink, !on || atoi(on) != 0);
    dm_haptics_route(0, 1);
    LOG("haptics: game vibration on the %s (gain %.2f; its level changes once in %llu ms, at once for an onset, a hit or a stop)%s", "phone's or controller's vibrator",
        g_gain, RR_WINDOW_NS / 1000000, on && !atoi(on) ? ", turned off by DM_RUMBLE=0" : "");
}
