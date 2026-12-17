// The phone's own motion sensors on Android (the AYN Odin 3's qmi8658, any device's accelerometer and gyroscope) drive player 1's six-axis sensor, as device motion
// does on the iPhone (dm/ios/Sources/DmGamepad.m): the device in the player's hands is the console in handheld mode. The host keeps them apart from a controller's
// motion and takes them while no controller supplies its own (hle_hid.c, DM_PHONE_MOTION).
// NDK sensors on a thread of their own (an ALooper), 100 Hz, no batching. Each gyroscope sample goes with the newest accelerometer sample to dm_motion_set_switch_at,
// turned into the Switch frame for how the display is turned (motion_fusion.h motion_android_acc / motion_android_gyro: x to the right of the picture, y to its top,
// z toward the player) and timed by the sensor's own timestamp (CLOCK_BOOTTIME, moved to the host's CLOCK_MONOTONIC), so the host integrates the gyro over the
// sensor's own intervals. The display's rotation is read through JNI (Display.getRotation) once a second while the sensors run: the Odin 3's natural orientation
// is portrait, and the game runs at ROTATION_90.
// The sensors run only while the game reads its six-axis sensor (dm_motion_read_ns: a read in the last MOTION_IDLE_NS), so a game that never asks, or one held
// in the background, costs no sensor power; checked every 250 ms while they are off. Whether the game uses what it reads is the game's own option (Ocarina of Time:
// the pause menu's motion-control aiming). DM_MOTION=0 or DM_PHONE_MOTION=0: not started. DM_MOTION_LOG=1: hle_hid.c logs player 1's sample once a second
#include <android/looper.h>
#include <android/sensor.h>
#include <jni.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dm.h"
#include "dm_input.h"
#include "motion_fusion.h"

#define MOTION_PERIOD_US 10000              // 100 Hz, as the iPhone's device motion
#define MOTION_IDLE_NS 5000000000ull        // the sensors stop this long after the game's last read
static JavaVM *g_vm; static jobject g_act;

static uint64_t clock_ns(clockid_t c) { struct timespec t; clock_gettime(c, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
// activity.getWindowManager().getDefaultDisplay().getRotation(), -1 when it cannot be read
static int display_rotation(JNIEnv *e) {
    int r = -1;
    jclass ac = (*e)->GetObjectClass(e, g_act);
    jmethodID m = (*e)->GetMethodID(e, ac, "getWindowManager", "()Landroid/view/WindowManager;");
    jobject wm = m ? (*e)->CallObjectMethod(e, g_act, m) : NULL;
    if (wm && !(*e)->ExceptionCheck(e)) {
        jclass wc = (*e)->GetObjectClass(e, wm);
        m = (*e)->GetMethodID(e, wc, "getDefaultDisplay", "()Landroid/view/Display;");
        jobject d = m ? (*e)->CallObjectMethod(e, wm, m) : NULL;
        if (d && !(*e)->ExceptionCheck(e)) {
            jclass dc = (*e)->GetObjectClass(e, d);
            m = (*e)->GetMethodID(e, dc, "getRotation", "()I");
            if (m) { r = (*e)->CallIntMethod(e, d, m); if ((*e)->ExceptionCheck(e)) r = -1; }
            (*e)->DeleteLocalRef(e, dc); (*e)->DeleteLocalRef(e, d);
        }
        (*e)->DeleteLocalRef(e, wc); (*e)->DeleteLocalRef(e, wm);
    }
    (*e)->DeleteLocalRef(e, ac);
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionClear(e); r = -1; }
    return r >= 0 && r <= 3 ? r : -1;
}
static char *package_name(JNIEnv *e) {
    char *out = NULL;
    jclass ac = (*e)->GetObjectClass(e, g_act);
    jmethodID m = (*e)->GetMethodID(e, ac, "getPackageName", "()Ljava/lang/String;");
    jstring s = m ? (*e)->CallObjectMethod(e, g_act, m) : NULL;
    if (s && !(*e)->ExceptionCheck(e)) { const char *u = (*e)->GetStringUTFChars(e, s, NULL); if (u) { out = strdup(u); (*e)->ReleaseStringUTFChars(e, s, u); } }
    if ((*e)->ExceptionCheck(e)) (*e)->ExceptionClear(e);
    return out;
}
static void *motion_thread(void *arg) {
    (void)arg; JNIEnv *e;
    if ((*g_vm)->AttachCurrentThread(g_vm, &e, NULL)) { LOG("[RED] motion: no JNI on the sensor thread: the phone's motion is not used"); return NULL; }
    char *pkg = package_name(e);
    ASensorManager *sm = ASensorManager_getInstanceForPackage(pkg ? pkg : "");
    const ASensor *acc = sm ? ASensorManager_getDefaultSensor(sm, ASENSOR_TYPE_ACCELEROMETER) : NULL, *gyr = sm ? ASensorManager_getDefaultSensor(sm, ASENSOR_TYPE_GYROSCOPE) : NULL;
    if (!acc || !gyr) {
        LOG("motion: the phone has no %s: the six-axis sensor stays at rest", !acc && !gyr ? "accelerometer or gyroscope" : !acc ? "accelerometer" : "gyroscope");
        (*g_vm)->DetachCurrentThread(g_vm); free(pkg); return NULL;
    }
    // The queue's fd has no callback (the loop reads it when pollOnce returns its ident), which a looper takes only when prepared to allow it: with ALooper_prepare(0)
    // ASensorManager_createEventQueue still returned a queue, but its fd was never added to the looper (Looper::addFd refuses, and the NDK does not check), so
    // pollOnce never returned the ident, no sample was read, and the sensor service dropped the queue's events (logcat: "Dropping 1 cached events"; Odin 3, 2026-12-16)
    ALooper *lp = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
    ASensorEventQueue *q = ASensorManager_createEventQueue(sm, lp, 1, NULL, NULL);
    if (!q) { LOG("[RED] motion: no sensor event queue: the phone's motion is not used"); (*g_vm)->DetachCurrentThread(g_vm); free(pkg); return NULL; }
    LOG("motion: the phone's %s and %s drive player 1's six-axis sensor while the game reads it (%d Hz)", ASensor_getName(acc), ASensor_getName(gyr), 1000000 / MOTION_PERIOD_US);
    int on = 0, rot = -1, have_acc = 0, quiet_said = 0; uint64_t rot_t = 0, on_t = 0, got = 0; float a[3] = {0, 0, -1};
    for (;;) {
        uint64_t now = clock_ns(CLOCK_MONOTONIC), read = dm_motion_read_ns();
        int want = read && now - read < MOTION_IDLE_NS;
        if (want != on) {
            if (want) {
                int ok = ASensorEventQueue_registerSensor(q, acc, MOTION_PERIOD_US, 0) >= 0 && ASensorEventQueue_registerSensor(q, gyr, MOTION_PERIOD_US, 0) >= 0;
                if (!ok) { LOG("[RED] motion: the phone's sensors did not start: the six-axis sensor stays at rest"); ASensorEventQueue_disableSensor(q, acc); ASensorEventQueue_disableSensor(q, gyr); break; }
                have_acc = 0; rot_t = 0; on_t = now; got = 0;
                LOG("motion: the game reads its six-axis sensor: the phone's sensors on");
            } else {
                ASensorEventQueue_disableSensor(q, acc); ASensorEventQueue_disableSensor(q, gyr);
                LOG("motion: the game has not read its six-axis sensor for %llu s: the phone's sensors off", MOTION_IDLE_NS / 1000000000ull);
            }
            on = want;
        }
        if (on && now - rot_t >= 1000000000ull) {
            int r = display_rotation(e); rot_t = now;
            if (r >= 0 && r != rot) LOG("motion: the display at ROTATION_%d: the picture's x is the device's %s", r * 90, (const char *[]){"x", "-y", "-x", "y"}[r]);
            if (r >= 0) rot = r; else if (rot < 0) rot = 0;
        }
        if (on && !got && !quiet_said && now - on_t > 2000000000ull) { LOG("[RED] motion: the phone's sensors are on but sent nothing in 2 s: the six-axis sensor stays at rest"); quiet_said = 1; }
        if (ALooper_pollOnce(250, NULL, NULL, NULL) != 1 || !on) continue;
        ASensorEvent ev[32]; ssize_t k;
        while ((k = ASensorEventQueue_getEvents(q, ev, 32)) > 0) {
            got += (uint64_t)k;
            uint64_t mono = clock_ns(CLOCK_MONOTONIC); int64_t boot_ahead = (int64_t)(clock_ns(CLOCK_BOOTTIME) - mono);   // CLOCK_BOOTTIME - CLOCK_MONOTONIC: the time spent asleep
            for (ssize_t i = 0; i < k; i++) {
                if (ev[i].type == ASENSOR_TYPE_ACCELEROMETER) { motion_android_acc(rot, ev[i].data, a); have_acc = 1; }
                else if (ev[i].type == ASENSOR_TYPE_GYROSCOPE && have_acc) {
                    float w[3]; motion_android_gyro(rot, ev[i].data, w);
                    int64_t t = ev[i].timestamp - boot_ahead;
                    dm_motion_set_switch_at(0, a, w, t > 0 && (uint64_t)t < mono ? (uint64_t)t : mono);
                }
            }
        }
    }
    ASensorManager_destroyEventQueue(sm, q); (*g_vm)->DetachCurrentThread(g_vm); free(pkg);
    return NULL;
}
// front_android.c, with the activity (a local reference of the calling thread): starts the sensor thread unless motion is turned off
void dm_motion_android_start(JavaVM *vm, JNIEnv *e, jobject activity) {
    const char *m = getenv("DM_MOTION"), *p = getenv("DM_PHONE_MOTION");
    if (m && !atoi(m)) { LOG("motion: off (DM_MOTION=0), the phone's sensors are not used"); return; }
    if (p && strcmp(p, "auto") && !atoi(p)) { LOG("motion: the phone's sensors are off (DM_PHONE_MOTION=0)"); return; }
    g_vm = vm; g_act = (*e)->NewGlobalRef(e, activity);
    pthread_t t; if (pthread_create(&t, NULL, motion_thread, NULL)) { LOG("[RED] motion: no sensor thread"); return; }
    pthread_detach(t);
}
