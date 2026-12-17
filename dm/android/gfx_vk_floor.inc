// ---------------- The GPU clock floor: DM_VK_GPU_FLOOR, the launcher's Keep the GPU clock up (a game setting, off by default) ----------------
// DM_VK_GPU_FLOOR=<pct> (0 or unset = off: no call at all): the device's own KGSL contexts get a power constraint, 100 (the launcher's) the highest clock, 2-99 a floor at that
// share of it where the GMU decides the clock (the highest clock elsewhere). Why: the Adreno's governor sizes the clock to the GPU's busy share, and a replay that keeps the
// GPU waiting for the CPU between chunks never shows it busy enough: Ocarina of Time's Kokiri Forest ran at 460-600 MHz of 1,300 on a Galaxy Z Fold 8 (21 fps), and at 26-29.5
// fps over 15 minutes with the floor, the battery 1 °C warmer against 1.2 °C cooler without it; a Galaxy S25 Edge gained nothing (its governor already ramps there) and ran
// 0.6 °C warmer. So it is a setting per game, never a default. The rules (which contexts, which level) are gpu_floor.h's; this file is the kernel's side: the
// process's /dev/kgsl-3d* descriptors (the driver's own, found in /proc/self/fd) and the ioctl. The rule reaches the GMU only while the context is registered with it (after
// its first submission, again after the GPU slept), so it is sent again every 30 presents. Written after BananaNative's vka_dev.c (MIT, Banana Native contributors), which does
// this through VK_QCOM_queue_perf_hint or this ioctl; neither the S25 Edge's nor the Fold 8's driver lists the extension. No root: the constraint is the process's own contexts'.
#include <dirent.h>
#include <sys/ioctl.h>
#include "gpu_floor.h"
struct fl_constraint { unsigned int type, context_id; void *data; size_t size; };     // kgsl_device_constraint
struct fl_prop { unsigned int type; void *value; size_t sizebytes; };                 // kgsl_device_getproperty
#define FL_IOCTL_SETPROPERTY _IOW(0x09, 0x32, struct fl_prop)
enum { FL_PROP_PWR_CONSTRAINT = 0x12 };
static gf_state g_fl;
// AutoTDP's say over the floor (DM_AUTOTDP; autotdp.c vk_gpu_floor_auto, from its worker thread): −1 none, the setting decides; 0 off; 1 on. With AutoTDP on, the device's
// contexts are found whatever the setting (the floor is then the highest clock), so that AutoTDP can turn the floor on and off: holding the GPU only, where AYN's
// PServerBinder is absent, it is AutoTDP's GPU path; holding the GPU through PServerBinder, it is off (it would pin the GPU at AutoTDP's ceiling). Sent by the present
// thread (fl_poll) when it changes, and again every 30 presents while on
static _Atomic int g_fl_auto = -1; static int g_fl_auto_sent = -1, g_fl_track;
void vk_gpu_floor_auto(int on) { atomic_store(&g_fl_auto, on ? 1 : 0); }
// The in-game menu's say (vk_gpu_floor_live, its Keep the GPU clock up): -1 none, the setting's floor; 0 off; 1 on. So that the menu can turn it on, the device's contexts
// are found with the setting off too, as for AutoTDP (fl_before_device: the floor sent as they are found, then cleared at the first present); g_fl_menu marks that case.
// Sent by the present thread (fl_poll) when it changes, and again every 30 presents while on
static _Atomic int g_fl_live = -1; static int g_fl_live_sent = 1, g_fl_menu;
static int fl_set(int fd, unsigned id, unsigned type, unsigned level) {
    unsigned lv = level; struct fl_constraint c = {type, id, &lv, sizeof lv}; struct fl_prop p = {FL_PROP_PWR_CONSTRAINT, &c, sizeof c};
    int r; do r = ioctl(fd, FL_IOCTL_SETPROPERTY, &p); while (r < 0 && (errno == EINTR || errno == EAGAIN));
    return r < 0 ? -errno : 0;
}
static int fl_fds(int *fd) {   // this process's descriptors on /dev/kgsl-3d*
    int n = 0; DIR *d = opendir("/proc/self/fd"); if (!d) return 0;
    struct dirent *de; char path[64], to[64];
    while ((de = readdir(d)) && n < GF_FDS) {
        int f = atoi(de->d_name); if (f <= 2) continue;
        snprintf(path, sizeof path, "/proc/self/fd/%d", f); ssize_t k = readlink(path, to, sizeof to - 1); if (k <= 0) continue; to[k] = 0;
        if (!strncmp(to, "/dev/kgsl-3d", 12)) fd[n++] = f;
    }
    closedir(d); return n;
}
static void fl_before_device(void) {
    g_fl.pct = gf_pct(getenv("DM_VK_GPU_FLOOR"));
    // the setting off and AutoTDP on: the floor is AutoTDP's alone, off until it wants it (also if AutoTDP stops at its start: the setting stays)
    { const char *a = getenv("DM_AUTOTDP"); g_fl_track = a && (!strcmp(a, "1") || !strcmp(a, "gpu")); if (g_fl_track && !g_fl.pct) { g_fl.pct = 100; atomic_store(&g_fl_auto, 0); } }
    if (!g_fl.pct && !access("/dev/kgsl-3d0", F_OK)) { g_fl.pct = 100; g_fl_menu = 1; atomic_store(&g_fl_live, 0); }   // off: found for the in-game menu's switch, cleared at once
    if (!g_fl.pct) return;
    int fd[GF_FDS], n = fl_fds(fd); gf_before(&g_fl, fl_set, fd, n);
}
static void fl_device_made(void) {   // the one line a report shows: taken, refused, or no context to constrain
    if (!g_fl.pct) return;
    int fd[GF_FDS], nfd = fl_fds(fd);
    if (!gf_after(&g_fl, fl_set, fd, nfd)) {
        LOG("[vk] GPU clock floor (DM_VK_GPU_FLOOR=%d): %s: no floor", g_fl.pct, nfd ? "no KGSL context of the device's own found" : "no descriptor on /dev/kgsl-3d0 (not Qualcomm's kernel GPU driver)");
        return;
    }
    char b[96]; size_t o = 0; b[0] = 0; for (int k = 0; k < g_fl.n && o < sizeof b; k++) o += (size_t)snprintf(b + o, sizeof b - o, "%s%u", k ? "," : "", g_fl.ctx[k].id);
    const char *kind = g_fl.host ? "the kernel decides the clock: the highest clock only" : "the GMU decides the clock: a floor in % of the highest";
    if (g_fl_menu) LOG("[vk] GPU clock floor: off (DM_VK_GPU_FLOOR); the device's KGSL context%s %s found for the in-game menu's switch (%s)%s", g_fl.n > 1 ? "s" : "", b, kind,
                       g_fl.last ? ": the kernel refused the floor, so the switch does nothing" : "");
    else if (g_fl.last) LOG("[RED] [vk] GPU clock floor (DM_VK_GPU_FLOOR=%d): refused by the kernel (%d) on the device's KGSL context%s %s (%s): the governor keeps the clock", g_fl.pct, g_fl.last, g_fl.n > 1 ? "s" : "", b, kind);
    else LOG("[vk] GPU clock floor (%s%d): taken on the device's KGSL context%s %s (%s)%s", g_fl_track ? "AutoTDP's, at " : "DM_VK_GPU_FLOOR=", g_fl.pct, g_fl.n > 1 ? "s" : "", b, kind, g_fl_track ? "; AutoTDP turns it on and off" : "");
}
// The GPU turbo: KGSL's power control off (KGSL_PROP_PWRCTRL 0), as libadrenotools' adrenotools_set_turbo and Eden's "Force maximum clocks (Adreno only)" do (Eden
// sends it again for as long as the game submits). DM_VK_GPU_TURBO=1, off by default: on the Odin3 Portal, with the highest-clock floor on, alternating runs of Ocarina of
// Time's save scene took 34.3 / 34.3 ms of GPU time a frame without it and 34.4 / 34.4 with it (one earlier run's 31.1 did not come again), at the same 900 MHz: the clock
// is capped there by KGSL's thermal level, which neither this nor the floor passes (Eden's text says the thermal limits apply). It is the device's setting, not the
// process's: turned back on when the app pauses (vk_gpu_turbo_off), and once at a start that does not want it, which clears what a session killed by force left
enum { FL_PROP_PWRCTRL = 0xE };
static int g_tb_on = -1, g_tb_fd = -1, g_tb_last; static uint64_t g_tb_sent, g_tb_refused;
static int tb_set(int turbo) {
    if (g_tb_fd < 0) g_tb_fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
    if (g_tb_fd < 0) return -errno;
    unsigned v = turbo ? 0 : 1; struct fl_prop p = {FL_PROP_PWRCTRL, &v, sizeof v};
    int r; do r = ioctl(g_tb_fd, FL_IOCTL_SETPROPERTY, &p); while (r < 0 && (errno == EINTR || errno == EAGAIN));
    return r < 0 ? -errno : 0;
}
static void tb_poll(uint64_t presents) {
    if (g_tb_on < 0) { const char *e = getenv("DM_VK_GPU_TURBO"); g_tb_on = e && *e == '1';
        if (!g_tb_on && !access("/dev/kgsl-3d0", F_OK)) { tb_set(0); if (g_tb_fd >= 0) { close(g_tb_fd); g_tb_fd = -1; } }   // power control on: what a killed session left cleared
        if (g_tb_on) { int r = tb_set(1); if (r) LOG("[RED] [vk] GPU turbo: KGSL_PROP_PWRCTRL refused (%d): the governor keeps the clock", r);
                       else LOG("[vk] GPU turbo (DM_VK_GPU_TURBO=1): KGSL's power control off (KGSL_PROP_PWRCTRL 0), sent again every 30 presents"); } }
    if (g_tb_on > 0 && presents % 30 == 0) { int r = tb_set(1); g_tb_sent++; if (r) { g_tb_refused++; g_tb_last = r; } }
}
void vk_gpu_turbo_off(void) { if (g_tb_on > 0) tb_set(0); }   // the app paused or the device goes: power control back on (tb_poll turns it off again at the next 30th present)
static void fl_poll(uint64_t presents) {
    tb_poll(presents);
    int a = atomic_load(&g_fl_auto);
    if (g_fl.n && a >= 0) {
        if (a != g_fl_auto_sent) { if (a) gf_apply(&g_fl, fl_set); else gf_clear(&g_fl, fl_set); g_fl_auto_sent = a; }
        else if (a && presents % 30 == 0) gf_apply(&g_fl, fl_set);
        return;
    }
    if (!g_fl.n) return;
    int on = atomic_load(&g_fl_live) != 0;
    if (on != g_fl_live_sent) { if (on) gf_apply(&g_fl, fl_set); else gf_clear(&g_fl, fl_set); g_fl_live_sent = on; }
    else if (on && presents % 30 == 0) gf_apply(&g_fl, fl_set);
}
// The in-game menu's Keep the GPU clock up (GameMenu.java, front_android.c n_live): 1 on, 0 off, from the next present; -1 only reads. -> 1 / 0, or -1 where the menu has
// none: no context of the device's found (not Qualcomm's kernel GPU driver), or AutoTDP holds the clocks (its say over the floor, above). The level is the setting's (the
// highest clock where it was off)
int vk_gpu_floor_live(int v) {
    if (!g_fl.n || g_fl_track) return -1;
    if (v >= 0 && (v > 0) != (atomic_load(&g_fl_live) != 0)) { atomic_store(&g_fl_live, v > 0); LOG("[vk] GPU clock floor %s (the in-game menu)", v > 0 ? "on" : "off"); }
    return atomic_load(&g_fl_live) != 0;
}
int vk_gpu_floor_pct(void) { return g_fl.pct; }   // panel.txt's DM_VK_GPU_FLOOR while on
static void fl_stats(void) { if (g_tb_on > 0) LOG("[vk] GPU turbo: %llu sent, %llu refused (last %d)", (unsigned long long)g_tb_sent, (unsigned long long)g_tb_refused, g_tb_last);
    if (g_fl.n) LOG("[vk] GPU clock floor (%s%d, now %s): %llu constraints sent, %llu refused (cumulative)", g_fl_menu ? "off at the start; the in-game menu's at " : "DM_VK_GPU_FLOOR=", g_fl.pct,
                    g_fl_track ? "AutoTDP's" : atomic_load(&g_fl_live) != 0 ? "on" : "off", (unsigned long long)g_fl.sent, (unsigned long long)g_fl.refused); }
