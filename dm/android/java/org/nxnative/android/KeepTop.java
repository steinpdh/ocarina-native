package org.nxnative.android;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.ComponentCallbacks2;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import java.io.BufferedReader;
import java.io.FileReader;

// The game keeps the top place when the low-memory killer ends the home screen of a second screen. On a handheld with two screens (the Ayn Thor) Android keeps a home
// screen on the second one (Launcher3's SecondaryDisplayLauncher on display 4) in the same process as the main one; it is visible, so the low-memory killer ranks
// it at 100, under the game's 0 but over every background app. In a burst of kills (Hyrule Field's entry in Ocarina of Time) lmkd ended it, the window manager
// made it again at once as a top activity, and the game, still on its own screen, lost the top place (onTopResumedActivityChanged false): its process fell to 50 (a
// foreground service, recently in front), and lmkd, still in the same burst, ended it 0.9 s later. The controller's keys had gone to the second screen as well.
// So when the game loses the top place while it is still resumed (another screen's activity took it; one on the game's own screen pauses the game), during a burst
// of low-memory kills it takes the place back: ActivityManager.AppTask.moveToFront of its own task, allowed to an app with a visible window. It looks 150 ms and
// 600 ms after the loss (lmkd ended the game 0.9 s after it). A burst is 70 ms or more of full memory stall from a second before the loss on (lmkd kills at 70 ms in
// a second, perfconfigstore ro.lmk.nstrat_psi_complete_ms, so the kill that made the other screen's home again came after such a second; /proc/pressure/memory read
// every 0.5 s while the game is in front) or a RUNNING_CRITICAL trim in the last 10 s (Android's word that the cached apps ran out); where the stall can't be read,
// MemFree under 512 MiB instead (the Thor's 36 kills came with 85-410 MB, but MemFree also passes 539 in calm play). On the Thor in calm play and at the field's
// entry without kills the stall was 0 ms in such a window. Outside one, the player touched the other screen: the place stays there (a game left out of the top place also loses the top app's CPU share: 22.7 fps and
// 1 % lows of 13-14 against 23.7 and 16-18 on the Thor). Once in 2 s at most outside a burst. DM_TOP_BACK (env.txt or launcher.txt): 0 never, 1 in a burst (the
// default), 2 always.
// When the burst is already there at the loss it looks after BURST_MS instead (long enough for the pause of a start on the game's own screen, which follows the loss
// within a few ms): at the Graveyard's entry on the Thor (2026-12-20, the patched Turnip) lmkd ended the game 70 ms after the loss, before the look at 150 ms. And in a
// burst it takes the place back again as often as it is taken (BURST_TAKES in 10 s at most): in an earlier run the second screen's home was ended and made again a
// second time 2 s later, the game left it there, and lmkd ended the game 90 ms after
final class KeepTop {
    static final long CHECK_MS = 150, CHECK2_MS = 600, BURST_MS = 25, TRIM_MS = 10000, AGAIN_MS = 2000, BURST_WIN_MS = 10000, SAMPLE_MS = 500, STALL_MS = 70;
    static final int FREE_MIB = 512, BURST_TAKES = 6;
    static final long[] takes = new long[BURST_TAKES]; static int tn;   // the last takes' times (uptime ms)
    static final long[] st = new long[4], sv = new long[4]; static int sn;   // the stall's last samples: times (uptime ms) and full totals (us)
    static final Handler h = new Handler(Looper.getMainLooper());
    static Activity act; static String game; static boolean resumed, top = true, psiTold; static int mode = -1, taken, left, looks; static long trimAt = -TRIM_MS, backAt = -AGAIN_MS, lostAt, baseAt, psiAt = -1;

    // From GameActivity.onCreate, before the host starts: a test run's env.txt is removed once the host has read it
    static void init(Activity a, String g) { String v = RamOnline.key(a, g, "DM_TOP_BACK"); mode = "0".equals(v) ? 0 : "2".equals(v) ? 2 : 1; }
    static void resumed(Activity a, String g, boolean r) {
        act = a; game = g; resumed = r; h.removeCallbacks(sample);
        if (r) { sn = 0; sample.run(); } else h.removeCallbacks(check);
    }
    static final Runnable sample = new Runnable() { public void run() {
        long v = psiFullUs(); if (v < 0) return;   // unreadable: no samples, MemFree decides
        st[sn % 4] = SystemClock.uptimeMillis(); sv[sn % 4] = v; sn++; h.postDelayed(this, SAMPLE_MS);
    } };
    static int base(long t) {   // the newest sample at least 1 s before t (the oldest one kept if none is that old; -1: none)
        int b = -1; for (int i = Math.max(0, sn - 4); i < sn; i++) { if (b < 0 || st[i % 4] <= t - 1000) b = i % 4; } return b;
    }
    static void trim(int level) {
        if (level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL) trimAt = SystemClock.uptimeMillis();
    }
    static void topChanged(boolean isTop) {
        top = isTop; h.removeCallbacks(check);
        if (!isTop && resumed) { lostAt = SystemClock.uptimeMillis(); int b = base(lostAt); baseAt = b < 0 ? lostAt : st[b]; psiAt = b < 0 ? psiFullUs() : sv[b]; looks = 0;
                                 long p = psiAt >= 0 && b >= 0 ? psiFullUs() : -1;   // a burst already: a short look (a pause of the game's own screen comes first)
                                 boolean now = p >= 0 && (p - psiAt) / 1000 >= STALL_MS || lostAt - trimAt < TRIM_MS;
                                 h.postDelayed(check, now ? BURST_MS : CHECK_MS); }   // a start on the game's own screen pauses it within this
    }
    static final Runnable check = new Runnable() { public void run() {
        if (!resumed || top || act == null || act.isFinishing()) return;
        if (mode < 0) init(act, game);
        if (mode == 0) return;
        long now = SystemClock.uptimeMillis(), free = memFreeMib(), p1 = psiFullUs(), stall = psiAt >= 0 && p1 >= 0 ? (p1 - psiAt) / 1000 : -1, waited = now - baseAt;
        if (!psiTold) { psiTold = true; log("[game] the memory stall for keeping the top place: " + (p1 >= 0 ? "read from /proc/pressure/memory" : "unreadable here, MemFree and trims alone")); }
        boolean stalled = stall >= STALL_MS, trimmed = now - trimAt < TRIM_MS, burst = stalled || trimmed || (stall < 0 && free >= 0 && free < FREE_MIB);
        String why = "MemFree " + free + " MiB, full stall " + (stall < 0 ? "unread" : stall + " ms") + " in " + waited + " ms from " + (lostAt - baseAt) + " ms before the loss" + (trimmed ? ", a critical trim " + (now - trimAt) + " ms ago" : "");
        if (mode == 1 && !burst) {
            if (looks++ == 0) { h.postDelayed(this, CHECK2_MS - CHECK_MS); return; }   // a burst may pause for a moment: once more
            if (left++ < 3) log("[game] another screen took the top place (" + why + "): left there, as after a touch on that screen");
            return;
        }
        int recent = 0; for (int i = 0; i < Math.min(tn, BURST_TAKES); i++) if (now - takes[i] < BURST_WIN_MS) recent++;
        if (now - backAt < AGAIN_MS && (!burst || recent >= BURST_TAKES)) {
            log("[RED] [game] another screen took the top place again within 2 s of taking it back" + (burst ? " (" + recent + " times in 10 s in a burst)" : "") + ": left there"); return; }
        backAt = now;
        try {
            for (ActivityManager.AppTask t : act.getSystemService(ActivityManager.class).getAppTasks()) {
                if (t.getTaskInfo().taskId != act.getTaskId()) continue;
                t.moveToFront(); taken++; takes[tn++ % BURST_TAKES] = now;
                log("[game] another screen took the top place " + (burst ? "in a low-memory burst (" : "(DM_TOP_BACK=2; ") + why + "): taken back " + (now - lostAt) + " ms after the loss (" + taken
                    + " in all), so the game keeps the low-memory killer's foreground rank and the controller");
                return;
            }
            log("[RED] [game] the top place was lost and the game's task is not among the app's tasks: left there");
        } catch (RuntimeException e) { log("[RED] [game] the top place could not be taken back: " + e); }
    } };
    static long memFreeMib() {   // /proc/meminfo's MemFree in MiB (-1: unreadable)
        try (BufferedReader r = new BufferedReader(new FileReader("/proc/meminfo"))) {
            for (String l; (l = r.readLine()) != null; ) if (l.startsWith("MemFree:")) return Long.parseLong(l.replaceAll("[^0-9]", "")) / 1024;
        } catch (Exception ignored) { }
        return -1;
    }
    static long psiFullUs() {   // /proc/pressure/memory's full total in microseconds (-1: unreadable)
        try (BufferedReader r = new BufferedReader(new FileReader("/proc/pressure/memory"))) {
            for (String l; (l = r.readLine()) != null; ) if (l.startsWith("full")) { int i = l.indexOf("total="); return i < 0 ? -1 : Long.parseLong(l.substring(i + 6).trim()); }
        } catch (Exception ignored) { }
        return -1;
    }
    static void log(String s) { Log.i(Launcher.TAG, s); try { Gamepad.nativeLog(s); } catch (UnsatisfiedLinkError ignored) { } }
}
