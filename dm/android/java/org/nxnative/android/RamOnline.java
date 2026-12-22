package org.nxnative.android;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import java.io.File;
import java.lang.reflect.Method;
import java.util.Map;

// All of the device's RAM kept online while the game is in front, on Snapdragon devices whose firmware takes part of it offline to save power (PASR, partial array self refresh).
// The Ayn Odin 2 Portal's firmware (kernel of 2026-03-19, vendor.pasr.enabled) has Qualcomm's mem-offline driver over its top 4 GB, in 1 GB steps. Its PASR manager
// takes free blocks offline once memory is plentiful (after a game exits, ~3 GB), and psiclient brings them back only when the memory stall (PSI) has already begun,
// into the Movable zone, which graphics memory (kgsl, not movable) cannot use: the GPU then has 11.2 GB to draw from where the Ayn Thor and the Odin 3 have 15.2 GB. At
// Hyrule Field's entry in Ocarina of Time the replay takes 1.5-2 GB of graphics memory in about 2 s, and the low-memory killer (70 ms of stall in a second) ended dozens of
// apps while the offline memory was still coming back; the Thor, the same chip and build without PASR, never did. The platform's own switch is the perf HAL's
// DISABLE_PASR resource (perfboostsconfig.xml: part of its Performance mode hint): this asks for that resource alone, through Qualcomm's BoostFramework, which apps reach
// over vendor.perfservice as its scroll boosts do. The lock lasts 60 s and is renewed every 30 s while the game is resumed, so a game that ends without onPause
// leaves it for at most a minute; onPause lets it go. A device without PASR, or without the BoostFramework, takes the request as a no-op or refuses it: logged, nothing
// else. DM_RAM_ONLINE=0 (env.txt or launcher.txt): not asked
final class RamOnline {
    static final int DISABLE_PASR = 0x42C1C000;   // major 0xB, minor 0x7: commonresourceconfigs.xml "SPECIAL_NODE - disable_pasr"
    static final int HOLD_MS = 60000, RENEW_MS = 30000;
    static Object bf; static Method acquire, release; static int handle = -1; static boolean tried, off, told;
    static final Handler h = new Handler(Looper.getMainLooper());
    static final Runnable renew = new Runnable() { public void run() { take(); h.postDelayed(this, RENEW_MS); } };

    // From GameActivity.onCreate (before the host starts) and onResume, on the main thread; game: the intent's title ID (its folder holds launcher.txt)
    static void hold(Context c, String game) {
        if (!tried) { tried = true; off = "0".equals(key(c, game, "DM_RAM_ONLINE")); if (off) Log.i(Launcher.TAG, "[mem] DM_RAM_ONLINE=0: the device's offline RAM (PASR) is left to the firmware"); else open(c); }
        if (off || bf == null) return;
        h.removeCallbacks(renew); renew.run();
    }
    // From GameActivity.onPause
    static void letGo() {
        h.removeCallbacks(renew);
        if (bf != null && handle > 0) { try { release.invoke(bf, handle); } catch (Exception e) { Log.w(Launcher.TAG, "[mem] the perf lock keeping RAM online was not let go: " + e); } handle = -1; }
    }
    static void take() {
        int old = handle, n = -1;
        try { n = (Integer) acquire.invoke(bf, HOLD_MS, new int[] {DISABLE_PASR, 1}); } catch (Exception e) { Log.w(Launcher.TAG, "[mem] the perf lock keeping RAM online failed: " + e); }
        handle = n > 0 ? n : -1;
        if (old > 0 && old != handle) { try { release.invoke(bf, old); } catch (Exception ignored) { } }
        if (!told) { told = true; Log.i(Launcher.TAG, handle > 0 ? "[mem] the device's RAM kept online while the game is in front (perf lock " + handle + ": DISABLE_PASR, renewed every 30 s)"
                                                              : "[mem] the perf service refused the lock keeping RAM online (" + n + "): the device's PASR, if it has one, stays as it is"); }
    }
    static void open(Context c) {
        try {
            Class<?> k = Class.forName("android.util.BoostFramework");
            try { bf = k.getConstructor(Context.class, boolean.class).newInstance(c, true); }   // the untrusted-app path: through vendor.perfservice
            catch (NoSuchMethodException e) { bf = k.getConstructor(Context.class).newInstance(c); }
            acquire = k.getMethod("perfLockAcquire", int.class, int[].class);
            release = k.getMethod("perfLockReleaseHandler", int.class);
        } catch (Throwable e) { bf = null; Log.i(Launcher.TAG, "[mem] no Qualcomm BoostFramework here (" + e.getClass().getSimpleName() + "): the device's RAM is left as it is"); }
    }
    static String key(Context c, String game, String k) {   // env.txt first, as front_android.c env_file reads them
        File d = c.getExternalFilesDir(null);
        Map<String, String> m = d == null ? null : Launcher.readKeys(new File(d, "env.txt"));
        if (m != null && m.containsKey(k)) return m.get(k);
        return game == null ? null : Launcher.readKeys(new File(PackService.gameDir(c, game), "launcher.txt")).get(k);
    }
}
