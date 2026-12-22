// The NPU switch (the NPU section of a game's settings, LauncherNpu.java). An AYN Odin 3 boots with its compute DSP, which holds the NPU, switched off: its
// bootloader marks the DSP's device-tree node "no" at every start, so no app can reach the NPU and the game's upscaler stays on the GPU. On the player's word the
// launcher switches it on until the next restart: it copies our kernel module (dm/android/npu/cdsp_on.c, assets/npu/ocn_cdsp_on.ko) and its script
// (assets/npu/npu_on.sh) into the app's storage and has AYN's root helper (PServerBinder, AutoTdp.run) run the script, which loads the module, waits for the DSP
// to run and opens /dev/fastrpc-cdsp to apps. After a restart the launcher does it again when the player presses Play with the NPU on (Launcher.play). Nothing
// else runs as root: the NPU runtime and the game reach the NPU as any app does once the device is there. The module refuses itself on anything but this DSP
// still marked "no", and a kernel with other numbers refuses the module (kmi.py); the script's account is <files>/npu_switch/npu_on.log, copied with the
// outcome to npu_switch.txt in the app's external folder.
// An AYN Odin 2 Portal (Snapdragon 8 Gen 2, board platform kalama; its bootloader marks the same node "no") takes the module's own build for its 5.15 kernel
// (assets/npu/ocn_cdsp_on_kalama.ko) and a script of its own (npu_on_kalama.sh), each copied under the one name the root helper's command uses. There FastRPC's device, /dev/adsprpc-smd, is there and open to apps with the
// DSP off (the audio DSP's too), so the NPU is ready once the compute DSP's remoteproc runs.
package org.nxnative.android;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Log;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

final class NpuSwitch {
    static final String PREF = "npu_switch";   // "1" in the app's preferences: the player agreed, and the launcher switches the NPU on after a restart
    static final String DEV = "/dev/fastrpc-cdsp", MODULE = "ocn_cdsp_on.ko", MODULE_KALAMA = "ocn_cdsp_on_kalama.ko", SCRIPT = "npu_on.sh", SCRIPT_KALAMA = "npu_on_kalama.sh", LOG = "npu_on.log";
    static volatile boolean busy;
    static volatile String last;   // the last try's outcome in words, for the section's row (null: none yet in this process)

    /** The NPU can be used: its FastRPC device is there and open to apps */
    static boolean ready() {
        if (LauncherNpu.kalama()) return cdspRunning() && new File("/dev/adsprpc-smd").canRead();
        File f = new File(DEV); return f.exists() && f.canRead() && f.canWrite();
    }
    /** The compute DSP's remoteproc (its device-tree node's 32300000.remoteproc-cdsp) runs */
    static boolean cdspRunning() {
        File[] rs = new File("/sys/class/remoteproc").listFiles(); if (rs == null) return false;
        for (File r : rs) if (read(new File(r, "name")).trim().equals("32300000.remoteproc-cdsp")) return read(new File(r, "state")).trim().equals("running");
        return false;
    }
    /** This phone's build of the module, in the APK's assets/npu */
    static String module() { return LauncherNpu.kalama() ? MODULE_KALAMA : MODULE; }
    /** The switch can be offered here: an AYN handheld on a Snapdragon 8 Elite or 8 Gen 2 whose root helper answers, with the module in this APK */
    static boolean offered(Context c) { return LauncherNpu.device() && AutoTdp.ayn() && hasModule(c) && AutoTdp.available(); }
    static boolean hasModule(Context c) { try (InputStream in = c.getAssets().open("npu/" + module())) { return true; } catch (IOException e) { return false; } }
    static boolean allowed(SharedPreferences app) { return "1".equals(app.getString(PREF, null)); }
    static File dir(Context c) { return new File(c.getFilesDir(), "npu_switch"); }

    /** On a thread of the caller's: switches the NPU on, waiting for the script (at most 20 s). Null when the NPU is ready, otherwise why not, in words */
    static String switchOn(Context c) {
        if (ready()) return null;
        synchronized (NpuSwitch.class) { if (busy) return "a switch-on is under way already"; busy = true; }
        long t0 = System.nanoTime();
        String why = null;
        try {
            File d = dir(c); d.mkdirs();
            copy(c, "npu/" + module(), new File(d, MODULE)); copy(c, "npu/" + (LauncherNpu.kalama() ? SCRIPT_KALAMA : SCRIPT), new File(d, SCRIPT));
            File log = new File(d, LOG); log.delete();
            String p = d.getPath();
            if (!p.matches("[A-Za-z0-9_./-]+")) return why = "the app's folder has characters the root helper's command cannot take (" + p + ")";
            // in the background (&): the helper hands back the command's first output line, and the DSP takes a second or two to start
            if (AutoTdp.run("sh " + p + "/" + SCRIPT + " " + p + " > " + p + "/" + LOG + " 2>&1 &") == null) return why = "AYN's root helper did not take the command";
            String text = "";
            while (System.nanoTime() - t0 < 20_000_000_000L) {
                text = read(log);
                if (text.contains("== end")) break;
                try { Thread.sleep(150); } catch (InterruptedException e) { break; }
            }
            if (text.contains("\n== on") && ready()) return why = null;
            if (!text.contains("== end")) return why = text.isEmpty() ? "the root helper's script did not start (no " + LOG + ")" : "the switch-on took over 20 s";
            for (String line : text.split("\n")) if (line.startsWith("stop: ")) return why = line.substring(6);
            return why = "the NPU's device did not come (" + LOG + ")";
        } catch (IOException e) {
            return why = "the module could not be copied: " + e.getMessage();
        } finally {
            last = why == null ? "switched on" : why;
            String line = String.format(java.util.Locale.ROOT, "launcher: NPU switch: %s (%.1f s)", last, (System.nanoTime() - t0) / 1e9);
            Log.i(Launcher.TAG, line);
            // the account where a computer reads it over USB (the app's external folder; this phone's logcat keeps only errors), as autotdp_check.txt
            File ext = c.getExternalFilesDir(null);
            if (ext != null) try (OutputStream o = new FileOutputStream(new File(ext, "npu_switch.txt"))) {
                o.write((line + "\n" + read(new File(dir(c), LOG))).getBytes(StandardCharsets.UTF_8)); } catch (IOException e) { /* only a note */ }
            busy = false;
        }
    }

    static void copy(Context c, String asset, File to) throws IOException {
        try (InputStream in = c.getAssets().open(asset); OutputStream out = new FileOutputStream(to)) {
            byte[] b = new byte[65536]; for (int n; (n = in.read(b)) > 0; ) out.write(b, 0, n);
        }
    }
    static String read(File f) {
        try (FileInputStream in = new FileInputStream(f)) { byte[] b = new byte[16384]; int n = in.read(b); return n <= 0 ? "" : new String(b, 0, n, StandardCharsets.UTF_8); }
        catch (IOException e) { return ""; }
    }
}
