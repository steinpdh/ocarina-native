// The NPU section of a game's settings screen (Launcher.java): the runtime that runs the game's upscaler network on the phone's NPU (dm/android/npu_rt.c,
// gfx_vk_npu.inc), which this app may not carry, downloaded on the player's word, and the toggle that uses it (DM_VK_NPU=npu; off by default).
//   What is downloaded: two archives from Maven Central, Microsoft's ONNX Runtime 1.21.0 with its QNN provider (onnxruntime-android-qnn: MIT) and Qualcomm's AI
//   runtime 2.53.0 (qnn-runtime: Qualcomm's AI Stack License, which the player accepts with the button that starts the download, the dialog saying so; its text is
//   one tap away there, Read the license: the archive's own LICENSE.pdf, fetched alone by byte ranges and checked against its SHA-256 pinned below, the very text the
//   download installs beside the libraries; since 2026-12-16, instead of a license dialog of its own after the download). Each archive is checked against its SHA-256 pinned below, and each of the six libraries taken from them against its own (npu_rt.c pins the same and
//   takes a file only at its pinned size), into <files>/npu, the app's own storage. Remove deletes the folder (with the compiled networks npu_rt.c keeps there).
//   Only on a Snapdragon 8 Elite (board platform sun: its NPU is Hexagon V79) or 8 Gen 2 (kalama: V73), each with its skel and stub pinned, and only for a game whose upscaler the host can replace
//   (its defaults carry DM_VK_UPSCALER). The NPU's device, /dev/fastrpc-cdsp, is said when missing: the game's upscaler then runs on the GPU.
//   On an AYN Odin 3, which boots with the NPU off, the NPU switch's row below offers to switch it on (NpuSwitch.java), and Play does it after a restart.
//   The first Play on a phone and game it can serve offers all of it at once (offer, below).
package org.nxnative.android;

import android.app.AlertDialog;
import android.content.DialogInterface;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.pdf.PdfRenderer;
import android.os.ParcelFileDescriptor;
import android.util.Log;
import android.view.View;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.util.Locale;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

final class LauncherNpu {
    final Launcher l;
    LauncherNpu(Launcher l) { this.l = l; }

    // The archives: URL, size, SHA-256
    static final String[][] ARCHIVES = {
        {"https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android-qnn/1.21.0/onnxruntime-android-qnn-1.21.0.aar", "7029994",
         "73ef04e21fa972955ecf1a220a6b452374451de2901ee77deea75ead786ada1e"},
        {"https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/2.53.0/qnn-runtime-2.53.0.aar", "84395958",
         "19145be81c2a0d9d067a8b9570dbda29686946757f482337cff25fd8126bccb7"},
    };
    // The libraries: archive, entry, size, SHA-256 (npu_rt.c k_npu_files), and the one board platform a DSP generation's skel and stub are for (forHere)
    static final String[][] FILES = {
        {"0", "jni/arm64-v8a/libonnxruntime.so", "19011816", "d8a6a6a0a3557ea0c443b485da8832eefe4f00032025f051128e6ae693ab0995"},
        {"1", "jni/arm64-v8a/libQnnHtp.so", "5124472", "327c4d8d0fde344f179e01a45d5f1a87ceb8b2781dc832ee40a16b00ad6354a3"},
        {"1", "jni/arm64-v8a/libQnnHtpPrepare.so", "91626448", "76c4c6aebd2a8b2d1b124c883204fec671eb3b8294a9efe95f47b60198a54757"},
        {"1", "jni/arm64-v8a/libQnnHtpV79Skel.so", "20689620", "d367934aa9342ac617e2b7d835be60fd24c5742d8a33dca4e5405260577600d4", "sun"},
        {"1", "jni/arm64-v8a/libQnnHtpV79Stub.so", "816224", "857c2ee1ffc341c92284a4247f0259b1a6179fd6cc62d680266368c49589ed7e", "sun"},
        {"1", "jni/arm64-v8a/libQnnHtpV73Skel.so", "20852764", "ca2a2b232060b49d521db80ec76ab32bb8e3485975ae4e1858f6fc4bc3985e9c", "kalama"},
        {"1", "jni/arm64-v8a/libQnnHtpV73Stub.so", "816224", "7398b503abec7f3d8b835cdb06787c8e253b7e6527ed1926d7a5bcd969ac27cb", "kalama"},
        {"1", "jni/arm64-v8a/libQnnSystem.so", "4319464", "edb7a38e50fb1351aa45a21150bf7b21f04ee9ff1276d4e420c23d5462141de3"},
    };
    static final String LICENSE = "qnn-runtime-LICENSE.pdf", NOTICE = "qnn-runtime-NOTICE.txt";   // kept beside the libraries
    // The license in the qnn-runtime archive (ARCHIVES[1]): LICENSE.pdf, its size and SHA-256. Read the license shows it before the download (fetchLicense)
    static final long LICENSE_SIZE = 147577;
    static final String LICENSE_SHA = "ec1dccfdcba5c6e64126e84199b8362bf4999107bfa567ebe831dbb4c461692b";
    static final String ACCEPTED = "npu_license";   // in the app's preferences: the runtime whose license the player accepted

    volatile boolean busy, cancel; TextView state;
    View section;          // the section's rows as last drawn (rows), for a redraw that brings them into view
    boolean focus;         // the next redraw scrolls to the section (the offer's Accept and set up)
    boolean pendingOn;     // a download the offer started: once installed, the toggle on, and on an Odin 3 the switch (the offer said so)

    File dir() { return new File(l.internal, "npu"); }
    static String platform() {   // ro.board.platform: sun on a Snapdragon 8 Elite (the Odin 3's CQ8725S too)
        try { return (String) Class.forName("android.os.SystemProperties").getMethod("get", String.class).invoke(null, "ro.board.platform"); } catch (Exception e) { return ""; }
    }
    static boolean device() { return "sun".equals(platform()) || kalama(); }
    static boolean forHere(String[] f) { return f.length < 5 || f[4].equals(platform()); }   // a library this phone's NPU takes
    static boolean kalama() { return "kalama".equals(platform()); }   // a Snapdragon 8 Gen 2 (the Odin 2 Portal's QCS8550): Hexagon V73, its skel and stub; its own host (loader.c)
    boolean forGame(Launcher.Game g, java.util.Map<String, String> defaults) { return device() && defaults.containsKey("DM_VK_UPSCALER"); }
    boolean installed() {
        for (String[] f : FILES) { if (!forHere(f)) continue; File x = new File(dir(), name(f[1])); if (!x.isFile() || x.length() != Long.parseLong(f[2])) return false; }
        return true;
    }
    static boolean npuOn() { return kalama() ? NpuSwitch.cdspRunning() : new File("/dev/fastrpc-cdsp").exists(); }   // (a Snapdragon 8 Gen 2: its DSP's remoteproc runs)
    // The game's shaders hold the network's NPU parts (<key>.npu.json beside them in spv.over, cut by spv_npu_split.py at translation or the install): a game packed before that runs
    // the network whole on the GPU with the toggle on (gfx_vk_npu.inc, "has no parts in the shaders' overlay"), as the Portal's, packed 2026-12-04, did on 2026-12-12
    static boolean hasParts(Launcher.Game g) {
        String[] ks = g == null || g.dir == null ? null : new File(g.dir, "spv.over").list();
        if (ks != null) for (String k : ks) if (k.endsWith(".npu.json")) return true;
        return false;
    }
    // The check of this phone's NPU, which the game's start makes once before the upscaler runs on it (gfx_vk_npu.inc npu_checked): its verdict, kept beside the runtime.
    // The toggle turned on has it made again at the next start
    File check() { return new File(dir(), "check.txt"); }
    boolean checkFailed() {
        try (java.io.BufferedReader r = new java.io.BufferedReader(new java.io.FileReader(check()))) { String s = r.readLine(); return s != null && s.startsWith("fail "); } catch (IOException e) { return false; }
    }
    void checkAgain() { if (check().delete()) Log.i(Launcher.TAG, "launcher: the NPU's check is made again at the next start"); }
    static String name(String entry) { return entry.substring(entry.lastIndexOf('/') + 1); }
    static long bytesOf(File f) { if (f.isFile()) return f.length(); long n = 0; File[] ks = f.listFiles(); if (ks != null) for (File k : ks) n += bytesOf(k); return n; }
    static String mb(long b) { return String.format(Locale.ROOT, "%.0f MB", b / 1e6); }

    // The toggle (Launcher.define, the NPU section): only once the runtime is there
    Launcher.Setting setting() {
        Launcher.Setting s = new Launcher.Setting("DM_VK_NPU", "toggle", "NPU", "Game's upscaler on the NPU",
            "Runs the matrix work of the game's upscaler network on the phone's NPU instead of the GPU: the same picture (it differs only in half-precision rounding), "
            + "with 2 to 2.5 ms of GPU time a frame freed for the rest of it (Zora's Fountain 24 to 29 fps, Hyrule Field 29 to 33). At every 3D resolution: at 960 rows up to 2 fps more, at 720 and 540 rows 1 to 4 (Hyrule Field 33 to 37 fps at 720). "
            + "The first start with it on prepares the network for the NPU (about half a second, kept for later starts). Off: the network runs on the GPU, as on the Switch 2.");
        s.on = "npu"; s.def = "0"; return s;
    }

    // The section's rows below the toggle: the runtime's state and its button; header: the section's label first (no toggle above it)
    View rows(final Launcher.Game g, boolean header) {
        LinearLayout box = new LinearLayout(l); box.setOrientation(LinearLayout.VERTICAL);
        if (header) { TextView h = l.caps("NPU"); h.setPadding(0, l.px(18), 0, l.px(6)); box.addView(h); }
        final boolean sw = NpuSwitch.offered(l);   // an Odin 3: the launcher can switch the NPU on (NpuSwitch.java)
        String off = npuOn() ? "" : sw ? " The NPU is off on this phone now: NPU switch below." : " The NPU is off on this phone now (no /dev/fastrpc-cdsp): until it is on, the game's upscaler runs on the GPU.";
        if (!hasParts(g)) off += " This game was packed before its shaders had the NPU's parts: until it is packed again, its upscaler runs on the GPU.";
        if (checkFailed()) off += " This phone's NPU did not pass its check: it makes errors, so the game's upscaler runs on the GPU. To have it checked again, turn the NPU off and on above.";
        View r;
        if (busy) r = l.saves.row("NPU runtime", "Downloading…", "Cancel", new Runnable() { public void run() { cancel = true; } });
        else if (installed())
            r = l.saves.row("NPU runtime", "ONNX Runtime 1.21.0 and Qualcomm's AI runtime 2.53.0, " + mb(bytesOf(dir())) + " in this app's storage." + off, "Remove…",
                new Runnable() { public void run() { remove(g); } });
        else {
            long dl = 0; for (String[] a : ARCHIVES) dl += Long.parseLong(a[1]);
            r = l.saves.row("NPU runtime", "Not downloaded. The game's upscaler can run on the NPU with two runtimes this app may not carry: " + mb(dl)
                + " from Maven Central, about 140 MB on the phone." + off, "Download…", new Runnable() { public void run() { ask(); } });
        }
        if (busy) { LinearLayout words = (LinearLayout) ((LinearLayout) r).getChildAt(0); state = (TextView) words.getChildAt(1); }
        box.addView(r);
        if (!busy && installed())
            box.addView(l.saves.row("Qualcomm's license", "Qualcomm's AI runtime is under Qualcomm's AI Stack License, accepted when it was downloaded.", "Read…",
                new Runnable() { public void run() { readLicense(); } }));
        if (sw) { View s = switchRow(); if (s != null) box.addView(s); }
        section = box;
        return box;
    }

    // The NPU offered once, at the first Play on a phone and game it can serve (2026-12-16): before, it took the settings' NPU
    // section, which a new player had no reason to open, four steps in it (Download..., Qualcomm's license, the toggle, the NPU switch on an Odin 3). Accept and set up
    // accepts Qualcomm's license (the offer says so, Read the license beside it), opens that section and starts the download there, its progress in the runtime's row;
    // once the runtime is installed the toggle goes on and, where the phone boots with its NPU off, the switch with it (the offer says how it works). Not now goes on to the game. Either way the app does not ask again: the section
    // stays. Not offered while the runtime is there or being fetched, while env.txt names DM_VK_NPU (a test's), for a game whose shaders have no NPU parts, or where the
    // NPU can't be reached (no /dev/fastrpc-cdsp, and no switch for it). → true when the offer is up, and Play waits for it
    static final String OFFERED = "npu_offered";   // "1" in the app's preferences: asked once
    boolean offer(final Launcher.Game g, final Runnable go) {
        if (busy || installed() || l.app.contains(OFFERED) || l.envFile.containsKey("DM_VK_NPU") || !forGame(g, l.defaults) || !hasParts(g)) return false;
        if (!"game".equals(l.chosen.get("DM_VK_UPSCALER"))) return false;   // another upscaler chosen (an 8 Gen 2's FSR 1 by default): the NPU would have nothing to do. Offered at a Play with the game's upscaler instead
        final boolean sw = !npuOn() && NpuSwitch.offered(l);
        if (!npuOn() && !sw) return false;
        l.app.edit().putString(OFFERED, "1").apply();
        long dl = 0; for (String[] a : ARCHIVES) dl += Long.parseLong(a[1]);
        withLicense(new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Use the phone's NPU?")
            .setMessage("This phone's NPU can do the matrix work of the game's upscaler network, which frees 2 to 2.5 ms of the GPU's time a frame for the rest of the game: "
                + "a few frames a second more where the GPU is the limit (on an Odin 3, Zora's Fountain 24 to 29 fps, Hyrule Field 29 to 33), the same picture.\n\n"
                + "It needs two runtimes this app may not carry, downloaded from Maven Central into the app's own storage (" + mb(dl) + ", about 140 MB on the phone): "
                + "ONNX Runtime by Microsoft (MIT) and Qualcomm's AI runtime, under Qualcomm's AI Stack License."
                + (sw ? "\n\nThis phone starts with its NPU switched off. The app switches it on until the next restart, and again when you press Play after one: it loads "
                    + SWITCH_WHAT + ". It changes nothing a restart keeps, and on another phone or kernel the module refuses to load." : "")
                + "\n\nThe game's settings keep all of it under NPU, to change later.\n\n"
                + "By tapping Accept and set up, you accept Qualcomm's AI Stack License, which Read the license shows.")
            .setPositiveButton("Accept and set up", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                Log.i(Launcher.TAG, "launcher: NPU offer: the player chose to set it up"); accepted(); pendingOn = true; focus = true; download(); } })
            .setNegativeButton("Not now", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                Log.i(Launcher.TAG, "launcher: NPU offer: not now"); go.run(); } }));
        return true;
    }
    // The runtime installed from the offer: the toggle on, then the switch where the phone needs it (NpuSwitch.java; the offer asked for it)
    void offerDone() {
        pendingOn = false;
        l.prefs.edit().putString("DM_VK_NPU", "npu").apply();
        Log.i(Launcher.TAG, "launcher: NPU offer: the runtime installed, the game's upscaler on the NPU");
        if (!NpuSwitch.ready() && NpuSwitch.offered(l)) {
            l.app.edit().putString(NpuSwitch.PREF, "1").apply(); Log.i(Launcher.TAG, "launcher: NPU switch: the player agreed (the NPU offer)");
            focus = true; switchNow(true); return;
        }
        l.toast("The NPU is set up: press Play to start the game");
    }

    // The NPU switch's row (NpuSwitch.java): offered while the NPU is off, and kept while the player's word stands, to take it back
    static final String SWITCH_WHAT = "a small kernel module of this app's own, loaded as root through AYN's root helper (the one CPU/GPU AutoTDP uses)";
    View switchRow() {
        boolean ready = NpuSwitch.ready(), allowed = NpuSwitch.allowed(l.app);
        String was = NpuSwitch.last != null && !ready ? " Last try: " + NpuSwitch.last + "." : "";
        if (NpuSwitch.busy) return l.saves.row("NPU switch", "Switching the NPU on…", "Wait", new Runnable() { public void run() { } });
        if (ready && allowed)
            return l.saves.row("NPU switch", "On. After a restart the app switches the NPU on again when you press Play, with " + SWITCH_WHAT + ".", "Stop…",
                new Runnable() { public void run() { stopAsk(); } });
        if (ready) return null;
        if (allowed)
            return l.saves.row("NPU switch", "Off since the phone's last restart: the app switches it on when you press Play with the game's upscaler on the NPU." + was,
                "Switch on", new Runnable() { public void run() { switchNow(); } });
        return l.saves.row("NPU switch", "The phone's bootloader leaves the NPU off at every start. The app can switch it on until the next restart, with " + SWITCH_WHAT + "." + was,
            "Switch on…", new Runnable() { public void run() { switchAsk(); } });
    }
    void switchAsk() {
        new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Switch the NPU on?")
            .setMessage("This phone starts with its NPU (the compute DSP) switched off: its bootloader marks it unused at every start, though Android's own driver and the "
                + "DSP's firmware are on the phone.\n\n"
                + "The app can switch it on until the next restart. It loads a small kernel module of its own (ocn_cdsp_on, 7 KB, in this app) as root through AYN's "
                + "root helper, the one CPU/GPU AutoTDP uses. The module marks the DSP as used and asks the kernel to start it with Android's own driver; it changes "
                + "nothing a restart keeps, and on another phone or kernel it refuses to load.\n\n"
                + "After a restart the app does it again when you press Play with the game's upscaler on the NPU. Stop takes your word back.")
            .setPositiveButton("Switch on", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                l.app.edit().putString(NpuSwitch.PREF, "1").apply(); Log.i(Launcher.TAG, "launcher: NPU switch: the player agreed"); switchNow(); } })
            .setNegativeButton("Cancel", null).show();
    }
    void stopAsk() {
        new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Stop switching the NPU on?")
            .setMessage("After the next restart the NPU stays off, and the game's upscaler runs on the GPU. Until then it stays on.")
            .setPositiveButton("Stop", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                l.app.edit().remove(NpuSwitch.PREF).apply(); Log.i(Launcher.TAG, "launcher: NPU switch: the player took their word back"); redraw(); } })
            .setNegativeButton("Cancel", null).show();
    }
    void switchNow() { switchNow(false); }
    void switchNow(final boolean offered) {   // offered: the last step of the NPU offer, which ends in Play
        if (NpuSwitch.busy) return;
        new Thread(new Runnable() { public void run() {
            l.ui.post(new Runnable() { public void run() { redraw(); } });
            final String why = NpuSwitch.switchOn(l);
            l.ui.post(new Runnable() { public void run() { l.toast(why == null ? (offered ? "The NPU is set up and on: press Play to start the game" : "The NPU is on until the next restart")
                : "The NPU stayed off: " + why + (offered ? ". The game's upscaler runs on the GPU meanwhile: press Play to start the game" : "")); redraw(); } });
        } }, "npu-switch").start();
    }
    // Play (Launcher.play): the NPU switched on first, when the player agreed and the game's upscaler is to run on it; the game then starts either way
    Runnable withSwitch(final Launcher.Game g, final Runnable go) {
        String v = l.envFile.containsKey("DM_VK_NPU") ? l.envFile.get("DM_VK_NPU") : l.chosen.get("DM_VK_NPU");   // env.txt wins, as for the game (Launcher.fixedBy)
        if (!"npu".equals(v) || !installed() || !NpuSwitch.allowed(l.app) || NpuSwitch.ready() || !NpuSwitch.offered(l)) return go;
        return new Runnable() { public void run() {
            l.toast("Switching the NPU on…");
            new Thread(new Runnable() { public void run() {
                final String why = NpuSwitch.switchOn(l);
                l.ui.post(new Runnable() { public void run() {
                    if (why != null) l.toast("The NPU stayed off (" + why + "): the game's upscaler runs on the GPU");
                    go.run(); } });
            } }, "npu-switch-play").start();
        } };
    }
    // The section in place again (after a download or a removal): the settings screen built anew, the toggle with it
    void redraw() {   // where the player was on the screen kept: the section stays in view
        if (l.game == null) return;
        final int y = l.settingsScroll != null ? l.settingsScroll.getScrollY() : 0;
        l.showSettings(l.game);
        final View at = focus ? section : null; focus = false;
        final android.widget.ScrollView sv = l.settingsScroll; if (sv != null) sv.post(new Runnable() { public void run() { sv.scrollTo(0, at != null ? topIn(sv, at) : y); } });
    }

    static int topIn(View sv, View v) {   // v's top within the scroll view's content, a little above it
        int y = 0; for (View u = v; u != null && u != sv; u = u.getParent() instanceof View ? (View) u.getParent() : null) y += u.getTop();
        return Math.max(0, y - 24);
    }

    void ask() {
        long dl = 0; for (String[] a : ARCHIVES) dl += Long.parseLong(a[1]);
        withLicense(new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Download the NPU runtime?")
            .setMessage("Two runtimes are downloaded from Maven Central (repo1.maven.org) into this app's own storage, " + mb(dl) + ", about 140 MB on the phone:\n\n"
                + "• ONNX Runtime 1.21.0 by Microsoft, under the MIT license\n"
                + "• Qualcomm AI Runtime (QNN) 2.53.0 by Qualcomm, under Qualcomm's AI Stack License\n\n"
                + "Each file is checked against the checksum this app was built with. Nothing else is sent or received. Remove deletes them again.\n\n"
                + "By tapping Accept and download, you accept Qualcomm's AI Stack License, which Read the license shows.")
            .setPositiveButton("Accept and download", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) { accepted(); download(); } })
            .setNegativeButton("Cancel", null));
    }
    void accepted() {   // the player's tap on a button that says it accepts the license
        l.app.edit().putString(ACCEPTED, "qnn-runtime 2.53.0").apply(); Log.i(Launcher.TAG, "launcher: NPU runtime: Qualcomm's AI Stack License accepted (qnn-runtime 2.53.0)");
    }
    // b shown with a Read the license button that leaves it open: the license over it, Close back to it
    void withLicense(AlertDialog.Builder b) {
        final AlertDialog d = b.setNeutralButton("Read the license", null).create();
        d.setOnShowListener(new DialogInterface.OnShowListener() { public void onShow(DialogInterface x) {
            d.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(new View.OnClickListener() { public void onClick(View v) { readLicense(); } }); } });
        d.show();
    }

    void say(final String s) { l.ui.post(new Runnable() { public void run() { if (state != null) state.setText(s); } }); }

    void download() {
        if (busy) return;
        busy = true; cancel = false; redraw();
        new Thread(new Runnable() { public void run() {
            File d = dir(), tmp = new File(d, "dl"); d.mkdirs(); tmp.mkdirs();
            String err = null; long total = 0, done = 0, t0 = System.nanoTime();
            for (String[] a : ARCHIVES) total += Long.parseLong(a[1]);
            try {
                for (int i = 0; i < ARCHIVES.length; i++) done = fetch(ARCHIVES[i], new File(tmp, i + ".aar"), done, total);
                Log.i(Launcher.TAG, String.format(Locale.ROOT, "launcher: NPU runtime: %d bytes downloaded and checked in %.1f s", done, (System.nanoTime() - t0) / 1e9));
                try (ZipFile z = new ZipFile(new File(tmp, "1.aar"))) {   // the license (the one Read the license showed) and notice, from the archive they come with
                    extract(z, "LICENSE.pdf", new File(tmp, LICENSE), LICENSE_SIZE, LICENSE_SHA); extract(z, "NOTICE.txt", new File(tmp, NOTICE), -1, null);
                }
            } catch (IOException e) { err = e.getMessage(); }
            final String why = err;
            l.ui.post(new Runnable() { public void run() {
                if (why != null) { busy = false; pendingOn = false; Launcher.deleteTree(new File(dir(), "dl")); Log.w(Launcher.TAG, "launcher: NPU runtime: " + why); redraw(); if (!cancel) l.saves.info("Download failed", why); return; }
                install();
            } });
        } }, "npu-download").start();
    }
    // One archive into f, its size and SHA-256 checked; returns done + its size
    long fetch(String[] a, File f, long done, long total) throws IOException {
        long size = Long.parseLong(a[1]);
        HttpURLConnection c = (HttpURLConnection) new URL(a[0]).openConnection();
        c.setConnectTimeout(20000); c.setReadTimeout(30000); c.setRequestProperty("User-Agent", "OcarinaNative");
        try {
            if (c.getResponseCode() != 200) throw new IOException(a[0] + ": HTTP " + c.getResponseCode());
            MessageDigest md = sha(); long got = 0; byte[] buf = new byte[1 << 16]; int n, last = -1;
            try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(f)) {
                while ((n = in.read(buf)) > 0) {
                    if (cancel) throw new IOException("Cancelled");
                    if ((got += n) > size) throw new IOException(name(a[0]) + " is larger than the " + size + " bytes expected");
                    md.update(buf, 0, n); out.write(buf, 0, n);
                    int pct = (int) ((done + got) * 100 / total); if (pct != last) { last = pct; say("Downloading… " + pct + "% of " + mb(total)); }
                }
            }
            if (got != size) throw new IOException(name(a[0]) + ": " + got + " bytes, not " + size);
            if (!hex(md.digest()).equals(a[2])) throw new IOException(name(a[0]) + "'s checksum is not the one this app was built with: not used");
            return done + size;
        } finally { c.disconnect(); }
    }
    static MessageDigest sha() throws IOException { try { return MessageDigest.getInstance("SHA-256"); } catch (Exception e) { throw new IOException("no SHA-256"); } }
    static String hex(byte[] b) { StringBuilder s = new StringBuilder(); for (byte x : b) s.append(String.format(Locale.ROOT, "%02x", x & 0xFF)); return s.toString(); }
    // An entry of z into to (through to.part); size and sha checked when given
    static void extract(ZipFile z, String entry, File to, long size, String sha) throws IOException {
        ZipEntry e = z.getEntry(entry); if (e == null) throw new IOException(entry + " is not in the archive");
        File part = new File(to.getPath() + ".part"); MessageDigest md = sha(); long got = 0; byte[] buf = new byte[1 << 16]; int n;
        try (InputStream in = z.getInputStream(e); OutputStream out = new FileOutputStream(part)) { while ((n = in.read(buf)) > 0) { md.update(buf, 0, n); out.write(buf, 0, n); got += n; } }
        if ((size >= 0 && got != size) || (sha != null && !hex(md.digest()).equals(sha))) { part.delete(); throw new IOException(entry + "'s checksum is not the one this app was built with: not used"); }
        if (!part.renameTo(to)) { part.delete(); throw new IOException(to + ": not written"); }
    }

    // Read the license: the installed copy, else the archive's own fetched alone (fetchLicense), kept in the app's cache
    void readLicense() {
        File have = new File(dir(), LICENSE); final File cached = new File(l.getCacheDir(), name(ARCHIVES[1][0]) + "-LICENSE.pdf");
        if (have.isFile()) { showLicense(have); return; }
        if (cached.isFile() && cached.length() == LICENSE_SIZE) { showLicense(cached); return; }
        final android.widget.Toast note = android.widget.Toast.makeText(l, "Fetching Qualcomm's license…", android.widget.Toast.LENGTH_LONG); note.show();   // gone once it shows
        new Thread(new Runnable() { public void run() {
            String err = null; try { fetchLicense(cached); } catch (IOException e) { err = e.getMessage(); }
            final String why = err;
            l.ui.post(new Runnable() { public void run() {
                note.cancel();
                if (why == null) { Log.i(Launcher.TAG, "launcher: Qualcomm's license fetched from the archive (" + cached.length() + " bytes)"); showLicense(cached); return; }
                Log.w(Launcher.TAG, "launcher: Qualcomm's license not fetched: " + why);
                l.saves.info("The license could not be fetched", why + ". It is LICENSE.pdf in " + ARCHIVES[1][0]);
            } });
        } }, "npu-license").start();
    }
    // Qualcomm's license alone, from the archive on Maven Central: LICENSE.pdf found through the zip's directory at its end and fetched by byte ranges (about 200 KB in
    // four requests, not the archive's 84 MB), checked against the SHA-256 pinned above, the text the download installs beside the libraries
    static void fetchLicense(File to) throws IOException {
        String url = ARCHIVES[1][0]; long size = Long.parseLong(ARCHIVES[1][1]);
        byte[] tail = range(url, Math.max(0, size - 22 - 65535), size - 1);   // the end record, after at most 64 KB of comment
        int e = -1; for (int p = tail.length - 22; p >= 0; p--) if (u32(tail, p) == 0x06054b50L) { e = p; break; }
        if (e < 0) throw new IOException(name(url) + " has no zip directory at its end");
        long cds = u32(tail, e + 12), cdo = u32(tail, e + 16);
        if (cds <= 0 || cds > (1 << 20) || cdo + cds > size) throw new IOException(name(url) + "'s zip directory is not where it should be");
        byte[] cd = range(url, cdo, cdo + cds - 1);
        for (int p = 0; p + 46 <= cd.length && u32(cd, p) == 0x02014b50L; ) {
            int method = u16(cd, p + 10), nl = u16(cd, p + 28), ml = u16(cd, p + 30), kl = u16(cd, p + 32);
            long csize = u32(cd, p + 20), usize = u32(cd, p + 24), lho = u32(cd, p + 42);
            if (p + 46 + nl > cd.length) break;
            if ("LICENSE.pdf".equals(new String(cd, p + 46, nl, "UTF-8"))) {
                if (usize != LICENSE_SIZE || csize > usize + 1024 || (method != 0 && method != 8)) throw new IOException("LICENSE.pdf is not the one this app was built with");
                byte[] lh = range(url, lho, lho + 29);
                if (u32(lh, 0) != 0x04034b50L) throw new IOException("LICENSE.pdf is not where the zip directory says");
                long at = lho + 30 + u16(lh, 26) + u16(lh, 28);
                byte[] data = range(url, at, at + csize - 1), pdf;
                if (method == 0) pdf = data;
                else {
                    Inflater inf = new Inflater(true); pdf = new byte[(int) usize]; int got = 0;
                    try {
                        inf.setInput(data);
                        while (got < pdf.length && !inf.finished()) { int n = inf.inflate(pdf, got, pdf.length - got); if (n == 0 && (inf.needsInput() || inf.needsDictionary())) break; got += n; }
                    } catch (DataFormatException x) { throw new IOException("LICENSE.pdf: " + x.getMessage()); } finally { inf.end(); }
                    if (got != pdf.length) throw new IOException("LICENSE.pdf: " + got + " bytes unpacked, not " + pdf.length);
                }
                if (!hex(sha().digest(pdf)).equals(LICENSE_SHA)) throw new IOException("LICENSE.pdf's checksum is not the one this app was built with: not shown");
                File part = new File(to.getPath() + ".part");
                try (OutputStream out = new FileOutputStream(part)) { out.write(pdf); }
                if (!part.renameTo(to)) { part.delete(); throw new IOException(to + ": not written"); }
                return;
            }
            p += 46 + nl + ml + kl;
        }
        throw new IOException("LICENSE.pdf is not in " + name(url));
    }
    // Bytes a to b of url (HTTP 206 only: a server that sends the whole file instead is not read)
    static byte[] range(String url, long a, long b) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(20000); c.setReadTimeout(30000); c.setRequestProperty("User-Agent", "OcarinaNative"); c.setRequestProperty("Range", "bytes=" + a + "-" + b);
        try {
            if (c.getResponseCode() != 206) throw new IOException(name(url) + ": HTTP " + c.getResponseCode() + " to a request for part of it");
            byte[] buf = new byte[(int) (b - a + 1)]; int got = 0, n;
            try (InputStream in = c.getInputStream()) { while (got < buf.length && (n = in.read(buf, got, buf.length - got)) > 0) got += n; }
            if (got != buf.length) throw new IOException(name(url) + ": " + got + " bytes of a part of " + buf.length);
            return buf;
        } finally { c.disconnect(); }
    }
    static int u16(byte[] b, int p) { return (b[p] & 0xFF) | (b[p + 1] & 0xFF) << 8; }
    static long u32(byte[] b, int p) { return u16(b, p) | (long) u16(b, p + 2) << 16; }

    // Qualcomm's license, its pages drawn from its LICENSE.pdf; Close goes back to what was open
    void showLicense(final File pdf) {
        LinearLayout pages = new LinearLayout(l); pages.setOrientation(LinearLayout.VERTICAL); pages.setBackgroundColor(Color.WHITE);
        int w = Math.min(Math.min(l.getResources().getDisplayMetrics().widthPixels - l.px(80), l.px(720)), 1100);   // at most 1100 px wide: about 5 MB a page (ARGB_8888, PdfRenderer's only format)
        try (ParcelFileDescriptor fd = ParcelFileDescriptor.open(pdf, ParcelFileDescriptor.MODE_READ_ONLY); PdfRenderer r = new PdfRenderer(fd)) {
            for (int i = 0; i < r.getPageCount(); i++) {
                try (PdfRenderer.Page p = r.openPage(i)) {
                    int h = Math.round((float) w * p.getHeight() / p.getWidth()); Bitmap bm = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888); bm.eraseColor(Color.WHITE);
                    p.render(bm, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
                    ImageView iv = new ImageView(l); iv.setImageBitmap(bm); iv.setAdjustViewBounds(true); pages.addView(iv);
                }
            }
        } catch (Exception e) { Log.w(Launcher.TAG, "launcher: Qualcomm's license not drawn: " + e); TextView t = l.text("The license could not be shown (" + e.getMessage() + "): it is "
            + "LICENSE.pdf in " + ARCHIVES[1][0] + ".", 13, Color.BLACK, 400); t.setPadding(l.px(16), l.px(16), l.px(16), l.px(16)); pages.addView(t); }
        ScrollView sv = new ScrollView(l); sv.addView(pages);
        new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Qualcomm AI Stack License").setView(sv).setPositiveButton("Close", null).show();
    }

    void install() {
        say("Installing…");
        new Thread(new Runnable() { public void run() {
            File d = dir(), tmp = new File(d, "dl"); String err = null;
            try {
                for (int i = 0; i < ARCHIVES.length; i++)
                    try (ZipFile z = new ZipFile(new File(tmp, i + ".aar"))) {
                        for (String[] f : FILES) if (forHere(f) && Integer.parseInt(f[0]) == i) extract(z, f[1], new File(d, name(f[1])), Long.parseLong(f[2]), f[3]);
                    }
                for (String n : new String[] {LICENSE, NOTICE}) if (!new File(tmp, n).renameTo(new File(d, n))) throw new IOException(n + ": not kept");
            } catch (IOException e) { err = e.getMessage(); }
            Launcher.deleteTree(tmp);
            final String why = err;
            l.ui.post(new Runnable() { public void run() {
                busy = false;
                if (why != null) { for (String[] f : FILES) new File(dir(), name(f[1])).delete(); l.saves.info("Install failed", why); }
                else if (pendingOn) { Log.i(Launcher.TAG, "launcher: NPU runtime installed (" + bytesOf(dir()) + " bytes)"); offerDone(); }
                else { Log.i(Launcher.TAG, "launcher: NPU runtime installed (" + bytesOf(dir()) + " bytes)");
                    String v = l.envFile.containsKey("DM_VK_NPU") ? l.envFile.get("DM_VK_NPU") : l.prefs.getString("DM_VK_NPU", "0");   // the toggle as the game will see it (env.txt wins)
                    l.toast("npu".equals(v) ? "NPU runtime installed: the game's upscaler runs on the NPU" : "NPU runtime installed: turn on \"Game's upscaler on the NPU\" to use it"); }
                if (why != null) pendingOn = false;
                redraw();
            } });
        } }, "npu-install").start();
    }

    void remove(final Launcher.Game g) {
        l.saves.whenClosed(g, "remove the NPU runtime", new Runnable() { public void run() {
            new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Remove the NPU runtime?")
                .setMessage("Deletes the NPU runtime (" + mb(bytesOf(dir())) + ") from this app's storage. The game's upscaler runs on the GPU again; Download brings it back.")
                .setPositiveButton("Remove", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                    Launcher.deleteTree(dir()); l.app.edit().remove(ACCEPTED).apply(); Log.i(Launcher.TAG, "launcher: NPU runtime removed"); redraw(); } })
                .setNegativeButton("Cancel", null).show();
        } });
    }
}
