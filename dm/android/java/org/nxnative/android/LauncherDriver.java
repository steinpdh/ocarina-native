// The GPU driver section of a game's settings screen (Launcher.java), on a phone with an Adreno GPU: the Vulkan driver the game runs on (DM_VK_DRIVER, dm/android/vk_driver.c).
//   The phone's own, the driver this app carries, or one the player brings. The one this app carries is Mesa's Turnip, built from Mesa's release by
//   dm/third_party/turnip/build.sh, in assets/driver/ with its licence notice (build_apk.py --driver): installBuiltIn puts it into the drivers folder as a package of
//   its own (BUILTIN), which the section lists with its notice instead of Remove, on a Snapdragon 8 Gen 2 alone (Launcher.showSettings), where Qualcomm's driver runs
//   out of memory; that chip's profile makes it the default there (android_defaults.txt, DM_VK_DRIVER@ayn.kalama). Qualcomm's drivers, repacked from other phones' firmware,
//   are Qualcomm's code, which this app may not pass on. The player downloads a package and adds it here: an AdrenoTools package, a .zip with meta.json and the
//   driver's libraries, as StevenMXZ/Adreno-Tools-Drivers on GitHub publishes them. What makes such a driver run is this app's own code: libadrenotools and its
//   hooks, and libbinder36_hook.so, which lets a Qualcomm driver built for Android 16 link on an older Android (dm/third_party/libadrenotools/src/hook/hook_impl.cpp).
//   Add: from the zip only meta.json and the .so files are taken, by their names alone, into <external files>/drivers/<vendor>-<name>/, where the setting's
//   DM_VK_DRIVER names the package's driver (libraryName). The host copies them into the app's internal files at the next start, opens the driver through
//   libadrenotools and falls back to the phone's own driver when it fails, once after a start that crashed or lost the GPU (its record: the game folder's
//   vk_driver_result.txt, which the package's row shows). Remove deletes the folder, the host's internal copy and the pipeline caches named for it.
package org.nxnative.android;

import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.Intent;
import android.net.Uri;
import android.util.Log;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import org.json.JSONObject;

final class LauncherDriver {
    static final String KEY = "DM_VK_DRIVER", SECTION = "GPU driver", SOURCE = "github.com/StevenMXZ/Adreno-Tools-Drivers";
    static final int ADD = 31;   // the file picker's request (LauncherSaves takes 21-23)
    static final long MAX_BYTES = 512L << 20;   // a package's files together: Qualcomm's are 30-80 MB unpacked
    static final String BUILTIN = "Ocarina-Native-Turnip";   // the built-in package's folder under drivers/ (its pipeline caches are named for it)
    static final String[] BUILTIN_FILES = {"libvulkan_freedreno.so", "NOTICE.txt", "meta.json"};   // assets/driver/ (build_apk.py DRIVER_FILES), meta.json last
    final Launcher l;
    volatile boolean busy;
    LauncherDriver(Launcher l) { this.l = l; }

    // A package added here: its folder under drivers/, what meta.json says, and the value the setting writes (DM_VK_DRIVER, relative to the external files)
    static final class Pkg { File dir; String name, vendor, version, lib, value; }

    static boolean forPhone() { return Launcher.kgsl(); }
    File root() { return new File(l.ext, "drivers"); }
    List<Pkg> packages() {
        List<Pkg> out = new ArrayList<>(); File[] ds = root().listFiles(); if (ds == null) return out;
        java.util.Arrays.sort(ds);
        for (File d : ds) { Pkg p = d.getName().startsWith(".") ? null : read(d); if (p != null) { if (builtIn(p)) out.add(0, p); else out.add(p); } }   // not .add or .builtin, a package being written; the built-in first
        return out;
    }
    static boolean builtIn(Pkg p) { return p.dir.getName().equals(BUILTIN); }

    // The driver this app carries, into drivers/BUILTIN/ unless that holds the same meta.json already (packageVersion is the library's hash: a new build replaces
    // the old one, its internal copy and its pipeline caches with it). → whether it is there. Not on an app without one (assets/driver/)
    boolean installBuiltIn() {
        byte[] meta;
        try (InputStream in = l.getAssets().open("driver/meta.json")) { meta = readStream(in); } catch (IOException e) { return false; }
        File d = new File(root(), BUILTIN), m = new File(d, "meta.json");
        if (m.isFile() && java.util.Arrays.equals(Launcher.readAll(m), meta) && new File(d, BUILTIN_FILES[0]).isFile()) return true;
        File tmp = new File(root(), ".builtin"); Launcher.deleteTree(tmp);
        try {
            if (!tmp.mkdirs()) throw new IOException(tmp + ": not made");
            byte[] buf = new byte[1 << 16];
            for (String f : BUILTIN_FILES)
                try (InputStream in = l.getAssets().open("driver/" + f); OutputStream out = new FileOutputStream(new File(tmp, f))) { for (int k; (k = in.read(buf)) > 0; ) out.write(buf, 0, k); }
            if (d.exists()) { forget(d); Launcher.deleteTree(d); }
            if (!tmp.renameTo(d)) throw new IOException(d + ": not written");
            Log.i(Launcher.TAG, "launcher: the built-in driver installed: " + d + " (" + LauncherNpu.bytesOf(d) + " bytes)");
            return true;
        } catch (IOException e) { Log.w(Launcher.TAG, "launcher: the built-in driver not installed: " + e); Launcher.deleteTree(tmp); return false; }
    }
    static byte[] readStream(InputStream in) throws IOException {
        java.io.ByteArrayOutputStream b = new java.io.ByteArrayOutputStream(); byte[] buf = new byte[8192]; for (int k; (k = in.read(buf)) > 0; ) b.write(buf, 0, k); return b.toByteArray();
    }
    static Pkg read(File d) {
        File m = new File(d, "meta.json"); if (!d.isDirectory() || !m.isFile()) return null;   // any folder: add reads its .add before the rename
        try {
            JSONObject j = new JSONObject(new String(Launcher.readAll(m), StandardCharsets.UTF_8));
            Pkg p = new Pkg(); p.dir = d; p.name = j.optString("name", d.getName()); p.vendor = j.optString("vendor", ""); p.version = j.optString("driverVersion", "");
            p.lib = j.optString("libraryName", ""); if (p.lib.isEmpty() || p.lib.contains("/") || !new File(d, p.lib).isFile()) return null;
            p.value = "drivers/" + d.getName() + "/" + p.lib; return p;
        } catch (Exception e) { Log.w(Launcher.TAG, "launcher: driver package " + d + ": " + e); return null; }
    }
    static String label(Pkg p) { return p.vendor.equalsIgnoreCase("Qualcomm") && !p.name.toLowerCase(Locale.ROOT).contains("qualcomm") ? "Qualcomm " + p.name : p.name; }

    // The choice (Launcher.define, the GPU driver section): only once a package is added
    Launcher.Setting setting() {
        List<Pkg> ps = packages(); if (ps.isEmpty()) return null;
        Launcher.Setting s = new Launcher.Setting(KEY, "choice", SECTION, "GPU driver",
            "The phone's own: the driver it came with. " + (builtIn(ps.get(0)) ? "Turnip (built in): Mesa's open-source driver for Adreno GPUs, which this app carries for this chip. " : "")
            + "Another: a driver package you added below. A driver that fails to start, or crashed the last start, "
            + "is left out once and the game runs on the phone's own; the first start with a driver builds the game's shaders for it again, which takes a few minutes.");
        s.values = new String[ps.size() + 1]; s.labels = new String[ps.size() + 1]; s.values[0] = ""; s.labels[0] = "Phone's own";
        for (int i = 0; i < ps.size(); i++) { s.values[i + 1] = ps.get(i).value; s.labels[i + 1] = label(ps.get(i)); }
        s.def = ""; return s;
    }
    // A kept choice whose package is gone reads as the phone's own (Launcher.nearest takes a value not among the choices as it is)
    static String kept(Launcher.Setting s, String v) { return s.key.equals(KEY) && Launcher.indexOf(s.values, v) < 0 ? "" : v; }

    // The section's rows below the choice: each package with its last start and Remove, then Add; header: the section's label first (no choice above it)
    View rows(Launcher.Game g, boolean header) {
        LinearLayout box = new LinearLayout(l); box.setOrientation(LinearLayout.VERTICAL);
        if (header) { TextView h = l.caps(SECTION); h.setPadding(0, l.px(18), 0, l.px(6)); box.addView(h); }
        Map<String, String> last = Launcher.readKeys(new File(g.dir, "vk_driver_result.txt"));
        for (final Pkg p : packages()) {
            String note = builtIn(p) ? "Mesa's Turnip, built from " + p.version + " and carried by this app; free software under the MIT license and others"
                : (p.vendor.isEmpty() ? "" : p.vendor + " · ") + (p.version.isEmpty() ? "" : p.version + " · ") + LauncherNpu.mb(LauncherNpu.bytesOf(p.dir));
            String drv = last.get("driver");
            if (drv != null && drv.equals(p.dir.getName() + "." + p.lib)) note += ". Last start: " + said(last);
            box.addView(builtIn(p) ? l.saves.row(label(p), note, "Licenses…", new Runnable() { public void run() { notice(p); } })
                                   : l.saves.row(label(p), note, "Remove…", new Runnable() { public void run() { remove(p); } }));
        }
        box.addView(l.saves.row("Add a driver package", busy ? "Adding…" : "A driver this app doesn't include, as an AdrenoTools package (.zip): Qualcomm's own, repacked from "
            + "other phones, or Mesa's Turnip, for example from " + SOURCE + ". They are not made or checked by this app: use them at your own risk.",
            "Add…", new Runnable() { public void run() { pick(); } }));
        return box;
    }
    static String said(Map<String, String> r) {
        String s = r.get("result"), why = r.get("reason");
        if (s == null) return "unknown";
        switch (s) {
            case "ok": return "it ran";
            case "fell back": return "it failed, the phone's own ran" + (why == null || why.isEmpty() ? "" : " (" + why + ")");
            case "skipped": return "left out after a start that went wrong, the phone's own ran";
            case "trying": return "it did not finish starting";
            default: return s + (why == null || why.isEmpty() ? "" : " (" + why + ")");
        }
    }

    void pick() {
        if (busy) return;
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
            .putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"application/zip", "application/x-zip-compressed", "application/octet-stream"});
        try { l.startActivityForResult(i, ADD); }
        catch (android.content.ActivityNotFoundException e) { l.saves.info("No file picker", "This phone has no app that picks files: " + e.getMessage()); }
    }
    boolean result(int req, int res, Intent data) {
        if (req != ADD) return false;
        if (res == android.app.Activity.RESULT_OK && data != null && data.getData() != null) add(data.getData());
        return true;
    }

    void add(final Uri u) {
        busy = true; redraw();
        new Thread(new Runnable() { public void run() {
            File tmp = new File(root(), ".add"); Launcher.deleteTree(tmp); String err = null; Pkg p = null;
            try {
                if (!tmp.mkdirs()) throw new IOException(tmp + ": not made");
                unzip(u, tmp);
                p = read(tmp);
                if (p == null) throw new IOException("This is not a driver package: it has no meta.json naming a library it holds.");
                if (!elf64(new File(tmp, p.lib))) throw new IOException(p.lib + " is not a 64-bit ARM library.");
                File to = new File(root(), folder(p));
                if (to.exists()) { forget(to); Launcher.deleteTree(to); }
                if (!tmp.renameTo(to)) throw new IOException(to + ": not written");
                p = read(to); if (p == null) throw new IOException(to + ": not readable");
            } catch (Exception e) { err = e.getMessage() != null ? e.getMessage() : e.toString(); }
            Launcher.deleteTree(tmp);
            final String why = err; final Pkg added = p;
            l.ui.post(new Runnable() { public void run() {
                busy = false;
                if (why != null) { Log.w(Launcher.TAG, "launcher: driver package not added: " + why); redraw(); l.saves.info("Driver package not added", why); return; }
                Log.i(Launcher.TAG, "launcher: driver package added: " + added.dir + " (" + LauncherNpu.bytesOf(added.dir) + " bytes)");
                l.prefs.edit().putString(KEY, added.value).apply();   // chosen at once: adding one says the player wants to try it
                redraw(); l.toast(label(added) + " added and chosen: Play starts the game with it");
            } });
        } }, "driver-add").start();
    }
    void unzip(Uri u, File to) throws IOException {
        try (InputStream in = l.getContentResolver().openInputStream(u)) {
            if (in == null) throw new IOException("The file could not be opened.");
            unzip(in, to, MAX_BYTES);
        }
    }
    // meta.json and the .so files of the zip, by their names alone (no folders: nothing lands outside to), at most max bytes together → how many files it wrote
    static int unzip(InputStream in, File to, long max) throws IOException {
        long total = 0; int files = 0; byte[] buf = new byte[1 << 16];
        try (ZipInputStream z = new ZipInputStream(new BufferedInputStream(in))) {
            ZipEntry e;
            while ((e = z.getNextEntry()) != null) {
                String n = e.getName().replace('\\', '/'); n = n.substring(n.lastIndexOf('/') + 1);
                if (e.isDirectory() || n.startsWith(".") || !(n.equals("meta.json") || n.endsWith(".so"))) continue;
                File f = new File(to, n); if (f.exists()) throw new IOException("The zip holds two files named " + n + ".");
                try (OutputStream out = new FileOutputStream(f)) {
                    for (int k; (k = z.read(buf)) > 0; ) { if ((total += k) > max) throw new IOException("The package is larger than " + LauncherNpu.mb(max) + "."); out.write(buf, 0, k); }
                }
                files++;
            }
        }
        return files;
    }
    static boolean elf64(File f) {   // ELF, 64-bit, little-endian, e_machine AArch64 (183)
        byte[] h = new byte[20];
        try (InputStream in = new FileInputStream(f)) { if (in.read(h) != h.length) return false; } catch (IOException e) { return false; }
        return h[0] == 0x7f && h[1] == 'E' && h[2] == 'L' && h[3] == 'F' && h[4] == 2 && h[5] == 1 && (h[18] & 0xFF) == 183 && h[19] == 0;
    }
    static String folder(Pkg p) {
        String s = (p.vendor.isEmpty() ? "" : p.vendor + "-") + p.name; s = s.replaceAll("[^A-Za-z0-9._-]+", "_").replaceAll("^[._]+", "");
        return s.isEmpty() ? "driver" : s.length() > 60 ? s.substring(0, 60) : s;
    }

    // The built-in driver's licenses: its NOTICE.txt (dm/third_party/turnip/notice.py: each license of the files it was built from, with their copyright lines)
    void notice(Pkg p) {
        String t; try { t = new String(Launcher.readAll(new File(p.dir, "NOTICE.txt")), StandardCharsets.UTF_8); } catch (Exception e) { t = "NOTICE.txt: " + e; }
        TextView v = new TextView(l); v.setText(t); v.setTextSize(11); v.setTypeface(android.graphics.Typeface.MONOSPACE); v.setTextIsSelectable(true); v.setPadding(l.px(20), l.px(8), l.px(20), l.px(8));
        android.widget.ScrollView sv = new android.widget.ScrollView(l); sv.addView(v);
        new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle(label(p) + ": licenses").setView(sv).setPositiveButton("OK", null).show();
    }

    void remove(final Pkg p) {
        l.saves.whenClosed(l.game, "remove " + label(p), new Runnable() { public void run() {
            new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Remove " + label(p) + "?")
                .setMessage("Deletes the driver package (" + LauncherNpu.mb(LauncherNpu.bytesOf(p.dir)) + ") and the game's shaders built for it. A game set to it runs on the phone's own driver again.")
                .setPositiveButton("Remove", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                    forget(p.dir); Launcher.deleteTree(p.dir);
                    if (p.value.equals(l.prefs.getString(KEY, ""))) l.prefs.edit().putString(KEY, "").apply();
                    Log.i(Launcher.TAG, "launcher: driver package removed: " + p.dir); redraw(); } })
                .setNegativeButton("Cancel", null).show();
        } });
    }
    // What the host made from a package (vk_driver.c open_custom, the pipeline caches gfx_vk_draw.inc names for its driver): its copy in vk_driver/<folder>/, in each
    // game's cache folder the files named .<folder>., and its start record (vk_driver_state/<folder>.<file>.json: a crash it records would leave out the same
    // package added again, once)
    void forget(File pkgDir) {
        String n = pkgDir.getName(); Launcher.deleteTree(new File(l.internal, "vk_driver/" + n));
        File[] st = new File(l.ext, "vk_driver_state").listFiles(); if (st != null) for (File f : st) if (f.isFile() && f.getName().startsWith(n + ".")) f.delete();
        File[] gs = new File(l.internal, "cache").listFiles(); if (gs == null) return;
        for (File g : gs) { File[] fs = g.listFiles(); if (fs != null) for (File f : fs) if (f.isFile() && f.getName().contains("." + n + ".")) f.delete(); }
    }

    void redraw() {   // the settings screen anew, where the player was kept (as LauncherNpu.redraw)
        if (l.game == null) return;
        final int y = l.settingsScroll != null ? l.settingsScroll.getScrollY() : 0;
        l.showSettings(l.game);
        final android.widget.ScrollView sv = l.settingsScroll; if (sv != null) sv.post(new Runnable() { public void run() { sv.scrollTo(0, y); } });
    }
}
