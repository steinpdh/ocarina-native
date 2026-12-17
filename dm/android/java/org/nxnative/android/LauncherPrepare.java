// The Prepare screen (Launcher.java): the player picks their own copy of the game, a .nup file, with Android's file picker, and the phone makes everything the game
// needs from it (PackService.java, dm/android/tools/phone_pack.py prepare): no computer. The .nup stays where the player put it and stays the game's files: the host reads
// them from it in place (dm/host/romfs_image.h, DMROMFS2), so the app keeps a persistable grant to it, and its URI in <files>/prepare/nup.uri.
//   The screen shows the seven steps, the one running with its own count (bytes, modules, shaders), the time so far, and Pause or Go on. It reads
//   <external files>/prepare/<title ID>/status.json, which phone_pack.py replaces whole twice a second; a run that ended without saying (the app's process ended) shows as paused.
//   Before Play, a game read from its .nup has that file opened once (playable): a .nup moved or deleted since asks to be picked again, not a host that stops.
//   After an app update whose packing tools differ (stale), the launcher prepares the game again before it lists it: phone_pack.py makes again what the new tools make.
package org.nxnative.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;

final class LauncherPrepare {
    static final int PICK = 0x5043;   // the file picker's request
    static final String[] STEPS = {"Checking the game's files", "Rewriting the game's code", "Finding the shaders", "Translating the shaders",
                                   "Preparing the upscaler for the NPU", "Packing the shaders", "Finishing"};   // phone_pack.py STEP_NAMES, in order
    final Launcher l;
    boolean shown;
    int shows;   // each show() starts its own refresh, and stops the one before
    LauncherPrepare(Launcher l) { this.l = l; }

    // status.json (phone_pack.py Status)
    static final class Status {
        String state = "", name = "", unit = "", error = "", phase = ""; int index, steps; long done, total; double started;
        static Status read(File f) {
            byte[] b = Launcher.readAll(f); if (b == null) return null;
            try {
                org.json.JSONObject j = new org.json.JSONObject(new String(b, StandardCharsets.UTF_8)); Status s = new Status();
                s.state = j.optString("state"); s.name = j.optString("name"); s.unit = j.optString("unit"); s.error = j.optString("error"); s.phase = j.optString("phase");
                s.index = j.optInt("index"); s.steps = j.optInt("steps", STEPS.length); s.done = j.optLong("done"); s.total = j.optLong("total"); s.started = j.optDouble("started", 0);
                return s;
            } catch (Exception e) { return null; }
        }
        // a run that could not start Python, or that Python left without saying why: the screen shows the reason
        static void fail(File f, String why) {
            try {
                byte[] b = Launcher.readAll(f); org.json.JSONObject j;
                try { j = b == null ? new org.json.JSONObject() : new org.json.JSONObject(new String(b, StandardCharsets.UTF_8)); } catch (org.json.JSONException e) { j = new org.json.JSONObject(); }
                j.put("state", "failed"); j.put("error", why); Launcher.writeText(f, j.toString());
            } catch (Exception e) { Log.w(Launcher.TAG, "prepare: status: " + e); }
        }
        String amount() {   // the count, and the part of the step it is of (the shaders are counted again in each part)
            String p = phase.isEmpty() ? "" : "  ·  " + phase;
            if (total <= 0) return phase;
            if (unit.equals("bytes")) return String.format(Locale.ROOT, "%.1f of %.1f GB", done / 1e9, total / 1e9) + p;
            if (unit.equals("%")) return (done * 100 / total) + " %" + p;   // the code step: its modules' rewrites, weighted by size (phone_pack.py rewrite)
            return String.format(Locale.ROOT, "%,d of %,d %s", done, total, unit) + p;
        }
    }

    // The game this app plays: the host it carries (libdmhost_<title ID>.so); null for none
    String game() { List<String> h = l.hosts(); return h.isEmpty() ? null : h.get(0); }
    File statusFile() { String id = game(); return id == null ? null : new File(PackService.report(l, id), "status.json"); }
    // A Prepare begun and not finished: the screen to show instead of the games
    boolean active() { File f = statusFile(); Status s = f == null ? null : Status.read(f); return s != null && !"done".equals(s.state); }

    // After an app update: a ready game this phone prepared, by other packing tools than the app now carries (assets/pack/version.txt, against the copy
    // PackService.unpack keeps in <files>/pack when a Prepare starts). A new app's host may read other code or shaders than the old tools made, so the game is
    // prepared again before it is played. phone_pack.py makes again only the steps whose tools changed, and takes the shaders made before back out of the game's
    // pack first (seed_spv): about 4 minutes on an Odin 3, and seconds when the tools' changes make nothing new. A game pushed from a computer has no status.json
    boolean stale() {
        File sf = statusFile(); Status s = sf == null ? null : Status.read(sf);
        if (s == null || !"done".equals(s.state) || PackService.readText(PackService.uriFile(l)) == null) return false;
        String want = PackService.readAsset(l.getAssets(), "pack/version.txt");
        return want != null && !want.equals(PackService.readText(new File(PackService.packDir(l), "version.txt")));
    }
    // The Prepare again: its status says running from now on (phone_pack.py keeps this start), so the games stay hidden until it is done, paused or not
    void again() {
        File sf = statusFile();
        try {
            org.json.JSONObject j = new org.json.JSONObject();
            j.put("state", "running"); j.put("steps", STEPS.length); j.put("index", 0); j.put("started", System.currentTimeMillis() / 1000.0);
            Launcher.writeText(sf, j.toString());
        } catch (Exception e) { Log.w(Launcher.TAG, "prepare: status: " + e); }
        Log.i(Launcher.TAG, "prepare: the app's packing tools changed: preparing the game again");
        go();
    }

    void pick() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*");
        try { l.startActivityForResult(i, PICK); } catch (Exception e) { l.toast("This phone has no file picker: " + e.getMessage()); }
    }

    boolean result(int req, int res, Intent data) {
        if (req != PICK) return false;
        if (res != Activity.RESULT_OK || data == null || data.getData() == null) return true;
        Uri uri = data.getData(); String id = game();
        if (id == null) { l.toast("This app carries no game host"); return true; }
        try { l.getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION); }
        catch (SecurityException e) { l.toast("Android gave this app no lasting access to that file: pick it again from the file picker's own folders"); return true; }
        String why = nup(uri);
        if (why != null) {
            release(uri);
            new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle("Not a game file").setMessage(why).setPositiveButton("OK", null).show(); return true;
        }
        String before = PackService.readText(PackService.uriFile(l));
        try { Launcher.writeText(PackService.uriFile(l), uri.toString()); } catch (IOException e) { l.toast("Can't keep the file's name: " + e.getMessage()); return true; }
        if (before != null && !before.equals(uri.toString())) release(Uri.parse(before));   // Android keeps a limited number of an app's lasting grants
        new File(PackService.report(l, id), "status.json").delete();   // a fresh screen; the steps' stamps stay (phone_pack.py takes them only for this same .nup)
        go();
        return true;
    }

    void release(Uri u) {
        try { l.getContentResolver().releasePersistableUriPermission(u, Intent.FLAG_GRANT_READ_URI_PERMISSION); } catch (RuntimeException e) { Log.w(Launcher.TAG, "prepare: " + e); }
    }

    // A .nup's mark: "NUP" and format version 1 (pack_nup.py SUPER); null when it is one
    String nup(Uri uri) {
        try (ParcelFileDescriptor p = l.getContentResolver().openFileDescriptor(uri, "r")) {
            if (p == null) return "The file can't be opened.";
            byte[] h = new byte[4];
            try (FileInputStream in = new FileInputStream(p.getFileDescriptor())) { if (in.read(h) != 4) return "The file is empty."; }
            if (h[0] != 'N' || h[1] != 'U' || h[2] != 'P' || h[3] != 1) return "That is not a .nup file: pick your copy of the game, packed as one .nup.";
            return null;
        } catch (Exception e) { return "The file can't be opened: " + e.getMessage(); }
    }

    // Before Play: a game made from a .nup (RomFS.nup.img in its folder) has that file opened once. null when it opens; else why not
    String playable(Launcher.Game g) {
        if (!new File(g.dir, "RomFS.nup.img").isFile()) return null;
        String u = PackService.readText(PackService.uriFile(l));
        if (u == null) return "The app no longer knows which file holds the game: pick your .nup again.";
        try (ParcelFileDescriptor p = l.getContentResolver().openFileDescriptor(Uri.parse(u), "r")) { return p == null ? "The game's file can't be opened." : null; }
        catch (Exception e) { return "The game's file can't be opened (moved, deleted, or its card taken out): pick it again. " + e.getMessage(); }
    }

    void go() { String id = game(); if (id != null) { PackService.start(l, id); show(); } }

    // The screen; it follows status.json twice a second while it is in front. Its views are made again only when what they show changes (the step, the state, whether
    // the service runs); the count, the bar and the time are updated in place. Made again twice a second, a tap whose press and release fell on either side of a
    // remake reached a view that was gone, and Pause did nothing (the test phone, 2026-12-15)
    String shape;                    // what the views were made for
    ProgressBar bar; TextView amount, note;

    void show() {
        shown = true; shape = null;
        final LinearLayout root = new LinearLayout(l); root.setOrientation(LinearLayout.VERTICAL); root.setPadding(l.px(40), l.px(20), l.px(40), l.px(16));
        // in two columns where the screen is wider than tall (build): what it is and its buttons, beside the steps; the scroll only for a screen too small even so
        android.widget.ScrollView sv = new android.widget.ScrollView(l); sv.setBackgroundColor(Launcher.INK); sv.setFillViewport(true);
        sv.addView(root); l.setContentView(sv);
        final int mine = ++shows;
        final Runnable tick = new Runnable() { public void run() {
            if (!shown || mine != shows) return;
            fill(root);
            l.ui.postDelayed(this, 500);
        } };
        tick.run();
    }
    void hide() { shown = false; }

    void fill(LinearLayout root) {
        File sf = statusFile();
        Status s = sf == null ? null : Status.read(sf);
        boolean running = PackService.running(l);
        if (s != null && "done".equals(s.state)) { hide(); l.showGames(); return; }
        String sh = (s == null ? "-" : s.state + " " + s.index + " " + (s.total > 0 || !s.phase.isEmpty()) + " " + s.error) + " " + running;
        if (!sh.equals(shape)) { shape = sh; build(root, s, running); }
        if (bar != null && s != null && s.total > 0) bar.setProgress((int) (1000L * s.done / s.total));
        if (amount != null && s != null) amount.setText(s.amount());
        note.setText(note(s, running));
    }

    String note(Status s, boolean running) {
        String t;
        if (s == null) t = running ? "Starting…" : "Not started";
        else if ("failed".equals(s.state)) t = "Stopped: " + s.error;
        else if (!running) t = "Paused. It goes on from where it stopped.";
        else if (before()) t = "This game was prepared before, by an earlier version of this app: what still holds is kept, so this takes a few minutes. You can leave this screen: it goes on, with a notification.";
        else t = "About 40 minutes in all on an Odin 3; the phone gets warm. You can leave this screen: it goes on, with a notification.";
        if (s != null && s.started > 0) t += String.format(Locale.ROOT, "  ·  %d min so far", (long) ((System.currentTimeMillis() / 1000.0 - s.started) / 60));
        return t;
    }

    boolean before() { String id = game(); return id != null && new File(PackService.gameDir(l, id), "spv.pack").isFile(); }   // a game prepared once: its shaders' pack is there

    void build(LinearLayout root, Status s, boolean running) {
        root.removeAllViews(); bar = null; amount = null;
        // compact, so it fits a phone's landscape screen without scrolling (2026-12-16): the steps on the right where the screen is wide
        boolean wide = l.getResources().getDisplayMetrics().widthPixels > l.getResources().getDisplayMetrics().heightPixels;
        LinearLayout left = root, steps = root;
        if (wide) {
            LinearLayout cols = new LinearLayout(l); cols.setOrientation(LinearLayout.HORIZONTAL);
            left = new LinearLayout(l); left.setOrientation(LinearLayout.VERTICAL); left.setPadding(0, 0, l.px(32), 0);
            steps = new LinearLayout(l); steps.setOrientation(LinearLayout.VERTICAL); steps.setPadding(0, l.px(4), 0, 0);
            cols.addView(left, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
            cols.addView(steps, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
            root.addView(cols);
        }
        TextView h = l.text("Preparing your game", 22, Launcher.TEXT, 700); h.setLetterSpacing(-0.02f); left.addView(h);
        TextView sub = l.text("Made on this phone from your own copy. The game's file stays where it is: the game reads it from there, so keep it on the phone.", 14, Launcher.TEXT2, 400);
        sub.setPadding(0, l.px(6), 0, l.px(wide ? 4 : 12)); sub.setLineSpacing(0, 1.25f); left.addView(sub);
        int at = s == null ? 0 : s.index;
        for (int i = 0; i < STEPS.length; i++) {
            boolean done = at > i + 1, now = at == i + 1;
            TextView t = l.text((done ? "✓  " : now ? "●  " : "○  ") + STEPS[i], 15, done ? Launcher.READY : now ? Launcher.TEXT : Launcher.TEXT2, now ? 500 : 400);
            t.setPadding(0, l.px(4), 0, l.px(4)); steps.addView(t);
            if (now && !"failed".equals(s.state)) {
                bar = new ProgressBar(l, null, android.R.attr.progressBarStyleHorizontal);
                bar.setIndeterminate(s.total <= 0); bar.setMax(1000);
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(wide ? LinearLayout.LayoutParams.MATCH_PARENT : l.px(420), l.px(12)); lp.leftMargin = l.px(28); steps.addView(bar, lp);
                if (s.total > 0 || !s.phase.isEmpty()) { amount = l.text("", 12, Launcher.TEXT2, 400); amount.setPadding(l.px(28), l.px(2), 0, l.px(2)); amount.setFontFeatureSettings("tnum"); steps.addView(amount); }
            }
        }
        note = l.text("", 13, s != null && "failed".equals(s.state) ? Launcher.BUILD : Launcher.TEXT2, 400);
        note.setPadding(0, l.px(12), 0, l.px(14)); note.setLineSpacing(0, 1.25f); note.setMaxWidth(l.px(640)); left.addView(note);
        LinearLayout buttons = new LinearLayout(l); buttons.setGravity(Gravity.CENTER_VERTICAL);
        TextView main = l.pill(running ? "Pause" : "Go on", Launcher.CREAM, Launcher.INK);
        main.setOnClickListener(new View.OnClickListener() { public void onClick(View v) {
            if (PackService.running(l)) PackService.pause(l); else go(); } });
        buttons.addView(main, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, l.px(44)));
        if (!running) {
            TextView other = l.pill("Pick another file", 0, Launcher.TEXT2);
            other.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { pick(); } });
            buttons.addView(other, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, l.px(44)));
        }
        left.addView(buttons);
    }
}
