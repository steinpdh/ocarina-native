// The launcher: the app's entry activity. First the games on the phone, then a game's settings screen (docs/android.md lists the settings), then the game.
//   Games: <external files>/games/<title ID>/, copied by scripts/build_android_from_nsp.py (control.nacp gives the name and version, game.json the name without it; icon.jpg the picture only in a build with another app icon). The APK carries a
//   host per game packed on the computer, lib/arm64-v8a/libdmhost_<title ID>.so: a folder whose host this APK lacks is listed as needing an app update.
//   Settings: the host's settings for that game, grouped into Game and Controls. Play writes the choices to the game's launcher.txt (KEY=VALUE per line) and starts the
//   GameActivity with the game's title ID (intent extra "game", read by loader.c), which reads that file after env.txt without overriding it (front_android.c
//   env_file): a key env.txt sets is shown greyed out with its value. The choices are kept in SharedPreferences, per game. Defaults: the setting's own, or the game's
//   defaults.txt (KEY=VALUE, written by the packing script: the game language picked with --language).
//   The game runs in a process of its own (":game", AndroidManifest.xml): a start ends what is left of an earlier one first.
//   Saves: internal storage, saves/<title ID> (front_android.c). Back up saves backs every save up to <external files>/backups/<time>/; a folder copied to backups/restore/
//   is copied back into internal storage at the next start (after a backup of what is there), a game at a time. A game's settings screen also exports, imports and puts back
//   that game's save (its Save rows: LauncherSaves.java), and removes the game from the phone, keeping its save (Remove game: LauncherRemove.java, Removal.java).
package org.nxnative.android;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.content.ComponentName;
import android.content.DialogInterface;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.system.Os;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class Launcher extends Activity {
    static final String TAG = "OcarinaNative";   // logcat's tag, as the host's (front_android.c); DroidPlay before 2026-12-15, nxnative before 0.5.0

    // nacp.py LANGUAGES: one bit of SupportedLanguageFlag (0x302C) per language, in this order
    static final String[][] LANGUAGES = {{"en-US", "American English"}, {"en-GB", "British English"}, {"ja", "Japanese"}, {"fr", "French"}, {"de", "German"},
        {"es-419", "Latin American Spanish"}, {"es", "Spanish"}, {"it", "Italian"}, {"nl", "Dutch"}, {"fr-CA", "Canadian French"}, {"pt", "Portuguese"}, {"ru", "Russian"},
        {"ko", "Korean"}, {"zh-Hant", "Traditional Chinese"}, {"zh-Hans", "Simplified Chinese"}, {"pt-BR", "Brazilian Portuguese"}};

    // A setting: an environment variable the host reads, one row of the settings screen
    static final class Setting {
        final String key, kind, section, label, note; String[] values, labels; float lo, hi, step; String def; String on = "1";   // on: the value a toggle writes when on
        boolean own;   // the launcher's own: not the host's, so not in launcher.txt
        String alias;   // an earlier variable for the same thing (DM_RENDER_SCALE beside the 3D resolution's DM_RENDER_ROWS): env.txt naming it fixes the row too, and Play leaves the key out so the host takes env.txt's
        Setting(String key, String kind, String section, String label, String note) { this.key = key; this.kind = kind; this.section = section; this.label = label; this.note = note; }
    }
    // A game folder on the phone
    static final class Game {
        String id, name, version; File dir; byte[] nacp; boolean hosted; long bytes;
    }

    File ext, games, internal; SharedPreferences app, prefs; Map<String, String> envFile, defaults;
    Game game;   // the one whose settings are shown
    final List<Setting> settings = new ArrayList<>();
    LauncherSaves saves; LauncherRemove remove; LauncherNpu npu; LauncherDriver driver; LauncherPrepare prepare;
    LauncherSupport support;   // what the game screen says of this device, and its own defaults from the profile (LauncherSupport.java)
    ScrollView settingsScroll;   // the settings panel's, for a redraw that keeps its place (LauncherNpu.redraw)
    // Rows kept in the code but not offered (since 2026-12-16): CPU/GPU AutoTDP for AYN devices (DM_AUTOTDP: the clock handling it competed with has
    // changed a lot and works well; to be measured afresh before it comes back), and the touch controls' size, inset and height (DM_PAD_SCALE / INSET / RAISE: the app
    // is for handhelds with controls of their own; for phones without, later). The game sees their defaults: AutoTDP off, the touch layout as standard
    static final boolean AUTOTDP_ROW = false, TOUCH_ROWS = false;
    final Map<String, String> chosen = new HashMap<>();
    LinearLayout list; float dp;
    final Handler ui = new Handler(Looper.getMainLooper());

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        ext = getExternalFilesDir(null); if (ext == null) ext = getFilesDir();
        games = new File(ext, "games"); internal = getFilesDir(); saves = new LauncherSaves(this); remove = new LauncherRemove(this); npu = new LauncherNpu(this); driver = new LauncherDriver(this); prepare = new LauncherPrepare(this);
        new Thread(new Runnable() { public void run() { Removal.sweep(games); } }, "sweep").start();   // a game folder a removal cut short left (Removal.java)
        final String files = getFilesDir().getPath();   // the clocks AutoTDP held in a game session that ended without putting them back (a forced stop, a crash): back now
        final File tdpNote = new File(ext, "autotdp_check.txt");
        new Thread(new Runnable() { public void run() { String r = AutoTdp.leftover(files); if (r != null) { AutoTdp.checkOut = tdpNote; AutoTdp.note("launcher: " + r); } } }, "autotdp-leftover").start();
        AutoTdp.checkOut = tdpNote;
        AutoTdp.lookup(new Runnable() { public void run() { ui.post(new Runnable() { public void run() {   // AYN's root helper answers: the toggle into a settings screen already up
            boolean shown = false; for (Setting t : settings) shown |= t.key.equals("DM_AUTOTDP");
            if (AUTOTDP_ROW && game != null && list != null && !shown) showSettings(game); } }); } });
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN | WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        dp = getResources().getDisplayMetrics().density;
        app = getSharedPreferences("app", MODE_PRIVATE);
        envFile = readKeys(new File(ext, "env.txt"));
        String note = restore();
        if (note != null) toast(note);
        showGames();
        opened(getIntent());
        if (b == null) skip(getIntent());
    }

    // ---- Start with the game (the setting SKIP_LAUNCHER): a tap on the app's icon goes to the game at once. It is Play with nothing pressed, so whatever Play would ask or
    // say first (a first start's shaders, the game's file gone, the NPU's offer) is still asked, on this screen; the launcher leaves only as the game starts (start, resume),
    // so a game that is closed goes back to the home screen. This screen is still reached from the in-game menu's Launcher, from the icon's Settings shortcut (held icon), and
    // by itself after a start that ended within SKIP_OK_MS, as a setting that keeps the game from starting could not be taken back otherwise
    static final String SKIP = "SKIP_LAUNCHER"; static final long SKIP_OK_MS = 60000;
    static File skipNote(android.content.Context c) { return new File(c.getFilesDir(), "skip.started"); }   // there from a start with the setting on until the game ran that long or was closed
    boolean skipOn() { return game != null && "1".equals(chosen.get(SKIP)); }
    void skip(Intent i) { if (skips(i)) { Log.i(TAG, "launcher: skipped, the game starts at once"); play(); } }
    boolean skips(Intent i) {
        if (!skipOn() || i == null || !Intent.ACTION_MAIN.equals(i.getAction()) || !i.hasCategory(Intent.CATEGORY_LAUNCHER) || i.hasExtra("game")) return false;
        saves.incoming(); if (saves.asking()) return false;   // a save the computer sent is asked about first, or an import still runs
        if (runningGame() != null) return true;
        if (skipNote(this).delete()) { toast("The game ended soon after its last start, so the launcher stays open this time"); return false; }
        return true;
    }
    void shortcut() {   // the icon's Settings shortcut, while the launcher is skipped
        android.content.pm.ShortcutManager m = getSystemService(android.content.pm.ShortcutManager.class); if (m == null) return;
        try {
            if (!skipOn()) { m.removeAllDynamicShortcuts(); return; }
            Intent i = new Intent(Intent.ACTION_VIEW).setClass(this, Launcher.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP);
            m.setDynamicShortcuts(java.util.Collections.singletonList(new android.content.pm.ShortcutInfo.Builder(this, "settings").setShortLabel("Settings").setLongLabel("Launcher and settings")
                .setIcon(android.graphics.drawable.Icon.createWithResource(this, getApplicationInfo().icon)).setIntent(i).build()));
        } catch (RuntimeException e) { Log.w(TAG, "launcher: no shortcut: " + e); }   // (a locked user, or too many calls at once)
    }

    // The desktop app's Play (scripts/nxnative_android.py: am start ... --es game <title ID> [--ez play true]): that game's settings, or the game itself
    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); setIntent(i); menuChoices(); opened(i); saves.incoming(); skip(i); }   // the computer's am start when the launcher is in front already
    // --ez show_when_locked true (a test run over adb, as peanuts-native's control commands): the launcher and the game it starts show over the lock
    // screen and turn the screen on, so a run needs nobody at the device. Only that extra asks for it: a player's own start keeps the lock screen in front
    boolean onLock;
    void opened(Intent i) {
        onLock = i != null && i.getBooleanExtra("show_when_locked", false);
        if (onLock) { setShowWhenLocked(true); setTurnScreenOn(true); }
        final String tdp = i != null ? i.getStringExtra("autotdp_check") : null;   // a test over adb: AYN's root helper tried from this app (AutoTdp.check), results in logcat
        if (tdp != null) { i.removeExtra("autotdp_check"); new Thread(new Runnable() { public void run() { AutoTdp.check(tdp, new File(ext, "autotdp_check.txt")); } }, "autotdp-check").start(); }
        String id = i != null ? i.getStringExtra("game") : null; if (id == null) return;
        for (Game g : scan()) if (g.id.equalsIgnoreCase(id) && g.hosted) { showSettings(g); if (i.getBooleanExtra("play", false)) play(true); return; }
        toast("The game " + id + " is not on this phone, or this app has no host for it");
    }

    @Override protected void onResume() { super.onResume(); menuChoices(); saves.incoming(); }   // a save the computer sent (LauncherSaves.incoming)
    @Override public void onBackPressed() { super.onBackPressed(); }   // the game's screen is the first: Back leaves the app (there is no games list behind it)
    @Override protected void onActivityResult(int req, int res, Intent data) {
        if (!saves.result(req, res, data) && !driver.result(req, res, data) && !prepare.result(req, res, data)) super.onActivityResult(req, res, data); }

    // ---------------- The games ----------------
    List<Game> scan() {
        List<Game> out = new ArrayList<>();
        String libs = getApplicationInfo().nativeLibraryDir;
        File[] ds = games.listFiles(); if (ds == null) return out;
        Arrays.sort(ds);
        for (File d : ds) {
            if (!d.isDirectory() || !d.getName().matches("[0-9A-Fa-f]{16}")) continue;
            if (!new File(d, "code/main.fixups.tsv").exists()) continue;
            Game g = new Game(); g.id = d.getName().toUpperCase(Locale.ROOT); g.dir = d; g.nacp = readAll(new File(d, "control.nacp"));
            g.name = title(g.nacp, packedName(d, g.id)); g.version = displayVersion(g.nacp); g.hosted = new File(libs, "libdmhost_" + g.id + ".so").exists();
            File img = new File(d, "RomFS.img"); g.bytes = img.exists() ? img.length() : romfsBytes(d);
            out.add(g);
        }
        return out;
    }

    // ---------------- The look ----------------
    // The desktop app's (scripts/nxnative_android.py): ink ground, one cream action (Play), the game's own colours washed behind its screen
    static final int INK = 0xFF0B0B0C, PANEL = 0xC7141416, LIFT = 0xFF1D1D20, SEG = 0xFF2A2A2E, LINE = 0x14FFFFFF;
    static final int TEXT = 0xFFF4F4F5, TEXT2 = 0xFFA1A1AA, CREAM = 0xFFFDF3DC, READY = 0xFF3DDC84, BUILD = 0xFFF5B82E;

    // A screen of the launcher, with the app's version (build_apk.py --version-name: the git tag) small in the lower left corner, inside the screens' own edge of 24 dp
    void screen(View v) {
        android.widget.FrameLayout f = new android.widget.FrameLayout(this); f.setBackgroundColor(INK);
        f.addView(v, new android.widget.FrameLayout.LayoutParams(-1, -1));
        String ver = null;
        try { ver = getPackageManager().getPackageInfo(getPackageName(), 0).versionName; } catch (android.content.pm.PackageManager.NameNotFoundException e) { Log.w(TAG, "launcher: no version: " + e); }
        if (ver != null) {
            TextView t = text("v" + ver, 11, TEXT2, 400); t.setAlpha(0.7f); t.setFontFeatureSettings("tnum");
            android.widget.FrameLayout.LayoutParams lp = new android.widget.FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM | Gravity.LEFT); lp.leftMargin = px(40); lp.bottomMargin = px(6);
            f.addView(t, lp);
        }
        setContentView(f);
    }

    void showGames() {
        game = null;
        if (prepare.active()) { prepare.show(); return; }   // a Prepare begun on this phone and not finished (LauncherPrepare)
        if (prepare.stale()) { prepare.again(); return; }   // an app update brought other packing tools: the game is prepared again first (LauncherPrepare)
        prepare.hide();
        // One game, so the app opens on its screen (Play and its settings), with no list of games before it (2026-12-16). The list stays for a
        // phone with no game yet (Pick your game's .nup) and for a game folder this app has no host for
        for (Game g : scan()) if (g.hosted) { showSettings(g); return; }
        int dpH = (int) (getResources().getDisplayMetrics().heightPixels / dp);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setBackgroundColor(INK); root.setPadding(px(40), px(24), px(40), px(24));
        LinearLayout bar = new LinearLayout(this); bar.setGravity(Gravity.CENTER_VERTICAL);
        ImageView mark = new ImageView(this); mark.setImageDrawable(getApplicationInfo().loadIcon(getPackageManager()));   // the app's icon, in the system's mask
        bar.addView(mark, new LinearLayout.LayoutParams(px(26), px(26)));
        TextView word = text(getApplicationInfo().loadLabel(getPackageManager()).toString(), 18, TEXT, 700);   // the app's name, as under its icon (build_apk.py: a test build's says which)
        word.setLetterSpacing(-0.02f); word.setPadding(px(12), 0, 0, 0);
        bar.addView(word, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        final String running = runningGame();
        if (running != null) {
            TextView r = pill("Resume " + nameOf(running), LIFT, TEXT); r.setCompoundDrawablesRelative(dot(READY), null, null, null); r.setCompoundDrawablePadding(px(8)); r.setPadding(px(12), 0, px(16), 0);
            r.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { resume(); } });
            bar.addView(r, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, px(36)));
        }
        TextView bk = pill("Back up saves", 0, TEXT2);
        bk.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { String w = backup(); toast(w != null ? "Saves backed up to " + w : "Nothing to back up"); } });
        bar.addView(bk, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, px(36)));
        root.addView(bar);
        List<Game> gs = scan();
        if (gs.isEmpty()) {
            LinearLayout empty = new LinearLayout(this); empty.setOrientation(LinearLayout.VERTICAL); empty.setGravity(Gravity.CENTER_VERTICAL);
            TextView h = text("No games on this phone yet", 22, TEXT, 700); h.setLetterSpacing(-0.02f); empty.addView(h);
            TextView t = text("Pick your own copy of the game, a .nup file on this phone: the phone prepares the game from it, with no computer.", 14, TEXT2, 400);
            t.setPadding(0, px(8), 0, px(8)); t.setLineSpacing(0, 1.3f); t.setMaxWidth(px(440)); empty.addView(t);
            View sup = new LauncherSupport(anyProfileKeys()).badge(this); sup.setPadding(0, px(4), 0, px(16)); empty.addView(sup);   // before a .nup is picked: whether this device is tested
            TextView add = pill("Pick your game's .nup", CREAM, INK);
            add.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { prepare.pick(); } });
            empty.addView(add, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, px(44)));
            TextView gap = new TextView(this); empty.addView(gap, new LinearLayout.LayoutParams(1, px(12)));
            TextView st = pill("Run the self test", LIFT, TEXT);
            st.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { selftest(); } });
            empty.addView(st, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, px(44)));
            root.addView(empty, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        } else {
            TextView label = caps("On this phone · " + gs.size() + (gs.size() == 1 ? " game" : " games")); label.setPadding(0, px(22), 0, px(22)); root.addView(label);
            int cover = Math.max(120, Math.min(220, dpH - 214));   // as large as the screen's height leaves
            HorizontalScrollView hs = new HorizontalScrollView(this); hs.setHorizontalScrollBarEnabled(false); hs.setClipToPadding(false);
            LinearLayout row = new LinearLayout(this);
            for (int i = 0; i < gs.size(); i++) {
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(px(cover), LinearLayout.LayoutParams.WRAP_CONTENT); if (i > 0) lp.leftMargin = px(24);
                row.addView(tile(gs.get(i), cover), lp);
            }
            hs.addView(row); root.addView(hs, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        }
        screen(root);
    }

    View tile(final Game g, int cover) {
        LinearLayout t = new LinearLayout(this); t.setOrientation(LinearLayout.VERTICAL);
        t.addView(art(g, 22), new LinearLayout.LayoutParams(px(cover), px(cover)));
        if (!g.hosted) t.getChildAt(0).setAlpha(0.45f);
        TextView n = text(g.name, 15, g.hosted ? TEXT : TEXT2, 500); n.setMaxLines(2); n.setEllipsize(android.text.TextUtils.TruncateAt.END); n.setPadding(0, px(12), 0, px(3));
        t.addView(n);
        String sub = g.hosted ? (g.version != null ? g.version + " · " : "") + String.format(Locale.ROOT, "%.1f GB", g.bytes / 1073741824.0) : "Update the app from your computer";
        TextView s = text(sub, 12, g.hosted ? TEXT2 : BUILD, 400); s.setFontFeatureSettings("tnum"); t.addView(s);
        press(t);
        t.setOnClickListener(new View.OnClickListener() { public void onClick(View v) {
            if (!g.hosted) {   // no settings screen to remove it from, so here
                new AlertDialog.Builder(Launcher.this, LauncherSaves.DIALOG).setTitle(g.name)
                    .setMessage("This app has no host for it yet (libdmhost_" + g.id + ".so): update the app from your computer to play it, or remove the game from this phone.")
                    .setPositiveButton("OK", null)
                    .setNeutralButton("Remove…", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) { remove.ask(g); } }).show();
                return;
            }
            showSettings(g); } });
        return t;
    }
    String nameOf(String id) { for (Game g : scan()) if (g.id.equalsIgnoreCase(id)) return g.name; return id; }

    // ---------------- A game's settings ----------------
    void showSettings(Game g) {
        game = g;
        prefs = getSharedPreferences("launcher_" + g.id, MODE_PRIVATE);
        defaults = readKeys(new File(g.dir, "defaults.txt")); defaults.putAll(profileKeys(g.id));   // this app's own profile over the copy from when the files were pushed
        support = new LauncherSupport(defaults);   // the profile's device lines out of defaults, this device's own defaults over the profile's (a player's choice in prefs stays)
        if (LauncherNpu.kalama()) driver.installBuiltIn();   // the driver this app carries for the 8 Gen 2, as a package the GPU driver section lists (a device line makes it the default there)
        settings.clear(); chosen.clear();
        define(g.nacp);
        mergePanel(g);
        choices();
        shortcut();
        screen(build(g));
    }
    void choices() { for (Setting s : settings) chosen.put(s.key, LauncherDriver.kept(s, nearest(s, prefs.getString(s.key, s.def)))); }

    // What the game's in-game menu chose last (GameMenu.java, written by front_android.c panel_write into the game folder's panel.txt) becomes this screen's choice, and the
    // file goes: from here on the screen's choice is the one the next start takes (Play writes launcher.txt). Only keys this screen has are taken
    // A choice of numbers whose kept value is not one of them (a render scale from the earlier slider, 0.75) reads as the nearest one
    static String nearest(Setting s, String v) {
        if (!s.kind.equals("choice") || v == null || indexOf(s.values, v) >= 0) return v;
        float x; try { x = Float.parseFloat(v); } catch (NumberFormatException e) { return v; }
        String best = null; float bd = Float.MAX_VALUE;
        for (String c : s.values) {   // (a choice that is not a number, as the 3D resolution's Dynamic, is never the nearest)
            float d; try { d = Math.abs(Float.parseFloat(c) - x); } catch (NumberFormatException e) { continue; }
            if (d < bd) { bd = d; best = c; } }
        return best != null ? best : v;
    }
    void mergePanel(Game g) {
        File f = new File(g.dir, "panel.txt"); Map<String, String> p = readKeys(f); if (p.isEmpty()) return;
        SharedPreferences.Editor e = prefs.edit();
        for (Setting s : settings) if (p.containsKey(s.key)) { e.putString(s.key, p.get(s.key)); Log.i(TAG, "in-game menu's " + s.key + "=" + p.get(s.key) + " taken into the settings"); }
        e.apply(); if (!f.delete()) Log.w(TAG, "panel.txt not removed");
    }
    // The same for a launcher that stayed under the game: closing the game (the menu's Close game, a swipe out of Recents) brings its screen back as it was before the game:
    // it showed the choices from before the menu's, and one changed there had no effect, as the next start reads panel.txt over launcher.txt
    void menuChoices() { if (game == null || list == null || !new File(game.dir, "panel.txt").isFile()) return; mergePanel(game); choices(); fill(); }

    // The Game language row's languages: the control data's SupportedLanguageFlag; a game without control data (a Switch 2 .nup carries none) has them in the
    // profile's DM_LANGUAGES instead, the codes it takes from nn::oe::GetDesiredLanguage. Without either there is no row and the game gets defaults.txt's DM_LANG
    static List<String[]> languages(byte[] nacp, String listed) {
        int flags = nacp != null && nacp.length >= 0x3030 ? (nacp[0x302C] & 0xFF) | (nacp[0x302D] & 0xFF) << 8 | (nacp[0x302E] & 0xFF) << 16 | (nacp[0x302F] & 0xFF) << 24 : 0;
        List<String> codes = flags == 0 && listed != null ? java.util.Arrays.asList(listed.trim().split("\\s*,\\s*")) : null;
        List<String[]> langs = new ArrayList<>();
        for (int i = 0; i < LANGUAGES.length; i++) if (codes != null ? codes.contains(LANGUAGES[i][0]) : (flags >> i & 1) != 0) langs.add(LANGUAGES[i]);
        return langs;
    }
    void define(byte[] nacp) {
        Setting s;
        // No Console mode row: the profile's android_defaults.txt fixes the mode (DM_OPMODE=0: handheld, the screen's own 1080 rows)
        List<String[]> langs = languages(nacp, defaults.get("DM_LANGUAGES"));
        if (langs.size() > 1) {
            s = new Setting("DM_LANG", "choice", "Game", "Game language", "The language of the game's text.");
            s.values = new String[langs.size()]; s.labels = new String[langs.size()];
            for (int i = 0; i < langs.size(); i++) { s.values[i] = langs.get(i)[0]; s.labels[i] = langs.get(i)[1]; }
            s.def = defaults.containsKey("DM_LANG") ? defaults.get("DM_LANG") : indexOf(s.values, "en-US") >= 0 ? "en-US" : s.values[0]; settings.add(s);
        }
        byte[] fx = readAll(new File(game.dir, "code/main.fixups.tsv"));   // the rewriter marks a build with a render-scale stub (patch_nso.py RENDER_SCALE n: it takes scales up to n)
        int scaleMax = renderScaleMax(fx);
        int out = (int) parse(defaults.get("DM_OUTPUT_HEIGHT"), 1080);
        String[][] sz = scaleMax >= 1 && defaults.containsKey("DM_RENDER_SIZES") ? withDynamic(renderSizes(defaults.get("DM_RENDER_SIZES"), out, scaleMax), defaults.get("DM_RENDER_LEVELS")) : null;
        if (sz != null) {
            // The game's 3D sizes at its output, from its android_defaults.txt (renderSizes): each in pixels and as a share of the output's rows, the game's own marked
            // Original and the default. The choice is the size's rows (DM_RENDER_ROWS; loader.c takes it over the game's own rows).
            // Ocarina of Time on the Odin 3: 1707 x 960 (89 %), 1440 x 810 (75 %) the Original, 1280 x 720 and 960 x 540 (not 1920 x 1080: its android_defaults.txt says why)
            boolean dyn = indexOf(sz[0], "dynamic") >= 0;
            s = new Setting("DM_RENDER_ROWS", "choice", "Game", "3D resolution",
                "The size the 3D scene is drawn at before the upscaler takes it to the " + out + "-row output (the HUD is always drawn at the output's own size). Smaller is faster and softer"
                + (scaleMax >= 2 ? "; above the Original the game draws more than it was made to: sharper, slower." : ".")
                + (dyn ? " Dynamic: the game's own sizes, " + sz[4][1] + " to " + sz[4][0] + " rows, the largest the frame rate you chose holds at, moment to moment (30 fps's while Unlocked)." : ""));
            s.values = sz[0]; s.labels = sz[1]; s.def = sz[3][0]; s.alias = "DM_RENDER_SCALE"; settings.add(s);
            String was = prefs.getString("DM_RENDER_SCALE", null);   // a choice kept under the earlier key, the size's scale: the same size's rows
            if (was != null) {
                SharedPreferences.Editor ed = prefs.edit().remove("DM_RENDER_SCALE");
                if (!prefs.contains("DM_RENDER_ROWS")) ed.putString("DM_RENDER_ROWS", rowsOfScale(sz, was));
                ed.apply();
            }
        }
        if (fx != null && new String(fx, StandardCharsets.UTF_8).contains("# FPS_UNLOCK\t1")) {   // a build whose frame step stub takes it (patch_nso.py capability FPS_UNLOCK; loader.c DM_FPS_UNLOCK)
            // The frame rate (hle_nvn.c dm_fps_fixed, DM_FPS_CAP; the in-game menu has it too, GameMenu.java): unlocked, or one rate held fixed. Only the rates this
            // screen's refresh divides into a whole number of refreshes are offered (fpsChoices), so every frame is shown for the same time. Both run on the unlocked
            // frame step, which play() turns on beside it (DM_FPS_UNLOCK=1). It replaced the "Unlocked frame rate" toggle (2026-12-12): fixed
            // rates to choose from, and no limit the app sets by itself
            float hz = screenHz(); String[][] fc = fpsChoices(hz);
            s = new Setting("DM_FPS_CAP", "choice", "Game", "Frame rate",
                "Unlocked: as fast as the phone runs the game, each frame a whole number of the screen's refreshes (60, 40, 30, 24 or 20 fps on a 120 Hz screen). "
                + "A number holds that rate: the game never runs faster, and a frame the phone is late with shows at the next refresh. "
                + (hz > 0 ? String.format(java.util.Locale.ROOT, "Listed: the rates this screen's %.0f Hz shows evenly.", hz) : "Listed: every rate (the screen's refresh is not known)."));
            s.values = fc[0]; s.labels = fc[1]; s.def = defaults.containsKey("DM_FPS_CAP") ? defaults.get("DM_FPS_CAP") : "0"; settings.add(s);
        }
        if (fx != null && new String(fx, StandardCharsets.UTF_8).contains("# SHADOW_TIER\t1")) {   // a build whose stub takes the shadow maps' tier (patches.py shadow_tier; loader.c DM_SHADOW_TIER):
            // Ocarina of Time's sun cascades, 1000 px a side in handheld mode (the game's own), 1600 px as docked (its android_defaults.txt: no cost measured on the Odin 3), 3072 px its largest
            // named Low / Medium (Default) / High (2026-12-16), the sizes in the note
            s = new Setting("DM_SHADOW_TIER", "choice", "Game", "Shadow quality",
                "The size of the sun's shadow maps: Low 1000 px a side, as the Switch 2 draws them in handheld mode; Medium 1600 px, as it draws them docked; High 3072 px. Larger draws sharper, steadier shadows: at Low thin ones, such as chains and banners, change shape as the camera moves.");
            s.values = new String[] {"0", "1", "2"}; s.labels = new String[] {"Low", "Medium (Default)", "High"};
            s.def = defaults.containsKey("DM_SHADOW_TIER") ? defaults.get("DM_SHADOW_TIER") : "0"; settings.add(s);
        }
        if (defaults.containsKey("DM_VK_UPSCALER")) {   // a game whose upscaler network the host can replace (its android_defaults.txt carries the key; gfx_vk_upsq.inc)
            s = new Setting("DM_VK_UPSCALER", "choice", "Game", "Upscaler",
                "The game's own: its network, as on the Switch 2 (about 6 ms of GPU time a frame on an Adreno 830). Bicubic: a plain scale, faster, a little softer. Snapdragon GSR and AMD FSR 1: "
                + "edge-aware scales with sharpening, faster than the network. ScaleForce: crisp edges with no sharpening; Original + FXAA below smooths their steps. Back in the game slides in a menu to switch between them as it runs.");
            s.values = new String[] {"game", "bicubic", "sgsr", "fsr", "scaleforce"}; s.labels = new String[] {"Game's own", "Bicubic", "Snapdragon GSR", "AMD FSR 1", "ScaleForce"};
            s.def = defaults.get("DM_VK_UPSCALER"); settings.add(s);
            s = new Setting("DM_VK_UPSCALER_GAME_SHARP", "range", "Game", "Game's sharpening",
                "The sharpening at the end of the game's own upscaler: 100% as the game made it, 0% off, for a softer picture without bright rims around edges. It has no effect with the other upscalers. Also in the in-game menu.");
            s.lo = 0; s.hi = 1; s.step = 0.1f; s.def = "1.00"; settings.add(s);   // gfx_vk_upsq.inc up_sharp
            s = new Setting("DM_ANTIALIAS", "choice", "Game", "Anti-aliasing",
                "Original: the game's own. Original + FXAA: FXAA after the upscaler as well, before the HUD, for smoother edges; also in the in-game menu (Back in the game).");
            s.values = new String[] {"game", "fxaa"}; s.labels = new String[] {"Original", "Original + FXAA"}; s.def = "game"; settings.add(s);   // gfx_vk_upsq.inc aa_mode
        }
        // No Game timing row (DM_AUDIO_PACE, hle_audren.c; env.txt still takes it): it held the music to the game's frames for games whose music-timed scenes ran ahead
        // of a slow picture (Super Mario Bros. Wonder). Ocarina of Time steps its time by the clock (1.001 of real time measured), so it only added silent gaps (not
        // offered since 2026-12-16)
        // The performance overlay (DM_HUD; Gamepad.hudSet, Hud.java): off, the frame rate alone, or all of it. It took the Frame-rate counter's place (DM_SHOW_FPS, drawn
        // by Gamepad in its own view) on 2026-12-13: a counter kept on becomes the frame rate alone, unless the whole overlay was on
        s = new Setting("DM_HUD", "choice", "Game", "Performance overlay",
            "Frame rate: the frame rate alone. Full: with a frame-time graph, the 1% low, the GPU's time a frame and its clock, the CPU, the temperature, the battery and the memory (as peanuts-native's overlay). "
            + "Top left, beside the in-game menu (Back in the game), which changes it as the game runs.");
        s.values = new String[] {"0", "fps", "1"}; s.labels = new String[] {"Off", "Frame rate", "Full"}; s.def = "0"; settings.add(s);
        // its background's transparency (DM_HUD_TRANSPARENCY, Hud.bg; the host blends the block over the picture: front_android.c hud_draw), since 2026-12-16
        s = new Setting("DM_HUD_TRANSPARENCY", "range", "Game", "Overlay transparency",
            "How much of the game shows through the performance overlay's background: 0% a solid block, 100% the numbers alone. Also in the in-game menu.");
        s.lo = 0; s.hi = 1; s.step = 0.05f; s.def = "0"; settings.add(s);
        if (prefs.contains("DM_SHOW_FPS")) {
            SharedPreferences.Editor ed = prefs.edit().remove("DM_SHOW_FPS");
            if ("1".equals(prefs.getString("DM_SHOW_FPS", null)) && !"1".equals(prefs.getString("DM_HUD", null))) ed.putString("DM_HUD", "fps");
            ed.apply();
        }
        if (kgsl()) {   // any game, on a phone whose GPU clock the host can hold up (gfx_vk_floor.inc); on, the highest clock, as Ocarina of Time's Galaxy Z Fold 8 runs used.
            // Its default from the profile's android_defaults.txt (DM_VK_GPU_FLOOR), else on, as Switch emulators hold the Adreno's clock up: the governor sizes the clock
            // to a busy share the replay never shows (the Odin3 Portal's 830 sat at 832-900 MHz with the GPU 77-88 % busy; held, the same scene took 34.8 ms of GPU time
            // instead of 37.5). Ocarina of Time's profile starts it off since 2026-12-16 (with its 30 fps cap)
            s = new Setting("DM_VK_GPU_FLOOR", "toggle", "Game", "Keep the GPU clock up",
                "Holds the GPU at its highest clock: faster in some games on some phones, no faster on others, and slower on a warm phone, which then limits its GPU harder. The phone runs warmer and uses more battery.");
            s.on = "100"; s.def = defaults.containsKey("DM_VK_GPU_FLOOR") ? defaults.get("DM_VK_GPU_FLOOR") : "100"; settings.add(s);
        }
        if (fastCores()) {   // any game, on a phone whose CPUs are not all as fast (plat_android.c DM_FAST_CORES: the replay and the recorder on the fastest of them); off
                             // unless the profile's android_defaults.txt starts it on (Ocarina of Time's since 2026-12-16)
            s = new Setting("DM_FAST_CORES", "toggle", "Game", "Fast CPU cores for rendering",
                "Runs the game's two rendering threads on the phone's fastest CPU cores: more frames where the CPU holds the GPU back (Ocarina of Time at Lake Hylia on an Odin 3: 29.8 fps instead of 28.5), for about a fifth more power and a warmer phone.");
            s.def = defaults.containsKey("DM_FAST_CORES") ? defaults.get("DM_FAST_CORES") : "0"; settings.add(s);
        }
        if (AUTOTDP_ROW && AutoTdp.seen == 1) {   // an AYN handheld: its root helper, PServerBinder (AutoTdp.java), lets the game set the CPU and GPU clocks itself while it is in front (autotdp.c);
                                   // looked up at the launcher's start on a thread of its own, the list drawn again when it answers (AutoTdp.lookup)
            s = new Setting("DM_AUTOTDP", "toggle", "Game", "CPU/GPU AutoTDP for AYN devices",
                "The game sets the GPU's clock range and the CPU's clock caps as it runs: the least clock that holds its frame rate, and a higher frame rate where the phone is cool enough for it. Whenever the game is not in front, the phone's own clocks come back. While on, it takes the place of Keep the GPU clock up.");
            s.def = "0"; settings.add(s);
        }
        s = new Setting(SKIP, "toggle", "Game", "Start with the game",
            "Opening the app starts the game at once, with the settings as they are here. Back to this screen: Launcher in the in-game menu (Back in the game), or hold the app's icon and tap Settings.");
        s.own = true; s.def = "0"; settings.add(s);
        s = new Setting("DM_PAD_ABXY", "choice", "Controls", "Controller face buttons",
            "By label for a controller that already gives its buttons Nintendo's letters (a Retroid in its Retro layout); by position for an Xbox-style controller. Custom: each button on its own, for example just X and Y swapped.");
        s.values = new String[] {"position", "label", "custom"}; s.labels = new String[] {"By position", "By label", "Custom"}; s.def = "position"; settings.add(s);   // front_android.c face_button; Custom keeps its map in the custom one's place (at, faceRows)
        s = new Setting("DM_RUMBLE", "toggle", "Controls", "Game rumble", null); s.def = "1"; settings.add(s);
        s = new Setting("DM_RUMBLE_GAIN", "range", "Controls", "Rumble strength", null); s.lo = 0; s.hi = 3; s.step = 0.1f; s.def = "1.0"; settings.add(s);
        // the touch controls' size and how far in from the sides they sit (Gamepad.java padScale, insetPx, raisePx): not offered while the app is for handhelds with
        // controls of their own (TOUCH_ROWS)
        if (TOUCH_ROWS) {
        s = new Setting("DM_PAD_SCALE", "range", "Controls", "Touch control size", "Stops growing where the controls would meet."); s.lo = 0.6f; s.hi = 1.4f; s.step = 0.05f; s.def = "1.0"; settings.add(s);
        s = new Setting("DM_PAD_INSET", "range", "Controls", "Touch control inset",
            "Moves the stick, the D-pad and the buttons in from the sides. 0% is the standard layout, 100% brings them together in the middle.");
        s.lo = 0; s.hi = 1; s.step = 0.05f; s.def = "0"; settings.add(s);
        s = new Setting("DM_PAD_RAISE", "range", "Controls", "Touch control height",
            "Moves the stick, the D-pad and the buttons up from the bottom. 0% is the standard layout; 100% stops just below the shoulder buttons.");
        s.lo = 0; s.hi = 1; s.step = 0.05f; s.def = "0"; settings.add(s);
        }
        if (LauncherDriver.forPhone()) { Setting d = driver.setting(); if (d != null) settings.add(d); }   // a driver package the player added (LauncherDriver.java)
        if (npu.forGame(game, defaults) && npu.installed()) settings.add(npu.setting());   // the NPU section's toggle, once its runtime is downloaded (LauncherNpu.java)
        for (Setting t : settings) if (defaults.containsKey(t.key)) t.def = defaults.get(t.key);
    }

    // Qualcomm's kernel GPU driver (KGSL), the one whose clock floor the host can ask for: its device node, as vk_driver.c adreno() tests it (there, or there but not
    // readable). A Mali, Xclipse or PowerVR GPU has none, and the setting would do nothing there
    static boolean kgsl() {
        try { Os.stat("/dev/kgsl-3d0"); return true; } catch (android.system.ErrnoException e) { return e.errno != android.system.OsConstants.ENOENT; }
    }

    // CPUs of more than one speed (their scheduler capacity, as plat_android.c cpus_caps reads it; cpuinfo_max_freq where there is none): a fastest cluster to move to
    static boolean fastCores() {
        long lo = Long.MAX_VALUE, hi = 0;
        for (int c = 0; c < 64; c++) {
            long v = readLong("/sys/devices/system/cpu/cpu" + c + "/cpu_capacity");
            if (v <= 0) v = readLong("/sys/devices/system/cpu/cpu" + c + "/cpufreq/cpuinfo_max_freq");
            if (v <= 0) { if (c > 0 && !new File("/sys/devices/system/cpu/cpu" + c).exists()) break; continue; }
            lo = Math.min(lo, v); hi = Math.max(hi, v);
        }
        return hi > 0 && lo < hi;
    }
    static long readLong(String path) {
        try (java.io.BufferedReader r = new java.io.BufferedReader(new java.io.FileReader(path))) { String l = r.readLine(); return l == null ? -1 : Long.parseLong(l.trim()); }
        catch (IOException | NumberFormatException e) { return -1; }
    }

    View build(Game g) {
        android.widget.FrameLayout root = new android.widget.FrameLayout(this); root.setBackgroundColor(INK);
        // the picture's colours washed over the ground: the app's ocarina (else the game's icon) shrunk to a few pixels and spread out, fading into ink on the right
        Bitmap bm = ocarina();
        if (bm == null) bm = BitmapFactory.decodeFile(new File(g.dir, "icon.jpg").getPath());
        if (bm != null) {
            ImageView wash = new ImageView(this); android.graphics.drawable.BitmapDrawable bd = new android.graphics.drawable.BitmapDrawable(getResources(), Bitmap.createScaledBitmap(bm, 12, 12, true));
            bd.setFilterBitmap(true); wash.setImageDrawable(bd); wash.setScaleType(ImageView.ScaleType.FIT_XY); wash.setAlpha(0.32f);
            root.addView(wash, new android.widget.FrameLayout.LayoutParams(-1, -1));
            View fade = new View(this); fade.setBackground(new GradientDrawable(GradientDrawable.Orientation.LEFT_RIGHT, new int[] {0x000B0B0C, 0xB30B0B0C, INK}));
            root.addView(fade, new android.widget.FrameLayout.LayoutParams(-1, -1));
        }
        LinearLayout body = new LinearLayout(this); body.setPadding(px(40), px(24), px(28), px(24));
        // left: the game and Play (no link back to a games list: the app opens here, showGames)
        LinearLayout left = new LinearLayout(this); left.setOrientation(LinearLayout.VERTICAL); left.setGravity(Gravity.CENTER_VERTICAL);
        left.addView(art(g, 20), new LinearLayout.LayoutParams(px(112), px(112)));
        TextView name = text(g.name, 26, TEXT, 700); name.setLetterSpacing(-0.02f); name.setLineSpacing(0, 1.05f); name.setPadding(0, px(16), 0, px(6)); left.addView(name);
        TextView meta = text((g.version != null ? g.version + " · " : "") + String.format(Locale.ROOT, "%.1f GB", g.bytes / 1073741824.0), 12, TEXT2, 400); meta.setFontFeatureSettings("tnum"); left.addView(meta);
        left.addView(support.badge(this));   // supported, experimental or not tested here, the details on a tap (LauncherSupport)
        TextView play = pill("Play", CREAM, INK); play.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16); play.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
        play.setCompoundDrawablesRelative(glyph(new float[] {4.5f, 2.5f, 13, 8, 4.5f, 13.5f}, INK, true), null, null, null); play.setCompoundDrawablePadding(px(10));
        play.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { play(); } }); press(play);
        LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(-1, px(52)); plp.topMargin = px(16); left.addView(play, plp);
        body.addView(left, new LinearLayout.LayoutParams(px(240), -1));
        // right: the settings, on a panel that scrolls
        ScrollView sv = new ScrollView(this); sv.setVerticalScrollBarEnabled(false); sv.setBackground(round(PANEL, 22, LINE)); sv.setClipToOutline(true); settingsScroll = sv;
        list = new LinearLayout(this); list.setOrientation(LinearLayout.VERTICAL); list.setPadding(px(24), px(14), px(24), px(18));
        sv.addView(list); fill();
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(0, -1, 1); slp.leftMargin = px(32); body.addView(sv, slp);
        root.addView(body, new android.widget.FrameLayout.LayoutParams(-1, -1));
        return root;
    }

    void fill() {
        list.removeAllViews();
        String section = null;
        boolean drv = LauncherDriver.forPhone(), drvDone = false;   // the GPU driver section's rows go after its choice, or alone with their label before the NPU's
        for (Setting s : settings) {
            if (!s.section.equals(section)) {
                if (LauncherDriver.SECTION.equals(section) || (drv && !drvDone && s.section.equals("NPU"))) { list.addView(driver.rows(game, !LauncherDriver.SECTION.equals(section))); drvDone = true; }
                section = s.section; TextView h = caps(section); h.setPadding(0, list.getChildCount() == 0 ? px(4) : px(18), 0, px(6)); list.addView(h);
            }
            list.addView(row(s));
            if (s.key.equals("DM_PAD_ABXY") && fixedBy(s) == null && GameMenu.isMap(chosen.get(s.key))) faceRows(s);
        }
        if (drv && !drvDone) list.addView(driver.rows(game, !LauncherDriver.SECTION.equals(section)));   // the GPU driver's packages: add, state, remove (LauncherDriver.java)
        if (npu.forGame(game, defaults)) list.addView(npu.rows(game, !"NPU".equals(section)));   // the NPU runtime: download, state, remove (LauncherNpu.java)
        TextView reset = text("Reset to tested defaults", 13, TEXT2, 500); reset.setGravity(Gravity.CENTER_VERTICAL);
        reset.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { prefs.edit().clear().apply(); for (Setting s : settings) chosen.put(s.key, s.def); fill(); shortcut(); } });
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, px(44)); lp.topMargin = px(12);
        list.addView(reset, lp);
        list.addView(saves.rows(game));
        list.addView(remove.rows(game));
    }

    static int at(Setting s, String v) { return s.key.equals("DM_PAD_ABXY") && GameMenu.isMap(v) ? 2 : Math.max(indexOf(s.values, v), 0); }   // the choice a value is: a map of the face buttons is Custom
    // Custom's rows under Controller face buttons: what each of the controller's buttons does in the game (GameMenu.abxySwap gives the button that did it the other's)
    void faceRows(final Setting s) {
        for (int i = 0; i < 4; i++) { final int k = i;
            Setting b = new Setting("", "choice", s.section, "Controller's " + GameMenu.FACES.charAt(i), null); b.values = b.labels = GameMenu.FACES.split("");
            LinearLayout r = new LinearLayout(this); r.setGravity(Gravity.CENTER_VERTICAL); r.setMinimumHeight(px(42)); r.setPadding(px(16), 0, 0, 0);
            r.addView(text(b.label, 13, TEXT2, 400), new LinearLayout.LayoutParams(0, -2, 1));
            r.addView(segments(b.labels, GameMenu.FACES.indexOf(chosen.get(s.key).charAt(i)), new GameMenu.Pick() { public boolean pick(int to) {
                set(s, GameMenu.abxySwap(chosen.get(s.key), k, GameMenu.FACES.charAt(to))); fill(); return true; } }));
            list.addView(r);
        }
    }
    LinearLayout segments(String[] labels, int at, final GameMenu.Pick pick) {   // a segmented control: every choice in sight
        final LinearLayout seg = new LinearLayout(this); seg.setPadding(px(3), px(3), px(3), px(3)); seg.setBackground(round(INK, 18, 0x0FFFFFFF));
        for (int i = 0; i < labels.length; i++) {
            final int k = i; TextView b = text(labels[i], 12, i == at ? TEXT : TEXT2, 500); b.setGravity(Gravity.CENTER); b.setPadding(px(14), 0, px(14), 0);
            if (i == at) b.setBackground(round(SEG, 15, 0));
            b.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { pick.pick(k); } });
            seg.addView(b, new LinearLayout.LayoutParams(-2, px(30)));
        }
        return seg;
    }

    View row(final Setting s) {
        final String fk = fixedBy(s); final boolean fixed = fk != null; final String cur = s.key.equals(fk) ? envFile.get(fk) : chosen.get(s.key);
        LinearLayout r = new LinearLayout(this); r.setGravity(Gravity.CENTER_VERTICAL); r.setMinimumHeight(px(48)); r.setPadding(0, px(6), 0, px(6));
        LinearLayout words = new LinearLayout(this); words.setOrientation(LinearLayout.VERTICAL);
        words.addView(text(s.label, 14, TEXT, 400));
        String note = fixed ? "Set in env.txt: " + fk + "=" + envFile.get(fk) : s.note;
        if (note != null) { TextView t = text(note, 11, TEXT2, 400); t.setPadding(0, px(2), px(12), 0); t.setLineSpacing(0, 1.2f); words.addView(t); }
        r.addView(words, new LinearLayout.LayoutParams(0, -2, 1));
        View ctl;
        int chars = 0; if (s.labels != null) for (String x : s.labels) chars += x.length();
        // a segmented control: every choice in sight, while their labels are short (30 characters in all; longer ones, as the shadow sizes' labels once (41) or two driver
        // packages' names, left the note a column a few words wide)
        if (s.kind.equals("choice") && s.values.length <= 3 && chars <= 30) {
            ctl = segments(s.labels, at(s, cur), new GameMenu.Pick() { public boolean pick(int k) {
                String was = chosen.get(s.key);   // Custom starts from the buttons as they are
                set(s, !"custom".equals(s.values[k]) ? s.values[k] : GameMenu.abxyMap(GameMenu.abxy(was))); fill(); return true; } });
        } else if (s.kind.equals("choice")) {   // a longer list: the value, and a sheet to pick from
            int at = Math.max(indexOf(s.values, cur), 0);
            TextView v = text(s.labels[at], 13, TEXT2, 500); v.setGravity(Gravity.CENTER_VERTICAL); v.setPadding(px(12), 0, 0, 0);
            v.setCompoundDrawablesRelative(null, null, glyph(new float[] {6, 3, 11, 8, 6, 13}, TEXT2, false), null); v.setCompoundDrawablePadding(px(4));
            v.setOnClickListener(new View.OnClickListener() { public void onClick(View x) {
                new AlertDialog.Builder(Launcher.this, android.R.style.Theme_DeviceDefault_Dialog_Alert).setTitle(s.label)
                    .setSingleChoiceItems(s.labels, Math.max(indexOf(s.values, chosen.get(s.key)), 0), new DialogInterface.OnClickListener() {
                        public void onClick(DialogInterface d, int i) { set(s, s.values[i]); d.dismiss(); fill(); } }).show(); } });
            ctl = v; v.setMinHeight(px(44));
        } else if (s.kind.equals("toggle")) {
            Switch sw = new Switch(this); sw.setChecked(!"0".equals(cur));
            int[][] st = {{android.R.attr.state_checked}, {}};
            sw.setThumbTintList(new android.content.res.ColorStateList(st, new int[] {INK, TEXT2}));
            sw.setTrackTintList(new android.content.res.ColorStateList(st, new int[] {CREAM, SEG})); sw.setTrackTintMode(android.graphics.PorterDuff.Mode.SRC);
            sw.setOnCheckedChangeListener(new android.widget.CompoundButton.OnCheckedChangeListener() { public void onCheckedChanged(android.widget.CompoundButton v, boolean on) { set(s, on ? s.on : "0"); if (on && s.key.equals("DM_VK_NPU")) npu.checkAgain(); if (s.own) shortcut(); } });
            ctl = sw;
        } else {
            LinearLayout box = new LinearLayout(this); box.setGravity(Gravity.CENTER_VERTICAL);
            final TextView val = text("", 13, TEXT2, 400); val.setMinWidth(px(44)); val.setGravity(Gravity.END); val.setFontFeatureSettings("tnum");
            SeekBar sb = new SeekBar(this); final int n = Math.round((s.hi - s.lo) / s.step); sb.setMax(n);
            sb.setProgressTintList(android.content.res.ColorStateList.valueOf(CREAM)); sb.setThumbTintList(android.content.res.ColorStateList.valueOf(CREAM));
            sb.setProgressBackgroundTintList(android.content.res.ColorStateList.valueOf(SEG)); sb.setProgressBackgroundTintMode(android.graphics.PorterDuff.Mode.SRC);
            float f = parse(cur, Float.parseFloat(s.def)); sb.setProgress(Math.round((f - s.lo) / s.step)); val.setText(pct(f));
            sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
                public void onProgressChanged(SeekBar b, int p, boolean user) { float v = s.lo + p * s.step; val.setText(pct(v)); if (user) set(s, String.format(Locale.ROOT, "%.2f", v)); }
                public void onStartTrackingTouch(SeekBar b) {}
                public void onStopTrackingTouch(SeekBar b) {}
            });
            box.addView(sb, new LinearLayout.LayoutParams(px(160), -2)); box.addView(val);
            ctl = box;
        }
        ctl.setEnabled(!fixed);
        if (fixed) { ctl.setAlpha(0.45f); if (ctl instanceof LinearLayout) for (int i = 0; i < ((LinearLayout) ctl).getChildCount(); i++) { ((LinearLayout) ctl).getChildAt(i).setEnabled(false); ((LinearLayout) ctl).getChildAt(i).setClickable(false); } ctl.setClickable(false); }
        r.addView(ctl);
        return r;
    }

    void set(Setting s, String v) { chosen.put(s.key, v); prefs.edit().putString(s.key, v).apply(); }

    // ---------------- Starting a game ----------------
    void play() { play(false); }
    // desktop: the desktop app's Play started it (it said the first start takes a while before it did), so a first start gets a toast here, not a dialog to tap
    void play(final boolean desktop) {
        final Game g = game;
        if (saves.busy) { toast("Wait for the save to finish copying, then press Play"); return; }
        StringBuilder sb = new StringBuilder("# written by the settings screen (Launcher.java); env.txt wins over these\n");
        for (Setting s : settings) if (fixedBy(s) == null && !s.own) sb.append(s.key).append('=').append(chosen.get(s.key)).append('\n');
        for (Setting s : settings) if (s.key.equals("DM_FPS_CAP")) sb.append("DM_FPS_UNLOCK=1\n");   // the frame rate's choices all run on the unlocked frame step (hle_nvn.c ul_fixed_hold)
        try (FileOutputStream o = new FileOutputStream(new File(g.dir, "launcher.txt"))) { o.write(sb.toString().getBytes(StandardCharsets.UTF_8)); } catch (IOException e) { Log.w(TAG, "launcher.txt: " + e); }
        final String running = runningGame();
        if (running != null && running.equals(g.id)) { resumeOrRestart(g); return; }
        String gone = prepare.playable(g);   // a game read from its .nup: that file still opens (LauncherPrepare)
        if (gone != null) {
            new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert).setTitle("Where is the game's file?").setMessage(gone)
                .setPositiveButton("Pick it", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) { prepare.pick(); } })
                .setNegativeButton("Cancel", null).show();
            return;
        }
        // (running is this game or none: the app carries one game's host, which the self test runs too)
        Runnable go = new Runnable() { public void run() { if (gameLeftover()) { endGame(); later(g.id, false); } else start(g.id, false); } };
        final Runnable npuFirst = npu.withSwitch(g, go);   // the NPU switched on first where the player agreed to it (LauncherNpu, NpuSwitch.java)
        Runnable begin = npuFirst;
        if (firstStart(g.id)) {
            // A first start compiles the profile's seed of pipelines into the driver's cache before the game starts, on the game's own start screen (front_android.c
            // ST_PREP, gfx_vk_draw.inc vk_prewarm_first): on the Odin 3 about 14 minutes, the CPU at its limit. Until 2026-12-16 it ran beside play, for
            // about 18 minutes with the game stopping at places it reached first. Later starts find the pipelines in the cache. A player who isn't told what the wait is
            // takes it for a hang
            Log.i(TAG, "launcher: first start of " + g.id + " (no pipeline cache)");
            if (desktop) toast(g.name + " prepares its shaders for this graphics driver before its first start, for about 15 minutes");
            else begin = new Runnable() { public void run() { firstStartNotice(g, npuFirst); } };
        }
        if (!desktop && npu.offer(g, begin)) return;   // the NPU offered at the first Play where it can run (LauncherNpu.offer): Not now goes on from here
        begin.run();
    }
    void firstStartNotice(Game g, final Runnable then) {
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert).setTitle("The first start prepares the shaders")
            .setMessage(g.name + " first prepares its shaders for this phone's graphics driver, before the game starts: about 15 minutes (longer on slower "
                        + "phones), with how far it is on the screen. The phone gets warm meanwhile. You can leave and come back: what is done is kept. Then the game "
                        + "plays without stopping to compile, and later starts take a few seconds.\n\n"
                        + "Play now on that screen starts the game at once: the rest compiles while you play, with short stops in places seen first.")
            .setPositiveButton("Start", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) { then.run(); } })
            .setNegativeButton("Cancel", null).show();
    }
    // No driver pipeline cache of the game's in internal storage: cache/<id>/pipeline.cache, where front_android.c points DM_PIPELINE_CACHE, or with a custom Vulkan
    // driver's name after it (gfx_vk_draw.inc). pipeline.cache.keys4 beside it is the list of pipelines to make again, which a start without the driver's cache
    // still makes slowly
    boolean firstStart(String id) {
        File[] fs = new File(internal, "cache/" + id.toUpperCase(Locale.ROOT)).listFiles();
        if (fs != null) for (File f : fs) { String n = f.getName(); if (n.startsWith("pipeline.cache") && !n.contains(".keys") && f.length() > 0) return false; }
        return true;
    }
    void selftest() {
        List<String> hosts = hosts(); if (hosts.isEmpty()) { toast("This app carries no game host"); return; }
        if (gameLeftover()) endGame();
        later(hosts.get(0), true);
    }
    void later(final String id, final boolean selftest) { ui.postDelayed(new Runnable() { public void run() { start(id, selftest); } }, 600); }   // after the old process is gone
    void start(String id, boolean selftest) {
        app.edit().putString("running", id).apply();
        File dir = PackService.gameDir(this, id), lt = new File(dir, "launcher.txt");   // what this start takes: resumeOrRestart compares later choices with it
        try { if (lt.isFile()) writeText(new File(dir, "launcher.started.txt"), new String(readAll(lt), StandardCharsets.UTF_8)); else new File(dir, "launcher.started.txt").delete(); }
        catch (IOException e) { Log.w(TAG, "launcher.started.txt: " + e); }
        Intent i = new Intent(this, GameActivity.class); i.putExtra("game", id); i.putExtra("selftest", selftest);
        if (onLock) i.putExtra("show_when_locked", true);
        if (skipOn() && !selftest) try { writeText(skipNote(this), "started\n"); } catch (IOException e) { Log.w(TAG, "skip.started: " + e); }
        startActivity(i); overridePendingTransition(0, 0); leave();
    }
    void leave() { if (skipOn() && !onLock) { finish(); overridePendingTransition(0, 0); } }   // the launcher is skipped: nothing of it stays under the game
    // Play on the game that runs: the choices it can take as it runs reach it as it comes to the front (LiveSettings.java). Those it reads only at its start (the shadow
    // resolution, the language, the GPU driver, the rumble: every key not in LiveSettings.LIVE) and that changed since (launcher.started.txt, start) need a restart:
    // the player chooses between restarting it and going back without them, which the next Play asks again
    void resumeOrRestart(final Game g) {
        Map<String, String> was = readKeys(new File(g.dir, "launcher.started.txt")), now = readKeys(new File(g.dir, "launcher.txt"));
        List<String> names = new ArrayList<>();
        if (!was.isEmpty()) for (Setting s : settings) {
            if (indexOf(LiveSettings.LIVE, s.key) >= 0 || envFile.containsKey(s.key)) continue;
            String b = now.get(s.key); if (b != null && !b.equals(was.get(s.key))) names.add(s.label);
        }
        if (names.isEmpty()) { resume(); return; }
        StringBuilder list = new StringBuilder();
        for (int i = 0; i < names.size(); i++) list.append(i == 0 ? "" : i == names.size() - 1 ? " and " : ", ").append(names.get(i));
        Log.i(TAG, "launcher: " + g.id + " runs; changed since its start and taken only at a start: " + list);
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert).setTitle("Restart the game?")
            .setMessage(list + (names.size() == 1 ? " changes" : " change") + " only when the game starts. Restart it now? Progress since your last save is lost.\n\n"
                + "Your other changes apply without a restart.")
            .setPositiveButton("Restart", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) {
                Log.i(TAG, "launcher: restarting " + g.id + " for its new settings"); endGame(); later(g.id, false); } })
            .setNegativeButton("Not now", new DialogInterface.OnClickListener() { public void onClick(DialogInterface d, int w) { resume(); } })
            .show();
    }
    void resume() {
        Intent i = new Intent(this, GameActivity.class); i.addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT);
        startActivity(i); overridePendingTransition(0, 0); leave();
    }
    ActivityManager.RunningAppProcessInfo gameProcess() {
        ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE); if (am == null) return null;
        List<ActivityManager.RunningAppProcessInfo> ps = am.getRunningAppProcesses(); if (ps == null) return null;
        for (ActivityManager.RunningAppProcessInfo p : ps) if ((getPackageName() + ":game").equals(p.processName)) return p;
        return null;
    }
    // The game's tasks: those with GameActivity at their base (the base intent's when no activity is left in it)
    List<ActivityManager.AppTask> gameTasks() {
        List<ActivityManager.AppTask> out = new ArrayList<>();
        ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE); if (am == null) return out;
        for (ActivityManager.AppTask t : am.getAppTasks()) {
            try {
                ActivityManager.RecentTaskInfo ti = t.getTaskInfo();
                ComponentName b = ti.baseActivity != null ? ti.baseActivity : ti.baseIntent != null ? ti.baseIntent.getComponent() : null;
                if (b != null && GameActivity.class.getName().equals(b.getClassName())) out.add(t);
            } catch (IllegalArgumentException e) { /* the task went meanwhile */ }
        }
        return out;
    }
    // A game runs where its process does and its task is still there. A :game process without the task has no game in it: Android brought the keep-alive service
    // back there after the game was swiped out of Recents (GameKeepAlive.java), and Play then sent GameActivity to the front with no game to run, which closed at once
    String runningGame() { return gameProcess() != null && !gameTasks().isEmpty() ? app.getString("running", null) : null; }
    // Whatever is left of a game that no longer runs: a :game process without its task, or a task whose process is gone. A start then ends it first (endGame, later)
    boolean gameLeftover() { return gameProcess() != null || !gameTasks().isEmpty(); }
    // The game's task goes too: a singleTask activity whose process was killed is otherwise recreated from its first intent on the next start (the closed game's
    // "game" extra; the new one only reaches onNewIntent, which the game activity ignores), and the game that was closed opened again
    void endGame() {
        for (ActivityManager.AppTask t : gameTasks()) try { t.finishAndRemoveTask(); } catch (IllegalArgumentException e) { /* gone meanwhile */ }
        ActivityManager.RunningAppProcessInfo p = gameProcess(); if (p != null) android.os.Process.killProcess(p.pid);
    }
    List<String> hosts() {   // the games this APK has a host for
        List<String> out = new ArrayList<>(); File[] fs = new File(getApplicationInfo().nativeLibraryDir).listFiles(); if (fs == null) return out;
        for (File f : fs) { String n = f.getName(); if (n.startsWith("libdmhost_") && n.endsWith(".so")) out.add(n.substring(10, n.length() - 3)); }
        return out;
    }

    // ---------------- Saves: backup, restore ----------------
    // Every save of the app's internal storage (saves/, and any other folder whose name starts with save) to <external files>/backups/<time>/, which adb
    // can pull. Files keep their xattrs (hle_fs.c's guest names of case collisions) in xattrs.tsv there: external storage does not keep them. → the folder, or null
    String backup() {
        File[] fs = internal.listFiles(); if (fs == null) return null;
        List<File> src = new ArrayList<>();
        for (File f : fs) if (f.getName().startsWith("save")) src.add(f);   // save, save_device, save.work, saves
        if (src.isEmpty()) return null;
        File to = new File(ext, "backups/" + new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(new Date()));
        StringBuilder xa = new StringBuilder();
        try {
            for (File f : src) copyTree(f, new File(to, f.getName()), xa, f.getName());
            writeText(new File(to, "xattrs.tsv"), xa.toString());
            writeText(new File(to, "README.txt"), "Ocarina Native save backup: the app's internal save folders as they were. Copy this folder to backups/restore/ on the phone to put them back.\n");
        } catch (IOException e) { Log.w(TAG, "backup: " + e); toast("Backup failed: " + e.getMessage()); return null; }
        Log.i(TAG, "saves backed up to " + to);
        return to.getPath();
    }
    // A folder pushed to <external files>/backups/restore/ (a backup) goes back into internal storage, over the folders of the same names, after a backup of those.
    // saves/ goes back a game at a time, so a game the backup has no save of keeps its own (a one-game backup from an import or an export holds saves/<title ID> alone)
    String restore() {
        File r = new File(ext, "backups/restore"); if (!r.isDirectory()) return null;
        if (runningGame() != null) return "A game is running: the backup in backups/restore is restored at the next start";
        String before = backup();
        Map<String, String[]> xa = readXattrs(new File(r, "xattrs.tsv"));
        File[] fs = r.listFiles(); if (fs == null) return null;
        try {
            for (File f : fs) {
                if (!f.isDirectory() || !f.getName().startsWith("save")) continue;
                if (!f.getName().equals("saves")) { restoreTree(f, new File(internal, f.getName()), f.getName(), xa); continue; }
                File[] gs = f.listFiles(); if (gs != null) for (File g : gs)
                    if (g.isDirectory() && Saves.TITLE.matcher(g.getName()).matches()) restoreTree(g, new File(internal, "saves/" + g.getName()), "saves/" + g.getName(), xa);
            }
        } catch (IOException e) { Log.w(TAG, "restore: " + e); return "Restore failed: " + e.getMessage(); }
        r.renameTo(new File(ext, "backups/restored-" + new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(new Date())));
        return "Saves restored" + (before != null ? " (the ones before are in " + before + ")" : "");
    }
    static void restoreTree(File src, File dst, String top, Map<String, String[]> xa) throws IOException {
        File tmp = new File(dst.getPath() + ".restoring");
        deleteTree(tmp); dst.getParentFile().mkdirs(); copyTree(src, tmp, null, null); applyXattrs(tmp, top, xa);
        deleteTree(dst); if (!tmp.renameTo(dst)) throw new IOException("rename " + tmp + " failed");
    }

    // ---- file helpers ----
    static void copyTree(File s, File d, StringBuilder xa, String rel) throws IOException {
        if (s.isDirectory()) {
            if (!d.isDirectory() && !d.mkdirs()) throw new IOException("mkdir " + d);
            if (xa != null) xattrsOf(s, rel, xa);
            String[] ns = s.list(); if (ns == null) throw new IOException("list " + s);
            for (String n : ns) copyTree(new File(s, n), new File(d, n), xa, rel + "/" + n);
        } else { copyFile(s, d); if (xa != null) xattrsOf(s, rel, xa); }
    }
    static void copyFile(File s, File d) throws IOException {
        try (FileInputStream in = new FileInputStream(s); FileOutputStream out = new FileOutputStream(d)) {
            byte[] b = new byte[1 << 16]; int k; while ((k = in.read(b)) > 0) out.write(b, 0, k); out.getFD().sync();
        }
        d.setLastModified(s.lastModified());
    }
    static boolean hasFiles(File f) { if (f.isFile()) return true; File[] ks = f.listFiles(); if (ks != null) for (File k : ks) if (hasFiles(k)) return true; return false; }
    static void deleteTree(File f) { File[] ks = f.listFiles(); if (ks != null) for (File k : ks) deleteTree(k); f.delete(); }
    static void xattrsOf(File f, String rel, StringBuilder out) {
        try { for (String n : Os.listxattr(f.getPath())) { byte[] v = Os.getxattr(f.getPath(), n); out.append(rel).append('\t').append(n).append('\t').append(hex(v)).append('\n'); } }
        catch (Exception e) { }   // a file system without xattrs
    }
    static Map<String, String[]> readXattrs(File f) {   // path relative to the backup → {name, hex value} rows
        Map<String, String[]> m = new LinkedHashMap<>(); byte[] b = readAll(f); if (b == null) return m; int i = 0;
        for (String line : new String(b, StandardCharsets.UTF_8).split("\n")) { String[] c = line.split("\t"); if (c.length == 3) m.put(c[0] + "\u0000" + (i++), c); }
        return m;
    }
    static void applyXattrs(File root, String top, Map<String, String[]> xa) {   // the user namespace alone: a backup's security.selinux rows are its phone's labels
        for (String[] c : xa.values()) {
            if (!c[1].startsWith("user.") || !c[0].equals(top) && !c[0].startsWith(top + "/")) continue;
            File f = new File(root, c[0].substring(top.length()));
            try { Os.setxattr(f.getPath(), c[1], unhex(c[2]), 0); } catch (Exception e) { Log.w(TAG, "xattr " + f + ": " + e); }
        }
    }
    static String hex(byte[] v) { StringBuilder s = new StringBuilder(); for (byte x : v) s.append(String.format("%02x", x & 0xFF)); return s.toString(); }
    static byte[] unhex(String s) { byte[] b = new byte[s.length() / 2]; for (int i = 0; i < b.length; i++) b[i] = (byte) Integer.parseInt(s.substring(2 * i, 2 * i + 2), 16); return b; }
    static void writeText(File f, String s) throws IOException { f.getParentFile().mkdirs(); try (FileOutputStream o = new FileOutputStream(f)) { o.write(s.getBytes(StandardCharsets.UTF_8)); } }

    // ---- helpers ----
    void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); Log.i(TAG, "launcher: " + s); }
    int px(float v) { return Math.round(v * dp); }
    TextView text(String s, float sp, int color, int weight) {   // weight 400, 500 (medium) or 700
        TextView t = new TextView(this); t.setText(s); t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp); t.setTextColor(color); t.setIncludeFontPadding(false);
        t.setTypeface(weight >= 700 ? Typeface.create("sans-serif", Typeface.BOLD) : weight >= 500 ? Typeface.create("sans-serif-medium", Typeface.NORMAL) : Typeface.create("sans-serif", Typeface.NORMAL));
        return t;
    }
    TextView caps(String s) { TextView t = text(s.toUpperCase(Locale.ROOT), 11, TEXT2, 500); t.setLetterSpacing(0.12f); return t; }   // a section's label
    TextView pill(String s, int bg, int fg) {   // a rounded button: filled (bg) or quiet (bg 0)
        TextView t = text(s, 13, fg, 500); t.setGravity(Gravity.CENTER); t.setPadding(px(16), 0, px(16), 0); t.setMinHeight(px(36));
        if (bg != 0) t.setBackground(round(bg, 999, 0)); press(t); return t;
    }
    GradientDrawable round(int color, float radiusDp, int stroke) {
        GradientDrawable d = new GradientDrawable(); d.setColor(color); d.setCornerRadius(px(radiusDp)); if (stroke != 0) d.setStroke(Math.max(1, px(1)), stroke); return d;
    }
    GradientDrawable dot(int color) { GradientDrawable d = new GradientDrawable(); d.setShape(GradientDrawable.OVAL); d.setColor(color); d.setBounds(0, 0, px(8), px(8)); return d; }
    android.graphics.drawable.Drawable glyph(float[] pts, int color, boolean fill) {   // a 16 dp glyph from points on a 16-unit grid: a filled triangle (Play) or a chevron
        android.graphics.Path p = new android.graphics.Path(); p.moveTo(pts[0], pts[1]); for (int i = 2; i < pts.length; i += 2) p.lineTo(pts[i], pts[i + 1]); if (fill) p.close();
        android.graphics.drawable.ShapeDrawable d = new android.graphics.drawable.ShapeDrawable(new android.graphics.drawable.shapes.PathShape(p, 16, 16));
        d.getPaint().setColor(color); d.getPaint().setAntiAlias(true);
        if (!fill) { d.getPaint().setStyle(android.graphics.Paint.Style.STROKE); d.getPaint().setStrokeWidth(1.6f); d.getPaint().setStrokeCap(android.graphics.Paint.Cap.ROUND); d.getPaint().setStrokeJoin(android.graphics.Paint.Join.ROUND); }
        d.setBounds(0, 0, px(16), px(16)); return d;
    }
    // The game's picture, rounded, with a hairline edge: the app's ocarina on the icon's cream, whether or not the .nup carries an icon. The game's own icon shows only in
    // a build with another app icon (build_apk.py --icon), and its name on a tile there when it has none
    View art(Game g, float radiusDp) {
        if (ocarina() != null) {
            ImageView i = new ImageView(this); i.setImageBitmap(ocarina()); i.setScaleType(ImageView.ScaleType.FIT_CENTER);
            int pad = px(radiusDp * 0.55f); i.setPadding(pad, pad, pad, pad);
            i.setBackground(round(CREAM, radiusDp, 0)); i.setClipToOutline(true); i.setForeground(round(0, radiusDp, LINE));
            return i;
        }
        Bitmap bm = BitmapFactory.decodeFile(new File(g.dir, "icon.jpg").getPath());
        if (bm == null) { TextView t = text(g.name, 13, TEXT2, 500); t.setGravity(Gravity.BOTTOM); t.setPadding(px(14), px(14), px(14), px(14)); t.setBackground(round(LIFT, radiusDp, LINE)); return t; }
        ImageView i = new ImageView(this); i.setImageBitmap(bm); i.setScaleType(ImageView.ScaleType.CENTER_CROP);
        i.setBackground(round(LIFT, radiusDp, 0)); i.setClipToOutline(true); i.setForeground(round(0, radiusDp, LINE));
        return i;
    }
    void press(View v) {   // the tactile answer to a touch: a slight shrink while held
        v.setOnTouchListener(new View.OnTouchListener() { public boolean onTouch(View x, android.view.MotionEvent e) {
            int a = e.getActionMasked();
            if (a == android.view.MotionEvent.ACTION_DOWN) x.animate().scaleX(0.97f).scaleY(0.97f).setDuration(110).start();
            else if (a == android.view.MotionEvent.ACTION_UP || a == android.view.MotionEvent.ACTION_CANCEL) x.animate().scaleX(1).scaleY(1).setDuration(160).start();
            return false; } });
    }
    // The ocarina of the app's icon (apk/res/mipmap-*/ic_launcher_fg.png) cut to the drawing itself; null in a build
    // with another icon (build_apk.py --icon), which has no such layer
    private Bitmap ocarinaBm; private boolean ocarinaRead;
    Bitmap ocarina() {
        if (ocarinaRead) return ocarinaBm;
        ocarinaRead = true;
        int id = getResources().getIdentifier("ic_launcher_fg", "mipmap", getPackageName());
        if (id == 0) return null;
        android.graphics.drawable.Drawable d = getResources().getDrawableForDensity(id, android.util.DisplayMetrics.DENSITY_XXXHIGH, null);
        if (!(d instanceof android.graphics.drawable.BitmapDrawable)) return null;
        Bitmap b = ((android.graphics.drawable.BitmapDrawable) d).getBitmap();
        int w = b.getWidth(), h = b.getHeight(), x0 = w, y0 = h, x1 = -1, y1 = -1; int[] row = new int[w];
        for (int y = 0; y < h; y++) {
            b.getPixels(row, 0, w, 0, y, w, 1);
            for (int x = 0; x < w; x++) if ((row[x] >>> 24) > 8) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; y1 = y; }
        }
        ocarinaBm = x1 < 0 ? b : Bitmap.createBitmap(b, x0, y0, x1 - x0 + 1, y1 - y0 + 1);
        return ocarinaBm;
    }
    static String pct(float v) { return Math.round(v * 100) + "%"; }
    static float parse(String s, float d) { try { return Float.parseFloat(s); } catch (Exception e) { return d; } }
    static int indexOf(String[] a, String v) { for (int i = 0; i < a.length; i++) if (a[i].equals(v)) return i; return -1; }
    // The frame rates a screen refreshing hz times a second shows evenly: those that are a whole number of its refreshes (within 5 % of one: the Odin 3's panel runs a shade
    // over 120 Hz), unlocked first; {values, labels}. hz 0 (not known): every rate. The in-game menu (GameMenu.java) asks with the refresh the game measures
    static final int[] FPS_RATES = {60, 40, 30, 24, 20};
    static String[][] fpsChoices(float hz) {
        List<String> v = new ArrayList<>(), l = new ArrayList<>(); v.add("0"); l.add("Unlocked");
        for (int f : FPS_RATES) { double n = hz / f; long k = Math.round(n); if (hz <= 0 || (k >= 1 && Math.abs(n - k) < 0.05)) { v.add(Integer.toString(f)); l.add(f + " fps"); } }
        return new String[][] {v.toArray(new String[0]), l.toArray(new String[0])};
    }
    // The refresh the game's window gets: the display's fastest mode at its size, up to the system's peak refresh setting where it can be read (Android picks the mode in
    // that range; the game asks for none). Display.getRefreshRate alone is the mode in use now, which a phone may lower while the launcher sits still
    float screenHz() {
        try {
            android.view.Display d = getWindowManager().getDefaultDisplay(); android.view.Display.Mode cur = d.getMode();
            float peak = 0; try { peak = android.provider.Settings.System.getFloat(getContentResolver(), "peak_refresh_rate", 0f); } catch (RuntimeException e) { peak = 0; }
            float best = 0;
            for (android.view.Display.Mode m : d.getSupportedModes()) {
                if (m.getPhysicalWidth() != cur.getPhysicalWidth() || m.getPhysicalHeight() != cur.getPhysicalHeight()) continue;
                float r = m.getRefreshRate(); if ((peak <= 0 || r <= peak + 0.5f) && r > best) best = r;
            }
            return best > 0 ? best : d.getRefreshRate();
        } catch (RuntimeException e) { return 0; }
    }
    String fixedBy(Setting s) { return envFile.containsKey(s.key) ? s.key : s.alias != null && envFile.containsKey(s.alias) ? s.alias : null; }   // the env.txt variable that fixes the setting, if any
    // The 3D resolution's choices from a game's DM_RENDER_SIZES ("WxH:scale,..." largest first; the scale is the DM_RENDER_SCALE that picks the size, 1.0 the game's own):
    // {the rows of each, its label ("1440 × 810 (75 %, Original)": pixels and the share of the output's rows), its scale, {the default's rows: the game's own, else the first}}.
    // Sizes above the game's own are left out for a build whose stubs only lower the size (scaleMax, the fixups table's RENDER_SCALE, below 2). null: an entry that is not
    // WxH:scale, or no size left
    static String[][] renderSizes(String sizes, int out, int scaleMax) {
        List<String> rows = new ArrayList<>(), labels = new ArrayList<>(), scales = new ArrayList<>(); String own = null;
        try {
            for (String e : sizes.split(",")) {
                String[] kv = e.trim().split(":"), wh = kv[0].trim().split("x"); int w = Integer.parseInt(wh[0].trim()), h = Integer.parseInt(wh[1].trim()); float f = Float.parseFloat(kv[1].trim());
                boolean original = Math.abs(f - 1f) < 1e-4f;
                if (f > 1f && !original && scaleMax < 2) continue;
                rows.add(Integer.toString(h)); scales.add(kv[1].trim()); if (original && own == null) own = Integer.toString(h);
                labels.add(w + " × " + h + " (" + Math.round(100f * h / out) + " %" + (original ? ", Original)" : ")"));
            }
        } catch (RuntimeException e) { return null; }   // (a number that does not parse, a part that is missing)
        if (rows.isEmpty()) return null;
        return new String[][] {rows.toArray(new String[0]), labels.toArray(new String[0]), scales.toArray(new String[0]), {own != null ? own : rows.get(0)}};
    }
    // The 3D resolution's Dynamic (loader.c DM_RENDER_ROWS=dynamic; hle_nvn.c dyn_tick): appended to renderSizes' choices where the game's profile lists the levels it walks
    // (DM_RENDER_LEVELS, rows largest first: Ocarina of Time's eight handheld levels, 810 to 480), with its value "dynamic" and a fifth array, {the largest, the smallest}
    // level's rows. renderSizes' result as it is without two levels or more
    static String[][] withDynamic(String[][] sz, String levels) {
        if (sz == null || levels == null) return sz;
        int hi = 0, lo = Integer.MAX_VALUE, n = 0;
        for (String e : levels.split(",")) { try { int r = Integer.parseInt(e.trim()); if (r > 0) { hi = Math.max(hi, r); lo = Math.min(lo, r); n++; } } catch (NumberFormatException x) { return sz; } }
        if (n < 2) return sz;
        String[][] o = new String[5][];
        for (int k = 0; k < 3; k++) { o[k] = java.util.Arrays.copyOf(sz[k], sz[k].length + 1); }
        o[0][sz[0].length] = "dynamic"; o[1][sz[0].length] = "Dynamic (" + lo + " to " + hi + " rows)"; o[2][sz[0].length] = "";
        o[3] = sz[3]; o[4] = new String[] {Integer.toString(hi), Integer.toString(lo)};
        return o;
    }
    static String rowsOfScale(String[][] sz, String scale) {   // the rows of the listed size whose scale is nearest (a choice kept as a DM_RENDER_SCALE); the default's for no number
        float x; try { x = Float.parseFloat(scale); } catch (NumberFormatException e) { return sz[3][0]; }
        int best = -1; float bd = Float.MAX_VALUE;
        for (int i = 0; i < sz[2].length; i++) { float d; try { d = Math.abs(Float.parseFloat(sz[2][i]) - x); } catch (NumberFormatException e) { continue; } if (d < bd) { bd = d; best = i; } }   // (Dynamic has no scale)
        return best >= 0 ? sz[0][best] : sz[3][0];
    }
    // The largest scale a build's render-scale stub takes: the number of "# RENDER_SCALE<tab>n" in its main's fixups table (1: it only lowers the size); 0 without the line
    static int renderScaleMax(byte[] fixups) {
        if (fixups == null) return 0;
        for (String line : new String(fixups, StandardCharsets.UTF_8).split("\n")) {
            String[] c = line.trim().split("\t");
            if (c.length == 2 && c[0].equals("# RENDER_SCALE")) try { return Integer.decode(c[1].trim()); } catch (NumberFormatException e) { return 0; }
        }
        return 0;
    }
    static byte[] titles(byte[] nacp) {   // the title area: newer SDKs compress it (a u16 size + raw deflate, 32 languages x 0x300: nacp.py name)
        if (nacp != null && nacp.length > 2) try {
            java.util.zip.Inflater z = new java.util.zip.Inflater(true); z.setInput(nacp, 2, Math.min((nacp[0] & 0xFF) | (nacp[1] & 0xFF) << 8, nacp.length - 2));
            byte[] t = new byte[0x6000]; int n = 0; while (n < t.length && !z.finished()) { int k = z.inflate(t, n, t.length - n); if (k == 0 && (z.needsInput() || z.needsDictionary())) break; n += k; }
            z.end(); if (n == 0x6000) return t;
        } catch (java.util.zip.DataFormatException e) { }   // not compressed
        return nacp;
    }
    static String title(byte[] nacp, String fallback) {   // the first language entry with a name (0x300 bytes each: name 0x200, publisher 0x100)
        byte[] t = titles(nacp);
        if (t != null) for (int i = 0; i < 16 && (i + 1) * 0x300 <= t.length; i++) {
            int o = i * 0x300, e = o; while (e < o + 0x200 && t[e] != 0) e++;
            if (e > o) return new String(t, o, e - o, StandardCharsets.UTF_8);
        }
        return fallback;
    }
    static String displayVersion(byte[] nacp) {   // DisplayVersion, 16 bytes at 0x3060 (nacp.py version)
        if (nacp == null || nacp.length < 0x3070) return null;
        int e = 0x3060; while (e < 0x3070 && nacp[e] != 0) e++;
        return e > 0x3060 ? new String(nacp, 0x3060, e - 0x3060, StandardCharsets.UTF_8) : null;
    }
    // game.json's name (build_android_from_nsp.py: the control data's, else the game profile's), for a game without control.nacp: a Switch 2 .nup may carry none, and its
    // card showed the title ID alone (a fresh pack of Ocarina of Time, 2026-12-15); fallback when it has none either
    static String packedName(File d, String fallback) {
        try { String n = new org.json.JSONObject(new String(readAll(new File(d, "game.json")), StandardCharsets.UTF_8)).optString("name", ""); return n.isEmpty() ? fallback : n; }
        catch (Exception e) { return fallback; }
    }
    // game.json's size of the RomFS, whose image is in another folder (build_android_from_nsp.py --romfs-dir), or of the .nup the game's files are read from
    // (nup_bytes: the phone's own Prepare, LauncherPrepare): 0 when it can't be read
    static long romfsBytes(File d) {
        try { org.json.JSONObject j = new org.json.JSONObject(new String(readAll(new File(d, "game.json")), StandardCharsets.UTF_8)); return j.optLong("romfs_bytes", 0) > 0 ? j.optLong("romfs_bytes") : j.optLong("nup_bytes", 0); }
        catch (Exception e) { return 0; }
    }
    static byte[] readAll(File f) {
        try (FileInputStream in = new FileInputStream(f)) { byte[] b = new byte[(int) f.length()]; int n = 0; while (n < b.length) { int k = in.read(b, n, b.length - n); if (k < 0) break; n += k; } return b; }
        catch (IOException e) { return null; }
    }
    static Map<String, String> readKeys(File f) { return keys(readAll(f)); }
    static Map<String, String> keys(byte[] b) {   // KEY=VALUE per line, # comments (as front_android.c env_file)
        Map<String, String> m = new LinkedHashMap<>(); if (b == null) return m;
        for (String line : new String(b, StandardCharsets.UTF_8).split("\r?\n")) { int eq = line.indexOf('='); if (line.startsWith("#") || eq <= 0) continue; m.put(line.substring(0, eq), line.substring(eq + 1)); }
        return m;
    }
    // The game profile's Android switches this app's host was built with (front_android.c g_android_profile; build_apk.py profile_text packs them as
    // assets/profile/<title ID>.txt), which the host takes over the game folder's defaults.txt (env_profile): that file is the packing script's copy from the day the
    // game's files were pushed, and an app updated since lists what that day's profile did. The 3D sizes trimmed on 2026-12-14 reached the in-game menu but not this
    // screen. Empty for a host packed before the marker, or without the asset. A Snapdragon 8 Gen 2 runs a host of its own (loader.c), whose profile is in assets/profile8g2
    Map<String, String> anyProfileKeys() {   // the one game's profile, for the screen before its files are on the phone (assets/profile/<title ID>.txt)
        try { String[] fs = getAssets().list("profile"); if (fs != null) for (String f : fs) if (f.endsWith(".txt")) return profileKeys(f.substring(0, f.length() - 4)); }
        catch (IOException e) { Log.w(TAG, "assets/profile: " + e); }
        return new LinkedHashMap<>();
    }
    Map<String, String> profileKeys(String id) {
        Map<String, String> m = LauncherNpu.kalama() ? profileKeys("profile8g2/", id) : null;
        return m != null && !m.isEmpty() ? m : profileKeys("profile/", id);
    }
    Map<String, String> profileKeys(String dir, String id) {
        try (java.io.InputStream in = getAssets().open(dir + id.toUpperCase(Locale.ROOT) + ".txt")) {
            java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream(); byte[] buf = new byte[4096]; for (int k; (k = in.read(buf)) > 0; ) o.write(buf, 0, k); return keys(o.toByteArray());
        } catch (IOException e) { return new LinkedHashMap<>(); }
    }
}
