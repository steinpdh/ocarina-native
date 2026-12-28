// The in-game menu: Back (a controller's or the phone's) or a controller's Mode or Menu key slides it in from the right over the running game, a Material 3 modal side
// sheet in the phone's own dark colours (Material You's system palettes on Android 12 and later, else Material 3's baseline scheme).
// It replaced two menus (2026-12-13): the pause menu the ≡ button opened (Resume, the touch layout, the frame-rate counter, the frame rate, the save, back to the launcher),
// drawn by hand over the held game, and the side menu Back slid in (the upscaler and the anti-aliasing), whose up / down took every row it passed, so a controller reached
// the anti-aliasing only through the last upscaler. Now it is Android's own views in a focusable window of their own, and a controller moves through it as through any
// Android screen: up / down from row to row (the D-pad, or the left stick through ViewRootImpl's joystick keys), A opens a row's drop-down or turns its switch (A falls
// back to DPAD_CENTER in Android's key maps, B to BACK), left / right step a drop-down row's choice in place, B or Back closes the drop-down, then the menu. A tap beside
// the sheet closes it too. The drop-downs are this file's (a ListPopupWindow under the row's value box), not a Spinner's: a Spinner's own drop-down opened on its first
// entry for a controller, and on a tap its long-press forwarding (ForwardingListener) opened a second, small one over ours.
// The game is not held: it goes on drawing, so a choice shows at the next frame and can be compared as it runs (the performance overlay sits at the top left, beside the
// sheet). It takes no input while the menu is open, and the menu's window taking the focus is not the game losing it (front_android.c g_side). Every choice here applies
// at once and is the next start's too (front_android.c panel.txt, which the launcher's settings screen takes in). Of the settings screen's choices those that can change as
// the game runs are here: the 3D resolution, the upscaler, the anti-aliasing, the frame
// rate, the NPU, the GPU clock floor, the fast CPU cores, the performance overlay and the controller's face buttons. The launcher's changes to these reach a game that
// runs when it comes back to the front (LiveSettings.java). At the foot: Close game (asked once more, as the progress since the last save goes), Launcher, Resume. Not here: the shadow resolution (the game reads it in its graphics mode setup, at its start and a change of
// mode), the language, the GPU driver and the rumble, which the launcher offers to restart the game for (Launcher.resumeOrRestart)
package org.nxnative.android;

import android.animation.ArgbEvaluator;
import android.animation.ValueAnimator;
import android.app.Activity;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.InsetDrawable;
import android.graphics.drawable.RippleDrawable;
import android.graphics.drawable.StateListDrawable;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.transition.Slide;
import android.util.TypedValue;
import android.view.ContextThemeWrapper;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.animation.AccelerateInterpolator;
import android.view.animation.DecelerateInterpolator;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ListPopupWindow;
import android.widget.ListView;
import android.widget.PopupWindow;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import java.util.Locale;

final class GameMenu {
    // The upscaler that takes the game's 3D scene to its output (gfx_vk_upsq.inc: front_android.c k_upscalers' order; the sixth, bilinear, is env.txt's alone)
    static final String[] UPS_NAME = {"Game's own", "Bicubic", "Snapdragon GSR", "AMD FSR 1", "ScaleForce"};
    static final String[] UPS_NOTE = {"The Switch 2's upscaler network", "Catmull-Rom, 16 texels", "Qualcomm's SGSR 1", "EASU + RCAS sharpening", "Crisp edges, no sharpening"};
    static final String[] AA_NAME = {"Original", "Original + FXAA"};
    static final String[] AA_NOTE = {"The game's own anti-aliasing", "And FXAA after the upscaler"};
    static final String[] HUD_NAME = {"Off", "Frame rate", "Full"};
    static final String[] HUD_NOTE = {"Nothing over the picture", "The frame rate alone, top left", "Frames, GPU, CPU, heat, battery, memory"};
    // front_android.c n_live's choices (Gamepad.nativeLive)
    static final int LV_NPU = 0, LV_GPU_FLOOR = 1, LV_FAST_CORES = 2, LV_ROWS = 4, LV_ROWS_HI = 5, LV_HUD = 6, LV_ABXY = 7, LV_HUD_SEE = 8, LV_SHARP = 9;
    static final String[] ABXY_NAME = {"By position", "By label", "Custom"};
    static final String[] ABXY_NOTE = {"For an Xbox-style controller: the right-hand button is A", "For a controller that gives its buttons Nintendo's letters", "Each button as you set it below"};
    // The controller's face buttons (DM_PAD_ABXY) as the host counts them (front_android.c abxy_parse): 0 by position, 1 by label, else 256 and a map, two bits for each
    // of Android's A, B, X and Y. A map is written as four letters, the game's button for each of those in that order
    static final String FACES = "ABXY";
    static boolean isMap(String v) { if (v == null || v.length() != 4) return false; for (int i = 0; i < 4; i++) if (v.indexOf(FACES.charAt(i)) < 0) return false; return true; }   // four letters with each of the four in them
    static int abxy(String v) { if ("label".equals(v)) return 1; if (!isMap(v)) return 0; int n = 256; for (int i = 0; i < 4; i++) n |= FACES.indexOf(v.charAt(i)) << 2 * i; return n; }
    static String abxyMap(int v) {   // the map a choice comes to: what Custom starts from
        if (v < 256) return v == 1 ? "ABXY" : "BAYX";
        StringBuilder s = new StringBuilder(); for (int i = 0; i < 4; i++) s.append(FACES.charAt(v >> 2 * i & 3)); return s.toString();
    }
    static String abxySwap(String map, int i, char to) {   // button i does `to` from now on, and the one that did takes what i had: every button of the game stays on one
        char[] m = map.toCharArray(); m[map.indexOf(to)] = m[i]; m[i] = to; return new String(m);
    }
    static final int IMMERSIVE = View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
        | View.SYSTEM_UI_FLAG_LAYOUT_STABLE | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION;   // GameActivity.immersive's

    final Gamepad pad; final Activity act; final Context ui; final float dp; final Handler h = new Handler(Looper.getMainLooper());
    // Material 3's dark colour roles
    final int primary, onPrimary, secCont, onSecCont, surface, surfHigh, surfHighest, onSurface, onSurfVar, outline, outlineVar;
    PopupWindow win; boolean open; View first; TextView info; String infoNow;
    Pick overlay;   // the overlay row's, for the self-check (Gamepad.selfCheck)

    GameMenu(Gamepad pad, Activity act) {
        this.pad = pad; this.act = act;
        ui = new ContextThemeWrapper(act, android.R.style.Theme_DeviceDefault);   // the device's own dark widgets (the activity's theme is the old fullscreen NoTitleBar)
        dp = act.getResources().getDisplayMetrics().density;
        // The tones of Material 3's dark scheme from the system palettes (accent1 primary, accent2 secondary, neutral1 neutral, neutral2 neutral variant; shade 100 is
        // tone 90, 900 tone 10), else the baseline scheme's
        boolean sys = Build.VERSION.SDK_INT >= 31;
        primary = sys ? col(android.R.color.system_accent1_200) : 0xFFD0BCFF;
        onPrimary = sys ? col(android.R.color.system_accent1_800) : 0xFF381E72;
        secCont = sys ? col(android.R.color.system_accent2_700) : 0xFF4A4458;
        onSecCont = sys ? col(android.R.color.system_accent2_100) : 0xFFE8DEF8;
        surface = sys ? col(android.R.color.system_neutral1_900) : 0xFF1D1B20;
        surfHighest = sys ? col(android.R.color.system_neutral1_800) : 0xFF36343B;
        surfHigh = sys ? mix(surface, surfHighest, 0.6f) : 0xFF2B2930;
        onSurface = sys ? col(android.R.color.system_neutral1_100) : 0xFFE6E0E9;
        onSurfVar = sys ? col(android.R.color.system_neutral2_200) : 0xFFCAC4D0;
        outline = sys ? col(android.R.color.system_neutral2_400) : 0xFF938F99;
        outlineVar = sys ? col(android.R.color.system_neutral2_700) : 0xFF49454F;
    }
    int col(int res) { return act.getColor(res); }
    static int mix(int a, int b, float t) { return (Integer)new ArgbEvaluator().evaluate(t, a, b); }
    static int alpha(int c, float a) { return (c & 0x00FFFFFF) | Math.round(a * 255) << 24; }
    int px(float v) { return Math.round(v * dp); }
    boolean isOpen() { return open; }
    void toggle(boolean key) { if (open) close(); else show(key); }

    // key: opened from a controller or a key, so the first row takes the focus at once (from a touch the screen stays in touch mode, with no focus shown)
    void show(boolean key) {
        if (open) return;
        try { Gamepad.nativeSide(true); } catch (UnsatisfiedLinkError e) { Gamepad.nativeLog("gamepad: menu: this game's host is older than the menu"); return; }
        pad.reset();   // every touch released first
        View content = build();
        win = new PopupWindow(content, ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, true);
        win.setClippingEnabled(false); win.setAttachedInDecor(false);
        Slide in = new Slide(Gravity.END); in.setDuration(220); in.setInterpolator(new DecelerateInterpolator(1.5f)); win.setEnterTransition(in);
        Slide out = new Slide(Gravity.END); out.setDuration(160); out.setInterpolator(new AccelerateInterpolator()); win.setExitTransition(out);
        win.setOnDismissListener(new PopupWindow.OnDismissListener() { public void onDismiss() { closed(); } });
        open = true;
        win.showAtLocation(act.getWindow().getDecorView(), Gravity.NO_GRAVITY, 0, 0);
        content.setSystemUiVisibility(IMMERSIVE);   // the focused window's flags decide the system bars: the game's own keep them away, so do these
        h.removeCallbacks(tick); h.post(tick);
        // From a key the first row takes the focus once the window is laid out (a post on a view not yet attached runs after its first traversal). requestFocusFromTouch:
        // the new window starts in the touch mode the last touch left, where a row (focusable, not in touch mode) refuses requestFocus; the first press then went
        // wherever Android's search from nothing led
        if (key && first != null) { final View f = first; f.post(new Runnable() { public void run() { if (open && f.isAttachedToWindow()) f.requestFocusFromTouch(); } }); }
        Gamepad.nativeLog("gamepad: menu open (" + (key ? "a key" : "a touch") + ")");
    }
    void close() { if (win != null) win.dismiss(); }   // closed() follows, from the dismiss listener (Back and a tap beside the sheet dismiss it too)
    void closed() {
        if (!open) return;
        open = false; win = null; first = null; info = null; h.removeCallbacks(tick);
        try { Gamepad.nativeSide(false); } catch (UnsatisfiedLinkError e) {}
        Gamepad.nativeLog("gamepad: menu closed");
    }
    final Runnable tick = new Runnable() { public void run() {   // the scene's sizes and the GPU's time, twice a second while open; set again only when the line changed
        if (!open) return;
        String s = infoLine(); if (info != null && !s.equals(infoNow)) { info.setText(s); infoNow = s; }
        h.postDelayed(this, 500);
    } };
    static String infoLine() {
        int[] v = new int[4]; try { Gamepad.nativeUpscalerInfo(v); } catch (UnsatisfiedLinkError e) {}
        boolean same = v[0] > 0 && v[0] == v[2] && v[1] == v[3];   // the scene at the output's own size: nothing to scale, the game's network runs whatever is chosen (gfx_vk_upsq.inc upsq_run)
        String s = v[0] <= 0 ? "3D scene not upscaled yet" : same ? String.format(Locale.ROOT, "3D scene %d × %d, not scaled: the game's own network runs", v[0], v[1])
            : String.format(Locale.ROOT, "3D scene %d × %d → %d × %d", v[0], v[1], v[2], v[3]);
        float g = Gamepad.nativeGpuMs();
        return g > 0 ? s + String.format(Locale.ROOT, " · GPU %.1f ms a frame", g) : s;
    }
    static int live(int what, int v) { try { return Gamepad.nativeLive(what, v); } catch (UnsatisfiedLinkError e) { return -1; } }

    // ---- The sheet ----
    View build() {
        FrameLayout root = new FrameLayout(ui) {   // the whole screen: beside the sheet a tap closes it, and nothing under it reaches the game's controls
            KeyEvent.DispatcherState st() { return getKeyDispatcherState(); }
            @Override public boolean dispatchKeyEvent(KeyEvent e) {
                int k = e.getKeyCode();
                // a controller's Mode or Menu key closes it as it opened it (unhandled, Mode falls back to HOME); acted on at the key's release, from a press seen here
                if (k == KeyEvent.KEYCODE_BUTTON_MODE || k == KeyEvent.KEYCODE_MENU) {
                    if (e.getAction() == KeyEvent.ACTION_DOWN && e.getRepeatCount() == 0 && st() != null) st().startTracking(e, this);
                    else if (e.getAction() == KeyEvent.ACTION_UP && st() != null && st().isTracking(e) && !e.isCanceled()) close();
                    return true;
                }
                return super.dispatchKeyEvent(e);
            }
        };
        root.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { close(); } });
        root.setFocusable(false);
        // Material 3's modal side sheet: at most 400 dp, its leading corners rounded (16 dp), the low surface container's tone
        float pw = Math.min(400 * dp, pad.getWidth() * 0.52f), r = 16 * dp;
        LinearLayout sheet = new LinearLayout(ui); sheet.setOrientation(LinearLayout.VERTICAL); sheet.setClickable(true);   // a tap on the sheet's own space stays there
        GradientDrawable bg = new GradientDrawable(); bg.setColor(surface); bg.setCornerRadii(new float[] {r, r, 0, 0, 0, 0, r, r});
        sheet.setBackground(bg); sheet.setElevation(px(8)); sheet.setClipToOutline(true);
        sheet.setPadding(0, (int)pad.insT, (int)pad.insR, (int)pad.insB);   // the cutout's safe area (Gamepad.onApplyWindowInsets)
        root.addView(sheet, new FrameLayout.LayoutParams((int)pw, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.END));

        // the header: the title (Title Large) and a close button
        LinearLayout head = new LinearLayout(ui); head.setGravity(Gravity.CENTER_VERTICAL); head.setPadding(px(28), px(8), px(12), px(4)); head.setMinimumHeight(px(64));
        TextView title = text("Menu", 22, onSurface); title.setTypeface(Typeface.create("sans-serif", Typeface.NORMAL));
        head.addView(title, new LinearLayout.LayoutParams(0, -2, 1));
        ImageView x = new ImageView(ui); x.setImageDrawable(new Glyph(Glyph.CLOSE, onSurfVar, dp)); x.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        x.setPadding(px(12), px(12), px(12), px(12)); x.setContentDescription("Close"); x.setFocusable(true); x.setClickable(true);
        x.setBackground(focusRing(24 * dp, Color.TRANSPARENT, true));
        x.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { close(); } });
        head.addView(x, new LinearLayout.LayoutParams(px(48), px(48)));
        sheet.addView(head);

        // Up from the first row and down from the last leave the list for the close button and the foot's buttons at once (a ScrollView's own arrow key there first
        // scrolls what is left of its padding, and that press moved nothing: the next A took the last row)
        ScrollView sv = new ScrollView(ui) {
            @Override public boolean executeKeyEvent(KeyEvent e) {
                int k = e.getKeyCode(), dir = k == KeyEvent.KEYCODE_DPAD_DOWN ? View.FOCUS_DOWN : k == KeyEvent.KEYCODE_DPAD_UP ? View.FOCUS_UP : 0;
                View f = findFocus();
                if (dir != 0 && e.getAction() == KeyEvent.ACTION_DOWN && f != null && android.view.FocusFinder.getInstance().findNextFocus(this, f, dir) == null) {
                    if (getChildCount() > 0) scrollTo(0, dir == View.FOCUS_DOWN ? Math.max(0, getChildAt(0).getHeight() - getHeight()) : 0);
                    return false;   // the window's focus search takes it on
                }
                return super.executeKeyEvent(e);
            }
        };
        sv.setFillViewport(true); sv.setVerticalScrollBarEnabled(true); sv.setClipToPadding(false);
        final LinearLayout list = new LinearLayout(ui); list.setOrientation(LinearLayout.VERTICAL); list.setPadding(px(12), 0, px(12), px(12));
        sv.addView(list, new ScrollView.LayoutParams(-1, -2));
        sheet.addView(sv, new LinearLayout.LayoutParams(-1, 0, 1));

        // ---- Picture: the 3D resolution, the upscaler, the anti-aliasing (a host without one answers -1: no such row) ----
        int u = -1, a = -1; try { u = Gamepad.nativeUpscaler(-1); a = Gamepad.nativeAntialias(-1); } catch (UnsatisfiedLinkError e) {}
        int rows = live(LV_ROWS, -1);
        String[][] sz = rows >= 0 ? sizes(rows) : null;
        if (sz != null || u >= 0 && u < UPS_NAME.length || a >= 0 && a < AA_NAME.length) list.addView(section("Picture"));
        if (sz != null) {
            // the launcher's sizes (Launcher.renderSizes from the profile's DM_RENDER_SIZES), as many as the host takes (front_android.c n_live LV_ROWS_HI), and Dynamic
            // (Launcher.withDynamic, rows 0) where the profile lists the game's levels; the game walks to the size through its own dynamic resolution, a frame or two later
            // (loader.c dm_render_rows_live)
            final int[] rv = new int[sz[0].length]; for (int i = 0; i < rv.length; i++) rv[i] = sz[0][i].equals("dynamic") ? 0 : Integer.parseInt(sz[0][i]);
            int at = 0; for (int i = 0; i < rv.length; i++) if (rv[i] == rows) at = i;
            list.addView(choice("3D resolution", sz[1], sz[2], sz[3], at, new Pick() { public boolean pick(int i) {
                int m = live(LV_ROWS, rv[i]);
                if (m != rv[i]) { Gamepad.nativeLog("[RED] menu: 3D views at " + rv[i] + " rows not taken (the host has " + m + ")"); return false; }
                Gamepad.nativeLog("gamepad: menu: 3D resolution " + (rv[i] == 0 ? "Dynamic" : rv[i] + " rows")); return true; } }));
        }
        if (u >= 0 && u < UPS_NAME.length) list.addView(choice("Upscaler", UPS_NAME, UPS_NAME, UPS_NOTE, u, new Pick() { public boolean pick(int i) {
            int m = -1; try { m = Gamepad.nativeUpscaler(i); } catch (UnsatisfiedLinkError e) {}
            if (m != i) { Gamepad.nativeLog("[RED] menu: upscaler " + UPS_NAME[i] + " not taken (the host has " + m + ")"); return false; }
            Gamepad.nativeLog("gamepad: menu: upscaler " + UPS_NAME[i]); return true; } }));
        int sharp = live(LV_SHARP, -1);   // the network's own sharpening (gfx_vk_upsq.inc vk_sharpness), in tenths of the game's
        if (sharp >= 0) list.addView(slider("Game's sharpening", "Only with its own upscaler", Math.round(sharp / 10f), 10, new Step() { public void step(int i) {
            live(LV_SHARP, i * 10); Gamepad.nativeLog("gamepad: menu: the game's sharpening " + (i * 10) + "%"); } }));
        if (a >= 0 && a < AA_NAME.length) list.addView(choice("Anti-aliasing", AA_NAME, AA_NAME, AA_NOTE, a, new Pick() { public boolean pick(int i) {
            int m = -1; try { m = Gamepad.nativeAntialias(i); } catch (UnsatisfiedLinkError e) {}
            if (m != i) { Gamepad.nativeLog("[RED] menu: anti-aliasing " + AA_NAME[i] + " not taken (the host has " + m + ")"); return false; }
            Gamepad.nativeLog("gamepad: menu: anti-aliasing " + AA_NAME[i]); return true; } }));
        if (u >= 0 || sz != null) { info = text(infoNow = infoLine(), 12, onSurfVar); info.setPadding(px(16), px(4), px(16), px(8)); list.addView(info); }

        // ---- Performance: the overlay, the frame rate, the NPU, the GPU clock, the fast CPU cores ----
        list.addView(section("Performance"));
        final int hm = pad.hudMode < 0 ? 0 : pad.hudMode;
        overlay = new Pick() { public boolean pick(int i) {   // Gamepad.hudSet draws it; the host keeps the choice for panel.txt
            pad.hudSet(act, i); live(LV_HUD, i); Gamepad.nativeLog("gamepad: menu: performance overlay " + HUD_NAME[i]); return true; } };
        list.addView(choice("Performance overlay", HUD_NAME, HUD_NAME, HUD_NOTE, hm, overlay));
        // its background's transparency (Hud.transparency, the launcher's Overlay transparency): drawn at the overlay's next tick; the host keeps it for panel.txt
        list.addView(slider("Overlay transparency", "How much of the game shows through its background", Math.round(Hud.transparency() * 20), 20, new Step() { public void step(int i) {
            Hud.transparency(i / 20f); live(LV_HUD_SEE, i * 5); Gamepad.nativeLog("gamepad: menu: overlay transparency " + (i * 5) + "%"); } }));
        // the frame rate (front_android.c n_frame_rate: 0 unlocked, else fps; -1 a game not on the unlocked frame step, which has no such row) from the rates the refresh
        // the game measures divides (Launcher.fpsChoices, as the launcher's row)
        int rate = -1; float hz = 0;
        try { rate = Gamepad.nativeFrameRate(-1); hz = Gamepad.nativeRefreshHz(); } catch (UnsatisfiedLinkError e) { rate = -1; }
        if (rate >= 0) {
            String[][] fc = Launcher.fpsChoices(hz); int n = fc[0].length, at = -1;
            for (int i = 0; i < n; i++) if (Integer.parseInt(fc[0][i]) == rate) at = i;
            final int[] rates = new int[at < 0 ? n + 1 : n]; final String[] labels = new String[rates.length], notes = new String[rates.length];
            for (int i = 0; i < n; i++) { rates[i] = Integer.parseInt(fc[0][i]); labels[i] = fc[1][i]; }
            if (at < 0) { rates[n] = rate; labels[n] = rate + " fps"; at = n; }   // a rate env.txt set that this screen does not divide evenly: shown as it is
            for (int i = 0; i < rates.length; i++) notes[i] = rates[i] == 0 ? "As fast as the phone runs the game" : "Held at that rate, never faster";
            list.addView(choice("Frame rate", labels, labels, notes, at, new Pick() { public boolean pick(int i) {
                int m = -1; try { m = Gamepad.nativeFrameRate(rates[i]); } catch (UnsatisfiedLinkError e) {}
                if (m != rates[i]) { Gamepad.nativeLog("[RED] menu: frame rate " + rates[i] + " not taken (the host has " + m + ")"); return false; }
                Gamepad.nativeLog("gamepad: menu: frame rate " + (m == 0 ? "unlocked" : m + " fps")); return true; } }));
        }
        int npu = live(LV_NPU, -1), floor = live(LV_GPU_FLOOR, -1), fast = live(LV_FAST_CORES, -1);
        if (npu >= 0) list.addView(liveToggle("Upscaler on the NPU", "Frees GPU time, at every 3D resolution", LV_NPU, npu, "the game's upscaler on the NPU"));
        if (floor >= 0) list.addView(liveToggle("Keep the GPU clock up", "Its highest clock: warmer, more power", LV_GPU_FLOOR, floor, "keep the GPU clock up"));
        if (fast >= 0) list.addView(liveToggle("Fast CPU cores", "Rendering on the fastest cores: more power", LV_FAST_CORES, fast, "fast CPU cores for rendering"));

        // ---- Controls: the controller's face buttons (front_android.c abxy_live: from the next key press) ----
        int abxy = live(LV_ABXY, -1);
        if (abxy >= 0) {
            list.addView(section("Controls"));
            final LinearLayout faces = new LinearLayout(ui); faces.setOrientation(LinearLayout.VERTICAL);   // Custom's four rows, there while it is chosen
            list.addView(choice("Controller face buttons", ABXY_NAME, ABXY_NAME, ABXY_NOTE, Math.min(abxy, 2), new Pick() { public boolean pick(int i) {
                if (!faces(faces, i < 2 ? i : abxy(abxyMap(live(LV_ABXY, -1))))) return false;
                Gamepad.nativeLog("gamepad: menu: controller face buttons " + ABXY_NAME[i].toLowerCase(java.util.Locale.ROOT)); return true; } }));
            list.addView(faces); faceRows(faces, abxy, -1);
        }

        // ---- The game's screen in the launcher (its Save rows, LauncherSaves.java, ask before closing the game: a save is never swapped under a running host) ----
        list.addView(section("Game"));
        list.addView(action("Export or import the save", "On the game's screen in the launcher", new Runnable() { public void run() { close(); pad.toLauncher(true); } }));

        // ---- The actions at the foot of the sheet (Material 3's side sheet: a divider, then its buttons, the main one last): the way back to the launcher, the game
        // going on behind it (Play there comes back to it), and Resume ----
        View div = new View(ui); div.setBackgroundColor(outlineVar); sheet.addView(div, new LinearLayout.LayoutParams(-1, Math.max(1, px(1))));
        LinearLayout foot = new LinearLayout(ui); foot.setOrientation(LinearLayout.VERTICAL); foot.setPadding(px(16), px(12), px(16), px(14));
        foot(foot, false);
        sheet.addView(foot);
        return root;
    }
    // Close game asks in the same place before it ends the game: the running game may hold progress its last save has not. Keep playing has the focus then, so a second press
    // of A does not close it by accident
    void foot(final LinearLayout foot, boolean ask) {
        boolean had = foot.findFocus() != null; foot.removeAllViews();
        if (ask) { TextView t = text("Close the game? Progress since your last save is lost.", 14, onSurface); t.setPadding(px(8), 0, px(8), px(10)); foot.addView(t); }
        View[] b = ask ? new View[] {
            button("Close game", false, new Runnable() { public void run() { close(); pad.quit(); } }),
            button("Keep playing", true, new Runnable() { public void run() { foot(foot, false); } }) } : new View[] {
            button("Close game", false, new Runnable() { public void run() { foot(foot, true); } }),
            button("Launcher", false, new Runnable() { public void run() { close(); pad.toLauncher(); } }),
            button("Resume", true, new Runnable() { public void run() { close(); } }) };
        LinearLayout r = new LinearLayout(ui);   // side by side in equal shares of the sheet's width
        for (int i = 0; i < b.length; i++) { LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, px(46), 1); if (i > 0) lp.leftMargin = px(4); r.addView(b[i], lp); }
        foot.addView(r);
        if (had) b[ask ? 1 : 0].requestFocus();
    }
    // Custom's rows: what each of the controller's buttons does in the game. Setting one gives the button that did it the other's (abxySwap)
    boolean faces(LinearLayout box, int v) {   // -> the host took it
        int m = live(LV_ABXY, v); if (m != v) { Gamepad.nativeLog("[RED] menu: face buttons " + abxyMap(v) + " not taken (the host has " + m + ")"); return false; }
        View f = box.findFocus(); int at = -1; for (int i = 0; i < box.getChildCount(); i++) if (box.getChildAt(i) == f) at = i;
        final LinearLayout b = box; final int now = v, on = at; b.post(new Runnable() { public void run() { if (open) faceRows(b, now, on); } });   // after the row's own change is drawn
        return true;
    }
    void faceRows(final LinearLayout box, int v, int focus) {
        box.removeAllViews(); if (v < 256) return;
        final String map = abxyMap(v); String[] in = new String[4]; for (int i = 0; i < 4; i++) in[i] = "Game's " + FACES.charAt(i);
        for (int i = 0; i < 4; i++) { final int k = i;
            box.addView(choice("Controller's " + FACES.charAt(i), in, in, null, FACES.indexOf(map.charAt(i)), new Pick() { public boolean pick(int to) {
                String m = abxySwap(map, k, FACES.charAt(to)); if (!faces(box, abxy(m))) return false;
                Gamepad.nativeLog("gamepad: menu: controller face buttons " + m); return true; } })); }
        if (focus >= 0 && focus < box.getChildCount()) box.getChildAt(focus).requestFocus();
    }
    // The 3D resolution's sizes: {rows, the drop-down's labels, the value box's (the pixels), the notes (the share and Original)}, the host's range kept; null: none
    String[][] sizes(int now) {
        String env = Gamepad.nativeEnv("DM_RENDER_SIZES"), oh = Gamepad.nativeEnv("DM_OUTPUT_HEIGHT"); if (env == null) return null;
        int out = 1080; try { if (oh != null) out = Integer.parseInt(oh.trim()); } catch (NumberFormatException e) {}
        String[][] sz = Launcher.withDynamic(Launcher.renderSizes(env, out, 2), Gamepad.nativeEnv("DM_RENDER_LEVELS")); if (sz == null) return null;
        int hi = live(LV_ROWS_HI, -1);
        java.util.List<String[]> keep = new java.util.ArrayList<>();
        for (int i = 0; i < sz[0].length; i++) { int r = sz[0][i].equals("dynamic") ? 0 : Integer.parseInt(sz[0][i]); if (r <= hi || r == now) keep.add(new String[] {sz[0][i], sz[1][i]}); }
        if (keep.isEmpty()) return null;
        String[][] o = new String[4][keep.size()];
        for (int i = 0; i < keep.size(); i++) {
            String l = keep.get(i)[1]; int p = l.indexOf(" (");
            o[0][i] = keep.get(i)[0]; o[1][i] = l; o[2][i] = p > 0 ? l.substring(0, p) : l;   // "1440 × 810 (75 %, Original)": the box "1440 × 810"
            String in = p > 0 && l.endsWith(")") ? l.substring(p + 2, l.length() - 1) : null;   // the note "75 % of the output · Original"
            o[3][i] = keep.get(i)[0].equals("dynamic") ? in + ", for the frame rate chosen"   // "Dynamic (480 to 810 rows)": "480 to 810 rows, for the frame rate chosen"
                    : in == null ? null : in.split(",")[0].trim() + " of the output" + (in.contains("Original") ? " · Original" : "");
        }
        return o;
    }

    // ---- Rows: the whole row takes the focus (a highlight that shows from across the room) and the click; its control follows it ----
    interface Pick { boolean pick(int i); }   // -> the choice was taken
    interface Flip { boolean flip(boolean on); }   // -> it was taken
    TextView text(String s, float sp, int color) { TextView t = new TextView(ui); t.setText(s); t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp); t.setTextColor(color); return t; }
    View section(String name) {   // Material 3's list subheader: Title Small in the primary colour
        TextView t = text(name, 14, primary); t.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL)); t.setLetterSpacing(0.007f);
        t.setPadding(px(16), px(18), px(16), px(6)); return t;
    }
    // A focusable surface's background: the focus as the secondary container's tone ringed in the primary colour, a ripple of the on-surface colour when touched
    Drawable focusRing(float radius, int rest, boolean round) {
        GradientDrawable focus = new GradientDrawable(); focus.setCornerRadius(radius); focus.setColor(round ? alpha(onSurface, 0.12f) : secCont); focus.setStroke(px(2), primary);
        StateListDrawable s = new StateListDrawable();
        s.addState(new int[] {android.R.attr.state_focused}, focus);
        GradientDrawable plain = new GradientDrawable(); plain.setCornerRadius(radius); plain.setColor(rest);
        s.addState(new int[] {}, plain);
        GradientDrawable mask = new GradientDrawable(); mask.setCornerRadius(radius); mask.setColor(Color.WHITE);
        return new RippleDrawable(ColorStateList.valueOf(alpha(onSurface, 0.12f)), s, mask);
    }
    // Material 3's list item: the headline (Body Large) over the supporting text (Body Medium), a trailing control; rounded, inset in the sheet
    LinearLayout row(String label, String note) {
        LinearLayout r = new LinearLayout(ui); r.setGravity(Gravity.CENTER_VERTICAL); r.setMinimumHeight(px(note != null ? 72 : 56)); r.setPadding(px(16), px(8), px(12), px(8));
        r.setFocusable(true); r.setClickable(true); r.setBackground(focusRing(16 * dp, Color.TRANSPARENT, false));
        LinearLayout words = new LinearLayout(ui); words.setOrientation(LinearLayout.VERTICAL);
        TextView l = text(label, 16, onSurface); l.setLetterSpacing(0.031f); words.addView(l);
        TextView n = text(note == null ? "" : note, 14, onSurfVar); n.setLetterSpacing(0.018f); n.setVisibility(note == null ? View.GONE : View.VISIBLE); words.addView(n);
        r.addView(words, new LinearLayout.LayoutParams(0, -2, 1));
        r.setTag(n);   // the note, for a choice row's
        if (first == null) first = r;
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = px(2); r.setLayoutParams(lp);
        return r;
    }
    // A drop-down: the choice in use in an outlined box with the drop-down arrow (Material 3's exposed drop-down menu), the choices in a menu under it with a check at
    // the one in use. names: the menu's entries; shown: the box's; notes: under the label, following the choice. A or a tap on the row opens it; left / right step it
    View choice(String label, final String[] names, final String[] shown, final String[] notes, int at, final Pick pick) {
        final LinearLayout r = row(label, notes != null ? notes[at] : null); final TextView note = (TextView)r.getTag();
        final LinearLayout box = new LinearLayout(ui); box.setGravity(Gravity.CENTER_VERTICAL); box.setPadding(px(12), 0, px(4), 0); box.setMinimumHeight(px(40));
        GradientDrawable bb = new GradientDrawable(); bb.setCornerRadius(8 * dp); bb.setStroke(Math.max(1, px(1)), outline); box.setBackground(bb);
        final TextView v = text(shown[at], 14, onSurface); v.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL)); v.setSingleLine(); v.setEllipsize(TextUtils.TruncateAt.END);
        v.setMaxWidth(px(150)); box.addView(v);
        ImageView arrow = new ImageView(ui); arrow.setImageDrawable(new Glyph(Glyph.ARROW, onSurfVar, dp)); box.addView(arrow, new LinearLayout.LayoutParams(px(24), px(24)));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, -2); lp.leftMargin = px(12); r.addView(box, lp);
        final int[] now = {at};
        final Pick take = new Pick() { public boolean pick(int i) {   // a choice from the menu or a step: taken, shown, felt
            if (i == now[0] || i < 0 || i >= names.length) return true;
            if (!pick.pick(i)) return false;
            now[0] = i; v.setText(shown[i]); if (notes != null) note.setText(notes[i]); pad.performHapticFeedback(android.view.HapticFeedbackConstants.KEYBOARD_TAP);
            return true; } };
        r.setOnClickListener(new View.OnClickListener() { public void onClick(View x) { drop(box, names, now[0], take); } });
        r.setOnKeyListener(new View.OnKeyListener() { public boolean onKey(View x, int k, KeyEvent e) {
            if (k != KeyEvent.KEYCODE_DPAD_LEFT && k != KeyEvent.KEYCODE_DPAD_RIGHT) return false;
            if (e.getAction() == KeyEvent.ACTION_DOWN) take.pick(now[0] + (k == KeyEvent.KEYCODE_DPAD_RIGHT ? 1 : -1));
            return true;   // nothing beside the row to move the focus to
        } });
        return r;
    }
    // The menu under the box: Material 3's menu (the high surface container's tone, rounded, 48 dp entries), the entry in use in the secondary container's tone with a
    // check. Opened on the entry in use, which a controller's focus starts on: ListPopupWindow.setSelection, again once the list is laid out with the focus (gaining it
    // with no selection laid out yet, the list selects its first entry: AbsListView.onFocusChanged)
    void drop(View anchor, final String[] names, final int at, final Pick take) {
        final ListPopupWindow lp = new ListPopupWindow(ui);
        lp.setAdapter(new ArrayAdapter<String>(ui, 0, names) {
            @Override public View getView(int i, View cv, ViewGroup parent) {
                boolean in = i == at;
                LinearLayout e = new LinearLayout(ui); e.setGravity(Gravity.CENTER_VERTICAL); e.setMinimumHeight(px(48));
                if (in) { GradientDrawable s = new GradientDrawable(); s.setCornerRadius(8 * dp); s.setColor(secCont); e.setBackground(new InsetDrawable(s, px(4), px(1), px(4), px(1))); }
                e.setPadding(px(16), 0, px(12), 0);   // after the background, whose insets would be the padding
                TextView t = text(names[i], 15, in ? onSecCont : onSurface); t.setLetterSpacing(0.031f); if (in) t.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
                e.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
                ImageView c = new ImageView(ui); if (in) c.setImageDrawable(new Glyph(Glyph.CHECK, onSecCont, dp)); e.addView(c, new LinearLayout.LayoutParams(px(24), px(24)));
                return e;
            }
        });
        GradientDrawable bg = new GradientDrawable(); bg.setCornerRadius(12 * dp); bg.setColor(surfHigh);
        lp.setBackgroundDrawable(bg);
        lp.setAnchorView(anchor); lp.setModal(true); lp.setInputMethodMode(ListPopupWindow.INPUT_METHOD_NOT_NEEDED);
        int w = px(200); for (String n : names) w = Math.max(w, Math.round(text(n, 15, 0).getPaint().measureText(n)) + px(16 + 12 + 24 + 16));
        lp.setWidth(Math.min(Math.max(anchor.getWidth(), w), px(340))); lp.setDropDownGravity(Gravity.END); lp.setVerticalOffset(px(4));
        lp.setOnItemClickListener(new AdapterView.OnItemClickListener() { public void onItemClick(AdapterView<?> p, View v, int i, long id) { lp.dismiss(); take.pick(i); } });
        lp.show();
        final ListView lv = lp.getListView();
        if (lv == null) return;
        lv.setDivider(null); lv.setPadding(0, px(4), 0, px(4)); lv.setClipToPadding(false);
        GradientDrawable sel = new GradientDrawable(); sel.setCornerRadius(8 * dp); sel.setColor(alpha(onSurface, 0.10f)); sel.setStroke(px(2), primary);
        StateListDrawable ss = new StateListDrawable();
        GradientDrawable pr = new GradientDrawable(); pr.setCornerRadius(8 * dp); pr.setColor(alpha(onSurface, 0.12f));
        ss.addState(new int[] {android.R.attr.state_pressed}, new InsetDrawable(pr, px(4), px(1), px(4), px(1)));
        ss.addState(new int[] {android.R.attr.state_focused}, new InsetDrawable(sel, px(4), px(1), px(4), px(1)));
        ss.addState(new int[] {android.R.attr.state_selected}, new InsetDrawable(sel, px(4), px(1), px(4), px(1)));
        ss.addState(new int[] {}, new ColorDrawable(Color.TRANSPARENT));
        lv.setSelector(ss); lv.setDrawSelectorOnTop(true);
        lv.setChoiceMode(ListView.CHOICE_MODE_SINGLE); lp.setSelection(at);
        lv.getRootView().setSystemUiVisibility(IMMERSIVE);
        lv.post(new Runnable() { public void run() { if (lp.isShowing()) lp.setSelection(at); } });   // again once it is laid out with the focus
    }
    // A slider row: Material 3's slider (a SeekBar in the primary colour) of n steps with the value in percent beside it; a controller's left / right on the row steps it
    interface Step { void step(int i); }
    View slider(String label, String note, int at, final int n, final Step step) {
        LinearLayout r = row(label, note);
        final TextView v = text(Math.round(100f * at / n) + "%", 14, onSurface); v.setMinWidth(px(44)); v.setGravity(Gravity.END); v.setFontFeatureSettings("tnum");
        final SeekBar sb = new SeekBar(ui); sb.setMax(n); sb.setProgress(at); sb.setFocusable(false);   // the row has the focus
        sb.setProgressTintList(ColorStateList.valueOf(primary)); sb.setThumbTintList(ColorStateList.valueOf(primary)); sb.setProgressBackgroundTintList(ColorStateList.valueOf(outline));
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar b, int p, boolean user) { v.setText(Math.round(100f * p / n) + "%"); step.step(p); }
            public void onStartTrackingTouch(SeekBar b) {}
            public void onStopTrackingTouch(SeekBar b) {}
        });
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(px(140), -2); lp.leftMargin = px(8); r.addView(sb, lp); r.addView(v);
        r.setOnKeyListener(new View.OnKeyListener() { public boolean onKey(View x, int k, KeyEvent e) {
            if (k != KeyEvent.KEYCODE_DPAD_LEFT && k != KeyEvent.KEYCODE_DPAD_RIGHT) return false;
            if (e.getAction() == KeyEvent.ACTION_DOWN) { int p = Math.max(0, Math.min(n, sb.getProgress() + (k == KeyEvent.KEYCODE_DPAD_RIGHT ? 1 : -1)));
                if (p != sb.getProgress()) { sb.setProgress(p); pad.performHapticFeedback(android.view.HapticFeedbackConstants.KEYBOARD_TAP); } }
            return true;   // nothing beside the row to move the focus to
        } });
        return r;
    }
    // A switch row: Material 3's switch (M3Switch), the row's click turns it; flip says whether the host took it
    View toggle(String label, String note, boolean on, final Flip flip) {
        LinearLayout r = row(label, note);
        final M3Switch sw = new M3Switch(on);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, -2); lp.leftMargin = px(12); r.addView(sw, lp);
        r.setOnClickListener(new View.OnClickListener() { public void onClick(View v) {
            boolean want = !sw.on; if (flip.flip(want)) { sw.set(want); pad.performHapticFeedback(android.view.HapticFeedbackConstants.KEYBOARD_TAP); } } });
        return r;
    }
    View liveToggle(String label, String note, final int what, int now, final String name) {   // one of the host's live switches (front_android.c n_live)
        return toggle(label, note, now > 0, new Flip() { public boolean flip(boolean on) {
            int m = live(what, on ? 1 : 0);
            if (m != (on ? 1 : 0)) { Gamepad.nativeLog("[RED] menu: " + name + " " + (on ? "on" : "off") + " not taken (the host has " + m + ")"); return false; }
            Gamepad.nativeLog("gamepad: menu: " + name + " " + (on ? "on" : "off")); return true; } });
    }
    View action(String label, String note, final Runnable go) {
        LinearLayout r = row(label, note);
        r.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { go.run(); } });
        return r;
    }
    // Material 3's buttons: filled (the primary colour) for the main action, outlined for the other; 40 dp high, fully rounded; the focus a 3 dp ring around it
    View button(String label, boolean filled, final Runnable go) {
        TextView b = text(label, 14, filled ? onPrimary : primary); b.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL)); b.setLetterSpacing(0.007f);
        b.setGravity(Gravity.CENTER); b.setMinHeight(px(46)); b.setPadding(px(12), 0, px(12), 0); b.setFocusable(true); b.setClickable(true);
        b.setSingleLine(); b.setAutoSizeTextTypeUniformWithConfiguration(9, 14, 1, TypedValue.COMPLEX_UNIT_SP);   // a narrow sheet or a large font size: the label shrinks into its share (foot)
        float rr = 20 * dp; int ins = px(3);
        GradientDrawable ring = new GradientDrawable(); ring.setCornerRadius(rr + ins); ring.setStroke(ins, onSurface);
        StateListDrawable s = new StateListDrawable();
        s.addState(new int[] {android.R.attr.state_focused}, new android.graphics.drawable.LayerDrawable(new Drawable[] {ring, new InsetDrawable(face(filled, rr), ins)}));
        s.addState(new int[] {}, new InsetDrawable(face(filled, rr), ins));
        GradientDrawable mask = new GradientDrawable(); mask.setCornerRadius(rr); mask.setColor(Color.WHITE);
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(alpha(filled ? onPrimary : primary, 0.12f)), s, new InsetDrawable(mask, ins)));
        b.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { go.run(); } });
        return b;
    }
    GradientDrawable face(boolean filled, float rr) {
        GradientDrawable c = new GradientDrawable(); c.setCornerRadius(rr);
        if (filled) c.setColor(primary); else { c.setColor(Color.TRANSPARENT); c.setStroke(Math.max(1, px(1)), outline); }
        return c;
    }

    // Material 3's switch: a 52 x 32 dp track, outlined when off with a 16 dp handle in the outline's colour, the primary colour when on with a 24 dp handle; the change
    // slides in 150 ms. The row takes the focus and the click
    final class M3Switch extends View {
        boolean on; float t; ValueAnimator anim; final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        M3Switch(boolean on) { super(ui); this.on = on; t = on ? 1 : 0; setFocusable(false); setClickable(false); setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO); }
        @Override protected void onMeasure(int w, int hh) { setMeasuredDimension(px(52), px(32)); }
        void set(boolean v) {
            if (v == on) return; on = v; if (anim != null) anim.cancel();
            anim = ValueAnimator.ofFloat(t, v ? 1 : 0); anim.setDuration(150); anim.setInterpolator(new DecelerateInterpolator());
            anim.addUpdateListener(new ValueAnimator.AnimatorUpdateListener() { public void onAnimationUpdate(ValueAnimator a) { t = (Float)a.getAnimatedValue(); invalidate(); } });
            anim.start();
        }
        @Override protected void onDraw(Canvas c) {
            float w = 52 * dp, hh = 32 * dp, r = hh / 2;
            p.setStyle(Paint.Style.FILL); p.setColor(mix(surfHighest, primary, t)); c.drawRoundRect(0, 0, w, hh, r, r, p);
            if (t < 1) { p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(2 * dp); p.setColor(alpha(outline, 1 - t)); c.drawRoundRect(dp, dp, w - dp, hh - dp, r - dp, r - dp, p); }
            p.setStyle(Paint.Style.FILL); p.setColor(mix(outline, onPrimary, t));
            c.drawCircle(r + (w - 2 * r) * t, hh / 2, (8 + 4 * t) * dp, p);
        }
    }

    // Material Symbols' close, arrow_drop_down and check, drawn on their 24-unit grid
    static final class Glyph extends Drawable {
        static final int CLOSE = 0, ARROW = 1, CHECK = 2;
        final int kind; final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG); final float dp;
        Glyph(int kind, int color, float dp) {
            this.kind = kind; this.dp = dp; p.setColor(color); p.setStrokeCap(Paint.Cap.ROUND); p.setStrokeJoin(Paint.Join.ROUND);
            p.setStyle(kind == ARROW ? Paint.Style.FILL : Paint.Style.STROKE); p.setStrokeWidth(2 * dp);
        }
        @Override public void draw(Canvas c) {
            Rect b = getBounds(); float s = Math.min(b.width(), b.height()) / 24f, x0 = b.left + (b.width() - 24 * s) / 2, y0 = b.top + (b.height() - 24 * s) / 2;
            Path q = new Path();
            if (kind == CLOSE) { q.moveTo(6, 6); q.lineTo(18, 18); q.moveTo(18, 6); q.lineTo(6, 18); }
            else if (kind == ARROW) { q.moveTo(7, 10); q.lineTo(17, 10); q.lineTo(12, 15); q.close(); }
            else { q.moveTo(5, 12.5f); q.lineTo(9.5f, 17); q.lineTo(19, 7.5f); }
            android.graphics.Matrix m = new android.graphics.Matrix(); m.setScale(s, s); m.postTranslate(x0, y0); q.transform(m);
            c.drawPath(q, p);
        }
        @Override public int getIntrinsicWidth() { return Math.round(24 * dp); }
        @Override public int getIntrinsicHeight() { return Math.round(24 * dp); }
        @Override public void setAlpha(int a) { p.setAlpha(a); }
        @Override public void setColorFilter(ColorFilter f) { p.setColorFilter(f); }
        @Override public int getOpacity() { return PixelFormat.TRANSLUCENT; }
    }
}
