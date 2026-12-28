package org.nxnative.android;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.os.BatteryManager;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.nxnative.android.hud.FrameStats;
import org.nxnative.android.hud.SocTemp;

/**
 * The performance overlay (DM_HUD=1, the settings screen's and the in-game menu's Performance overlay): a table in the top-left corner (the menu slides in from the
 * right; until 2026-12-13 the top right), laid out as peanuts-native's overlay table
 * (dev.peanuts.overlay.Hud): FPS large, a bar graph of the newest frames coloured against the window's median (green up to 115 % of it, red from twice it), the 1% low,
 * the frame time, the GPU's time a frame and its clock, the NPU's time a run and its share of the time (only while the game's upscaler runs there), the main CPU cluster's clock cap, the SoC's hottest CPU / GPU zone (SocTemp, from peanuts-native), the battery, the
 * game's memory and the phone's, the Vulkan driver's vendor and, under it, its version. Drawn twice a second into a bitmap on the UI thread and handed to the host (Gamepad.nativeHudSet), whose present blends
 * it over each image it shows (front_android.c hud_draw; its background as transparent as DM_HUD_TRANSPARENCY), as peanuts-native puts its overlay into the picture: an Android view over the game made the app's window draw a new buffer at every change and
 * the compositor take a second changing layer, which cost a GPU-bound game frames (peanuts-native issue #34). Each reading that needs a file or a system call is made on
 * a thread of its own every 2 s; the UI thread formats the last ones. DM_HUD=fps (FPS): the frame rate alone, the first row, in a block of its own size (it replaced
 * the frame-rate counter Gamepad drew in its own view, DM_SHOW_FPS).
 */
final class Hud {
    static final int GREEN = 0xFF4CAF50, YELLOW = 0xFFFFC107, RED = 0xFFF44336, WHITE = 0xFFEEEEEE, GREY = 0xFF9E9E9E, BG = 0x101418;
    // The background's transparency (DM_HUD_TRANSPARENCY, the settings screen's and the in-game menu's Overlay transparency: 0 a solid block, 1 the text and graph
    // alone over the game), blended over the picture by the host (front_android.c hud_draw). Before 2026-12-16 the block was copied over black: solid
    static volatile float see = -1;
    static float transparency() { if (see < 0) { float t = 0; try { t = Float.parseFloat(Gamepad.nativeEnv("DM_HUD_TRANSPARENCY")); } catch (Exception e) {} see = Math.max(0, Math.min(1, t)); } return see; }
    static void transparency(float t) { see = Math.max(0, Math.min(1, t)); }   // the menu's or the launcher's change: drawn at the next tick (show's key holds it)
    static int bg() { return Math.round(255 * (1 - transparency())) << 24 | BG; }
    static final int[] LEVEL = {GREEN, YELLOW, RED};
    static final int BARS = 48, SOC_HOT = 80;   // the graph's newest frames; °C from which TEMP is red (peanuts-native SocTemp.HOT)
    static final double GIB = 1024.0 * 1024 * 1024;

    private final Activity act;
    private final float dp;
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG), label = new Paint(Paint.ANTI_ALIAS_FLAG), big = new Paint(Paint.ANTI_ALIAS_FLAG), fill = new Paint();
    private final float[] ft = new float[512], npu = new float[2];   // npu: the NPU's row (Gamepad.nativeNpu)
    private long frames0, at0;
    private float fps = Float.NaN;
    private Bitmap bm; private Canvas canvas; private ByteBuffer px;
    private String lastKey;
    private String[] driver;   // the Vulkan driver that runs: its vendor and its version (Gamepad.nativeDriver), once the device is made

    // readings made every 2 s on their own thread (files and system calls), read here as they last were
    private static ExecutorService slow;
    private volatile long rss = -1, memTotal, memAvail, gpuHz = -1, capKHz = -1, maxKHz = -1;
    private volatile boolean memLow;
    private volatile int batLevel = -1; private volatile float batTemp = Float.NaN;
    private long slowAt;
    private String mainCluster;   // the cpufreq policy with the most cores (the game's threads run there), found once

    static final int PREP = 0, FPS = 1, FULL = 2;   // the preparing row alone (the overlay off: Gamepad ticks it while the start-up list runs); the frame rate; all of it
    private final int kind;
    Hud(Activity a, int kind) {
        this.kind = kind;
        act = a; dp = a.getResources().getDisplayMetrics().density;
        Typeface mono = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL), monoBold = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD);
        text.setTypeface(mono); text.setTextSize(11 * dp); text.setColor(WHITE);
        label.setTypeface(monoBold); label.setTextSize(11 * dp);
        big.setTypeface(monoBold); big.setTextSize(17 * dp); big.setColor(WHITE);
    }

    private static long readLong(String path) {
        try { return Long.parseLong(new String(Files.readAllBytes(new File(path).toPath()), StandardCharsets.US_ASCII).trim()); }
        catch (Exception e) { return -1; }
    }
    private static long vmRss() {   // this process's resident set (the game and the host run in it), bytes
        try { for (String l : new String(Files.readAllBytes(new File("/proc/self/status").toPath()), StandardCharsets.US_ASCII).split("\n"))
                  if (l.startsWith("VmRSS:")) return Long.parseLong(l.replaceAll("[^0-9]", "")) * 1024; }
        catch (Exception e) { /* none */ }
        return -1;
    }
    private void findCluster() {
        File[] ps = new File("/sys/devices/system/cpu/cpufreq").listFiles();
        int best = -1;
        if (ps != null) for (File p : ps) {
            if (!p.getName().startsWith("policy")) continue;
            int cores = 1;
            try { cores = new String(Files.readAllBytes(new File(p, "related_cpus").toPath()), StandardCharsets.US_ASCII).trim().split("\\s+").length; } catch (Exception e) { /* one */ }
            if (cores > best) { best = cores; mainCluster = p.getPath(); }
        }
        if (mainCluster == null) mainCluster = "";
    }
    private void readSlow() {   // on the readings' thread
        rss = vmRss();
        ActivityManager am = (ActivityManager) act.getSystemService(Context.ACTIVITY_SERVICE);
        if (am != null) { ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo(); am.getMemoryInfo(mi); memTotal = mi.totalMem; memAvail = mi.availMem; memLow = mi.lowMemory; }
        gpuHz = readLong("/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq");   // Qualcomm's kernel GPU driver; -1 where it is not or the app may not read it
        if (mainCluster == null) findCluster();
        if (!mainCluster.isEmpty()) { capKHz = readLong(mainCluster + "/scaling_cur_freq"); maxKHz = readLong(mainCluster + "/cpuinfo_max_freq"); }
        Intent b = act.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));   // the sticky broadcast: no receiver is registered
        if (b != null) {
            int l = b.getIntExtra(BatteryManager.EXTRA_LEVEL, -1), s = b.getIntExtra(BatteryManager.EXTRA_SCALE, 100), t = b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
            batLevel = l >= 0 && s > 0 ? l * 100 / s : -1; batTemp = t != Integer.MIN_VALUE ? t / 10f : Float.NaN;
        }
    }
    private void askSlow() {
        long now = SystemClock.elapsedRealtime(); if (now - slowAt < 2000 && slowAt != 0) return; slowAt = now;
        synchronized (Hud.class) { if (slow == null) slow = Executors.newSingleThreadExecutor(new java.util.concurrent.ThreadFactory() {   // (no lambdas: the APK's javac has no LambdaMetafactory)
            public Thread newThread(Runnable r) { Thread t = new Thread(r, "hud-read"); t.setDaemon(true); return t; } }); }
        slow.execute(new Runnable() { public void run() { readSlow(); } });
    }

    private static final class Row { final String label, value; final int color; final boolean big; final float[] bars; final float target;
        Row(String l, String v, int c) { this(l, v, c, false, null, 0); }
        Row(String l, String v, int c, boolean b, float[] bars, float target) { label = l; value = v; color = c; big = b; this.bars = bars; this.target = target; } }

    /** The start-up list's row (Gamepad.nativePrewarm): the pipelines the host makes ahead of play, so a scene seen before (and the game's compute) does not stop to compile
     *  them; null when it is not running */
    private static Row prepRow() {
        long p = Gamepad.nativePrewarm(); if (p < 0) return null;
        int done = (int) (p >>> 32), total = (int) (p & 0xffffffffL); if (total <= 0) return null;
        float[] bar = {Math.min(1f, done / (float) total)};
        return new Row("PREP", String.format(Locale.ROOT, "%d%% %d/%d", done * 100L / total, done, total), YELLOW, false, bar, -1);
    }
    /** Twice a second (Gamepad's counter tick): the readings, the table, and the block handed to the present when it changed; false: the preparing row alone is done */
    boolean tick() {
        if (kind == PREP) {
            Row r = prepRow();
            if (r == null) { if (Gamepad.nativePrewarm() == -1) { off(); return false; } return true; }   // not started yet: wait
            List<Row> rows = new ArrayList<>(); rows.add(r);
            String k = r.value; if (!k.equals(lastKey)) { lastKey = k; draw(rows); }
            return true;
        }
        if (kind == FULL) askSlow();
        long n = Gamepad.nativeFrames(), t = SystemClock.elapsedRealtime();
        if (at0 != 0 && t > at0) fps = (n - frames0) * 1000f / (t - at0);
        frames0 = n; at0 = t;
        List<Row> rows = new ArrayList<>();
        rows.add(new Row("FPS", Float.isNaN(fps) ? "--" : String.format(Locale.ROOT, "%.0f", fps), FrameStats.LABEL_FPS, true, null, 0));
        if (kind == FPS) { Row prep = prepRow(); if (prep != null) rows.add(prep); return show(rows); }
        int nf = Gamepad.nativeFrameTimes(ft);
        float target = nf >= 10 ? FrameStats.median(ft, nf) : Float.NaN, low = FrameStats.onePercentLowFps(ft, nf), gpu = Gamepad.nativeGpuMs();
        if (nf >= 10) {
            float[] bars = new float[Math.min(BARS, nf)]; System.arraycopy(ft, nf - bars.length, bars, 0, bars.length);
            rows.add(new Row("", "", 0, false, bars, target));
            rows.add(new Row("1%L", Float.isNaN(low) ? "--" : String.format(Locale.ROOT, "%.0f", low), FrameStats.LABEL_FPS));
            rows.add(new Row("FT", String.format(Locale.ROOT, "%.1f ms", target), FrameStats.LABEL_FPS));
        }
        if (gpu >= 0) rows.add(new Row("GPU", String.format(Locale.ROOT, "%.1f ms", gpu), FrameStats.LABEL_GPU));
        if (gpuHz > 0) rows.add(new Row("GPU", String.format(Locale.ROOT, "%d MHz", gpuHz / 1000000), FrameStats.LABEL_GPU));
        if (Gamepad.nativeNpu(npu) > 0) rows.add(new Row("NPU", String.format(Locale.ROOT, "%.1f ms %.0f%%", npu[0], npu[1]), FrameStats.LABEL_NPU));   // only while it works
        if (capKHz > 0 && maxKHz > 0) rows.add(new Row("CPU", String.format(Locale.ROOT, "%.2f GHz", capKHz / 1e6), FrameStats.LABEL_CPU));
        int soc = SocTemp.celsius();
        if (soc != SocTemp.NONE) rows.add(new Row("TEMP", soc + "°", FrameStats.LABEL_SOC));
        if (batLevel >= 0) rows.add(new Row("BAT", (Float.isNaN(batTemp) ? "" : String.format(Locale.ROOT, "%.0f° ", batTemp)) + batLevel + "%", FrameStats.LABEL_SOC));
        if (rss >= 0) rows.add(new Row("GAME", String.format(Locale.ROOT, "%.1fG", rss / GIB), FrameStats.LABEL_MEM));
        if (memTotal > 0) rows.add(new Row("RAM", String.format(Locale.ROOT, "%.1f/%.1fG", (memTotal - memAvail) / GIB, memTotal / GIB) + (memLow ? " low" : ""), FrameStats.LABEL_MEM));
        if (driver == null) { String d = Gamepad.nativeDriver(); if (d != null) driver = d.split("\n", 2); }
        if (driver != null) { rows.add(new Row("DRV", driver[0], GREY)); if (driver.length > 1) rows.add(new Row("", driver[1], GREY)); }   // two lines: the vendor, the version
        Row prep = prepRow(); if (prep != null) rows.add(prep);
        return show(rows);
    }
    private boolean show(List<Row> rows) {   // drawn and handed over when the rows changed
        StringBuilder key = new StringBuilder();
        key.append(bg()).append(';');   // a new transparency draws it again
        for (Row r : rows) { key.append(r.label).append('=').append(r.value).append(';'); if (r.bars != null) for (float b : r.bars) key.append(FrameStats.level(b, r.target)); }
        String k = key.toString();
        if (k.equals(lastKey)) return true;
        lastKey = k;
        draw(rows);
        return true;
    }

    private void draw(List<Row> rows) {
        float pad = 6 * dp, lw = label.measureText("GAME") + 6 * dp, vw = 0, lh = text.getFontSpacing(), bh = big.getFontSpacing();
        for (Row r : rows) if (r.bars == null || r.target < 0) vw = Math.max(vw, (r.big ? big : text).measureText(r.value));
        boolean graph = false; for (Row r : rows) graph |= r.bars != null && r.target >= 0;
        if (graph) vw = Math.max(vw, BARS * 1.5f * dp - lw);   // the frames' graph wide enough for its bars
        float h = pad * 2; for (Row r : rows) h += r.big ? bh : r.bars != null && r.target < 0 ? lh + 7 * dp : r.bars != null ? lh * 1.4f : lh;
        int w = (int) Math.ceil(pad * 2 + lw + vw), hh = (int) Math.ceil(h);
        if (bm == null || bm.getWidth() < w || bm.getHeight() < hh) {
            bm = Bitmap.createBitmap(w + 16, hh + 16, Bitmap.Config.ARGB_8888); canvas = new Canvas(bm); px = ByteBuffer.allocateDirect(bm.getByteCount());
        }
        bm.eraseColor(Color.TRANSPARENT);
        fill.setColor(bg()); canvas.drawRoundRect(new RectF(0, 0, w, hh), 6 * dp, 6 * dp, fill);
        // with the background see-through, a soft dark halo keeps the words readable over a bright sky; none on the solid block (it would not show)
        for (Paint p : new Paint[] {text, label, big}) if (transparency() > 0) p.setShadowLayer(1.5f * dp, 0, 0, 0xFF000000); else p.clearShadowLayer();
        float y = pad;
        for (Row r : rows) {
            if (r.bars != null && r.target < 0) {   // a progress row: its label and value, and under them a bar across the block, the done share filled
                Paint vp = text; float base = y + lh - text.descent();
                label.setColor(r.color); canvas.drawText(r.label, pad, base, label); canvas.drawText(r.value, w - pad - vp.measureText(r.value), base, vp);
                y += lh; float bh2 = 3 * dp;
                fill.setColor(0xFF333840); canvas.drawRect(pad, y + dp, w - pad, y + dp + bh2, fill);
                fill.setColor(r.color); canvas.drawRect(pad, y + dp, pad + (w - 2 * pad) * r.bars[0], y + dp + bh2, fill);
                y += bh2 + 3 * dp; continue;
            }
            if (r.bars != null) {   // the frames' bars, coloured by their level against the window's median, scaled to twice the median
                float gh = lh * 1.2f, x0 = pad, step = (w - 2 * pad) / BARS, top = r.target * 2;
                for (int i = 0; i < r.bars.length; i++) {
                    float v = Math.min(r.bars[i], top), bar = Math.max(1 * dp, gh * v / top);
                    fill.setColor(LEVEL[FrameStats.level(r.bars[i], r.target)]);
                    float x = x0 + (BARS - r.bars.length + i) * step; canvas.drawRect(x, y + gh - bar, x + step * 0.7f, y + gh, fill);
                }
                y += lh * 1.4f; continue;
            }
            Paint vp = r.big ? big : text; float rh = r.big ? bh : lh, base = y + rh - (r.big ? big : text).descent();
            label.setColor(r.color); canvas.drawText(r.label, pad, base, label);
            canvas.drawText(r.value, w - pad - vp.measureText(r.value), base, vp);
            y += rh;
        }
        px.rewind(); bm.copyPixelsToBuffer(px);   // premultiplied RGBA, as the present blends it over the picture (front_android.c hud_draw)
        Gamepad.nativeHudSet(px, w, hh, bm.getRowBytes());
    }

    /** Off: the present draws no block (an empty one) */
    static void off() { Gamepad.nativeHudSet(null, 0, 0, 0); }
}
