package org.nxnative.android;

import android.app.Activity;
import java.io.File;
import java.util.HashMap;
import java.util.Map;

// The launcher's changes reach a game that runs (since 2026-12-16; before, a setting changed in the launcher while the game ran did nothing until a restart).
// Play writes the game folder's launcher.txt and brings the game to the front; GameActivity.onResume then hands the file here. When it differs from the one the game
// last took (its start read it as the host's environment, front_android.c env_file), each setting the game can change as it runs is set through the in-game menu's
// own calls (GameMenu.java): the 3D resolution, the frame rate, the upscaler, the game's own sharpening, the anti-aliasing, the NPU, the GPU clock floor, the fast CPU cores, the performance
// overlay and its transparency, and the controller's face buttons. A key env.txt names stays as env.txt set it (it wins over launcher.txt at a start too). The others (the shadow resolution,
// the language, the GPU driver, the rumble) need a restart, which the launcher offers before it brings the game back (Launcher.resumeOrRestart). Coming back any
// other way (Home, Recents) finds the file unchanged, so the in-game menu's choices since stay
final class LiveSettings {
    // the launcher.txt keys taken as the game runs (Launcher.resumeOrRestart offers a restart for any other that changed)
    static final String[] LIVE = {"DM_RENDER_ROWS", "DM_FPS_CAP", "DM_VK_UPSCALER", "DM_ANTIALIAS", "DM_HUD", "DM_VK_NPU", "DM_VK_GPU_FLOOR", "DM_FAST_CORES", "DM_PAD_ABXY", "DM_FPS_UNLOCK", "DM_HUD_TRANSPARENCY",
        "DM_VK_UPSCALER_GAME_SHARP"};
    static final String[] UPS = {"game", "bicubic", "sgsr", "fsr", "scaleforce", "bilinear"}, AA = {"game", "fxaa"}, HUD = {"0", "fps", "1"};   // front_android.c k_upscalers, k_antialias, k_hud
    static String seen;   // launcher.txt as the game last took it

    static void resumed(Activity a, String id) {
        if (id == null) return;
        File dir = PackService.gameDir(a, id);
        String now = PackService.readText(new File(dir, "launcher.txt"));
        if (now == null) return;
        if (seen == null) { seen = now; return; }   // the first resume: the start took it
        if (now.equals(seen)) return;
        seen = now;
        File ext = a.getExternalFilesDir(null);
        Map<String, String> env = ext != null ? Launcher.readKeys(new File(ext, "env.txt")) : new HashMap<String, String>(), k = Launcher.readKeys(new File(dir, "launcher.txt"));
        StringBuilder later = new StringBuilder();
        for (Map.Entry<String, String> e : k.entrySet()) {
            String key = e.getKey(), v = e.getValue();
            if (env.containsKey(key)) continue;
            int r = take(a, key, v);
            if (r > 0) Gamepad.nativeLog("gamepad: launcher's " + key + "=" + v + " taken as the game runs");
            else if (r < 0) { Gamepad.nativeLog("gamepad: launcher's " + key + "=" + v + " not taken as the game runs: at the next start"); later.append(later.length() > 0 ? ", " : "").append(name(key)); }
        }
        if (later.length() > 0) android.widget.Toast.makeText(a, later + ": at the game's next start", android.widget.Toast.LENGTH_LONG).show();
    }
    // one key: 1 set now, 0 already so (or not a live key), -1 the game can't take it as it runs
    static int take(Activity a, String key, String v) {
        try {
            switch (key) {
                case "DM_RENDER_ROWS": return set(GameMenu.LV_ROWS, "dynamic".equals(v) ? 0 : num(v));
                case "DM_FPS_CAP": { int want = num(v), cur = Gamepad.nativeFrameRate(-1); if (want < 0 || cur < 0) return -1; return cur == want ? 0 : Gamepad.nativeFrameRate(want) == want ? 1 : -1; }
                case "DM_VK_UPSCALER": { int want = indexOf(UPS, v), cur = Gamepad.nativeUpscaler(-1); if (want < 0 || cur < 0) return -1; return cur == want ? 0 : Gamepad.nativeUpscaler(want) == want ? 1 : -1; }
                case "DM_ANTIALIAS": { int want = indexOf(AA, v), cur = Gamepad.nativeAntialias(-1); if (want < 0 || cur < 0) return -1; return cur == want ? 0 : Gamepad.nativeAntialias(want) == want ? 1 : -1; }
                case "DM_VK_NPU": return set(GameMenu.LV_NPU, "npu".equals(v) ? 1 : 0);
                case "DM_VK_GPU_FLOOR": return set(GameMenu.LV_GPU_FLOOR, "0".equals(v) ? 0 : 1);
                case "DM_FAST_CORES": return set(GameMenu.LV_FAST_CORES, "1".equals(v) ? 1 : 0);
                case "DM_PAD_ABXY": return set(GameMenu.LV_ABXY, GameMenu.abxy(v));
                case "DM_VK_UPSCALER_GAME_SHARP": try { return set(GameMenu.LV_SHARP, Math.round(100 * Math.max(0, Math.min(1, Float.parseFloat(v.trim()))))); } catch (NumberFormatException e) { return -1; }
                case "DM_HUD": {
                    int want = indexOf(HUD, v); Gamepad g = Gamepad.view;
                    if (want < 0 || g == null) return -1;
                    if (g.hudMode == want) return 0;
                    g.hudSet(a, want); Gamepad.nativeLive(GameMenu.LV_HUD, want); return 1;
                }
                case "DM_HUD_TRANSPARENCY": {   // Hud.java draws it; the host keeps it for panel.txt
                    float t; try { t = Math.max(0, Math.min(1, Float.parseFloat(v.trim()))); } catch (Exception e) { return -1; }
                    if (Math.abs(Hud.transparency() - t) < 0.005f) return 0;
                    Hud.transparency(t); Gamepad.nativeLive(GameMenu.LV_HUD_SEE, Math.round(t * 100)); return 1;
                }
                default: return 0;
            }
        } catch (UnsatisfiedLinkError e) { return -1; }
    }
    static int set(int what, int want) {
        if (want < 0) return -1;
        int cur = Gamepad.nativeLive(what, -1);
        if (cur < 0) return -1;
        return cur == want ? 0 : Gamepad.nativeLive(what, want) == want ? 1 : -1;
    }
    static int num(String v) { try { return Integer.parseInt(v.trim()); } catch (Exception e) { return -1; } }
    static int indexOf(String[] a, String v) { for (int i = 0; i < a.length; i++) if (a[i].equals(v)) return i; return -1; }
    static String name(String key) {
        switch (key) {
            case "DM_RENDER_ROWS": return "3D resolution"; case "DM_FPS_CAP": return "Frame rate"; case "DM_VK_UPSCALER": return "Upscaler";
            case "DM_ANTIALIAS": return "Anti-aliasing"; case "DM_HUD": return "Performance overlay"; case "DM_VK_NPU": return "Upscaler on the NPU";
            case "DM_VK_GPU_FLOOR": return "Keep the GPU clock up"; case "DM_FAST_CORES": return "Fast CPU cores"; case "DM_PAD_ABXY": return "Controller face buttons";
            case "DM_HUD_TRANSPARENCY": return "Overlay transparency"; case "DM_VK_UPSCALER_GAME_SHARP": return "Game's sharpening";
            default: return key;
        }
    }
}
