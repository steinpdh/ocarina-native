package org.nxnative.android;

import android.app.NativeActivity;
import android.os.Bundle;
import android.view.View;

// The game's activity: android.app.NativeActivity (the manifest's android.app.lib_name loads nxloader) that also takes the
// system bars off the screen. Theme.NoTitleBar.Fullscreen hides the status bar only, so on a phone with three-button navigation
// (or the gesture bar) Menu, Home and Back sat over the game's own picture and touch controls. Immersive-sticky hides both; the
// bars come back for a swipe from the edge and slide away again, and the touch controls' insets (Gamepad.onApplyWindowInsets)
// then see the whole screen.
public class GameActivity extends NativeActivity {
    // A Snapdragon 8 Gen 2's memory helpers (RamOnline, KeepTop): what they are for was found and measured on that chip's handhelds alone, so no other phone runs them
    static final boolean GEN2 = LauncherNpu.kalama();
    @Override protected void onCreate(Bundle b) {
        base();   // before super.onCreate loads the host, which reads its environment as it starts
        if (GEN2) { RamOnline.hold(this, game()); KeepTop.init(this, game()); }   // the device's offline RAM (PASR) back before the host takes its memory
        super.onCreate(b);
        // A test run's start over adb (Launcher onLock: --ez show_when_locked true): over the lock screen, the screen turned and kept on
        if (getIntent() != null && getIntent().getBooleanExtra("show_when_locked", false)) {
            setShowWhenLocked(true); setTurnScreenOn(true); getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        }
        immersive();
    }
    @Override protected void onResume() {
        super.onResume();
        if (GEN2) { KeepTop.resumed(this, game(), true); RamOnline.hold(this, game()); }
        if (!ran) { ran = true; new android.os.Handler(getMainLooper()).postDelayed(new Runnable() { public void run() { Launcher.skipNote(GameActivity.this).delete(); } }, Launcher.SKIP_OK_MS); }
        GameKeepAlive.start(this);   // from the foreground only (Android 12 and later refuse it from the background)
        LiveSettings.resumed(this, getIntent() != null ? getIntent().getStringExtra("game") : null);   // the launcher's changes since, where the game takes them as it runs
    }
    boolean ran;   // this start's minute has begun (Launcher.skips: a game that ends within it has the launcher stay open at the next one)
    @Override protected void onDestroy() { if (isFinishing()) Launcher.skipNote(this).delete(); super.onDestroy(); }   // closed by the player
    @Override protected void onPause() {
        if (GEN2) { RamOnline.letGo(); KeepTop.resumed(this, game(), false); }   // a suspended game takes no new memory: the firmware may manage its RAM again
        super.onPause();
    }
    // Another screen's activity taking the top place while the game stays resumed (KeepTop: a second screen's home made again by the low-memory killer)
    @Override public void onTopResumedActivityChanged(boolean isTop) { super.onTopResumedActivityChanged(isTop); if (GEN2) KeepTop.topChanged(isTop); }
    @Override public void onTrimMemory(int level) { super.onTrimMemory(level); if (GEN2) KeepTop.trim(level); }
    String game() { return getIntent() != null ? getIntent().getStringExtra("game") : null; }
    @Override public void onWindowFocusChanged(boolean has) {
        super.onWindowFocusChanged(has);
        if (has) immersive();   // the bars return when the app loses focus (the keyboard, a dialog); take them back on return
    }
    // A game the phone prepared from the player's .nup (LauncherPrepare, PackService) reads its files from that .nup in place: RomFS.nup.img in its folder is the
    // index (dm/host/romfs_image.h, DMROMFS2), and the .nup is DM_ROMFS_BASE, a descriptor of the file the player picked (the app holds a persistable grant to it;
    // Android gives no path). Open for the process's life, as the host keeps it; the host refuses another file than the one the index was made from
    void base() {
        String id = getIntent() != null ? getIntent().getStringExtra("game") : null;
        if (id == null || getIntent().getBooleanExtra("selftest", false) || !new java.io.File(PackService.gameDir(this, id), "RomFS.nup.img").isFile()) return;
        String u = PackService.readText(PackService.uriFile(this));
        try {
            android.os.ParcelFileDescriptor p = u == null ? null : getContentResolver().openFileDescriptor(android.net.Uri.parse(u), "r");
            if (p == null) { android.util.Log.w(Launcher.TAG, "game: no .nup to read the game from (pick it again in the launcher)"); return; }
            long len = p.getStatSize(); int fd = p.detachFd();
            android.system.Os.setenv("DM_ROMFS_BASE", "fd:" + fd + ":0:" + len, true);
        } catch (Exception e) { android.util.Log.w(Launcher.TAG, "game: the .nup can't be opened: " + e); }
    }
    void immersive() {
        int f = View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
              | View.SYSTEM_UI_FLAG_LAYOUT_STABLE | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION;
        getWindow().getDecorView().setSystemUiVisibility(f);
    }
}
