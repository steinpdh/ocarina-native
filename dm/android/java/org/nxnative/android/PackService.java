package org.nxnative.android;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.content.res.AssetManager;
import android.net.Uri;
import android.os.Build;
import android.os.IBinder;
import android.os.ParcelFileDescriptor;
import android.util.Log;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

// The Prepare (LauncherPrepare.java), in a process of its own (":pack" in the manifest): python.org's Python, embedded through libocn_pack.so
// (dm/android/ondevice/pack/pack_jni.c), runs dm/android/tools/phone_pack.py prepare on the player's .nup. It is a foreground service, so Android keeps it while the
// player uses the phone (the whole game takes about 40 minutes on an Odin 3), and its notification says where it is. Python starts once a process, so the process
// ends when the run does, and when the player pauses it (stopService: onDestroy). phone_pack.py stamps each step it finishes, and the shader step keeps every shader it
// made, so the next start goes on from there.
//   First, and after an app update: assets/pack/python.zip and tools.zip unpacked into <files>/pack/python and <files>/pack/tools, the fonts copied to
//   <files>/pack/fonts (assets/pack/version.txt, kept in <files>/pack/version.txt, says which are there). dm/android/ondevice/stage_pack.py makes them.
//   The .nup: the document the player picked (LauncherPrepare: a persistable grant; its URI in <files>/prepare/nup.uri), opened here and handed to Python as
//   fd:<descriptor>: Android's file picker gives the app no path.
//   What it makes: <files>/prepare/<title ID> (the steps' stamps, the shaders before they are packed), <external files>/prepare/<title ID> (status.json and
//   prepare.log, which adb and the player can read) and the launcher's game folder, <external files>/games/<title ID>, which the launcher lists once its code is
//   there (Launcher.scan).
public class PackService extends Service {
    static final String TAG = Launcher.TAG, CHANNEL = "prepare";
    static final int ID = 2;
    static native int python(String[] vars, String[] args, String log);

    static boolean running;   // in this process: one run a process

    static File work(Context c, String id) { return new File(new File(c.getFilesDir(), "prepare"), id.toUpperCase(Locale.ROOT)); }
    static File report(Context c, String id) {   // status.json and prepare.log, where adb and the player can read them: <external files>/prepare/<title ID>
        File ext = c.getExternalFilesDir(null); if (ext == null) ext = c.getFilesDir();
        return new File(new File(ext, "prepare"), id.toUpperCase(Locale.ROOT));
    }
    // A notification's status bar icon: the one-colour ocarina of the app's icon (apk/res mipmap-*/ic_launcher_mono.png; the status bar draws only a small icon's
    // alpha, so the full-colour icon would be a blank shape), else the system's fallback in a build with another icon (build_apk.py --icon)
    static int statusIcon(Context c, int fallback) {
        int id = c.getResources().getIdentifier("ic_launcher_mono", "mipmap", c.getPackageName());
        return id != 0 ? id : fallback;
    }
    static File packDir(Context c) { return new File(c.getFilesDir(), "pack"); }   // the packing tools, unpacked (unpack)
    static File uriFile(Context c) { return new File(new File(c.getFilesDir(), "prepare"), "nup.uri"); }
    static File gameDir(Context c, String id) {
        File ext = c.getExternalFilesDir(null); if (ext == null) ext = c.getFilesDir();
        return new File(new File(ext, "games"), id.toUpperCase(Locale.ROOT));
    }

    // From the launcher: start (or go on with) the Prepare of game id
    static void start(Context c, String id) {
        Intent i = new Intent(c, PackService.class).putExtra("game", id);
        c.startForegroundService(i);
    }
    static void pause(Context c) { c.stopService(new Intent(c, PackService.class)); }
    static boolean running(Context c) {   // the :pack process is there (its service ends it when the run does)
        android.app.ActivityManager am = c.getSystemService(android.app.ActivityManager.class);
        List<android.app.ActivityManager.RunningAppProcessInfo> ps = am == null ? null : am.getRunningAppProcesses();
        if (ps != null) for (android.app.ActivityManager.RunningAppProcessInfo p : ps) if (p.processName.equals(c.getPackageName() + ":pack")) return true;
        return false;
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        final String id = intent != null ? intent.getStringExtra("game") : null;
        if (id == null) { stopSelf(); return START_NOT_STICKY; }   // Android's restart of a run it ended: the launcher starts it again on the player's word
        try {
            NotificationManager nm = getSystemService(NotificationManager.class);
            if (nm != null && nm.getNotificationChannel(CHANNEL) == null) {
                NotificationChannel ch = new NotificationChannel(CHANNEL, "Preparing a game", NotificationManager.IMPORTANCE_LOW);
                ch.setShowBadge(false); nm.createNotificationChannel(ch);
            }
            Notification n = note("Preparing the game", "Starting", 0, 0);
            if (Build.VERSION.SDK_INT >= 34) startForeground(ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
            else startForeground(ID, n);
        } catch (RuntimeException e) { Log.w(TAG, "prepare: could not go to the foreground: " + e); }
        if (running) return START_NOT_STICKY;
        running = true;
        new Thread(new Runnable() { public void run() { prepare(id); } }, "prepare").start();
        new Thread(new Runnable() { public void run() { watch(id); } }, "prepare-note").start();
        return START_NOT_STICKY;
    }

    @Override public void onDestroy() {   // paused by the player, or the run is over: Python can't be stopped in its process, and can't start twice in one
        super.onDestroy();
        android.os.Process.killProcess(android.os.Process.myPid());
    }

    @Override public IBinder onBind(Intent intent) { return null; }

    Notification note(String title, String text, long done, long total) {
        Intent open = new Intent(this, Launcher.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        Notification.Builder b = new Notification.Builder(this, CHANNEL)
            .setSmallIcon(statusIcon(this, android.R.drawable.stat_sys_download))
            .setContentTitle(title).setContentText(text).setOngoing(true).setOnlyAlertOnce(true)
            .setContentIntent(PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT));
        if (total > 0) b.setProgress(1000, (int) (1000L * done / total), false);
        return b.build();
    }

    // The notification follows status.json (phone_pack.py Status) twice a second
    void watch(String id) {
        File st = new File(report(this, id), "status.json");
        NotificationManager nm = getSystemService(NotificationManager.class);
        long seen = 0;
        while (true) {
            try { Thread.sleep(500); } catch (InterruptedException e) { return; }
            if (nm == null || st.lastModified() == seen) continue;
            seen = st.lastModified();
            LauncherPrepare.Status s = LauncherPrepare.Status.read(st);
            if (s == null || !"running".equals(s.state)) continue;
            nm.notify(ID, note("Preparing the game · step " + s.index + " of " + s.steps, s.name + (s.total > 0 ? " · " + s.amount() : ""), s.done, s.total));
        }
    }

    void prepare(String id) {
        File work = work(this, id), rep = report(this, id); work.mkdirs(); rep.mkdirs();
        File log = new File(rep, "prepare.log");
        String why = null;
        try {
            File pack = packDir(this);
            unpack(pack);
            String uri = readText(uriFile(this));
            if (uri == null) throw new IOException("no game file picked");
            ParcelFileDescriptor pfd;
            try { pfd = getContentResolver().openFileDescriptor(Uri.parse(uri.trim()), "r"); }
            catch (Exception e) { throw new IOException("The game file you picked can't be opened any more (moved, deleted, or the card taken out): pick it again. " + e.getMessage()); }
            if (pfd == null) throw new IOException("The game file you picked can't be opened: pick it again");
            int fd = pfd.detachFd();   // open for the process's life: Python maps it, and the process ends with the run
            String libs = getApplicationInfo().nativeLibraryDir, tools = new File(pack, "tools").getPath();
            File tmp = new File(pack, "tmp"); tmp.mkdirs();
            List<String> vars = new ArrayList<>();
            vars.add("PYTHONHOME=" + new File(pack, "python").getPath());
            vars.add("PYTHONPATH=" + tools + "/dm/android/ondevice/py:" + tools + "/site");
            vars.add("PYTHONMALLOC=mimalloc");   // Scudo's 256 MB a size class runs out in the rewrite of the game's main (phone_pack.py)
            vars.add("PYTHONUTF8=1");
            vars.add("TMPDIR=" + tmp.getPath());
            vars.add("HOME=" + pack.getPath());
            vars.add("DM_GAME=" + id.toUpperCase(Locale.ROOT));
            vars.add("LIBCAPSTONE_PATH=" + libs);
            vars.add("OCN_UNPACK_LIB=" + libs + "/libocn_unpack.so");
            vars.add("SPIRV_LIB=" + libs + "/libocn_spirv.so");
            if (LauncherNpu.kalama()) vars.add("OCN_STEADY_WRITES=1");   // the low-memory killer ended the Prepare on the Odin 2 Portal (phone_pack.py Steady)
            String[] args = {"python3", tools + "/dm/android/tools/phone_pack.py", "prepare", "fd:" + fd, work.getPath(), gameDir(this, id).getPath(),
                             "--xlate", libs + "/libdmsh_xlate.so", "--fonts", new File(pack, "fonts").getPath(), "--report", rep.getPath()};
            System.loadLibrary("ocn_pack");
            Log.i(TAG, "prepare: " + id + " from " + uri.trim());
            int code = python(vars.toArray(new String[0]), args, log.getPath());
            Log.i(TAG, "prepare: Python ended with " + code);
            if (code != 0) {
                LauncherPrepare.Status s = LauncherPrepare.Status.read(new File(rep, "status.json"));
                if (s == null || !"failed".equals(s.state)) why = "The Prepare stopped (" + code + "): its log is " + log.getPath();
            }
        } catch (Throwable e) {
            why = e.getMessage() != null ? e.getMessage() : e.toString();
            Log.w(TAG, "prepare: " + e);
        }
        if (why != null) LauncherPrepare.Status.fail(new File(rep, "status.json"), why);
        // The end, for a player who left the screen: the running notification goes with the service, this one stays until it is tapped
        LauncherPrepare.Status end = LauncherPrepare.Status.read(new File(rep, "status.json"));
        NotificationManager nm = getSystemService(NotificationManager.class);
        if (nm != null && end != null && ("done".equals(end.state) || "failed".equals(end.state))) {
            Notification n = note("done".equals(end.state) ? "Your game is ready" : "The Prepare stopped",
                                  "done".equals(end.state) ? "Tap to play" : end.error, 0, 0);
            n.flags = (n.flags & ~Notification.FLAG_ONGOING_EVENT) | Notification.FLAG_AUTO_CANCEL;
            nm.notify(ID + 1, n);
        }
        stopSelf();   // onDestroy ends the process
    }

    // assets/pack → <files>/pack, unless version.txt says it is there already
    void unpack(File pack) throws IOException {
        AssetManager am = getAssets();
        String want = readAsset(am, "pack/version.txt");
        if (want == null) throw new IOException("this app was built without its packing tools (assets/pack)");
        if (want.equals(readText(new File(pack, "version.txt")))) return;
        new File(pack, "version.txt").delete();
        for (String z : new String[] {"python", "tools"}) {
            File dst = new File(pack, z); Launcher.deleteTree(dst); dst.mkdirs();
            unzip(am.open("pack/" + z + ".zip"), dst);
        }
        File fonts = new File(pack, "fonts"); Launcher.deleteTree(fonts); fonts.mkdirs();
        String[] fs = am.list("pack/fonts");
        if (fs != null) for (String f : fs) try (InputStream in = am.open("pack/fonts/" + f); OutputStream o = new FileOutputStream(new File(fonts, f))) { copy(in, o); }
        try (OutputStream o = new FileOutputStream(new File(pack, "version.txt"))) { o.write(want.getBytes(StandardCharsets.UTF_8)); }
    }

    static void unzip(InputStream in, File dst) throws IOException {
        String root = dst.getCanonicalPath() + File.separator;
        try (ZipInputStream z = new ZipInputStream(in)) {
            for (ZipEntry e; (e = z.getNextEntry()) != null; ) {
                File f = new File(dst, e.getName());
                if (!f.getCanonicalPath().startsWith(root)) throw new IOException("an entry outside its folder: " + e.getName());
                if (e.isDirectory()) { f.mkdirs(); continue; }
                f.getParentFile().mkdirs();
                try (OutputStream o = new FileOutputStream(f)) { copy(z, o); }
            }
        }
    }
    static void copy(InputStream in, OutputStream o) throws IOException { byte[] b = new byte[1 << 16]; for (int n; (n = in.read(b)) > 0; ) o.write(b, 0, n); }
    static String readAsset(AssetManager am, String name) {
        try (InputStream in = am.open(name)) { java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream(); copy(in, o); return o.toString("UTF-8").trim(); }
        catch (IOException e) { return null; }
    }
    static String readText(File f) {
        byte[] b = Launcher.readAll(f);
        return b == null ? null : new String(b, StandardCharsets.UTF_8).trim();
    }
}
