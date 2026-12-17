package org.nxnative.android;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;

// A game in the background keeps all its memory (Ocarina of Time holds about 9 GB with what it has in swap), but without a service its process ranks with the cached
// apps (oom_score_adj 700 or more), which the low-memory killer ends first, the largest first: opening another game ended it, and the progress since the last save with it
// (BananaNative 4b961873 measured this on an Odin 3). This foreground service, in the game's own process (:game), makes a suspended game rank as perceptible instead. It
// does no work: GameActivity starts it once its screen is resumed (Android 12 and later refuse one started from the background), and it ends with the process. Its
// notification shows only where the player allowed the app's notifications; the service runs either way.
// It must not outlive the game. A game swiped out of Recents left it started while Android killed the process, and Android brought the "crashed" service back
// in a new :game process with no game in it, which kept the notification up for hours and which the launcher took for the game: Play sent it to the front without a
// game to run (a game swiped out of Recents came back as an empty process). The manifest's stopWithTask stops it with the game's task; a
// start that no GameActivity of this process asked for (Android's restart) stops it here
public class GameKeepAlive extends Service {
    static final String CHANNEL = "game";
    static final int ID = 1;
    static boolean started;

    // From GameActivity.onResume, on the main thread: once per process
    static void start(Context c) {
        if (started) return;
        started = true;
        try { c.startForegroundService(new Intent(c, GameKeepAlive.class)); }
        catch (RuntimeException e) { started = false; android.util.Log.w("nxnative", "the keep-alive service did not start: " + e); }
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (!started) {   // Android restarted it in a process whose game is gone: no game to keep, and a restart need not go to the foreground
            android.util.Log.w("nxnative", "the keep-alive service was restarted without a game in its process: stopping it");
            stopSelf();
            return START_NOT_STICKY;
        }
        try {
            NotificationManager nm = getSystemService(NotificationManager.class);
            if (nm != null && nm.getNotificationChannel(CHANNEL) == null) {
                NotificationChannel ch = new NotificationChannel(CHANNEL, "Game running", NotificationManager.IMPORTANCE_MIN);
                ch.setShowBadge(false);
                nm.createNotificationChannel(ch);
            }
            CharSequence label = getApplicationInfo().loadLabel(getPackageManager());
            Notification n = new Notification.Builder(this, CHANNEL)
                .setSmallIcon(PackService.statusIcon(this, android.R.drawable.ic_media_play))
                .setContentTitle(label)
                .setContentText("The game stays in memory while it is in the background")
                .setOngoing(true)
                .build();
            if (Build.VERSION.SDK_INT >= 34) startForeground(ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
            else startForeground(ID, n);
        } catch (RuntimeException e) {
            android.util.Log.w("nxnative", "the keep-alive service could not go to the foreground: " + e);
            stopSelf();
        }
        return START_NOT_STICKY;   // not restarted on its own: it belongs to the game's process
    }

    @Override public IBinder onBind(Intent intent) { return null; }
}
