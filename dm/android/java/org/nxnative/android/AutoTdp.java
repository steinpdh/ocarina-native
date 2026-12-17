package org.nxnative.android;

import android.os.IBinder;
import android.os.Parcel;
import android.system.Os;
import android.util.Log;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

/**
 * AutoTDP's hands on an AYN handheld (the launcher's CPU/GPU AutoTDP for AYN devices, DM_AUTOTDP; the rule is dm/android/autotdp_rule.h, run by autotdp.c, which calls
 * here). AYN's firmware runs a root service, pservice, that registers PServerBinder with the service manager and runs a shell command for any app that sends one: the
 * way OdinHub, P.U.L.S.E. and AYN's own Odin Settings set the clocks without su. The call is OdinHub's (ShellExecutor.kt, MIT, dfdx047, github.com/dfdx047/OdinHub; its
 * notice is in dm/third_party/odinhub/LICENSE): ServiceManager.getService("PServerBinder") by reflection, then transaction 0 with a string array {command, "1"}, "1"
 * asking for the command's output back as a byte array. adb's shell cannot reach the service (SELinux: "service: Service PServerBinder does not exist" from service
 * call), an app can. A call blocks until the command ends, with no timeout, so it is made on a thread of its own, never the UI thread.
 *   What it holds: each node it writes (cpufreq policy*\/scaling_max_freq, KGSL min_pwrlevel and max_pwrlevel) is read before its first write, value and mode, and
 *   handed back by restore() whenever the game leaves the foreground (front_android.c APP_CMD_PAUSE), ends, or crashes (crash.c's end hook). What goes back depends on
 *   who else writes the node (backValue): one a tool locked (no write bit: OdinHub's caps at 0444) gets its value and mode back; one the firmware writes too (left
 *   writable: 0664 cpufreq caps, which AYN's firmware lowers and raises by itself, 2.23 / 3.51 GHz at an idle home screen with OdinHub on Stock) is released, a cap to
 *   the cluster's hardware maximum and the GPU's levels to the full range, as OdinHub's Stock does, so that no value read at the session's start is frozen in it.
 *   While held, a writable cap is locked at 0444 (as OdinHub locks its own): on stock the firmware sets in-game caps of its own (2.23 / 3.51 GHz) and would undo a
 *   raise above them; every put-back gives the mode found back with the value. Every node held is
 *   in the marker file (files/autotdp_applied: the game process's pid, then path, value found, mode found, value written) before it changes, so a session that ended
 *   without its restore (a forced stop, a kill, a crash whose restore did not finish) is put back at the next start of the app (leftover(): the launcher's or the
 *   game's), once that process is gone. A node whose mode does not let root write it (OdinHub locks the caps it sets at 0444) is opened for the write and given its
 *   mode back after it, three calls, as OdinHub makes them.
 */
final class AutoTdp {
    static final String TAG = Launcher.TAG, MARKER = "autotdp_applied";
    private static final Pattern SAFE_PATH = Pattern.compile("/sys/[A-Za-z0-9_./-]+"), SAFE_VALUE = Pattern.compile("[0-9]{1,12}");
    private static final Pattern SET_ONE = Pattern.compile("(/sys/[A-Za-z0-9_./-]+)=([0-9]{1,12}(?::[0-9]{1,12})?)@([0-7]{3})");   // check step set: one node (cpu:value for msm_performance)
    private static IBinder binder;

    /** The service, looked up again after it died (a pservice restart). null: none on this phone */
    static synchronized IBinder binder() {
        if (binder != null && binder.isBinderAlive()) return binder;
        binder = null;
        try { binder = (IBinder) Class.forName("android.os.ServiceManager").getMethod("getService", String.class).invoke(null, "PServerBinder"); if (binder == null) why = "getService returned null"; }
        catch (Throwable t) { binder = null; why = t.toString(); }
        return binder;
    }
    static volatile String why = "";   // why the last lookup found no service

    /** The launcher's look-up, on a thread of its own at its start: seen 1 when the service answers, 0 when not (why says why), −1 before; onFound runs (on that
     *  thread) once it is seen. On the Odin 3 the toggle stayed hidden when the settings list asked on the UI thread while it was built, though the same look-up
     *  answered from a background thread a moment later: the list now goes by this and is drawn again when the service turns up */
    static volatile int seen = -1;
    static void lookup(final Runnable onFound) {
        Thread t = new Thread(new Runnable() { public void run() { boolean a = available(); seen = a ? 1 : 0; if (a && onFound != null) onFound.run();
            if (!a && (ayn() || !why.startsWith("getService returned null"))) note("launcher: autotdp: the look-up of PServerBinder failed: " + why); } }, "autotdp-lookup");   // (an error, or an AYN phone without it: not another phone)
        t.setDaemon(true); t.start();
    }

    /** An AYN handheld by its maker's name (OdinHub's DeviceUtils reads the same), where a look-up that finds no service is worth a note */
    static boolean ayn() { return "AYN".equalsIgnoreCase(android.os.Build.MANUFACTURER); }

    /** Whether this phone has the service: the launcher shows the toggle only then. A lookup at the service manager, no command */
    static boolean available() { return binder() != null; }

    /** One command as root: its output, trimmed ("" for none), or null when it was not delivered (no service, refused, or the service died) */
    static String run(String cmd) {
        IBinder b = binder(); if (b == null) return null;
        Parcel d = Parcel.obtain(), r = Parcel.obtain();
        try {
            d.writeStringArray(new String[] {cmd, "1"});
            if (!b.transact(0, d, r, 0)) return null;
            byte[] out;
            try { out = r.createByteArray(); } catch (RuntimeException e) { out = null; }
            return out == null ? "" : new String(out, StandardCharsets.UTF_8).trim();
        } catch (Throwable t) {
            synchronized (AutoTdp.class) { binder = null; }
            Log.w(TAG, "autotdp: PServerBinder call failed: " + t);
            return null;
        } finally { d.recycle(); r.recycle(); }
    }

    /** A node's text as an app reads it (cpufreq and KGSL nodes are readable without root), trimmed; null when it can't be read */
    static String read(String path) {
        try (FileInputStream in = new FileInputStream(path)) { byte[] b = new byte[512]; int n = in.read(b); return n <= 0 ? "" : new String(b, 0, n, StandardCharsets.UTF_8).trim(); }
        catch (IOException e) { return null; }
    }
    static int mode(String path) { try { return Os.stat(path).st_mode & 07777; } catch (Exception e) { return -1; } }
    static int parse(String s) { try { return s == null ? -1 : Integer.parseInt(s.trim()); } catch (NumberFormatException e) { return -1; } }

    // ---------------- the nodes held ----------------
    static final class Node {
        final String path, orig; final int mode; String written, found; boolean open;   // orig: what goes back (backValue); found: what it read; open: written with its mode
                                                                                         // opened (chmod 666, echo, chmod back)
        int holdMode;   // its mode while held: a writable cpufreq cap is locked (0444) so the firmware's own in-game caps can't undo a raise; else the mode found
        final java.util.HashSet<String> wrote = new java.util.HashSet<>();      // every value this session wrote into it
        Node(String p, String o, int m) { path = p; orig = o; mode = m; }
    }
    private static final LinkedHashMap<String, Node> held = new LinkedHashMap<>();
    private static List<Node> putBack = new ArrayList<>();   // the nodes of the last put-back, checked again a few seconds after it (recheck)
    private static File marker;
    private static String lastErr = "";
    private static final StringBuilder pending = new StringBuilder();   // lines for the game's log, taken by autotdp.c (pending())
    private static int watcher;   // the root watcher's process (0: none)
    static final String SCRIPT = "autotdp_putback.sh", WATCHLOG = "autotdp_watch.txt";

    private static boolean watching = true;
    /** The game process at its start (autotdp.c): where the marker goes, whether a watcher covers the session (DM_AUTOTDP_WATCH=0: none, a test of the next start's
     *  put-back), and what a session that ended without its put-back left, put back. → the leftover's report */
    static synchronized String begin(String filesDir, boolean watch) {
        marker = new File(filesDir, MARKER); watching = watch;
        return leftover(filesDir);
    }

    /** Writes value into path, as root; the first time, the node's mode and the value it goes back to (backValue) are kept and put in the marker before the write.
     *  → the value read back after the write (it may differ: the kernel clamps, or a cpufreq cap reads as the lowest of every limit on it), or null when nothing
     *  could be written */
    static synchronized String set(String path, String value) {
        if (marker == null || !SAFE_PATH.matcher(path).matches() || !SAFE_VALUE.matcher(value).matches()) { lastErr = "refused: " + path + " = " + value; return null; }
        Node n = held.get(path); boolean fresh = n == null;
        if (fresh) {
            String o = read(path); int m = mode(path), locked = m < 0 ? 0 : (m & 0222) == 0 ? 1 : 0;
            if (o == null || !SAFE_VALUE.matcher(o).matches() || m < 0) { lastErr = "can't read " + path; return null; }
            // (a locked node can't be in one of the firmware's boosts, which can't write it; a writable one is released whatever it read)
            String b = backValue(path, o, m);
            if (b == null) { lastErr = "no value to give " + path + " back"; return null; }
            n = new Node(path, b, m); n.found = o; n.holdMode = locked == 0 && path.endsWith("/scaling_max_freq") ? 0444 : m; held.put(path, n);
        }
        n.written = value; n.wrote.add(value);
        if (!save()) { lastErr = "the marker can't be written"; return null; }
        if ((fresh || watcher == 0) && !watch()) { lastErr = "no watcher: " + lastErr; return null; }
        return write(n, value, n.holdMode);
    }

    /**
     * The watcher: a root process (started through the service, which returns at once and leaves it running with init as its parent) that waits for this process to
     * end, then runs the put-back script: every node held back to the value found, with its mode, the marker removed, and the same again 3 and 10 s later (the
     * firmware raises the GPU's floor for 3-8 s at a time, at an app's start too, and then puts back what it found when it began, which may be AutoTDP's). It covers what no code of the game's can: a
     * forced stop, a kill, a crash in the thread that would do it. A put-back of the game's own stops it first (restore). The command stays under the 256 bytes the
     * service runs of one (longer ones are cut); the script is a file of this app's (the service runs with every capability, so it reads it there).
     */
    private static boolean watch() {
        File dir = marker.getParentFile(), sc = new File(dir, SCRIPT), wl = new File(dir, WATCHLOG);
        StringBuilder b = new StringBuilder("# AutoTDP's put-back (AutoTdp.java), run as root by its watcher once the game's process ").append(android.os.Process.myPid()).append(" has ended\n");
        List<Node> l = new ArrayList<>(held.values()); int k = 0;
        for (int i = l.size() - 1; i >= 0; i--, k++) { Node n = l.get(i); b.append(String.format(Locale.ROOT, "chmod 666 %1$s; echo %2$s > %1$s; chmod %3$o %1$s\n", n.path, n.orig, n.mode)); }
        b.append("rm -f ").append(marker.getPath()).append('\n');
        b.append("[ -z \"$1\" ] && echo \"$(date +%F_%T) process ").append(android.os.Process.myPid()).append(" ended: ").append(k).append(" nodes put back\" >> ").append(wl.getPath()).append(" && chmod 644 ").append(wl.getPath()).append('\n');
        File tmp = new File(dir, SCRIPT + ".tmp");
        try (FileOutputStream o = new FileOutputStream(tmp)) { o.write(b.toString().getBytes(StandardCharsets.UTF_8)); o.getFD().sync(); } catch (IOException e) { lastErr = "the put-back script: " + e; return false; }
        if (!tmp.renameTo(sc)) { lastErr = "the put-back script can't be written"; return false; }
        if (watcher > 0 || !watching) return true;
        String cmd = "sh -c 'S=" + sc.getPath() + ";while [ -d /proc/" + android.os.Process.myPid() + " ];do sleep 1;done;sh $S;sleep 3;sh $S 2;sleep 7;sh $S 2' </dev/null >/dev/null 2>&1 & echo $!";
        if (cmd.length() > 250) { lastErr = "the watcher's command is " + cmd.length() + " bytes"; return false; }
        watcher = parse(run(cmd));
        if (watcher <= 0) { lastErr = "the watcher did not start"; watcher = 0; return false; }
        note("autotdp: the root watcher (process " + watcher + ") puts the clocks back if this process ends without doing it");
        return true;
    }

    /** What a node goes back to: a node without a write bit (a tool locked it at its value) gets its value; a writable one, which the firmware writes too, is
     *  released: a cpufreq cap to cpuinfo_max_freq, KGSL's floor to the slowest level and its ceiling to the fastest. null: no such value can be read */
    static String backValue(String path, String found, int mode) {
        if ((mode & 0222) == 0) return found;
        if (path.endsWith("/scaling_max_freq")) { String t = read(path.substring(0, path.length() - "scaling_max_freq".length()) + "cpuinfo_max_freq"); return t != null && SAFE_VALUE.matcher(t).matches() ? t : null; }
        if (path.endsWith("/min_pwrlevel")) { int n = parse(read(path.substring(0, path.length() - "min_pwrlevel".length()) + "num_pwrlevels")); return n > 0 ? Integer.toString(n - 1) : null; }
        if (path.endsWith("/max_pwrlevel")) return "0";
        return found;
    }

    // value into the node, then its mode set to end (the hold's, or the one found when it goes back)
    private static String write(Node n, String value, int end) {
        String got;
        if (!n.open) {
            if (run("echo " + value + " > " + n.path) == null) { lastErr = "PServerBinder did not take the command"; return null; }
            if (value.equals(got = read(n.path))) { if (mode(n.path) != end) run("chmod " + Integer.toOctalString(end) + " " + n.path); return got; }
        }
        // not taken: written again with the node opened, then its mode back. Taken so, the node is opened for every later write; not taken so either, it is the kernel's
        // own answer (a clamp, or a cap that reads as a lower limit on it), and the next write tries the plain way first again
        if (run("chmod 666 " + n.path) == null) { lastErr = "PServerBinder did not take the command"; return null; }
        run("echo " + value + " > " + n.path);
        run("chmod " + Integer.toOctalString(end) + " " + n.path);
        got = read(n.path);
        n.open = value.equals(got);
        return got;
    }

    /** Every node held back to what it was, in reverse order; the marker removed. → a line for the log (null: nothing was held): how many, and any that did not take */
    static synchronized String restore(String why) {
        if (held.isEmpty()) return null;
        if (watcher > 0) { run("kill " + watcher); watcher = 0; }
        List<Node> l = new ArrayList<>(held.values());
        StringBuilder bad = new StringBuilder(); int ok = 0, released = 0;
        for (int i = l.size() - 1; i >= 0; i--) {
            Node n = l.get(i); String got = write(n, n.orig, n.mode);
            if (n.orig.equals(got)) ok++; else bad.append(String.format(Locale.ROOT, "; %s reads %s, not %s", n.path, got, n.orig));
            if (!n.orig.equals(n.found)) released++;
            int m = mode(n.path); if (m != n.mode) bad.append(String.format(Locale.ROOT, "; %s has mode %o, not %o", n.path, m, n.mode));
        }
        held.clear(); putBack = l;
        if (marker != null && !marker.delete() && marker.exists()) bad.append("; the marker stays");
        if (marker != null) new File(marker.getParentFile(), SCRIPT).delete();
        final List<Node> again = l;
        Thread t = new Thread(new Runnable() { public void run() { recheck(again); } }, "autotdp-recheck"); t.setDaemon(true); t.start();
        return String.format(Locale.ROOT, "%d of %d nodes put back (%s; %d released to the firmware, the rest as found)%s", ok, l.size(), why, released, bad);
    }

    // 0.5, 1.5, 4 and 10 s after a put-back, while nothing is held again: a KGSL node that reads a value this session wrote is given back again (the firmware's boosts
    // of the GPU's floor last 3-8 s and end by putting back what they found when they began, which may be AutoTDP's). Not the caps: the firmware sets them itself, and
    // a value of its own that happens to be one AutoTDP wrote must stand
    private static void recheck(List<Node> l) {
        for (long ms : new long[] {500, 1000, 2500, 6000}) {
            try { Thread.sleep(ms); } catch (InterruptedException e) { return; }
            synchronized (AutoTdp.class) {
                if (!held.isEmpty() || putBack != l) return;
                for (Node n : l) { if (!n.path.contains("/kgsl/")) continue; String now = read(n.path);
                    if (now != null && !now.equals(n.orig) && n.wrote.contains(now)) { String got = write(n, n.orig, n.mode);
                        pending.append(String.format(Locale.ROOT, "%s read %s (a value of this session's) after the put-back: written back to %s, reads %s\n", n.path, now, n.orig, got)); } }
            }
        }
    }
    /** Lines for the game's log since the last call (autotdp.c), or null */
    static synchronized String pending() { if (pending.length() == 0) return null; String r = pending.toString().trim(); pending.setLength(0); return r; }

    /** The nodes held, found and now, for the log */
    static synchronized String holding() {
        StringBuilder b = new StringBuilder();
        for (Node n : held.values()) b.append(String.format(Locale.ROOT, "%s%s %s (back: %s) → %s", b.length() > 0 ? ", " : "", n.path.replace("/sys/devices/system/cpu/cpufreq/", "").replace("/sys/class/kgsl/kgsl-3d0/", ""), n.found, n.orig, read(n.path)));
        return b.toString();
    }
    static synchronized String lastError() { return lastErr; }

    // The marker: "pid <the game process's>", then a line a node: path TAB value found TAB mode found (octal) TAB value written
    private static boolean save() {
        StringBuilder b = new StringBuilder("pid ").append(android.os.Process.myPid()).append('\n');
        for (Node n : held.values()) b.append(n.path).append('\t').append(n.orig).append('\t').append(Integer.toOctalString(n.mode)).append('\t').append(n.written).append('\n');
        File tmp = new File(marker.getPath() + ".tmp");
        try (FileOutputStream o = new FileOutputStream(tmp)) { o.write(b.toString().getBytes(StandardCharsets.UTF_8)); o.getFD().sync(); }
        catch (IOException e) { return false; }
        return tmp.renameTo(marker);
    }

    /**
     * A marker left by a session that is gone: every node back to the value found, with its mode, whatever it reads now (a cpufreq cap reads as the lowest of every
     * limit on it, so "still what that session wrote" can't be told reliably). A marker whose game process still runs is that game's, and stays. → a line for the log,
     * or null when there was none
     */
    static synchronized String leftover(String filesDir) {
        File f = new File(filesDir, MARKER), wl = new File(filesDir, WATCHLOG);
        String watched = null;
        if (wl.isFile()) {   // what a watcher did since the last start: its lines, for the log
            try (FileInputStream in = new FileInputStream(wl)) { byte[] b = new byte[(int) Math.min(wl.length(), 4096)]; int n = in.read(b); watched = n > 0 ? new String(b, 0, n, StandardCharsets.UTF_8).trim().replace("\n", "; ") : null; }
            catch (IOException e) { watched = null; }
            wl.delete();
        }
        if (!f.isFile()) return watched == null ? null : "autotdp: the root watcher put the clocks back: " + watched;
        String text;
        try (FileInputStream in = new FileInputStream(f)) { byte[] b = new byte[(int) Math.min(f.length(), 1 << 16)]; int n = in.read(b); text = n > 0 ? new String(b, 0, n, StandardCharsets.UTF_8) : ""; }
        catch (IOException e) { return "autotdp: a marker was left, unreadable (" + e + ")"; }
        String[] lines = text.split("\n");
        int pid = lines.length > 0 && lines[0].startsWith("pid ") ? parse(lines[0].substring(4)) : -1;
        if (pid > 0 && pid != android.os.Process.myPid()) {
            String cmd = read("/proc/" + pid + "/cmdline");
            if (cmd != null && cmd.contains(":game")) return null;   // that game still runs: its nodes are its own
        }
        if (!available()) return "autotdp: the session of process " + pid + " ended without its restore, and there is no PServerBinder to put its nodes back: the marker stays";
        StringBuilder r = new StringBuilder(); int ok = 0, all = 0;
        for (int i = lines.length - 1; i >= 1; i--) {
            String[] c = lines[i].split("\t");
            if (c.length < 4 || !SAFE_PATH.matcher(c[0]).matches() || !SAFE_VALUE.matcher(c[1]).matches()) continue;
            int m; try { m = Integer.parseInt(c[2], 8); } catch (NumberFormatException e) { continue; }
            all++;
            Node n = new Node(c[0], c[1], m);
            String now = read(c[0]), got = write(n, c[1], m);
            if (c[1].equals(got)) ok++;
            r.append(String.format(Locale.ROOT, "; %s %s → %s (written %s)", c[0], now, got, c[3]));
        }
        if (!f.delete() && f.exists()) r.append("; the marker stays");
        return String.format(Locale.ROOT, "autotdp: the session of process %d ended without its restore: %d of %d nodes put back%s%s", pid, ok, all, r, watched == null ? "" : "; the root watcher had: " + watched);
    }

    /**
     * A check of the service from this app, step by step (the launcher's intent extra autotdp_check), each result a line of <external files>/autotdp_check.txt (this
     * phone's logcat keeps only errors from apps): id (who the commands run as), caps (its capabilities and SELinux context), gpu (one harmless change: the GPU's lowest
     * allowed level one step up, read back, and put back), detach (whether a command can leave a process running after it returns, as a restore watcher would).
     */
    static File checkOut;
    static void check(String step, File out) {
        checkOut = out;
        long t0 = System.nanoTime();
        if (!available()) { note("autotdp check: no PServerBinder on this phone"); return; }
        if (step.equals("id") || step.equals("all")) {
            say("id", run("id"));
            say("echo", run("echo autotdp_probe_ok"));
        }
        if (step.equals("caps") || step.equals("all")) {
            say("caps", run("grep -E '^(Cap|Uid|Gid)' /proc/self/status"));
            say("context", run("cat /proc/self/attr/current"));
            say("enforce", run("getenforce"));
            say("files", run("ls -ld /data/user/0/dev.ocarinanative.debug /data/user/0/dev.ocarinanative.debug/files"));
        }
        if (step.equals("gpu")) {
            String p = "/sys/class/kgsl/kgsl-3d0/min_pwrlevel";
            String was = read(p);
            say("gpu min_pwrlevel before", was + " mode " + Integer.toOctalString(mode(p)));
            int lv = parse(was);
            if (lv > 0) {
                say("write " + (lv - 1), run("echo " + (lv - 1) + " > " + p));
                say("read back", read(p));
                say("write " + lv, run("echo " + lv + " > " + p));
                say("read back", read(p) + " mode " + Integer.toOctalString(mode(p)));
            }
        }
        if (step.equals("long")) {   // how long a command the service runs whole: an echo of 100 to 1,600 characters, its output's length back
            for (int n : new int[] {100, 250, 260, 400, 800, 1600}) { StringBuilder x = new StringBuilder(); for (int i = 0; i < n; i++) x.append((char) ('a' + i % 26)); String r = run("echo " + x); say("echo of " + n, r == null ? null : Integer.toString(r.length())); }
            say("capeff", run("grep CapEff /proc/self/status"));
            say("capbnd", run("grep CapBnd /proc/self/status"));
        }
        if (step.equals("detach")) {
            say("detach", run("sh -c 'sleep 20' </dev/null >/dev/null 2>&1 &"));
            say("after", run("ps -A -o PID,PPID,USER,NAME,ARGS | grep 'sleep 2[0]'"));
        }
        if (step.startsWith("set:")) {   // set:<path>=<value>@<mode>,... (a test over adb): each node opened, written, read back and left at that mode, in order; a
            // test phone given another phone's clock limits, locked at 0444 so that AYN's pservice, which re-applies its performance mode every 10 s, cannot undo them
            for (String w : step.substring(4).split(",")) {
                java.util.regex.Matcher m = SET_ONE.matcher(w);
                if (!m.matches()) { say("set " + w, "refused: not path=value@mode or path=cpu:value@mode"); continue; }
                String p = m.group(1), v = m.group(2), md = m.group(3);
                run("chmod 666 " + p); run("echo " + v + " > " + p); run("chmod " + md + " " + p);
                say("set " + p + " " + v + " @" + md, read(p) + " mode " + Integer.toOctalString(mode(p)));
            }
        }
        note(String.format(Locale.ROOT, "autotdp check %s: done in %.1f ms", step, (System.nanoTime() - t0) / 1e6));
    }
    private static void say(String what, String out) { note("autotdp check: " + what + ": " + (out == null ? "(not delivered)" : "[" + out.replace("\n", " | ") + "]")); }
    static void note(String line) {
        Log.i(TAG, line);
        synchronized (AutoTdp.class) { if (marker != null) pending.append(line).append('\n'); }
        if (checkOut == null) return;
        try (FileOutputStream o = new FileOutputStream(checkOut, true)) { o.write((line + "\n").getBytes(StandardCharsets.UTF_8)); } catch (IOException e) { Log.w(TAG, "autotdp: " + e); }
    }
}
