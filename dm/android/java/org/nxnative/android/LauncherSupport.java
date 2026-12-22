package org.nxnative.android;

import android.app.AlertDialog;
import android.os.Build;
import android.util.Log;
import android.view.View;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

// What the launcher says of the device it runs on, and the defaults the game's profile gives that device (2026-12-18). The profile's android_defaults.txt names a device by
// the maker and board platform Android reports (KEY@ayn.sun=..., or KEY@kalama=... for any maker): a chip with its maker's firmware is what a test covers. A third part
// names models of that maker and chip, as a part of Build.MODEL in lower case without spaces (KEY@ayn.kalama.thor: the Thor reports "AYN Thor", the Odin 2s "Odin2",
// "Odin2 Mini" and "Odin2 Portal"), for what differs between them: their controllers' face buttons. The most specific line wins: model, then maker and chip, then chip.
//   DM_SUPPORT@<device>: supported (tested here, its defaults measured here, each release checked here against the last) or experimental (it runs, with known limits).
//     A device no line names is not tested: the screen says so, and the game still plays.
//   DM_SUPPORT_NAME@<device>: the devices the line covers, as the screen names them; DM_SUPPORT_NOTE@<device>: what it adds for them.
//   Any other KEY@<device>: that device's default for the setting KEY, over the profile's own (a player's choice stays: Launcher.showSettings).
// The host passes over every KEY@<device> line (front_android.c env_line): the launcher writes the setting itself, as it writes every setting, to launcher.txt at Play.
final class LauncherSupport {
    static final String SUPPORTED = "supported", EXPERIMENTAL = "experimental";
    final String here, tier, name, note;                 // this device ("ayn.kalama"); its tier ("" not tested), its line's name and note
    final Map<String, String> own = new LinkedHashMap<>();   // this device's defaults, KEY → value
    final List<String> tested = new ArrayList<>(), tried = new ArrayList<>();   // the names of the supported and the experimental devices, for an untested one's dialog

    static String maker() { return Build.MANUFACTURER == null ? "" : Build.MANUFACTURER.toLowerCase(Locale.ROOT).trim(); }   // "ayn" on the Odin 3, "AYN" on the Odin 2 Portal
    static String platform() { return LauncherNpu.platform().toLowerCase(Locale.ROOT).trim(); }   // ro.board.platform: sun on a Snapdragon 8 Elite, kalama on an 8 Gen 2
    static String model() { return Build.MODEL == null ? "" : Build.MODEL.toLowerCase(Locale.ROOT).replace(" ", ""); }   // "odin2portal", "aynthor"
    // How well a line's device fits this one: 3 its maker, chip and a part of its model; 2 its maker and chip; 1 its chip alone; 0 not this device
    static int fits(String dev, String maker, String pf, String model) {
        String[] p = dev.split("\\.", -1);
        if (p.length == 3) return p[0].equals(maker) && p[1].equals(pf) && !p[2].isEmpty() && model.contains(p[2]) ? 3 : 0;
        if (p.length == 2) return p[0].equals(maker) && p[1].equals(pf) ? 2 : 0;
        return !pf.isEmpty() && dev.equals(pf) ? 1 : 0;
    }

    // Takes the device lines out of keys (the profile's, and defaults.txt's copy of an older one) and puts this device's defaults over the profile's own there
    LauncherSupport(Map<String, String> keys) {
        here = maker() + "." + platform();
        String pf = platform(), mk = maker(), md = model();
        Map<String, String> best = new LinkedHashMap<>(); Map<String, Integer> rank = new LinkedHashMap<>();   // per KEY: the value of the most specific line (fits)
        Map<String, String> tiers = new LinkedHashMap<>(), names = new LinkedHashMap<>();   // per device: its DM_SUPPORT and DM_SUPPORT_NAME, for the lists
        for (Iterator<Map.Entry<String, String>> it = keys.entrySet().iterator(); it.hasNext(); ) {
            Map.Entry<String, String> e = it.next(); int at = e.getKey().indexOf('@'); if (at <= 0) continue;
            it.remove();
            String key = e.getKey().substring(0, at), dev = e.getKey().substring(at + 1).toLowerCase(Locale.ROOT).trim();
            if (key.equals("DM_SUPPORT")) tiers.put(dev, e.getValue().trim().toLowerCase(Locale.ROOT));
            if (key.equals("DM_SUPPORT_NAME")) names.put(dev, e.getValue().trim());
            int r = fits(dev, mk, pf, md);
            if (r > 0 && (!rank.containsKey(key) || rank.get(key) < r)) { rank.put(key, r); best.put(key, e.getValue()); }
        }
        for (Map.Entry<String, String> e : tiers.entrySet()) {
            String n = names.containsKey(e.getKey()) ? names.get(e.getKey()) : e.getKey();
            if (e.getValue().equals(SUPPORTED)) tested.add(n); else if (e.getValue().equals(EXPERIMENTAL)) tried.add(n);
        }
        String t = best.remove("DM_SUPPORT");
        tier = SUPPORTED.equals(t) || EXPERIMENTAL.equals(t) ? t : "";
        name = best.remove("DM_SUPPORT_NAME"); note = best.remove("DM_SUPPORT_NOTE");
        own.putAll(best); keys.putAll(best);
        Log.i(Launcher.TAG, "launcher: this device is " + here + " (" + Build.MODEL + ", " + md + "): " + (tier.isEmpty() ? "not tested" : tier) + (own.isEmpty() ? "" : ", its own defaults " + own));
    }

    // The line under the game's name: a dot and a word, the details on a tap
    View badge(final Launcher l) {
        int dot = tier.equals(SUPPORTED) ? Launcher.READY : tier.equals(EXPERIMENTAL) ? Launcher.BUILD : 0xFFE5484D;
        TextView b = l.text(tier.equals(SUPPORTED) ? "Supported on this handheld" : tier.equals(EXPERIMENTAL) ? "Experimental on this handheld" : "Not tested on this device", 12, Launcher.TEXT2, 500);
        b.setCompoundDrawablesRelative(l.dot(dot), null, null, null); b.setCompoundDrawablePadding(l.px(8));
        b.setPadding(0, l.px(8), 0, l.px(8)); l.press(b);
        b.setOnClickListener(new View.OnClickListener() { public void onClick(View v) { details(l); } });
        return b;
    }

    void details(Launcher l) {
        String title, msg;
        if (tier.equals(SUPPORTED)) {
            title = "Supported";
            msg = "Ocarina Native is made and tested on " + (name != null ? name : "this handheld") + ". Its defaults are measured here, and each new version is checked here against the last before it is released.";
        } else if (tier.equals(EXPERIMENTAL)) {
            title = "Experimental";
            msg = "Ocarina Native runs on " + (name != null ? name : "this handheld") + ", with known limits." + (note != null ? " " + note : "")
                + (own.isEmpty() ? "" : "\n\nIts own defaults here: " + described(l) + ". Your own choices stay as you set them.");
        } else {
            title = "Not tested on this device";
            msg = "Ocarina Native is made and tested on " + list(tested, "AYN's handhelds") + (tried.isEmpty() ? "" : ", and runs as an experiment on " + list(tried, "")) + ". "
                + "This device (" + Build.MANUFACTURER + " " + Build.MODEL + ") has not been tested: the game may not start, may run slowly or may draw wrongly, and problems "
                + "found here may not be fixed. You can still try it.";
        }
        new AlertDialog.Builder(l, LauncherSaves.DIALOG).setTitle(title).setMessage(msg).setPositiveButton("OK", null).show();
    }

    static String list(List<String> ns, String none) {
        if (ns.isEmpty()) return none;
        StringBuilder s = new StringBuilder();
        for (int i = 0; i < ns.size(); i++) s.append(i == 0 ? "" : i == ns.size() - 1 ? " and " : ", ").append(ns.get(i));
        return s.toString();
    }

    // This device's defaults as the settings screen names them ("3D resolution 960 × 540 (50 %)"); a key with no row of its own by its name
    String described(Launcher l) {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, String> e : own.entrySet()) {
            String d = e.getKey() + " " + e.getValue();
            for (Launcher.Setting s : l.settings) {
                if (!s.key.equals(e.getKey())) continue;
                int i = s.values != null ? Launcher.indexOf(s.values, e.getValue()) : -1;
                d = s.label + " " + (i >= 0 && s.labels != null ? s.labels[i] : e.getValue());
            }
            out.add(d);
        }
        return list(out, "");
    }
}
