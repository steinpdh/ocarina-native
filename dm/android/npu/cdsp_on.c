// SPDX-License-Identifier: MIT OR GPL-2.0-only
// cdsp_on.c: the kernel module (ocn_cdsp_on.ko) that switches an AYN Odin 3's compute DSP, the Hexagon NPU, on until the next restart. The launcher loads it as
// root through AYN's root helper, on the player's word (NpuSwitch.java, npu_on.sh). The bootloader writes status "no" into the DSP's device-tree node at every
// boot (the chip's partial-goods label); Android's own driver (qcom_q6v5_pas) and the signed firmware are on the phone. This changes the in-memory status to
// "okay" and asks the kernel to create the platform device, which that driver then probes. The idea is yantalibal-null's Nexagon-sm8750 (via The412Banner's
// Odin3Portal-Tools); this is our own version with checks: the node must be the CDSP of this SoC (Snapdragon 8 Elite, "sun") and still "no", and the status goes
// back if no device came. Elsewhere it changes nothing and fails to load. The AYN Odin 2 Portal (Snapdragon 8 Gen 2, "kalama", the same node path, the
// bootloader's same "no") has its own build: COMPAT its DSP's, and its 5.15 kernel's numbers in cdsp_on_kmi_kalama.S.
// Built freestanding against no kernel headers (dm/android/CMakeLists.txt, target ocn_cdsp_on): only the first four fields of struct property are used, and their
// layout has not changed since Linux 2.6. The module's metadata for the running kernel (vermagic, symbol CRCs, struct module offsets, kCFI hashes) is in
// cdsp_on_kmi.S, written by dm/android/tools/kmi.py from the phone's own modules; a kernel with other numbers refuses the module (insmod: Exec format error).

struct property { char *name; int length; void *value; struct property *next; };
struct device_node;
struct platform_device;

extern int _printk(const char *fmt, ...);
extern struct device_node *of_find_node_opts_by_path(const char *path, const char **opts);
extern struct property *of_find_property(const struct device_node *np, const char *name, int *lenp);
extern int of_device_is_compatible(const struct device_node *np, const char *compat);
extern struct platform_device *of_platform_device_create(struct device_node *np, const char *bus_id, void *parent);

#define NODE "/soc/remoteproc-cdsp@32300000"
#ifndef COMPAT
#define COMPAT "qcom,sun-cdsp-pas"   // Snapdragon 8 Elite; the Snapdragon 8 Gen 2 build (ocn_cdsp_on_kalama.ko) sets "qcom,kalama-cdsp-pas"
#endif

static char okay[] = "okay";
static struct property *patched;
static void *old_value;
static int old_length;

static int same(const char *a, const char *b, int n) { for (int i = 0; i < n; i++) if (a[i] != b[i]) return 0; return 1; }

int ocn_cdsp_init(void)
{
    struct device_node *np = of_find_node_opts_by_path(NODE, 0);
    if (!np) { _printk("\0013ocn_cdsp_on: " NODE " not found, nothing changed\n"); return -19; }
    if (of_device_is_compatible(np, COMPAT) <= 0) { _printk("\0013ocn_cdsp_on: the node is not " COMPAT ", nothing changed\n"); return -19; }
    int len = 0;
    struct property *st = of_find_property(np, "status", &len);
    if (!st || len != 3 || !same(st->value, "no", 3)) { _printk("\0013ocn_cdsp_on: status is not \"no\" (switched on already?), nothing changed\n"); return -16; }
    old_value = st->value; old_length = st->length; patched = st;
    st->value = okay; st->length = sizeof okay;
    struct platform_device *pd = of_platform_device_create(np, 0, 0);
    if (!pd) {
        st->value = old_value; st->length = old_length; patched = 0;
        _printk("\0013ocn_cdsp_on: the kernel created no device, status put back to \"no\"\n");
        return -5;
    }
    _printk("\0016ocn_cdsp_on: compute DSP device created\n");
    return 0;   // stays loaded: the node's status points at this module's string until the next restart
}

void ocn_cdsp_exit(void)
{
    if (patched) { patched->value = old_value; patched->length = old_length; }
    _printk("\0016ocn_cdsp_on: unloaded (the device stays until the next restart)\n");
}
