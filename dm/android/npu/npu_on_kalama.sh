#!/system/bin/sh
# npu_on_kalama.sh <folder>: npu_on.sh for AYN's Snapdragon 8 Gen 2 handhelds (kalama), a script of its own so that the Odin 3's stays as it is (the launcher copies it
# under npu_on.sh's name). Run as root by AYN's root helper (PServerBinder) for the launcher (NpuSwitch.java), on the player's word: switch the compute DSP,
# the NPU, on with our module (cdsp_on.c, <folder>/ocn_cdsp_on.ko) until the next restart, then let apps open its FastRPC device as the vendor's own setup
# does once the DSP runs (/dev/fastrpc-cdsp 0666, the vendor's cdsprpcd). Writes what it did to stdout (the launcher sends it to <folder>/npu_on.log, which ends
# with "== on" when the NPU can be used) and stops at anything unexpected: a device tree that does not say "no" while no DSP runs, or a kernel that refuses the
# module (other numbers: kmi.py). A DSP that runs already only has its device opened to apps.
# The module is its own build (ocn_cdsp_on_kalama.ko, copied here under the same name), and FastRPC's
# device here is /dev/adsprpc-smd, open to apps with or without the DSP; its kernel would stop in Qualcomm's crash-dump mode if the DSP's start panicked it,
# so that mode is off while the DSP starts (as it was before, afterwards), and the phone restarts normally instead.
D=$1
dl=/sys/module/qcom_dload_mode/parameters/download_mode; dl_was=
dl_back() { [ -n "$dl_was" ] && { echo "$dl_was" > "$dl"; echo "crash-dump mode: back to $(cat "$dl")"; dl_was=; }; }
trap 'dl_back; echo "== end"' EXIT   # (the launcher waits for it)
[ -n "$D" ] && [ -f "$D/ocn_cdsp_on.ko" ] || { echo "stop: no module in '$D'"; exit 1; }
chmod 0644 "$D/npu_on.log" 2>/dev/null   # (made by root: the app reads it)
cdsp() { for r in /sys/class/remoteproc/remoteproc*; do [ "$(cat "$r/name" 2>/dev/null)" = 32300000.remoteproc-cdsp ] && { echo "$r"; return; }; done; }
state() { [ -n "$1" ] && cat "$1/state" 2>/dev/null; }
echo "== $(date) kernel $(uname -r) firmware $(getprop ro.build.display.id) SELinux $(getenforce 2>&1)"
kalama=; [ "$(getprop ro.board.platform)" = kalama ] && kalama=1
[ -n "$kalama" ] && [ -w "$dl" ] && { dl_was=$(cat "$dl"); echo 0 > "$dl"; echo "crash-dump mode: $dl_was -> $(cat "$dl") while the DSP starts"; }
r=$(cdsp)
if [ -z "$r" ]; then
  st=$(tr -d '\0' < /proc/device-tree/soc/remoteproc-cdsp@32300000/status 2>/dev/null)
  [ "$st" = no ] || { echo "stop: the compute DSP's device-tree status is '$st', not no"; exit 1; }
  if grep -q '^ocn_cdsp_on ' /proc/modules; then echo "the module is loaded already"; else
    insmod "$D/ocn_cdsp_on.ko"; rc=$?; echo "insmod: $rc"
    [ $rc = 0 ] || { echo "stop: this phone's kernel refused the module (insmod $rc)"; dmesg | grep -E 'ocn_cdsp_on' | tail -3; exit 1; }
  fi
  i=0; while [ $i -lt 40 ]; do r=$(cdsp); [ "$(state "$r")" = running ] && break; sleep 0.25; i=$((i+1)); done
  if [ "$(state "$r")" = offline ]; then [ -n "$kalama" ] && echo enabled > "$r/recovery"; echo start > "$r/state"; sleep 2; echo "started by hand"; fi
fi
dl_back
s=$(state "$r"); echo "compute DSP: ${r:-none} ${s:-}"
[ "$s" = running ] || { echo "stop: the compute DSP did not start"; dmesg | grep -E 'ocn_cdsp_on|remoteproc-cdsp|cdsp' | tail -8; exit 1; }
if [ -n "$kalama" ]; then
  echo "adsprpc-smd: $(ls -l /dev/adsprpc-smd 2>&1); cdsprpcd: $(getprop init.svc.vendor.cdsprpcd)"
  [ "$(getprop init.svc.vendor.cdsprpcd)" = running ] || start vendor.cdsprpcd
  echo "== on"; exit 0
fi
i=0; while [ ! -e /dev/fastrpc-cdsp ] && [ $i -lt 40 ]; do sleep 0.25; i=$((i+1)); done
chmod 0666 /dev/fastrpc-cdsp
[ "$(getprop init.svc.vendor.cdsprpcd)" = running ] || start vendor.cdsprpcd
echo "fastrpc-cdsp: $(ls -l /dev/fastrpc-cdsp 2>&1); cdsprpcd: $(getprop init.svc.vendor.cdsprpcd)"
echo "== on"
