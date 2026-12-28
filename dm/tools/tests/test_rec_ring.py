"""The command recorder's ring (dm/android/gfx_vk_rec.inc: rq_take, rq_push, rec_drain, rq_thread), cut out of the source, built for the PC and run with two threads: every
record made once, in order and unchanged, as the calls come and with DM_VK_REC_LATE (a chunk's calls once all of them are queued), across the ring's end, with chunks larger
than the ring and with drains in the middle of a chunk. And that DM_VK_REC_LATE is off unless asked for. Skipped without the NDK (its Vulkan headers) or a C compiler."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rec_desc import compiler   # noqa: E402
from test_spv_readonly import NDK, HOST, REPO   # noqa: E402

BEFORE = r'''
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#define EXPORT __attribute__((visibility("default")))
#define LOG(...) do { } while (0)
#define pthread_setname_np(t, n) ((void)0)
static uint64_t t_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
#define clock_gettime_nsec_np(c) t_ns()
#define tl_now() t_ns()
static struct { VkPhysicalDeviceProperties props; } g_vk; static int g_qcom_driver;
void nvn_stage_thread(void) { } void dm_android_host_thread_cpus(const char *who) { (void)who; }
static void rq_make(const uint8_t *rec);
'''
AFTER = r'''
static void hint_note(void) { }
static int rec_time_on(void) { return 0; }
// a record: its number and a filling that depends on it. The recorder checks both; g_early counts the records made before their chunk was whole
static _Atomic uint64_t g_made, g_bad, g_whole; static _Atomic int g_early;
static void rq_make(const uint8_t *rec) {
    const rq_hdr *h = (const rq_hdr *)(const void *)rec; if (h->fn == R_WRAP) return;
    uint64_t no; memcpy(&no, rec + sizeof *h, 8); if (no != atomic_load(&g_made)) atomic_fetch_add(&g_bad, 1);
    for (uint32_t i = (uint32_t)sizeof *h + 8; i < h->n; i++) if (rec[i] != (uint8_t)(no * 31 + i)) { atomic_fetch_add(&g_bad, 1); break; }
    if (no >= atomic_load(&g_whole)) atomic_fetch_add(&g_early, 1);
    atomic_fetch_add(&g_made, 1);
}
static uint64_t g_no; static uint32_t g_seed = 1;
static uint32_t rnd(void) { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }
static void put(uint32_t fn, size_t extra) {
    size_t n = sizeof(rq_hdr) + 8 + extra; uint8_t *r = rq_take(fn, VK_NULL_HANDLE, n); rq_hdr *h = (rq_hdr *)(void *)r;
    memcpy(r + sizeof *h, &g_no, 8); for (uint32_t i = (uint32_t)sizeof *h + 8; i < h->n; i++) r[i] = (uint8_t)(g_no * 31 + i);
    g_no++; if (fn == R_SUBMIT || fn == R_ENDCB) atomic_store(&g_whole, g_no); rq_push(r);
}
EXPORT int start(void) { return rec_on(); }
EXPORT void chunks(int n, int calls, int extra, int drain) {   // n chunks of so many calls; drain: in the middle of every drain-th chunk
    for (int c = 0; c < n; c++) { for (int k = 0; k < calls; k++) { put(R_DRAWIDX, rnd() % (uint32_t)extra); if (drain && c % drain == 0 && k == calls / 2) { atomic_store(&g_whole, g_no); rec_drain(); } }
        put(R_SUBMIT, 0); }
}
EXPORT int drained(void) { rec_drain(); return atomic_load(&g_made) == g_no; }
EXPORT uint64_t bad(void) { return atomic_load(&g_bad); }
EXPORT uint64_t records(void) { return g_no; }
EXPORT uint64_t rounds(void) { return atomic_load(&g_rq_w) / RQ_SIZE; }
EXPORT int early(void) { return atomic_load(&g_early); }
EXPORT int late_on(uint32_t version, int qcom) { g_vk.props.driverVersion = version; g_qcom_driver = qcom; return rec_late(); }
'''


def cut():
    s = (REPO / 'dm/android/gfx_vk_rec.inc').read_text(encoding='utf-8')
    head = s[s.index('#include <sched.h>'):s.index('#define RQ_ARR(')]
    at = s.index('static void *rq_thread(void *arg) {'); thread = s[at:s.index('\n}\n', at) + 3]
    # DM_VK_REC_TIME's counters, further down in the source: the thread names them (they stay at 0 here)
    decl = ['enum { RQ_NT = 64 }; static uint64_t g_rqt_ns[RQ_NT], g_rqt_n[RQ_NT], g_rqt_max[RQ_NT], g_rq_t_wake;']
    return BEFORE + head + '\n'.join(decl) + AFTER + thread


@unittest.skipIf(NDK is None or not compiler(), 'no Android NDK (its Vulkan headers) or no C compiler')
class RecRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp()); inc = cls.tmp / 'inc'; inc.mkdir()
        for d in ('vulkan', 'vk_video'):
            p = NDK / 'toolchains/llvm/prebuilt' / HOST / 'sysroot/usr/include' / d
            if p.is_dir(): shutil.copytree(p, inc / d)
        src = cls.tmp / 'r.c'; src.write_text(cut(), encoding='utf-8')
        subprocess.run([*compiler(), '-shared', '-fPIC', '-O1', '-w', '-Werror=implicit-function-declaration', '-pthread', '-I', inc, src, '-o', cls.tmp / 'r.so'], check=True)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_ring(self, late, code):   # in a process of its own (the ring and its thread are static), stopped if it hangs
        prog = f'import ctypes; L = ctypes.CDLL({str(self.tmp / "r.so")!r}); [setattr(getattr(L, f), "restype", ctypes.c_uint64) for f in ("bad", "records", "rounds")]; assert L.start() == 1\n{code}'
        r = subprocess.run([sys.executable, '-c', prog], env={**os.environ, 'DM_VK_RECORDER': '1', 'DM_VK_REC_LATE': late}, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr); return [int(x) for x in r.stdout.split()]

    def test_every_record_once_in_order(self):
        for late in '01':
            with self.subTest(late=late):   # 39 chunks a frame of 600 calls: several rounds of the ring, a drain in every seventh chunk
                ok, bad, n, rounds, early = self.run_ring(late, 'L.chunks(600, 600, 180, 7); print(L.drained(), L.bad(), L.records(), L.rounds(), L.early())')
                self.assertEqual((ok, bad, n), (1, 0, 600 * 601)); self.assertGreater(rounds, 3)
                if late == '1': self.assertEqual(early, 0, 'records made before their chunk was whole')

    def test_a_chunk_larger_than_the_ring(self):
        for late in '01':
            with self.subTest(late=late):
                ok, bad, rounds = self.run_ring(late, 'L.chunks(2, 200000, 180, 0); print(L.drained(), L.bad(), L.rounds())')
                self.assertEqual((ok, bad), (1, 0)); self.assertGreater(rounds, 3)

    def test_off_by_default(self):   # on every driver: late, more pictures stand on the screen for another time than the rest
        v = {'512.800.40': (0x80320028, 1, 0), '512.800.72': (0x80320048, 1, 0), '512.842.6': (0x8034a006, 1, 0), '512.891.17': (0x8037b011, 1, 0), 'Turnip': (0x6863063, 0, 0)}
        for name, (ver, qcom, on) in v.items():
            with self.subTest(driver=name):
                r = subprocess.run([sys.executable, '-c', f'import ctypes; print(ctypes.CDLL({str(self.tmp / "r.so")!r}).late_on(ctypes.c_uint32({ver}), {qcom}))'],
                                   env={k: x for k, x in os.environ.items() if k != 'DM_VK_REC_LATE'}, capture_output=True, text=True, check=True)
                self.assertEqual(int(r.stdout), on)


if __name__ == '__main__':
    unittest.main()
