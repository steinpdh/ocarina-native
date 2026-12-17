// What the graphics tests (dm/gfx/tests) need of the Android front end beside the Vulkan replay (gfx_vk.c): no window, presents only counted.
#include "dm.h"
#include "nvn_obj.h"
__attribute__((weak)) int front_has_window(void) { return 0; }
__attribute__((weak)) void front_android_present(const tex_t *t, const int crop[4]) { (void)t; (void)crop; }
__attribute__((weak)) uint64_t front_vsync(uint64_t *refresh) { *refresh = 0; return 0; }
// host functions the graphics tests do not link (hle_os.c, front end; nvn_mtl.m's test hook)
__attribute__((weak)) int dm_detclock_enabled(void) { return 0; }
__attribute__((weak)) void dm_guest_frame_tick(void) {}
__attribute__((weak)) int front_screen_max_fps(void) { return 0; }
__attribute__((weak)) uint64_t guest_ns(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC); }
__attribute__((weak)) void mtl_present_test_stall(uint64_t ns) { (void)ns; }
__attribute__((weak)) int dm_opmode(void) { return 1; }   // hle_oe.c: docked (the graphics tests have no front end to ask)
// what gfx_vk.c takes from the rest of the app, which the graphics tests do not link: the build stamp (build_stamp.c), the app's folders (front_android.c),
// the 3D rows' side (loader.c) and the NPU's runtime (npu_rt.c: none here, so the upscaler network stays on the GPU)
#include "../npu_rt.h"
__attribute__((weak)) const char *dm_build_commit(void) { return "t_nvn"; }
__attribute__((weak)) const char *dm_android_ext_dir(void) { return ""; }
__attribute__((weak)) const char *dm_android_int_dir(void) { return ""; }
__attribute__((weak)) void dm_render_rows_busy(int d) { (void)d; }
__attribute__((weak)) int dm_render_rows_dyn(const int **levels, int *now, int *busy) { (void)levels; (void)now; (void)busy; return 0; }
__attribute__((weak)) int dm_render_rows_auto(int rows) { return rows; }
__attribute__((weak)) int npu_rt_load(const char *dir, const char *ext, char *why, size_t nwhy) { (void)dir; (void)ext; snprintf(why, nwhy, "no NPU in the tests"); return 0; }
__attribute__((weak)) npu_sess *npu_rt_make(const char *dir, const char *key, const uint32_t *w, size_t nw, const npu_shape *sh, uint32_t ih, uint32_t iw, uint32_t oh, uint32_t ow, char *why, size_t nwhy) {
    (void)dir; (void)key; (void)w; (void)nw; (void)sh; (void)ih; (void)iw; (void)oh; (void)ow; snprintf(why, nwhy, "no NPU in the tests"); return NULL;
}
__attribute__((weak)) int npu_rt_run(npu_sess *s, const void *in, void *out, char *why, size_t nwhy) { (void)s; (void)in; (void)out; snprintf(why, nwhy, "no NPU in the tests"); return 0; }
__attribute__((weak)) void npu_rt_free(npu_sess *s) { (void)s; }
