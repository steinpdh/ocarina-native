// The 3D render size in the frame step state page (loader.c dm_fps_state_apply): DM_RENDER_ROWS over the profile's render_base rows for the operation mode, DM_RENDER_SCALE
// when it is unset, the stub's largest scale, a factor above 1.0 at +0x294 for a build with view-size stubs (the RENDER_VIEW_SCALE capability) and refused there in console
// mode. No game files: a state page of zeros and the fixups table's values. Build with the profile's header (GAME=<base game title ID>)
#include "../loader.c"
#include <assert.h>
#include <math.h>

void mtl_present_screen(uint32_t w, uint32_t h) { (void)w; (void)h; }   // loader.c: a screen taller than 16:9; no renderer here
static int g_mode;
int dm_opmode(void) { return g_mode; }
struct dm_flags g_flag;
uint64_t now_ns(void) { return 0; }
void gate_register(uint64_t a, const char *k, int n, uint64_t o) { (void)a; (void)k; (void)n; (void)o; }
void hlecount_seal(void) {}
void *hlecount_wrap(const char *kind, const char *name, void *fn) { (void)kind; (void)name; return fn; }
uint64_t resolve_import(module_t *m, const char *name) { (void)m; (void)name; return 0; }
int hle_implements(const char *name) { (void)name; return 0; }

static uint8_t image[0x4000 + 0x1000];   // a key page and the state page after it
typedef struct { float level, view; } fields;   // state +0x10 (the whole factor) and +0x294 (the part above 1.0, for view-size stubs)

// One start: a main whose fixups table says RENDER_SCALE <largest> and, with view, RENDER_VIEW_SCALE; the operation mode; the two variables (NULL = unset)
static fields start(uint32_t largest, int view, int docked, const char *rows, const char *scale) {
    module_t m = {.base = image, .size = sizeof image, .key_page_off = 0, .key_page_size = 0x4000, .fps_state_off = 0x4000, .render_scale_max = largest, .render_view_scale = (uint32_t)view};
    snprintf(m.name, sizeof m.name, "main");
    memset(image, 0, sizeof image); g_render_scale_max = 1.0f; install_fps_state(&m); g_mode = docked;
    if (rows) setenv("DM_RENDER_ROWS", rows, 1); else unsetenv("DM_RENDER_ROWS");
    if (scale) setenv("DM_RENDER_SCALE", scale, 1); else unsetenv("DM_RENDER_SCALE");
    dm_fps_state_apply();
    fields f; memcpy(&f.level, dm_fps_state + 0x10, 4); memcpy(&f.view, dm_fps_state + 0x294, 4);
    return f;
}
static int is(fields f, float level, float view) { return f.level == level && f.view == view; }

int main(void) {
    char s[32]; fields f;
    const int hh = DM_GAME_RENDER_ROWS_HANDHELD, dk = DM_GAME_RENDER_ROWS_DOCKED;
    // The factor alone, whatever the profile: as before for a stub that only lowers the size, and its largest scale holds
    assert(is(start(1, 0, 0, NULL, NULL), 1.0f, 0.0f));
    assert(is(start(1, 0, 0, NULL, "0.75"), 0.75f, 0.0f));
    assert(is(start(1, 0, 0, NULL, "1.25"), 1.0f, 0.0f));          // above its largest scale: refused
    assert(is(start(1, 0, 0, NULL, "0.4"), 1.0f, 0.0f) && is(start(1, 0, 0, NULL, "x"), 1.0f, 0.0f) && is(start(1, 0, 0, NULL, "0.75x"), 1.0f, 0.0f));
    assert(is(start(3, 0, 1, NULL, "2.5"), 2.5f, 0.0f));           // a stub that raises the size itself (Hades II's): the whole factor at +0x10 in console mode too, +0x294 left alone
    // View-size stubs: a factor above 1.0 at both fields, 1.0 at +0x294 otherwise; console mode refuses one above 1.0
    assert(is(start(2, 1, 0, NULL, NULL), 1.0f, 1.0f));
    assert(is(start(2, 1, 0, NULL, "0.75"), 0.75f, 1.0f));
    assert(is(start(2, 1, 0, NULL, "1.25"), 1.25f, 1.25f));
    assert(is(start(2, 1, 0, NULL, "2.5"), 1.0f, 1.0f));
    assert(is(start(2, 1, 1, NULL, "1.25"), 1.0f, 1.0f));
    assert(is(start(2, 1, 1, NULL, "0.75"), 0.75f, 1.0f));
    if (!hh || !dk) {   // a profile without render_base: rows are refused, the factor is not
        assert(!hh && !dk);
        assert(is(start(2, 1, 0, "900", NULL), 1.0f, 1.0f));
        assert(is(start(2, 1, 0, "900", "0.75"), 1.0f, 1.0f));     // (the rows were named: the factor beside them is not taken instead)
        printf("t_render_rows: PASS (no render_base in this profile)\n");
        return 0;
    }
    // Rows over the mode's own: the level stub's factor below them, the view-size stubs' above (Ocarina of Time handheld: 810 own, 1080 the output's)
    snprintf(s, sizeof s, "%d", hh); assert(is(start(2, 1, 0, s, NULL), 1.0f, 1.0f));
    snprintf(s, sizeof s, "%d", hh * 4 / 3); f = start(2, 1, 0, s, NULL); assert(f.level == f.view && f.view == (float)(hh * 4 / 3) / (float)hh && f.view > 1.33f && f.view < 1.34f);
    snprintf(s, sizeof s, "%d", hh * 8 / 9); f = start(2, 1, 0, s, NULL); assert(f.view == 1.0f && f.level == (float)(hh * 8 / 9) / (float)hh);
    snprintf(s, sizeof s, "%d", hh * 4 / 3); assert(is(start(2, 1, 0, s, "0.75"), (float)(hh * 4 / 3) / (float)hh, (float)(hh * 4 / 3) / (float)hh));   // rows win over the factor
    snprintf(s, sizeof s, "%d", (hh + 1) / 2); assert(is(start(2, 1, 0, s, NULL), (float)((hh + 1) / 2) / (float)hh, 1.0f));   // the range is the factor's, 0.5 to the stub's largest
    snprintf(s, sizeof s, "%d", (hh + 1) / 2 - 1); assert(is(start(2, 1, 0, s, NULL), 1.0f, 1.0f));
    snprintf(s, sizeof s, "%d", 2 * hh); assert(is(start(2, 1, 0, s, NULL), 2.0f, 2.0f));
    snprintf(s, sizeof s, "%d", 2 * hh + 1); assert(is(start(2, 1, 0, s, NULL), 1.0f, 1.0f));
    snprintf(s, sizeof s, "%d", hh + 90); assert(is(start(1, 0, 0, s, NULL), 1.0f, 0.0f));   // a rewrite whose stub only lowers the size: rows above its own refused
    snprintf(s, sizeof s, "%dp", hh); assert(is(start(2, 1, 0, s, "0.75"), 1.0f, 1.0f));   // not a number: refused, and the factor beside it is not taken instead
    assert(is(start(2, 1, 0, "", NULL), 1.0f, 1.0f));
    // Console mode counts from its own rows, and takes none above them here
    snprintf(s, sizeof s, "%d", dk); assert(is(start(2, 1, 1, s, NULL), 1.0f, 1.0f));
    snprintf(s, sizeof s, "%d", dk * 5 / 6); f = start(2, 1, 1, s, NULL); assert(f.view == 1.0f && f.level == (float)(dk * 5 / 6) / (float)dk);
    snprintf(s, sizeof s, "%d", dk * 5 / 4); assert(is(start(2, 1, 1, s, NULL), 1.0f, 1.0f));
    printf("t_render_rows: PASS (own rows %d handheld, %d console)\n", hh, dk);
    return 0;
}
