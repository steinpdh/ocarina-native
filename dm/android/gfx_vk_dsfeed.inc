// ---------------- The depth attachment sampled in its own pass (nvn_mtl.m fb_depth_rule) ----------------
// On the console a draw that samples its pass's depth attachment reads what is stored when it starts, and NVN makes rendering visible to texture reads only through a
// barrier. In Vulkan the same draw is a feedback loop: with depth writes on its result is undefined, and on a tiler it reads whatever the image's memory held when the
// pass last stored it, which depends on where the replay happened to cut the pass (a chunk sent mid-pass, g_mid_draws, falls elsewhere every frame). Ocarina of Time's
// translucent passes draw into a copy of the scene depth and sample that same image: the Ice Cavern's clear-ice layers (fragment a431c39e4efba8ca, five draws with
// LEQUAL and depth writes on) fade by the distance between their own depth and the sampled one. (That floor's occasional flash stays with the rule on or off: open.)
// As on the Mac, by what the pass and the draw write:
// - a draw that writes depth or stencil and samples the attachment through a texture slot reads a copy of it, taken when such a draw first needs it (the pass ended for
//   the copy and begun again) and reused until the game's next barrier or submission;
// - a draw that samples it after an earlier draw of the pass wrote depth or stencil, and writes none itself, ends the pass first and reads the stored depth;
// - a draw that samples it first in its pass reads it directly, and a later draw of that pass that writes depth or stencil ends the pass first.
// Only texture slots of a draw's own stages that name the attachment's vtex (a texture over the same storage resolves to it: vt_get_ share); a view that is not the
// attachment's level and layer alone, a layered or multisample attachment, reads it directly as before. DM_VK_FB_DEPTH=0 (env.txt): all of them read it directly, as before
static int g_dsf_dsw = -1;   // the draw being bound (dsf_begin): -1 none (a dispatch, a draw under rasterizer discard, no depth attachment), else whether it writes depth or stencil
static int g_dsf_read;   // the draw being bound samples the attachment directly (dsf_tex): its pass is marked so once it is drawn (dsf_end)
static uint64_t g_dsf_bar = 1;   // game barriers (OP_BARRIER with bits) and submissions (mtl_sub_begin): a copy is reused until the next
static uint64_t g_dsf_copies, g_dsf_reuse, g_dsf_rsplit, g_dsf_wsplit, g_dsf_direct, g_dsf_n;   // copies taken, draws that reused one, passes ended before a reader / a writer, writers left reading directly
typedef struct { const vtex *src; uint64_t ser, bar, use; uint32_t lv, ly; vtex *snap; } dsf_ent;
static dsf_ent g_dsf[4]; static uint64_t g_dsf_use;
static int dsf_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_FB_DEPTH"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_FB_DEPTH=0: draws that sample their pass's depth attachment read it in the pass, as before"); }
    return v;
}
// the bound state writes the prepared pass's depth or stencil (NVN's stencil op KEEP is 1: stop)
static int dsf_writes(void) {
    if (!P.key.depth || !P.dv) return 0;
    if (D.ds.dt && D.ds.dw) return 1;
    if (D.ds.st && (P.dv->aspect & VK_IMAGE_ASPECT_STENCIL_BIT)) { unsigned o[6] = {D.ds.fail_f, D.ds.zfail_f, D.ds.zpass_f, D.ds.fail_b, D.ds.zfail_b, D.ds.zpass_b};
        for (int i = 0; i < 6; i++) if (o[i] >= 2 && o[i] <= 8) return 1; }
    return 0;
}
// a draw's binding begins (after rp_prepare, before stage_set): on: a rasterized draw into the prepared pass
static void dsf_begin(int on) { g_dsf_dsw = on && P.dv && dsf_on() ? dsf_writes() : -1; g_dsf_read = 0; }
// before rp_start: a draw that writes depth or stencil after a draw of the open pass read the attachment directly begins a pass of its own
static void dsf_start(void) {
    if (g_dsf_dsw <= 0 || !P.active || !P.dread) return;
    rp_end(); g_dsf_wsplit++;
    if (g_dsf_wsplit == 1 || g_dsf_wsplit == 1000 || g_dsf_wsplit % 100000 == 0)
        LOG("[vk] same-pass depth sampling: pass end #%llu before a draw that writes the depth attachment s%llu an earlier draw of its pass sampled", (unsigned long long)g_dsf_wsplit, (unsigned long long)P.dv->serial);
}
// after the draw is recorded in its pass
static void dsf_end(void) {
    if (g_dsf_dsw >= 0 && P.active) { if (g_dsf_read) P.dread = 1; if (g_dsf_dsw > 0) P.dwrote = 1; }
    g_dsf_dsw = -1; g_dsf_read = 0;
}
// the copy of attachment v's level and layer the draw reads (made or reused), or NULL: it reads v directly
static vtex *dsf_snap(vtex *v, const view_t *vv, VkImageViewType vt, const char *key) {
    if (v->samples > 1 || P.layers > 1 || (vt != VK_IMAGE_VIEW_TYPE_2D && vt != VK_IMAGE_VIEW_TYPE_2D_ARRAY)) return NULL;
    uint32_t bl = vv && vv->set_levels ? vv->base_level : 0, nl = vv && vv->set_levels && vv->nlevels ? vv->nlevels : (v->levels > bl ? v->levels - bl : 0);
    uint32_t by = vv && vv->set_layers ? vv->min_layer : 0, ny = vv && vv->set_layers && vv->nlayers ? vv->nlayers : (v->layers > by ? v->layers - by : 0);
    if (bl != P.dlv || nl != 1 || by != P.dly || ny != 1) return NULL;
    uint32_t w = v->w >> bl ? v->w >> bl : 1, h = v->h >> bl ? v->h >> bl : 1;
    dsf_ent *e = NULL;
    for (int i = 0; i < 4 && !e; i++) if (g_dsf[i].snap && g_dsf[i].src == v && g_dsf[i].ser == v->serial && g_dsf[i].lv == bl && g_dsf[i].ly == by) e = &g_dsf[i];
    if (e && e->snap->w == w && e->snap->h == h && e->snap->fmt == v->fmt && e->bar == g_dsf_bar) { e->use = ++g_dsf_use; g_dsf_reuse++; return e->snap; }
    if (!e) {   // by rank: unused, then not live with the same shape, then not live, then the least recently used
        int best = 1 << 30;
        for (int i = 0; i < 4; i++) { dsf_ent *c = &g_dsf[i]; int live = c->snap && c->bar == g_dsf_bar, same = c->snap && c->snap->w == w && c->snap->h == h && c->snap->fmt == v->fmt;
            int r = !c->snap ? 0 : !live && same ? 1 : !live ? 2 : 3;
            if (r < best || (r == best && c->use < e->use)) { best = r; e = c; } }
    }
    if (e->snap && (e->snap->w != w || e->snap->h != h || e->snap->fmt != v->fmt)) { vt_destroy(e->snap); e->snap = NULL; }
    e->src = NULL;
    if (!e->snap) {
        tex_t t; memset(&t, 0, sizeof t); t.magic = MAGIC('T', 'E', 'X', 0); t.serial = ~0x20000ull - g_dsf_n++; t.d.target = NVN_TEXTURE_TARGET_2D; t.d.format = v->desc.format;
        t.d.width = w; t.d.height = h; t.d.depth = 1; t.d.levels = 1;
        vtex *s = vt_create(&t);   // (cleared: it ends the open pass)
        if (!s || s->fmt != v->fmt || s->aspect != v->aspect) { if (s) vt_destroy(s);
            RED_ONCE(210, "same-pass depth sampling: no copy of depth attachment s%llu (format %d) could be made; draws read it in the pass", (unsigned long long)v->serial, v->fmt); return NULL; }
        e->snap = s;
    }
    VkCommandBuffer c = cb(); if (!c) return NULL;   // outside the pass: cb ends it, and the next rp_start begins it again on the same targets
    cb_barrier();
    VkImageCopy r[2]; uint32_t n = 0;
    for (int a = 0; a < 2; a++) { VkImageAspectFlags b = a ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT; if (!(v->aspect & b)) continue;
        r[n++] = (VkImageCopy){.srcSubresource = {b, bl, by, 1}, .dstSubresource = {b, 0, 0, 1}, .extent = {w, h, 1}}; }
    vkCmdCopyImage(c, v->img, VK_IMAGE_LAYOUT_GENERAL, e->snap->img, VK_IMAGE_LAYOUT_GENERAL, n, r);
    cb_barrier();
    e->src = v; e->ser = v->serial; e->lv = bl; e->ly = by; e->bar = g_dsf_bar; e->use = ++g_dsf_use; g_dsf_copies++;
    if (g_dsf_copies == 1 || g_dsf_copies == 10 || g_dsf_copies == 1000 || g_dsf_copies % 100000 == 0)
        LOG("[vk] same-pass depth sampling: copy #%llu, %llu draws reused one (shader %s samples its depth attachment s%llu %ux%u format %d while writing it; DM_VK_FB_DEPTH=0: off)",
            (unsigned long long)g_dsf_copies, (unsigned long long)g_dsf_reuse, key, (unsigned long long)v->serial, w, h, v->fmt);
    return e->snap;
}
// stage_set: a texture slot of the draw being bound (g_dsf_dsw >= 0) names its pass's depth attachment v through view vv of type vt. Returns the image to view: a copy (viewed
// at its level 0 and layer 0), or v itself, read directly (the pass ended first when an earlier draw of it wrote depth or stencil)
static vtex *dsf_tex(vtex *v, const view_t *vv, VkImageViewType vt, const char *key) {
    if (g_dsf_dsw > 0) {
        vtex *s = dsf_snap(v, vv, vt, key); if (s) return s;
        if (!g_dsf_direct++) LOG("[vk] same-pass depth sampling: shader %s samples its depth attachment s%llu while writing it through a view no copy stands in for (levels or layers); read in the pass", key, (unsigned long long)v->serial);
        g_dsf_read = 1; return v;
    }
    if (P.active && P.dwrote) { rp_end(); g_dsf_rsplit++;
        if (g_dsf_rsplit == 1 || g_dsf_rsplit == 1000 || g_dsf_rsplit % 100000 == 0)
            LOG("[vk] same-pass depth sampling: pass end #%llu, shader %s samples the depth attachment s%llu an earlier draw of its pass wrote", (unsigned long long)g_dsf_rsplit, key, (unsigned long long)v->serial); }
    g_dsf_read = 1; return v;
}
