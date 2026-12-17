# The Legend of Zelda: Ocarina of Time (0400486024DEC000): the rewriter's patches of this game's own code. dm/tools/patch_nso.py loads every profile's patches.py;
# MATCH_FRAME_STEP as described there ("Registered patches"). Patches of Nintendo SDK module builds are in dm/tools/sdk_patches.py
from nso_asm import ADRP, B

# The game's frame ratio. Once a frame the function at main+0x6e6be0 (v131072) divides its base rate (60.0, or 30.0 while bit 0 of [x21+0x24f] is set) by the int frame rate at
# [x21+0x2c8] (fdiv s8,s1,s0 at +0xe4) and hands the result to the time object (main+0x3b4e300: ratio at +0x10, 1 / ratio at +0x14, round(60 / ratio) at +0x1c), which the game
# steps by; the frame's own time never enters it, so a frame that takes two vsyncs at rate 60 plays at half speed. The stub gives the ratio the host's step instead: step × base / 60
# (the division's value when the host keeps frames 60 / rate vsyncs), and counts the vsyncs stepped. Until the host has decided a step, and at fps_target 0, the division runs.
# s0 and x16 / x17 are free there (s0 is written again on every path before it is read; the function uses neither x16 nor x17); s1 keeps the base rate.
# Lichii (a GPL emulator; only the fact was taken) found the division (its notes: main+0x6E6CC4, 60 / [x21+0x2C8])
# The unlocked frame rate (state +0xa0 set, DM_FPS_UNLOCK; capability FPS_UNLOCK): the ratio is the time since the last call instead, elapsed seconds × base rate, the guest's
# system counter (31.25 MHz) read through a cntpct gate, the last reading kept at state +0xa8; at most 0.1 s a call (after a stall or a pause), and the division's value on the
# first call. The game then plays at real speed whatever the frames take, and the host presents each frame as it is ready instead of holding whole vsyncs (hle_nvn.c
# fps_unlocked). With a step from the host (state +0xb0: the hold in counter ticks, the frame's time on screen) the stub takes it instead, plus one refresh (+0xb8) a frame
# while the host has issued refreshes a late frame lost (+0xc0) that it has not paid (+0xc8): the Mac's frame step with its catch-up, in the screen's refreshes (hle_nvn.c
# ul_step). After Lichii's FPS Unlock add-on and BananaNative's form of it (dm/games/0400486024DEC000/patches.py lichii_options, GPL), which patch this same division
def frame_step(ctx):
    here, emit, fs_site, fs_put, FS_STATE_OFF, base = ctx.here, ctx.emit, ctx.site, ctx.put, ctx.state, ctx.base
    site = base + 0xe4
    fs_site(site, '2818201e')   # fdiv s8,s1,s0
    start = here(); emit(ADRP(16, here(), FS_STATE_OFF))
    emit(0xb940a211)   # ldr w17,[x16,#0xa0]    unlocked frame rate
    emit(0x35000231)   # cbnz w17,unlock (+17)
    for w in (0xb9400211,   # ldr w17,[x16]          target fps (0 = off)
              0x340001b1,   # cbz w17,orig (+13)
              0xb9402211,   # ldr w17,[x16,#0x20]    step in vsyncs
              0x34000171,   # cbz w17,orig (+11)     not decided yet
              0x1e230220,   # ucvtf s0,w17
              0xf9401a10,   # ldr x16,[x16,#0x30]
              0x8b110210):  # add x16,x16,x17
        emit(w)
    emit(ADRP(17, here(), FS_STATE_OFF))
    for w in (0xf9001a30,   # str x16,[x17,#0x30]    vsyncs stepped
              0x1e210808,   # fmul s8,s0,s1          step × base rate
              0x52a84e10,   # mov w16,#0x42700000    60.0
              0x1e270200,   # fmov s0,w16
              0x1e201908):  # fdiv s8,s8,s0          / 60
        emit(w)
    emit(B(here(), site + 4))
    emit(0x1e201828); emit(B(here(), site + 4))   # orig: fdiv s8,s1,s0; back
    assert here() == start + 19 * 4, 'frame ratio: the unlock branch'
    emit(0x1e201828)   # unlock: fdiv s8,s1,s0     the first call's ratio
    ctx.counter(16, site)   # x16 = the guest's system counter
    emit(ADRP(17, here(), FS_STATE_OFF))
    for w in (0xf9405631,   # ldr x17,[x17,#0xa8]    the last reading
              0xb4000451):  # cbz x17,first (+34)
        emit(w)
    first_at = here() + (16 + 17) * 4
    emit(0xcb110211)   # sub x17,x16,x17        ticks since
    # The host's step (state +0xb0, the hold in counter ticks; 0: the ticks as measured), and one refresh more (+0xb8) while the host has issued catch-up refreshes (+0xc0)
    # this stub has not paid (+0xc8): the step of hle_nvn.c ul_step. x0..x3 are the caller's: kept on the stack meanwhile; no flags are set
    emit(0xa9bf07e0)   # stp x0,x1,[sp,#-16]!
    emit(0xa9bf0fe2)   # stp x2,x3,[sp,#-16]!
    emit(ADRP(0, here(), FS_STATE_OFF))
    for w in (0xf9405801,   # ldr x1,[x0,#0xb0]      the host's step
              0xb4000141,   # cbz x1,keep (+10)      none: the ticks as measured
              0xf9406002,   # ldr x2,[x0,#0xc0]      refreshes issued
              0xf9406403,   # ldr x3,[x0,#0xc8]      paid
              0xcb030042,   # sub x2,x2,x3
              0xb40000a2,   # cbz x2,step (+5)
              0x91000463,   # add x3,x3,#1
              0xf9006403,   # str x3,[x0,#0xc8]      one more paid
              0xf9405c02,   # ldr x2,[x0,#0xb8]      a refresh
              0x8b020021,   # add x1,x1,x2
              0xaa0103f1,   # step: mov x17,x1
              0xf9006811,   # keep: str x17,[x0,#0xd0]  the step taken, for the host's frame table (@ustep_ms)
              0xa8c10fe2,   # ldp x2,x3,[sp],#16
              0xa8c107e0,   # ldp x0,x1,[sp],#16
              0x9e220220):  # scvtf s0,x17
        emit(w)
    emit(ADRP(17, here(), FS_STATE_OFF))
    for w in (0xf9005630,   # str x16,[x17,#0xa8]
              0x528e0bf0,   # movz w16,#0x705f
              0x72a66130,   # movk w16,#0x3309,lsl #16   1 / 31,250,000
              0x1e270208,   # fmov s8,w16
              0x1e280800,   # fmul s0,s0,s8          seconds
              0x1e2703e8,   # fmov s8,wzr
              0x1e286800,   # fmaxnm s0,s0,s8        at least 0
              0x529999b0,   # movz w16,#0xcccd
              0x72a7b990,   # movk w16,#0x3dcc,lsl #16   0.1
              0x1e270208,   # fmov s8,w16
              0x1e287800,   # fminnm s0,s0,s8        at most 0.1 s
              0x1e210808):  # fmul s8,s0,s1          × base rate
        emit(w)
    emit(B(here(), site + 4))
    assert here() == first_at, 'frame ratio: the first reading branch'
    emit(ADRP(17, here(), FS_STATE_OFF))
    emit(0xf9005630)   # first: str x16,[x17,#0xa8]
    emit(B(here(), site + 4))
    ctx.capabilities.add('FPS_UNLOCK')
    fs_put(site, [B(site, start)], 'frame ratio: the host\'s step × base rate / 60 instead of base rate / the game\'s frame rate (state page target fps; 0 = the game\'s ratio), '
           'or with the unlocked frame rate (state +0xa0) the seconds since the last frame × base rate')
    dynamic_resolution(ctx)
    render_scale(ctx)
    shadow_tier(ctx)

# The game's dynamic resolution (game__gfx__DynamicResolutionParam: LoadThreshold, ReduceCounterMax, IncreaseCounterMax and a list of levels, each a ResolutionReduceScale and a
# Priority; on v131072 levels 0..9 at 0.75..0.333 of 2048x1152, 1536x864 to 683x384). Its update (main+0x805aa0) reads the frame's GPU load (about 0.2 ms a unit) into +0x8, subtracts
# its small model of the fixed costs and divides the rest by the square of the current scale: it takes the rest of the frame's cost to grow with the pixel count, as on the Switch 2
# its constants were tuned for. The level function (main+0x8065e0) adds that back times each level's scale squared and returns the best level under the threshold (+0x10, 83 = about
# 16.4 ms). On Apple GPUs this game's cost hardly depends on the resolution (mesh, compute and the upscaler's fixed 2048x1152 dominate): 683x384 cost 14.3 ms and 1536x864 14.7 ms on
# an M4 Pro, yet at 683x384 the extrapolation put 1536x864 at about 300 units against the 83 it allows, so the controller sat at its floor for good (game note, Dynamic resolution).
# The stub replaces the level function. With DM_DYNAMIC_RESOLUTION 0 (the default; state +0x40 0) it returns 0: full resolution. With 1 it climbs on what was measured at each
# level, with no model of how the cost grows: one level down when the load (+0x8) has been over the threshold for 8 calls in a row, and that level is marked as not fitting; one level
# up when the load fits and the level above was never measured, fitted when it was last measured, or was measured more than 600 calls (about 10 s) ago; else the current level
# (+0x174). Nothing is decided or recorded until a level has held 8 calls: the load is read a few frames late, so before that it may be the previous level's. The 8 calls over in a
# row keep a single slow frame, or the first frames at a new size (its render targets), from marking a level that fits (on the full library at level 1: one burst to 90 against loads
# of 77-80 at levels 2 and 1). The game's counters still pace the steps (down after ReduceCounterMax frames, up after IncreaseCounterMax); its level count (+0x1a0) is the floor.
# The memory is in the state page: +0x200 calls, +0x204 the last call's level, +0x208 calls at it, +0x20c calls over in a row, +0x210 the load measured at each level (16 floats),
# +0x250 the call it was measured at (0 = never). Run against a model of the update (a level moves after the stub asked 5 times up or 2 times down; the load two frames late): a load
# of 70 at every level climbs from the floor to full size in 9 steps, as does Ocarina's measured 72-80 with a spike every 37 frames and a burst after each change; a load that grows
# with the pixel count settles at the highest level that fits and tries the one above once per 600 calls; a scene that gets lighter climbs again, a heavier one steps down.
# Render scale (state +0x10, a float the loader writes from DM_RENDER_ROWS or DM_RENDER_SCALE; 0 or 1.0 = not set, the paths above): the stub returns the game's own level whose
# ResolutionReduceScale is nearest that fraction of level 0's, every call, so the update walks there and holds it, whatever the load. A factor above 1.0 is nearest level 0, the
# largest: the stub holds it, and the view-size stubs below (render_scale) take the picture above the game's own size. The game's levels are the controller's sead
# list (its sentinel at +0x190, the first node at +0x198, each node's next at +8, the count at +0x1a0; each level's scale sits 8 bytes before its node and its priority 4 before),
# which the original function walks the same way to price each level. The game sizes its 3D views by the level (its width rounded to its alignment, +0x80), so the picture takes
# one of its own sizes, not the fraction itself: eight levels in handheld mode (1440x810 to 854x480), ten in console mode (to 0.33334); a slider at 0.75 gives the level nearest
# 0.5625 (the game note has the table). The rounding keeps
# every reader of the scale (the upscaler network's input size, the shader ratio) the game's own. A tie keeps the larger picture; no levels (an empty list) gives 0. The level
# count, not the list alone, ends the walk, as the original's loop does. Checked natively (stub/test.c of the oot-scale session) over the slider's values, a 2-level tie, a count
# under the list's length, an empty list, and the climb's first call unchanged with the scale at 1.0 (2026-11-12).
# The function is a leaf: x2..x11, x16, x17 and s0..s2 are free, w0 its only result (the original also stores its predicted cost at +0x18, which only it and the update's own
# decision read). The update's fingerprint is required too: +0x8 and +0x174 are its fields
drs_controller = (   # drs_stub.s, assembled with clang; x0 the controller, x16 the state page (the ADRP before it)
    0xb9401211, 0x340003f1, 0x52091a22, 0x340003a2,                                                   # render scale (state +0x10): 0 or 1.0, the paths below
    0xf940cc02, 0x91064003, 0xeb03005f, 0x540002e0,                                                   # the level list's first node and sentinel; empty: level 0
    0x1e270220, 0xbc5f8041, 0x1e210800, 0xb941a004, 0x1e27f002, 0x2a1f03e5, 0x2a1f03e6,               # the scale asked = fraction x level 0's; count; nearest so far
    0xbc5f8041, 0x1e203821, 0x1e20c021, 0x1e222020, 0x54000065, 0x1e204022, 0x2a0503e6,               # |level's scale - asked| smaller: this level
    0xf9400442, 0x110004a5, 0xeb03005f, 0x54000060, 0x6b0400bf, 0x54fffe83, 0x2a0603e0, 0xd65f03c0,   # next node, to the sentinel or the count; the nearest level
    0x2a1f03e0, 0xd65f03c0,                                                                           # no levels: 0
    0xb9404211, 0x35000071, 0x2a1f03e0, 0xd65f03c0,                                                   # off (state +0x40 0): level 0
    0xbd400800, 0xbd401001, 0xb9417402, 0xb941a003, 0x7100005f, 0x1a9fa042, 0x528001e9, 0x6b09005f,   # load, threshold, level (0..15), count
    0x1a89d042, 0xb9420204, 0x11000484, 0xb9020204, 0xb9420605, 0xb9420a06, 0x6b0200bf, 0x1a8617e6,   # calls + 1; calls at this level
    0xb9020602, 0xb9020a06, 0x35000046, 0xb9020e1f, 0x91084207, 0x91094208, 0x710020df, 0x5400040b,   # a new level: none over; under 8 calls: stay
    0x1e212000, 0x540001ad, 0xb9420e0b, 0x1100056b, 0xb9020e0b, 0x7100217f, 0x5400032b,               # over: under 8 in a row, stay
    0xbc2258e0, 0xb8225904, 0x51000469, 0x1100044a, 0x6b09015f, 0x1a89d140, 0xd65f03c0,               # 8 in a row: record it, down one (to the floor)
    0xb9020e1f, 0xbc2258e0, 0xb8225904, 0x34000182, 0x51000449, 0xb869590a, 0x340000ea, 0x4b0a008a,   # fits: record it; at 0 stay; the level above's record
    0x7109615f, 0x54000088, 0xbc6958e2, 0x1e212040, 0x540000aa, 0x2a0903e0, 0xd65f03c0,               # never, stale or fitting: up one
    0x2a1f03e0, 0xd65f03c0, 0x2a0203e0, 0xd65f03c0)                                                   # 0; or stay
def dynamic_resolution(ctx):
    here, emit, fs_site, fs_put, FS_STATE_OFF = ctx.here, ctx.emit, ctx.site, ctx.put, ctx.state
    site = ctx.others.get('dynamic resolution')
    if site is None or ctx.others.get('dynamic resolution update') is None: return   # not both found in this build (a red line from the locator): the game's own dynamic resolution
    fs_site(site, '017c40bd')   # ldr s1,[x0,#0x7c]
    start = here(); emit(ADRP(16, here(), FS_STATE_OFF))
    for w in drs_controller: emit(w)
    fs_put(site, [B(site, start)], 'dynamic resolution level: the game\'s level nearest the host render scale (state +0x10, DM_RENDER_SCALE); else 0 (full resolution), or with state +0x40 (DM_DYNAMIC_RESOLUTION) a climb on the load measured at each level')
    ctx.render_scale = 1   # the stub takes a render scale (lowering only): the fixups table says RENDER_SCALE 1, and the launchers offer the setting (2 with the view-size stubs: render_scale)
    ctx.capabilities.add('DYNAMIC_RESOLUTION')

# 3D views above the game's own size (state +0x294, a float the loader writes: the render scale when it is above 1.0, from DM_RENDER_ROWS or DM_RENDER_SCALE, else 1.0; dm/host/loader.c).
# The views' sizes come from the scale the engine stores at +0xd48 of its view-size update (str s0,[x20,#0xe5c]; v131072 main+0x31d3200, found by its fingerprint; the only float
# store to #0xe5c in main): the level's ResolutionReduceScale (0.75 at level 0) normalized by [x20+0xe58] / [x20+0xe50], the fraction of the frame buffer the views take: 810 of
# the handheld output's 1080 rows at level 0. That store and the size loop after it (+0xdd8, which clears the "scale changed" bit 3 of [x20+0xe2c]) run only in a frame where the
# dynamic-resolution update (main+0x805aa0, which always returns the level's float scale in w0) answers status 0, a new scale: at a steady level it answers status 2, so a stub at
# the store alone changes nothing until the level changes.
# Two stubs. At the update's answer (+0xce4, ubfx of its status byte) a factor other than 1.0 (a positive float under 31.0) whose last stored value (state +0x290) does not match
# [x20+0xe5c] makes any status but 1 a 0, so that frame recomputes the sizes (and again if [x20+0xe5c] is ever reset). At the store (+0xd48) the freshly computed s0 is multiplied
# by the factor, held to 1.0 (the frame buffer's own size, where the game's upscaler has nothing left to scale: a factor of 4/3 in handheld mode) and recorded at state +0x290.
# A factor of 0 or 1.0 runs the game's own code and clears +0x290; a return to 1.0 after a scaled size recomputes once more at the game's own. Registers and flags are preserved
# except x8 (the status, read next) and s0 (stored, dead after +0xd48: reloaded at +0xd84). The level stub above holds level 0 under such a factor (it reads the same factor at
# state +0x10), so the size is fixed. The game does not draw the fraction itself: it takes the next of its upscaler's sizes at or above it (main+0x6552c0 walks the networks'
# table; game note, Render scale: 1600x900, 1707x960 and 1920x1080 above 1440x810 in handheld mode), so a float's last bit in the product does not change the picture.
# Its own field, not the level stub's +0x10 (which the Mac's stubs of this pair read): there a factor below 1.0 picks a level, and must not shrink that level's views again.
# The render targets' memory stays the game's own (its 305 MiB budget; no stub there): handheld mode's 1920x1080 output with 3D views of that size ran in it on a Mac
# (2026-11-23; game note, Render scale). Console mode's sizes above its own are not checked against it, so the loader takes a factor above 1.0 in handheld mode only (the
# RENDER_VIEW_SCALE capability; game note, open)
def render_scale_status_body(state_adrp):   # 24 words; state_adrp is word 4 (ADRP x16, state; mov x16,x1 in the native test)
    return (
        0xd3609c08,  # ubfx x8,x0,#32,#8      the original
        0xa9be47f0,  # stp x16,x17,[sp,#-32]!
        0xd53b4210,  # mrs x16,nzcv
        0xf9000bf0,  # str x16,[sp,#16]
        state_adrp,  # x16 = the state page
        0xb9429611,  # ldr w17,[x16,#0x294]   the factor's bits
        0x340001f1,  # cbz w17,done           0: none
        0x53137e31,  # lsr w17,w17,#19
        0x7120fe3f,  # cmp w17,#0x83f
        0x54000182,  # b.hs done              31.0 or more, negative, not a number: none
        0xb9429611,  # ldr w17,[x16,#0x294]
        0x52091a31,  # eor w17,w17,#0x3f800000
        0xb9429210,  # ldr w16,[x16,#0x290]   the last scaled value stored
        0x35000071,  # cbnz w17,scaled
        0x340000f0,  # cbz w16,done           1.0 and nothing scaled: the game's own
        0x14000004,  # b force                1.0 after a scaled size: once more
        0xb94e5e91,  # scaled: ldr w17,[x20,#0xe5c]
        0x6b11021f,  # cmp w16,w17
        0x54000060,  # b.eq done              the game holds the scaled value
        0x7100051f,  # force: cmp w8,#1
        0x1a9f0108,  # csel w8,w8,wzr,eq      status 0: new sizes this frame
        0xf9400bf0,  # done: ldr x16,[sp,#16]
        0xd51b4210,  # msr nzcv,x16
        0xa8c247f0)  # ldp x16,x17,[sp],#32

def render_scale_store_body(state_adrp):   # 23 words; state_adrp is word 2
    return (
        0xadbf7ffe,  # stp q30,q31,[sp,#-32]!
        0xa9bf47f0,  # stp x16,x17,[sp,#-16]!
        state_adrp,  # x16 = the state page
        0xd53b4211,  # mrs x17,nzcv
        0xbd42961e,  # ldr s30,[x16,#0x294]   the factor
        0x1e2023c8,  # fcmp s30,#0.0
        0x5400018d,  # b.le own
        0x1e2e101f,  # fmov s31,#1.0
        0x1e3f23c0,  # fcmp s30,s31
        0x54000120,  # b.eq own
        0x1e27f01f,  # fmov s31,#31.0
        0x1e3f23c0,  # fcmp s30,s31
        0x540000ca,  # b.ge own
        0x1e3e0800,  # fmul s0,s0,s30         the game's scale x the factor
        0x1e2e101f,  # fmov s31,#1.0
        0x1e3f7800,  # fminnm s0,s0,s31       at most the frame buffer's size
        0xbd029200,  # str s0,[x16,#0x290]    the scaled value, for the status stub
        0x14000002,  # b store
        0xb902921f,  # own: str wzr,[x16,#0x290]
        0xbd0e5e80,  # store: str s0,[x20,#0xe5c]   the original
        0xd51b4211,  # msr nzcv,x17
        0xa8c147f0,  # ldp x16,x17,[sp],#16
        0xacc17ffe)  # ldp q30,q31,[sp],#32

def render_scale(ctx):
    here, emit = ctx.here, ctx.emit
    fn = ctx.others.get('render scale')
    if fn is None or ctx.render_scale != 1: return   # the view-size update is not in this build (a red line from the locator), or the level stub that holds level 0 under a factor is not placed: sizes up to the game's own
    status, store = fn + 0xce4, fn + 0xd48
    ctx.site(status, '089c60d3')   # ubfx x8,x0,#32,#8
    s = here()
    for w in render_scale_status_body(ADRP(16, s + 4 * 4, ctx.state)): emit(w)
    emit(B(here(), status + 4))
    ctx.put(status, [B(status, s)], 'dynamic-resolution status: a 3D size above the game\'s own that is not stored yet asks for new sizes (state +0x294, DM_RENDER_ROWS)')
    ctx.site(store, '805e0ebd')    # str s0,[x20,#0xe5c]
    s = here()
    for w in render_scale_store_body(ADRP(16, s + 4 * 2, ctx.state)): emit(w)
    emit(B(here(), store + 4))
    ctx.put(store, [B(store, s)], '3D view scale: the game\'s own x the factor of a size above its own (state +0x294, DM_RENDER_ROWS), at most the frame buffer\'s size')
    ctx.render_scale = 2   # with the level stub: factors up to the frame buffer's size (4/3 in handheld mode; RENDER_SCALE is a whole number, and the store holds the product to it)
    ctx.capabilities.add('RENDER_VIEW_SCALE')   # the loader writes a factor above 1.0 to state +0x294, in handheld mode only

# Shadow map size tier (state +0x298, a u32 the loader writes from DM_SHADOW_TIER; 0 = the game's own). The game's graphics mode setup (main+0xe830d0 on v131072) reads its mode
# byte (+0x2e9 of the object at main+0x4c7e740) and stores a tier byte at +0x21 of its shadow settings (gfx system +0xb30; strb at main+0xe83210): 0 in handheld mode (mode 3:
# mov x1, xzr at +0x44), 1 in console mode (modes 1 and 2), 2 for mode 0. The cascades' size function (main+0x472370) indexes a u16 table at +0x78 of the same object by the
# tier (6 bytes a tier: 1000 / 1400 / 1600, 1600 / 2000 / 2200, 3072 / 3072 / 3072) and writes the sun's map size to its views (+0x408 / +0x428, str at main+0x472a04), which the
# shadow pass asks for ("shadow_map_depth", main+0x649460). The views, the cascade matrices and the filter's texel size follow from it, as in console mode. The stub puts the
# state's tier in x1 at +0x44 (handheld mode only: console mode's path is the game's), a value above 2 as 0. The flags it sets are dead: the next read follows a compare (+0x64)
def shadow_tier(ctx):
    fn = ctx.others.get('shadow tier')
    if fn is None: return   # the mode setup is not in this build (a red line from the locator): the game's own tier
    site = fn + 0x44
    ctx.site(site, 'e1031faa')   # mov x1, xzr
    s = ctx.here()
    ctx.emit(ADRP(1, s, ctx.state))
    for w in (0xb9429821,   # ldr w1,[x1,#0x298]    the tier asked
              0x7100083f,   # cmp w1,#2
              0x1a9f9021):  # csel w1,w1,wzr,ls     above 2: the game's own
        ctx.emit(w)
    ctx.emit(B(ctx.here(), site + 4))
    ctx.put(site, [B(site, s)], 'shadow map tier in handheld mode: the tier at state +0x298 (DM_SHADOW_TIER; 0 = the game\'s own, 1000 px; 1 = console mode\'s, 1600 px; 2 = 3072 px)')
    ctx.capabilities.add('SHADOW_TIER')

MATCH_FRAME_STEP = {'main': [
    {'name': 'frame ratio from the host\'s step', 'size': 0x9b4, 'fingerprints': ['6ae2aff5344d14568e4dbaf93455e2d8278384bf892ed6c6eca87fef98fbcd1d'], 'stub': frame_step,   # v131072 main+0x6e6be0
     'others': {'dynamic resolution': {'size': 0x294, 'fingerprints': ['7af6ceb0aedf8e0c17dc08ce17fcd6a7cba6d394a0d09e3b504c6d668dc418e7']},   # v131072 main+0x8065e0
                'dynamic resolution update': {'size': 0xb24, 'fingerprints': ['5a423697838976baf286cffa5e2ceef0d4e037abbcd9d371e90e9e702d61b3d4']},   # main+0x805aa0
                'render scale': {'size': 0xfc8, 'fingerprints': ['2c1804f08798ceee012ae30a1ba6b177a6b6a61ce732185bad28e9989d05e165']},   # main+0x31d3200, the 3D view size update
                'shadow tier': {'size': 0x134, 'fingerprints': ['b97693d11afc6ac26460a601dac544bdffd66b95751d824021686125f9ed63e4']}}},   # main+0xe830d0, the graphics mode setup
]}

# The movie player's pictures per frame. Once a frame the player's update (main+0x3b5ca60 on v131072) adds the frame's time (the time object's +0x18, the frame ratio / 60 s, times
# 60) to a count at +0x8, takes its whole pictures (the movie's rate at the player's +0x324; the title's and the opening's are 60 fps) and advances that many (main+0x3b61ea0 pops them from its
# queue and shows the last), but never more than the player's +0x20 (csel at main+0x3b5cb2c), and the count keeps what was left. The constructor (main+0x3b5cec0) sets +0x20 to
# 1, or to 2 when its last argument is 2 or more (cmp w27, #2; cinc w8, w28, ge at +0x1c4, w28 = 1), and the queue's size at +0x50 to twice that; the game's one caller passes 1
# (main+0x3b5c55c). So a frame of two vsyncs shows one picture where the movie had two, the picture falls behind for good (the count only grows), and the movie's sound, a stream of
# the sound engine on real time, runs ahead and ends before the picture: at a 30 fps frame step a movie played at exactly 0.500 of its speed (58.00 s of movie in 115.95 s) with
# the count at 1,350 pictures after 45 s. The console holds one vsync a frame in its movies, so the limit never shows there; here the frame step hands the game steps of 2 and 3.
# The cut gives the constructor's own value for 2 (+0x20 = 2, +0x50 = 4), so a frame of two vsyncs shows every second picture and a movie that fell behind catches up at two
# pictures a frame: at the 30 fps frame step 1.000 (95.00 s in 94.97 s).
movie_pictures = 'movie pictures a frame: up to 2, the constructor\'s value for an argument of 2 or more, whatever its caller passes (1)'
# The update's cap, 3. The constructor's limit also sizes the decoder's pipeline: the picture pool is twice it (video-frame-count, registered from a four-slot array at the player's
# +0x168, which the teardown frees slot by slot) and the inputs in flight are as many as it (their buffers two slots at +0x188 and +0x190: main+0x3b5ff30 takes slot 0 for an id of
# 2 or more). So 3 cannot be the limit: with the game's pool of 6 the registration wrote over the two input buffers (the game stopped at the movie's start with a copy to a null
# pointer in sdk), and with the pool kept at 4 the third input reused slot 0 while in flight (a VideoToolbox decode error after 150 pictures of the title movie). The frame step's
# largest hold is 3 vsyncs, and with a cap of 2 each such frame left the picture one behind for as long as the step stayed at 2. The update reads the limit only for its cap
# (ldr w9, [x0, #0x20] at +0xc0, before the csel); the cut puts 3 there and leaves the limit, the pool and the inputs at the constructor's 2. The advance pops up to that many from
# its own queue and stops when the queue is empty, so a frame takes a third picture only when the decoder has one.
movie_cap = 'movie update cap: 3 pictures a frame, the frame step\'s largest hold, in place of the limit (2), which also sizes the decoder pipeline'
# The movie's frame, which its event follows. The event that plays a movie (its update main+0x3b3e9a0 on v131072) reads the movie's frame (its vtable's +0x78, main+0x3b3ec10: the
# movie object's int at +0x2f8) and moves its timeline up to it when the timeline is behind (main+0x122d520), then measures the movie's sound stream against it (main+0x3b3ea50).
# The opening's timeline carries its subtitles, the narrator's voice lines (EventFlowMsg/Dm_Kokiri_0000, played with them), its rumble and the title logo
# (EventOpenOpeningTitle). The movie's draw (main+0x3b5c710, and main+0x3b5c870 for its first draw) adds 1 to that frame each frame a picture is on screen (ldr, add #1,
# str at +0xb4 and +0x98), so the frame counts frames drawn, not pictures shown: the same while the player takes one picture a frame, half of them when it takes two. With the
# cut above, a frame of two vsyncs showed the picture in real time but the subtitles and voice at half speed, and the logo, due after the movie's end, never showed. The cut
# sets the frame to the pictures the player has taken (the player's +0xc: its update adds what it advances each frame; reset when a movie starts, as +0x2f8 is), so the
# timeline follows the picture whatever the frame takes. The player is the object at +0x10, already read by both draws (main+0x3b5ce80 on it) just before.
movie_frame = 'movie frame: the pictures the player has taken (its +0xc), not 1 more for each frame drawn'
MATCH_CUTS = {'main': [
    {'name': movie_pictures, 'size': 828, 'fingerprints': ['f61ad468b6b4e1d574fe8678f5a12dfc60e1aab71be7375142a4b48b0d73ce19'],   # v131072 main+0x3b5cec0
     'cuts': [(452, '88b79c1a', '48008052', movie_pictures + ' (cinc w8, w28, ge → mov w8, #2; as v131072 main+0x3b5d084)')]},
    {'name': movie_cap, 'size': 368, 'fingerprints': ['6a29b27559214b3b89cc31a5b85f14bda4a55685f1ae4fe486d53eda66855867'],   # v131072 main+0x3b5ca60, the update
     'cuts': [(192, '092040b9', '69008052', movie_cap + ' (ldr w9, [x0, #0x20] → mov w9, #3; as v131072 main+0x3b5cb20)')]},
    {'name': movie_frame, 'functions': [
        {'size': 344, 'fingerprints': ['cc1ca04feb1ca4e553a6c7a4f36f99b13f56977185eea8ef5cd8dd3dbbdcdbcd'],   # v131072 main+0x3b5c710, the draw
         'cuts': [(180, '88fa42b908050011', '880a40f9080d40b9', movie_frame + ' (ldr w8, [x20, #0x2f8]; add w8, w8, #1 → ldr x8, [x20, #0x10]; ldr w8, [x8, #0xc]; as v131072 main+0x3b5c7c4)')]},
        {'size': 196, 'fingerprints': ['8fe123ca6fcd016cd9c718e5e66035c807b27f63408861235765e47b4ec34da3'],   # v131072 main+0x3b5c870, the first draw
         'cuts': [(152, '88fa42b908050011', '880a40f9080d40b9', movie_frame + ' (the same; as v131072 main+0x3b5c908)')]},
    ]},
]}

BINDING = [
    {'what': 'movie pictures a frame: up to 2', 'now': 'game', 'goal': 'game', 'purpose': 'frame rate',
     'why': "the game's own movie player constructor, found by its function's fingerprint on any build that keeps the function; no other game has it: the fingerprint matches no function in the mains of Donkey Kong Bananza, Splatoon Raiders, Pokopia, Mario Tennis Fever, Switch Sports, Yoshi and the Mysterious Book, Mario Golf, Xenoblade Chronicles 2 or Super Mario 3D All-Stars, and Breath of the Wild's and Tears of the Kingdom's movies go through subsdk0's movie::Decoder, not a player in main",
     'checked': 'v131072 main: one function with this fingerprint, the constructor, its one caller, the update and the advance read by disassembly; the limit and the count read in play with DM_PROBE, the opening movie timed at a 30 fps frame step without and with the cut (2026-11-12)'},
    {'what': 'movie update cap: 3 pictures a frame', 'now': 'game', 'goal': 'game', 'purpose': 'frame rate',
     'why': "the game's own movie player update, found by its function's fingerprint on any build that keeps the function; it goes with the player's two-picture cut and has no wider binding",
     'checked': 'v131072 main: one function with this fingerprint, the cap\'s only read of the limit, the pool and input slots the limit sizes and the advance read by disassembly; the opening with frames forced to three vsyncs at cap 2, limit 3 with pool 4 (decode error) and cap 3 (2026-11-16)'},
    {'what': 'movie frame: the pictures the player has taken', 'now': 'game', 'goal': 'game', 'purpose': 'frame rate',
     'why': "the game's own movie draw functions, found by their functions' fingerprints on any build that keeps them; it is the counter the same game's player keeps, so it goes with the player's two-picture cut and has no wider binding",
     'checked': 'v131072 main: one function with each fingerprint, each with one caller, the event update that reads the frame (vtable +0x78), the timeline and sound syncs and the player\'s +0xc read by disassembly; the opening timed with frames forced to two vsyncs (2026-11-16)'},
    {'what': 'frame ratio from the host\'s step', 'now': 'game', 'goal': 'game', 'purpose': 'frame rate',
     'why': "the game's own frame-ratio division, found by its function's fingerprint on any build that keeps the function",
     'checked': 'v131072 main: one function with this fingerprint, the site and its free registers read by disassembly (2026-11-08); the unlocked branch with the host\'s step, x0..x3 kept on the stack and no flags set, read by disassembly of the rewritten main and run on the Odin 3 (2026-11-30)'},
    {'what': 'dynamic resolution: full size, the level nearest a render scale, or a climb on the load measured at each level', 'now': 'game', 'goal': 'game', 'purpose': 'rendering',
     'why': "the game's own dynamic-resolution level function and update, found by their functions' fingerprints on any build that keeps both; switchable (DM_DYNAMIC_RESOLUTION, DM_RENDER_SCALE)",
     'checked': 'v131072 main: one function with each fingerprint (the level function a leaf, x2..x11 / x16 / x17 / s0..s2 free), its callers, the update and the controller fields read by disassembly, the fields read in play (2026-11-08); the climb run natively against a model of the update and in play to full size (2026-11-09); the level list\'s layout read from the original\'s loop and the render-scale pick run natively over the slider\'s values (2026-11-12)'},
    {'what': '3D views above the game\'s own size, at most the frame buffer\'s (DM_RENDER_ROWS)', 'now': 'game', 'goal': 'game', 'purpose': 'rendering',
     'why': "the game's own view-size update (its test of the dynamic-resolution status and its scale store), found by its function's fingerprint on any build that keeps it; it goes with the level stub above, which holds level 0 under a factor above 1.0",
     'checked': 'v131072 main: one function with this fingerprint (main+0x31d3200, 0xfc8 bytes); the status ubfx at +0xce4, the store at +0xd48 (s0 computed from the update\'s w0 at +0xd34, reloaded at +0xd84), the size loop at +0xdd8 and the upscaler\'s size walk (main+0x6552c0) read by disassembly, the networks\' ratios read from agl_ndsr_vr_light.pck (2026-12-02); both stubs and the level stub under a factor above 1.0 executed natively on ARM64 in test_ocarina_drs.py. Not run in play on Android yet'},
    {'what': 'shadow map tier in handheld mode (DM_SHADOW_TIER)', 'now': 'game', 'goal': 'game', 'purpose': 'rendering',
     'why': "the game's own graphics mode setup (its tier byte for the shadow maps' size), found by its function's fingerprint on any build that keeps it; switchable, the game's own tier by default",
     'checked': 'v131072 main: one function with this fingerprint (main+0xe830d0, 0x134 bytes); its mode branches, the tier store (main+0xe83210), the cascades\' size function (main+0x472370) and its u16 table, the views\' size store (main+0x472a04) and the shadow pass\'s request (main+0x649460) read by disassembly; in play on the Odin 3 the handheld game asked for 1600x1600x3 at tier 1 (DM_NVN_SIZE_TRACE, 2026-12-08)'},
]
