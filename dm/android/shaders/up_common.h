// What the upscaler passes in place of a game's upscaler network share (gfx_vk_upsq.inc: up_bicubic.comp, up_sgsr.comp, up_easu.comp, up_rcas.comp, up_scaleforce.comp): the input as a
// sampled texture, the output an RGBA16F image (the replay's intermediate, which a blit turns into the network's output format), one output pixel per invocation.
// Push constants: con0-con3 FSR's EASU constants (FsrEasuCon), size the output's, sharp a pass's sharpness, flags bit 0: square on the way out. The network's input is
// square-root colour (Ocarina of Time's pre-pass a335c1db6270c355), close to the gamma-2 space these filters are made for, and its output linear colour: the last pass squares
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D src;
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D dst;
layout(push_constant) uniform P { uvec4 con0, con1, con2, con3; uvec2 size; float sharp; uint flags; } pc;
// No negative (a filter's overshoot below black; the output's unsigned format has none) and no NaN (one spreads through every later blur of the game's)
void up_store(ivec2 p, vec3 c) {
    c = max(mix(c, vec3(0.0), isnan(c)), vec3(0.0));
    if ((pc.flags & 1u) != 0u) c *= c;
    imageStore(dst, p, vec4(c, 1.0));
}
