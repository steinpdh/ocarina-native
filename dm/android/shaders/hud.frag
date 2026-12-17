#version 450
// The performance overlay's block over the picture (front_android.c hud_draw): Hud.java's bitmap, premultiplied RGBA one word a pixel (red in its low byte), from a
// storage buffer, blended ONE / ONE_MINUS_SRC_ALPHA, so the game shows through where the block's background is partly transparent (DM_HUD_TRANSPARENCY) and outside
// its rounded corners. srgb: the swapchain encodes what it is given, so the bitmap's sRGB values are taken to linear first (unpremultiplied for it)
layout(std430, set = 0, binding = 0) readonly buffer Px { uint px[]; };
layout(push_constant) uniform PC { int stride, w, h, srgb; } pc;
layout(location = 0) out vec4 o;
void main() {
    ivec2 q = ivec2(gl_FragCoord.xy);
    if (q.x >= pc.w || q.y >= pc.h) discard;
    vec4 c = unpackUnorm4x8(px[q.y * pc.stride + q.x]);
    if (pc.srgb != 0 && c.a > 0.0) {
        vec3 u = clamp(c.rgb / c.a, 0.0, 1.0);
        u = mix(u / 12.92, pow((u + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), u));
        c.rgb = u * c.a;
    }
    o = c;
}
