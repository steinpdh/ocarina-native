#version 450
// The performance overlay's block (front_android.c hud_draw): one triangle over the viewport, which is the block's rectangle in the swapchain image
void main() { vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
