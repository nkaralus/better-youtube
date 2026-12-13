"""GLSL 3.30 shaders: Catmull-Rom bicubic resample, FidelityFX-style CAS, HUD quad."""

VERT = """
#version 330
out vec2 uv;
void main() {
    // fullscreen triangle, uv (0,0)=top-left
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv = vec2(p.x, 1.0 - p.y);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

BICUBIC_FRAG = """
#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D src;
uniform vec4 crop;     // x, y, w, h in source pixels (y from top)
uniform int flip_y;    // 1 when the source texture row 0 is the top row

vec4 weights(float t) {   // Catmull-Rom
    float t2 = t * t, t3 = t2 * t;
    return vec4(-0.5*t3 + t2 - 0.5*t, 1.5*t3 - 2.5*t2 + 1.0, -1.5*t3 + 2.0*t2 + 0.5*t, 0.5*t3 - 0.5*t2);
}
vec3 fetch(ivec2 p) {
    ivec2 lo = ivec2(crop.xy), hi = ivec2(crop.xy + crop.zw) - 1;
    p = clamp(p, lo, hi);
    return texelFetch(src, p, 0).rgb;
}
void main() {
    vec2 pos = crop.xy + uv * crop.zw - 0.5;
    ivec2 i = ivec2(floor(pos));
    vec2 f = pos - vec2(i);
    vec4 wx = weights(f.x), wy = weights(f.y);
    vec3 acc = vec3(0.0);
    for (int y = 0; y < 4; ++y) {
        vec3 row = vec3(0.0);
        for (int x = 0; x < 4; ++x) row += fetch(i + ivec2(x - 1, y - 1)) * wx[x];
        acc += row * wy[y];
    }
    color = vec4(clamp(acc, 0.0, 1.0), 1.0);
}
"""

CAS_FRAG = """
#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D src;
uniform float sharpness;   // 0..1; 0 disables CAS
uniform float detail;      // 0..2 extra local-contrast (unsharp) amount
vec3 px(ivec2 p, ivec2 sz) { return texelFetch(src, clamp(p, ivec2(0), sz - 1), 0).rgb; }
void main() {
    ivec2 sz = textureSize(src, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 a = px(p + ivec2(-1,-1), sz), b = px(p + ivec2(0,-1), sz), c = px(p + ivec2(1,-1), sz);
    vec3 d = px(p + ivec2(-1, 0), sz), e = px(p, sz),               f = px(p + ivec2(1, 0), sz);
    vec3 g = px(p + ivec2(-1, 1), sz), h = px(p + ivec2(0, 1), sz), i = px(p + ivec2(1, 1), sz);
    vec3 mn = min(min(min(d, e), min(f, b)), h);
    vec3 mn2 = min(min(min(mn, a), min(c, g)), i);
    mn += mn2;
    vec3 mx = max(max(max(d, e), max(f, b)), h);
    vec3 mx2 = max(max(max(mx, a), max(c, g)), i);
    mx += mx2;
    vec3 amp = clamp(min(mn, 2.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0);
    amp = sqrt(amp);
    float peak = -1.0 / mix(8.0, 5.0, clamp(sharpness, 0.0, 1.0));
    vec3 w = amp * peak;
    vec3 outc = (((b + d + f + h) * w) + e) / (1.0 + 4.0 * w);
    if (detail > 0.0) {
        vec3 blur = (a + c + g + i + 2.0 * (b + d + f + h) + 4.0 * e) / 16.0;
        outc += detail * (e - blur);
    }
    color = vec4(clamp(outc, 0.0, 1.0), 1.0);
}
"""

BLIT_FRAG = """
#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D src;
void main() { color = vec4(texelFetch(src, ivec2(gl_FragCoord.xy), 0).rgb, 1.0); }
"""

HUD_VERT = """
#version 330
uniform vec4 rect;      // x, y, w, h in framebuffer pixels from top-left
uniform vec2 fb;        // framebuffer size
out vec2 uv;
void main() {
    vec2 c = vec2(gl_VertexID & 1, (gl_VertexID >> 1) & 1);
    uv = vec2(c.x, c.y);   // (0,0) = top-left of the HUD image
    vec2 px = rect.xy + c * rect.zw;
    gl_Position = vec4(px.x / fb.x * 2.0 - 1.0, 1.0 - px.y / fb.y * 2.0, 0.0, 1.0);
}
"""

HUD_FRAG = """
#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D hud;
void main() { color = texture(hud, uv); }
"""
