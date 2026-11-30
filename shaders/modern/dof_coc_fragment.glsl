#version 410 core
// dof_coc_fragment.glsl — half-res color + signed CoC (in half-res pixels).
#include "dof.glsl"
in vec2 vUV;
out vec4 FragColor;
uniform sampler2D uColor;
uniform sampler2D uDepth;
uniform vec2 uFullTexel;
void main() {
    vec3 c = vec3(0.0);
    float coc = 0.0;
    float nearest = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 o = (vec2(i & 1, i >> 1) - 0.5) * uFullTexel;
        c += textureLod(uColor, vUV + o, 0.0).rgb;
        float k = cocPixels(textureLod(uDepth, vUV + o, 0.0).r);
        coc += k;
        nearest = min(nearest, k);  // keep foreground CoC so blurry fg bleeds outward
    }
    coc *= 0.25;
    if (nearest < coc) coc = mix(coc, nearest, 0.6);
    FragColor = vec4(c * 0.25, coc * 0.5);
}
