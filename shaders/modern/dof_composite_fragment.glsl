#version 410 core
// dof_composite_fragment.glsl — blends sharp and blurred images by the full-res CoC.
#include "dof.glsl"
in vec2 vUV;
out vec4 FragColor;
uniform sampler2D uSharp;
uniform sampler2D uBlur;
uniform sampler2D uDepth;
void main() {
    vec3 sharp = textureLod(uSharp, vUV, 0.0).rgb;
    vec4 blur = textureLod(uBlur, vUV, 0.0);
    float coc = abs(cocPixels(textureLod(uDepth, vUV, 0.0).r));
    // foreground blur also spreads over in-focus pixels (from the half-res CoC)
    float t = max(smoothstep(0.6, 2.5, coc), blur.a < 0.0 ? smoothstep(0.3, 1.5, -blur.a) : 0.0);
    FragColor = vec4(mix(sharp, blur.rgb, t), 1.0);
}
