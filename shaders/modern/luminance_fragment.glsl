#version 410 core
// luminance_fragment.glsl — log-luminance for auto-exposure, center-weighted metering.
// Writes (w·log2 L, w); mipmapping then yields a weighted average in the 1x1 level.
#include "common.glsl"
in vec2 vUV;
out vec2 FragColor;
uniform sampler2D uScene;
void main() {
    vec3 c = textureLod(uScene, vUV, 2.0).rgb;
    float l = log2(max(luminance(c), 1e-5));
    vec2 d = vUV - 0.5;
    float w = exp(-dot(d, d) * 4.0) + 0.15;
    FragColor = vec2(l * w, w);
}
