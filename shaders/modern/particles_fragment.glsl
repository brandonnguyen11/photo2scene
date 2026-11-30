#version 410 core
// particles_fragment.glsl — soft spray sprites lit by sun (forward-scattering) + sky.
#include "common.glsl"

in vec2 vCorner;
in float vAlpha;
in float vAge01;
out vec4 FragColor;

uniform vec3 uSunDir;
uniform vec3 uSunRadiance;
uniform vec3 uAmbient;
uniform vec3 uViewDir;
uniform float uOpacity;
uniform vec3 uTint;

void main() {
    float r2 = dot(vCorner, vCorner);
    if (r2 > 1.0) discard;
    float a = (1.0 - r2) * (1.0 - r2) * vAlpha * uOpacity * (1.0 - 0.6 * vAge01);
    float mu = dot(normalize(uViewDir), normalize(uSunDir));
    float phase = phaseHG(mu, 0.55) * 4.0 * PI;
    vec3 col = uAmbient * 2.0 + uSunRadiance * (0.3 + 0.6 * phase) * 0.45;
    FragColor = vec4(col * uTint * a, a);
}
