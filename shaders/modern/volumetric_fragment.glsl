#version 410 core
// volumetric_fragment.glsl — half-resolution raymarched participating media.
// Exponential height fog lit by the sun through the cascaded shadow map (god rays /
// crepuscular rays) and by the sky (isotropic). Per-step integration is the
// energy-conserving analytic form (Hillaire 2015):
//   S_int = (S - S·e^{-σt·Δ}) / σt,   L += T·S_int,   T *= e^{-σt·Δ}
// Interleaved-gradient jitter + TAA turn few steps into a smooth result.
#include "shadows.glsl"
#include "clouds.glsl"

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uDepth;
uniform samplerCube uIrradiance;
uniform mat4 uInvViewProj;
uniform mat4 uView;
uniform vec3 uCameraPos;
uniform vec2 uResolution;
uniform float uFrame;
uniform vec3 uSunDir;
uniform vec3 uSunRadiance;
uniform bool uSunOn;
uniform float uFogDensity;     // extinction at the base height (1/m)
uniform float uFogFalloff;     // 1 / scale height (1/m)
uniform float uFogBase;        // base height (m)
uniform float uAnisotropy;     // HG g
uniform float uMaxDistance;
uniform int uSteps;
uniform float uVolIntensity;
uniform bool uCloudShadows;

void main() {
    float depth = textureLod(uDepth, vUV, 0.0).r;
    vec3 P = worldFromDepth(vUV, min(depth, 0.999999), uInvViewProj);
    vec3 ray = P - uCameraPos;
    float dist = depth >= 1.0 ? uMaxDistance : min(length(ray), uMaxDistance);
    vec3 rd = normalize(ray);

    float noise = ign(vUV * uResolution + uFrame * 5.588238);
    float stepLen = dist / float(uSteps);
    float t = stepLen * noise;
    vec3 T = vec3(1.0);
    vec3 L = vec3(0.0);
    vec3 amb = textureLod(uIrradiance, vec3(0, 1, 0), 0.0).rgb;
    float phase = phaseHG(dot(rd, uSunDir), uAnisotropy);
    vec3 fwd = normalize(-(uView * vec4(0, 0, 1, 0)).xyz);

    for (int i = 0; i < 64; ++i) {
        if (i >= uSteps) break;
        vec3 p = uCameraPos + rd * t;
        float h = p.y - uFogBase;
        float sigma = uFogDensity * exp(-max(h, -20.0) * uFogFalloff);
        // a little drifting density variation
        sigma *= 0.75 + 0.5 * vnoise3(p * 0.035 + vec3(uTime * 0.05, 0.0, uTime * 0.03));
        vec3 S = amb * (sigma * 0.7);
        if (uSunOn) {
            float vd = dot(p - uCameraPos, fwd);
            float sh = shadowCSMFast(p, vd);
            if (uCloudShadows) sh *= cloudShadow(p, uSunDir);
            S += uSunRadiance * sh * phase * sigma * uVolIntensity;
        }
        float sigmaT = max(sigma, 1e-7);
        float Tstep = exp(-sigmaT * stepLen);
        L += T * (S - S * Tstep) / sigmaT;
        T *= Tstep;
        t += stepLen;
    }
    FragColor = vec4(L, dot(T, vec3(1.0 / 3.0)));
}
