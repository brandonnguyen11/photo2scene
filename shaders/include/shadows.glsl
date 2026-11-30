#ifndef P2S_SHADOWS_GLSL
#define P2S_SHADOWS_GLSL
// shadows.glsl — cascaded shadow maps (CSM) with
//   * stable cascades (texel-snapped on the CPU, see ModernRenderer.cpp)
//   * normal-offset + slope-scaled bias
//   * PCSS (Fernando 2005): blocker search -> penumbra width from the sun's angular size
//   * Vogel-disk PCF on hardware 2x2 comparison taps, rotated per pixel (TAA resolves noise)
//   * dithered cascade blending
#include "common.glsl"

#define MAX_CASCADES 4
uniform sampler2DArrayShadow uShadowCmp;  // compare-mode sampler
uniform sampler2DArray uShadowRaw;        // raw depth for the blocker search
uniform mat4 uCascadeMat[MAX_CASCADES];
uniform vec4 uCascadeSplits;              // far view-depth of each cascade
uniform vec4 uCascadeTexel;               // world-space size of one shadow texel
uniform vec4 uCascadeDepth;               // world-space depth range of each cascade
uniform int uCascadeCount;
uniform bool uShadowsOn;
uniform bool uPCSS;
uniform float uSunSoftness;               // multiplies the sun's angular radius
uniform float uShadowMapSize;

vec2 vogel(int i, int n, float phi) {
    float r = sqrt((float(i) + 0.5) / float(n));
    float theta = float(i) * 2.39996323 + phi;
    return r * vec2(cos(theta), sin(theta));
}

int cascadeFor(float viewDepth) {
    for (int c = 0; c < MAX_CASCADES; ++c) {
        if (c >= uCascadeCount) break;
        if (viewDepth < uCascadeSplits[c]) return c;
    }
    return -1;
}

float sampleCascade(int c, vec3 worldPos, vec3 N, float NoL, float noise, bool soft) {
    float texel = uCascadeTexel[c];
    vec3 p = worldPos + N * texel * (1.5 + 2.0 * (1.0 - NoL));
    vec4 lp = uCascadeMat[c] * vec4(p, 1.0);
    vec3 sc = lp.xyz / lp.w * 0.5 + 0.5;
    if (any(lessThan(sc.xy, vec2(0.0))) || any(greaterThan(sc.xy, vec2(1.0))) || sc.z > 1.0)
        return 1.0;
    float bias = 0.00025 + 0.0006 * (1.0 - NoL);
    float z = sc.z - bias;
    float phi = noise * TWO_PI;
    float invSize = 1.0 / uShadowMapSize;

    float radiusTex = 1.2;
    if (soft && uPCSS) {
        // Blocker search over a fixed world-space region.
        float searchTex = clamp(0.35 / texel, 2.0, 18.0) * uSunSoftness;
        float blockerSum = 0.0, blockers = 0.0;
        for (int i = 0; i < 8; ++i) {
            vec2 o = vogel(i, 8, phi) * searchTex * invSize;
            float d = texture(uShadowRaw, vec3(sc.xy + o, float(c))).r;
            if (d < z) { blockerSum += d; blockers += 1.0; }
        }
        if (blockers < 0.5) return 1.0;
        float avgBlocker = blockerSum / blockers;
        float distWorld = (z - avgBlocker) * uCascadeDepth[c];
        // tan(0.53deg/2) ~ 0.0046; artistic softness on top.
        float penumbraWorld = distWorld * 0.0093 * 2.5 * uSunSoftness;
        radiusTex = clamp(penumbraWorld / texel, 1.0, 14.0);
    }
    const int TAPS = 12;
    float lit = 0.0;
    for (int i = 0; i < TAPS; ++i) {
        vec2 o = vogel(i, TAPS, phi) * radiusTex * invSize;
        lit += texture(uShadowCmp, vec4(sc.xy + o, float(c), z));
    }
    return lit / float(TAPS);
}

float shadowCSM(vec3 worldPos, vec3 N, float NoL, float viewDepth, float noise) {
    if (!uShadowsOn) return 1.0;
    int c = cascadeFor(viewDepth);
    if (c < 0) return 1.0;
    // Dithered blend into the next cascade over the last 12% of this one.
    float start = c == 0 ? 0.0 : uCascadeSplits[c - 1];
    float end = uCascadeSplits[c];
    float blend = saturate((viewDepth - mix(start, end, 0.88)) / (end - mix(start, end, 0.88)));
    if (blend > noise && c + 1 < uCascadeCount) c += 1;
    float s = sampleCascade(c, worldPos, N, NoL, noise, true);
    // Fade out at the far end of the last cascade.
    float fade = saturate((viewDepth - uCascadeSplits[uCascadeCount - 1] * 0.9) /
                          (uCascadeSplits[uCascadeCount - 1] * 0.1));
    return mix(s, 1.0, fade);
}

// One hardware-filtered tap: cheap version for volumetric marching.
float shadowCSMFast(vec3 worldPos, float viewDepth) {
    if (!uShadowsOn) return 1.0;
    int c = cascadeFor(viewDepth);
    if (c < 0) return 1.0;
    vec4 lp = uCascadeMat[c] * vec4(worldPos, 1.0);
    vec3 sc = lp.xyz / lp.w * 0.5 + 0.5;
    if (any(lessThan(sc.xy, vec2(0.0))) || any(greaterThan(sc.xy, vec2(1.0))) || sc.z > 1.0)
        return 1.0;
    return texture(uShadowCmp, vec4(sc.xy, float(c), sc.z - 0.0008));
}

#endif
