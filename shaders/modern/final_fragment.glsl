#version 410 core
// final_fragment.glsl — display transform at window resolution.
//   exposure -> bloom -> white balance / contrast / saturation (scene-linear)
//   -> tonemap (AgX | ACES fitted | Khronos PBR Neutral | Reinhard)
//   -> contrast-adaptive sharpening (AMD CAS-style) -> vignette, grain, chromatic
//   aberration -> sRGB OETF + triangular dither (kills banding in skies).
#include "common.glsl"

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uColor;        // TAA output (render resolution)
uniform sampler2D uBloom;
uniform sampler2D uExposure;     // 1x1 EV
uniform sampler2D uDebugTex;
uniform int uDebugMode;          // 0 off, 1 rgb, 2 r, 3 alpha
uniform vec2 uSrcTexel;
uniform vec2 uOutRes;
uniform float uTime;
uniform bool uBloomOn;
uniform float uBloomIntensity;
uniform int uTonemapper;
uniform float uContrast;
uniform float uSaturation;
uniform float uTemperature;
uniform float uTint;
uniform float uVignette;
uniform float uGrain;
uniform float uSharpen;
uniform float uChromatic;

vec3 agx(vec3 c) {
    const mat3 inMat = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                            0.0784335999999992, 0.878468636469772, 0.0784336,
                            0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outMat = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                             -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                             -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393, maxEv = 4.026069;
    c = inMat * c;
    c = clamp(log2(max(c, 1e-10)), minEv, maxEv);
    c = (c - minEv) / (maxEv - minEv);
    vec3 x2 = c * c, x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
    // "Punchy" look
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = pow(max(c, 0.0), vec3(1.08));
    c = l + 1.15 * (c - l);
    c = outMat * c;
    return pow(max(c, 0.0), vec3(2.2));
}

vec3 acesFitted(vec3 c) {
    const mat3 inM = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    const mat3 outM = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    c = inM * c;
    vec3 a = c * (c + 0.0245786) - 0.000090537;
    vec3 b = c * (0.983729 * c + 0.4329510) + 0.238081;
    return saturate(outM * (a / b));
}

vec3 pbrNeutral(vec3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, vec3(newPeak), g);
}

vec3 tonemap(vec3 c) {
    if (uTonemapper == 0) return agx(c);
    if (uTonemapper == 1) return acesFitted(c);
    if (uTonemapper == 2) return pbrNeutral(c);
    return c / (1.0 + luminance(c));
}

vec3 whiteBalance(vec3 c, float temp, float tint) {
    // Shift in an LMS-like space (approximation of a von Kries adaptation).
    float t1 = temp * 0.1, t2 = tint * 0.1;
    vec3 w = vec3(1.0 + t1 - t2 * 0.5, 1.0 + t2, 1.0 - t1 - t2 * 0.5);
    return c * w;
}

vec3 grade(vec3 c) {
    c = whiteBalance(c, uTemperature, uTint);
    // contrast in log space around middle grey
    vec3 lc = log2(max(c, 1e-6));
    lc = (lc - log2(0.18)) * uContrast + log2(0.18);
    c = exp2(lc);
    float l = luminance(c);
    c = max(l + uSaturation * (c - l), 0.0);
    return c;
}

vec3 fetchScene(vec2 uv, float exposure) {
    vec3 c = textureLod(uColor, uv, 0.0).rgb;
    if (uBloomOn) c = mix(c, textureLod(uBloom, uv, 0.0).rgb * (1.0 / 6.0), uBloomIntensity);
    return tonemap(grade(c * exposure));
}

void main() {
    if (uDebugMode != 0) {
        vec4 d = textureLod(uDebugTex, vUV, 0.0);
        vec3 c = uDebugMode == 1 ? d.rgb : (uDebugMode == 2 ? d.rrr : d.aaa);
        FragColor = vec4(linearToSrgb(saturate(c)), 1.0);
        return;
    }
    float exposure = exp2(-texelFetch(uExposure, ivec2(0), 0).r);
    vec3 c;
    if (uChromatic > 0.0) {
        vec2 d = (vUV - 0.5) * uChromatic * 0.006;
        c.r = fetchScene(vUV - d, exposure).r;
        c.g = fetchScene(vUV, exposure).g;
        c.b = fetchScene(vUV + d, exposure).b;
    } else {
        c = fetchScene(vUV, exposure);
    }
    if (uSharpen > 0.0) {
        vec3 n = fetchScene(vUV + vec2(0, uSrcTexel.y), exposure);
        vec3 s = fetchScene(vUV - vec2(0, uSrcTexel.y), exposure);
        vec3 e = fetchScene(vUV + vec2(uSrcTexel.x, 0), exposure);
        vec3 w = fetchScene(vUV - vec2(uSrcTexel.x, 0), exposure);
        vec3 mn = min(c, min(min(n, s), min(e, w)));
        vec3 mx = max(c, max(max(n, s), max(e, w)));
        vec3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
        vec3 wgt = -amp * mix(0.125, 0.2, uSharpen);
        c = saturate((c + (n + s + e + w) * wgt) / (1.0 + 4.0 * wgt));
    }
    // vignette (cos^4-like falloff)
    vec2 v = vUV - 0.5;
    v.x *= uOutRes.x / uOutRes.y;
    float vig = pow(saturate(1.0 - dot(v, v) * uVignette * 1.2), 1.6);
    c *= vig;
    // film grain (luminance-dependent)
    float gn = hash12(vUV * uOutRes + fract(uTime * 13.37) * 512.0) - 0.5;
    c += gn * uGrain * (0.3 + 0.7 * (1.0 - luminance(c)));
    vec3 outc = linearToSrgb(saturate(c));
    // triangular dither
    float dn = hash12(gl_FragCoord.xy + 0.37) + hash12(gl_FragCoord.xy * 1.31 + 7.1) - 1.0;
    outc += dn / 255.0;
    FragColor = vec4(outc, 1.0);
}
