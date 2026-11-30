#version 410 core
// water_fragment.glsl — physically motivated water surface (forward pass over HDR).
//  * Normal: Gerstner waves (vertex) + two scrolling detail normal octaves (fragment)
//  * Reflection: screen-space ray march against the opaque depth buffer with binary
//    refinement, falling back to the prefiltered sky probe; Schlick Fresnel (F0 = 0.02)
//  * Refraction: screen-space offset by the normal, validated against depth
//  * Absorption: Beer-Lambert per channel over the water column + single-scatter tint
//  * Sun: GGX highlight with cascaded shadows
//  * Foam: wherever the water column is thin (shores, basin rims) and on wave crests
#include "brdf.glsl"
#include "shadows.glsl"

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vViewDepth;
in vec2 vLocalXZ;
in float vTime;
out vec4 FragColor;

uniform sampler2D uSceneColor;   // HDR copy of the opaque scene
uniform sampler2D uSceneDepth;   // opaque depth copy
uniform samplerCube uPrefiltered;
uniform samplerCube uIrradiance;
uniform float uPrefilterMips;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat4 uInvProj;
uniform vec3 uCameraPos;
uniform vec2 uResolution;
uniform float uNear;
uniform float uFar;
uniform float uFrame;
uniform vec3 uSunDir;
uniform vec3 uSunRadiance;
uniform bool uSunOn;
uniform vec3 uDeepColor;      // sRGB scatter tint (deep)
uniform vec3 uShallowColor;   // sRGB scatter tint (shallow)
uniform float uClarity;       // scales absorption (1 = clear pool, <1 murkier)
uniform float uClipRadius;
uniform float uShoreZ;
uniform bool uSSR;
uniform float uWaveScale;

float linZ(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear));
}

vec3 detailNormal(vec2 p, float t) {
    // Analytic derivatives of two scrolling noise octaves (finite differences).
    float e = 0.04;
    vec2 q1 = p * 1.7 + vec2(t * 0.35, t * 0.21);
    vec2 q2 = p * 4.3 + vec2(-t * 0.52, t * 0.47);
    float h = fbm2(q1, 3) * 0.6 + fbm2(q2, 2) * 0.4;
    float hx = fbm2(q1 + vec2(e * 1.7, 0.0), 3) * 0.6 + fbm2(q2 + vec2(e * 4.3, 0.0), 2) * 0.4;
    float hz = fbm2(q1 + vec2(0.0, e * 1.7), 3) * 0.6 + fbm2(q2 + vec2(0.0, e * 4.3), 2) * 0.4;
    return normalize(vec3(-(hx - h) / e, 1.0, -(hz - h) / e) * vec3(0.12, 1.0, 0.12));
}

bool traceSSR(vec3 Pv, vec3 Rv, float jitter, out vec2 hitUV, out float conf) {
    conf = 0.0;
    hitUV = vec2(0.0);
    const int STEPS = 40;
    float stepLen = 0.35;
    vec3 p = Pv + Rv * stepLen * jitter;
    vec3 prev = p;
    for (int i = 0; i < STEPS; ++i) {
        prev = p;
        p += Rv * stepLen;
        stepLen *= 1.09;
        vec4 c = uProj * vec4(p, 1.0);
        if (c.w <= 0.0) return false;
        vec2 uv = c.xy / c.w * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return false;
        float sceneZ = linZ(textureLod(uSceneDepth, uv, 0.0).r);
        float rayZ = -p.z;
        float diff = rayZ - sceneZ;
        if (diff > 0.0 && diff < max(stepLen * 2.5, 0.6)) {
            // binary refinement
            vec3 a = prev, b = p;
            for (int k = 0; k < 6; ++k) {
                vec3 m = 0.5 * (a + b);
                vec4 cm = uProj * vec4(m, 1.0);
                vec2 um = cm.xy / cm.w * 0.5 + 0.5;
                float sz = linZ(textureLod(uSceneDepth, um, 0.0).r);
                if (-m.z > sz) b = m; else a = m;
            }
            vec4 cb = uProj * vec4(b, 1.0);
            hitUV = cb.xy / cb.w * 0.5 + 0.5;
            vec2 edge = smoothstep(vec2(0.0), vec2(0.08), hitUV) * (1.0 - smoothstep(vec2(0.92), vec2(1.0), hitUV));
            conf = edge.x * edge.y * (1.0 - float(i) / float(STEPS));
            if (textureLod(uSceneDepth, hitUV, 0.0).r >= 1.0) conf = 0.0;  // hit the sky
            return conf > 0.0;
        }
    }
    return false;
}

void main() {
    if (uClipRadius > 0.0 && length(vLocalXZ) > uClipRadius) discard;
    bool beach = uShoreZ < 1.0e5;
    if (beach && vWorldPos.z > uShoreZ) discard;

    vec2 pixel = gl_FragCoord.xy;
    vec2 uv = pixel / uResolution;
    float noise = ign(pixel + uFrame * 5.588238);

    // Ripple strength follows the body's wave scale: an ocean or river is choppy, a fountain
    // basin is nearly a mirror. (Ocean-strength ripples on a small basin spread a low sun's
    // glitter over half the pool, which TAA averages into a flat grey sheet.)
    float chop = mix(0.22, 1.0, smoothstep(0.03, 0.45, uWaveScale));
    vec3 N = normalize(vNormal);
    vec3 dn = detailNormal(vWorldPos.xz, vTime) * chop;
    N = normalize(vec3(N.x + dn.x, N.y, N.z + dn.z));
    vec3 V = normalize(uCameraPos - vWorldPos);
    float NoV = max(dot(N, V), 1e-3);

    // Water column thickness along the view ray.
    float opaqueZ = linZ(textureLod(uSceneDepth, uv, 0.0).r);
    float waterZ = vViewDepth;
    float column = max(opaqueZ - waterZ, 0.0);

    // --- refraction
    vec2 refrUV = uv + N.xz * 0.045 * saturate(column * 0.5) / max(waterZ * 0.06, 1.0);
    float refrZ = linZ(textureLod(uSceneDepth, refrUV, 0.0).r);
    if (refrZ < waterZ) { refrUV = uv; refrZ = opaqueZ; }
    vec3 behind = textureLod(uSceneColor, refrUV, 0.0).rgb;
    float path = max(refrZ - waterZ, 0.0);
    path = min(path, 60.0);
    vec3 sigmaA = vec3(0.45, 0.075, 0.045) * 1.6 / max(uClarity, 0.05);
    vec3 trans = exp(-sigmaA * path);
    vec3 ambient = textureLod(uIrradiance, vec3(0, 1, 0), 0.0).rgb;
    vec3 scatterTint = mix(srgbToLinear(uShallowColor), srgbToLinear(uDeepColor), saturate(path / 8.0));
    vec3 inscatter = scatterTint * (ambient + uSunRadiance * saturate(uSunDir.y) * 0.25) * 0.5 * mix(0.25, 1.0, saturate(uClarity));
    vec3 under = behind * trans + inscatter * (1.0 - trans);

    // --- reflection
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);
    float rough = 0.04;
    vec3 refl = textureLod(uPrefiltered, R, rough * uPrefilterMips + 0.5).rgb;
    if (uSSR) {
        vec3 Pv = (uView * vec4(vWorldPos, 1.0)).xyz;
        vec3 Rv = normalize(mat3(uView) * R);
        vec2 hit;
        float conf;
        if (traceSSR(Pv, Rv, noise, hit, conf)) refl = mix(refl, textureLod(uSceneColor, hit, 0.0).rgb, conf);
    }
    float F = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);

    vec3 color = mix(under, refl, F);

    // --- sun highlight
    if (uSunOn) {
        vec3 L = normalize(uSunDir);
        vec3 H = normalize(L + V);
        float NoL = saturate(dot(N, L));
        float D = D_GGX(saturate(dot(N, H)), 0.03);
        float Vis = V_SmithGGXCorrelated(NoV, NoL, 0.03);
        // calm water: a compact sun image instead of a sheet of sub-pixel glints
        D = mix(D * 0.35, D, chop);
        float sh = shadowCSM(vWorldPos, vec3(0, 1, 0), 1.0, waterZ, noise);
        vec3 Fs = F_Schlick(vec3(0.02), saturate(dot(V, H)));
        color += min(D * Vis * Fs * NoL, vec3(60.0)) * uSunRadiance * sh;
    }

    // --- foam
    float foamN = fbm2(vWorldPos.xz * 2.2 + vec2(vTime * 0.25, -vTime * 0.18), 4);
    float shore = 1.0 - smoothstep(0.0, 0.12 + 0.08 * sin(vTime * 0.8 + vWorldPos.x * 0.3), column);
    float crest = smoothstep(0.25, 0.6, (vWorldPos.y - (uWaveScale > 0.5 ? 0.25 : 0.05)) * uWaveScale);
    float foam = saturate(shore * (0.35 + 0.9 * foamN) + crest * foamN * 0.6);
    foam *= smoothstep(0.35, 0.65, foamN + shore * 0.3);
    vec3 foamCol = (ambient + uSunRadiance * saturate(uSunDir.y)) * 0.75 * INV_PI * 2.0;
    color = mix(color, foamCol, foam * 0.85);

    FragColor = vec4(color, 1.0);
}
