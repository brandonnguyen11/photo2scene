#version 410 core
// lighting_fragment.glsl — deferred shading (full-screen).
//
//   Lo = Σ_lights f(l,v) E_l (n·l) V_shadow  +  IBL_diffuse·AO  +  IBL_specular·SO  +  emissive
//
// Sun: Cook-Torrance GGX + Burley diffuse, PCSS cascaded shadows, screen-space contact
// shadows, cloud shadows. Foliage/grass get a wrap + forward-scattering transmission term.
// Ambient: split-sum image-based lighting from the sky probe (irradiance + prefiltered
// specular + DFG LUT) with multi-scattering energy compensation (Fdez-Agüera 2019),
// GTAO with a multi-bounce fit (Jimenez 2016) and specular occlusion (Lagarde 2014).
// Sky pixels: background probe + full-res clouds + sun disk with limb darkening + stars.
#include "brdf.glsl"
#include "shadows.glsl"
#include "clouds.glsl"

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D gAlbedo;
uniform sampler2D gNormal;
uniform sampler2D gEmissive;
uniform sampler2D gDepth;
uniform sampler2D uAO;
uniform sampler2D uBrdfLut;
uniform samplerCube uIrradiance;
uniform samplerCube uPrefiltered;
uniform samplerCube uSkyCube;
uniform float uPrefilterMips;

uniform mat4 uInvViewProj;
uniform mat4 uView;
uniform mat4 uViewProj;
uniform vec3 uCameraPos;
uniform vec2 uResolution;
uniform float uFrame;

uniform vec3 uSunDir;          // toward the light
uniform vec3 uSunRadiance;     // illuminance at the ground (linear rgb)
uniform bool uSunOn;
uniform vec3 uSunDiskDir;      // the real sun (for the disk), may differ from the light at night
uniform vec3 uSunDiskRadiance;
uniform vec3 uMoonDir;
uniform float uNight;
uniform float uIBLIntensity;
uniform bool uAOOn;
uniform bool uContactShadows;
uniform bool uCloudShadows;
uniform int uDebugView;
uniform float uCausticLevel;

// Animated caustics: light focused by the waves onto the sea floor (two drifting Voronoi
// layers, min-combined, sharpened), fading with depth.
float caustics(vec3 P) {
    float depth = uCausticLevel - P.y;
    if (depth <= 0.0) return 1.0;
    vec2 p = P.xz * 0.9;
    float a = worley2(p + vec2(uTime * 0.25, uTime * 0.11)).x;
    float b = worley2(p * 1.3 + vec2(-uTime * 0.17, uTime * 0.21) + 7.0).x;
    float c = pow(1.0 - min(a, b), 7.0) * 1.8;
    float fade = exp(-depth * 0.35) * smoothstep(0.0, 0.25, depth);
    return 1.0 + c * fade - 0.25 * fade;
}

float contactShadow(vec3 P, vec3 L, float viewDepth, float noise) {
    // March 12 steps toward the light in world space, test against the depth buffer.
    float len = clamp(viewDepth * 0.02, 0.15, 0.6);
    vec3 stepV = L * len / 12.0;
    vec3 p = P + stepV * noise;
    for (int i = 0; i < 12; ++i) {
        p += stepV;
        vec4 c = uViewProj * vec4(p, 1.0);
        vec3 ndc = c.xyz / c.w;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float sceneD = textureLod(gDepth, uv, 0.0).r;
        float rayD = ndc.z * 0.5 + 0.5;
        if (sceneD < rayD) {
            // Thickness test in linear view depth.
            vec3 sp = worldFromDepth(uv, sceneD, uInvViewProj);
            float dz = distance(uCameraPos, p) - distance(uCameraPos, sp);
            if (dz > 0.0 && dz < 0.35) return 0.0;
        }
    }
    return 1.0;
}

vec3 skyBackground(vec3 rd) {
    // Below the horizon (past the end of the terrain) continue the hazy horizon color
    // instead of the dark planet surface.
    vec3 rdSky = rd.y < 0.012 ? normalize(vec3(rd.x, 0.012, rd.z)) : rd;
    vec3 col = textureLod(uSkyCube, rdSky, 0.0).rgb * (rd.y < 0.0 ? mix(1.0, 0.82, saturate(-rd.y * 6.0)) : 1.0);
    // Sun disk with limb darkening.
    float mu = dot(rd, uSunDiskDir);
    float ang = acos(clamp(mu, -1.0, 1.0));
    const float angR = 0.0047 * 1.35;
    if (ang < angR && uSunDiskDir.y > -0.03) {
        float r = ang / angR;
        float disk = 1.0 - smoothstep(0.9, 1.0, r);
        float limb = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - r * r, 0.0)));
        col += uSunDiskRadiance * 1500.0 * disk * limb * step(0.0, rd.y + 0.01);
    }
    // Stars + moon at night.
    if (uNight > 0.01 && rd.y > 0.0) {
        vec3 sd = rd * 300.0;
        vec3 cell = floor(sd);
        vec3 h = hash33(cell);
        float star = step(0.9975, h.x) * smoothstep(0.5, 0.0, length(fract(sd) - 0.5 - (h - 0.5) * 0.3));
        float tw = 0.7 + 0.3 * sin(uTime * (2.0 + h.y * 4.0) + h.z * 40.0);
        col += vec3(0.8, 0.85, 1.0) * star * tw * uNight * 0.6 * smoothstep(0.0, 0.2, rd.y);
        float m = dot(rd, uMoonDir);
        float moon = smoothstep(0.999986, 0.999991, m);
        float crater = fbm2(rd.xz * 900.0, 3);
        col += vec3(0.75, 0.78, 0.85) * moon * (0.7 + 0.3 * crater) * uNight * 3.0;
        col += vec3(0.25, 0.3, 0.45) * pow(max(m, 0.0), 300.0) * uNight * 0.04;
    }
    vec3 amb = textureLod(uIrradiance, vec3(0, 1, 0), 0.0).rgb;
    vec4 c = cloudLayer(uCameraPos, rd, uSunDiskDir.y > -0.1 ? uSunDiskDir : uMoonDir,
                        uSunDiskDir.y > -0.1 ? uSunDiskRadiance : uSunRadiance, amb * 0.9);
    return col * (1.0 - c.a) + c.rgb;
}

void main() {
    float depth = textureLod(gDepth, vUV, 0.0).r;
    vec3 rd = normalize(worldFromDepth(vUV, 1.0, uInvViewProj) - uCameraPos);
    if (depth >= 1.0) {
        FragColor = vec4(skyBackground(rd), 1.0);
        if (uDebugView != 0) FragColor = vec4(0.0);
        return;
    }

    vec4 g0 = textureLod(gAlbedo, vUV, 0.0);
    vec4 g1 = textureLod(gNormal, vUV, 0.0);
    vec4 g2 = textureLod(gEmissive, vUV, 0.0);
    vec3 albedo = g0.rgb * g0.rgb;
    float matAO = g0.a;
    vec3 N = octDecode(g1.xy);
    float rough = clamp(g1.z, 0.03, 1.0);
    float metal = g1.w;
    vec3 emissive = g2.rgb;
    float flag = g2.a;

    vec3 P = worldFromDepth(vUV, depth, uInvViewProj);
    vec3 V = normalize(uCameraPos - P);
    float viewDepth = -(uView * vec4(P, 1.0)).z;
    vec2 pixel = vUV * uResolution;
    float noise = ign(pixel + uFrame * 5.588238);

    float NoV = max(dot(N, V), 1e-4);
    vec2 dfg = textureLod(uBrdfLut, vec2(NoV, rough), 0.0).rg;
    vec3 f0 = mix(vec3(0.04), albedo, metal);
    vec3 energyComp = 1.0 + f0 * (1.0 / max(dfg.x + dfg.y, 1e-3) - 1.0);

    vec3 color = vec3(0.0);
    float shadowVis = 1.0;
    int cascadeDbg = -1;

    // --- directional light
    if (uSunOn) {
        vec3 L = normalize(uSunDir);
        float NoL = dot(N, L);
        float NoLs = saturate(NoL);
        bool foliage = flag > 0.5 && flag < 1.5 || flag > 2.5;
        float sh = shadowCSM(P, N, max(abs(NoL), 0.05), viewDepth, noise);
        if (uContactShadows && sh > 0.02 && viewDepth < 60.0) sh *= contactShadow(P, L, viewDepth, noise);
        if (uCloudShadows) sh *= cloudShadow(P, L);
        sh *= caustics(P);
        shadowVis = sh;
        cascadeDbg = cascadeFor(viewDepth);
        vec3 spec;
        vec3 diff = evalBRDF(N, V, L, albedo, rough, metal, energyComp, spec);
        color += (diff + spec) * uSunRadiance * NoLs * sh;
        if (foliage) {
            // Light transmitted through thin leaves: wrap lighting + forward scattering.
            float wrap = saturate((-NoL + 0.4) / 1.4);
            float fwd = pow(saturate(dot(-V, L)), 6.0);
            float thick = flag > 2.5 ? 1.0 : 0.55;
            vec3 trans = albedo * vec3(1.0, 1.1, 0.6) * (wrap * 0.25 + fwd * 1.1) * thick;
            color += trans * uSunRadiance * sh * INV_PI;
        }
    }

    // --- image-based ambient
    float ao = uAOOn ? textureLod(uAO, vUV, 0.0).r : 1.0;
    ao = min(ao, matAO);
    // multi-bounce: brighter albedo bounces more light into cavities
    vec3 aoMB;
    {
        vec3 a = 2.0404 * albedo - 0.3324;
        vec3 b = -4.7951 * albedo + 0.6417;
        vec3 c = 2.7552 * albedo + 0.6903;
        aoMB = max(vec3(ao), ((ao * a + b) * ao + c) * ao);
    }
    vec3 R = reflect(-V, N);
    // Horizon occlusion: reflections can't come from below the geometric surface.
    float horizon = saturate(1.0 + dot(R, N));
    vec3 irr = textureLod(uIrradiance, N, 0.0).rgb;
    vec3 pre = textureLod(uPrefiltered, R, rough * uPrefilterMips).rgb * horizon * horizon;
    vec3 F = F_SchlickRoughness(f0, NoV, rough);
    vec3 specIBL = pre * (f0 * dfg.x + dfg.y) * energyComp;
    vec3 kd = (1.0 - F) * (1.0 - metal);
    float so = saturate(pow(NoV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao);  // specular occlusion
    if (flag > 2.5) irr = mix(irr, textureLod(uIrradiance, vec3(0, 1, 0), 0.0).rgb, 0.5);
    color += (kd * albedo * irr * aoMB + specIBL * so) * uIBLIntensity;

    color += emissive;

    if (uDebugView == 1) color = albedo;
    else if (uDebugView == 2) color = N * 0.5 + 0.5;
    else if (uDebugView == 3) color = vec3(rough, metal, 0.0);
    else if (uDebugView == 4) color = vec3(ao);
    else if (uDebugView == 5) color = vec3(shadowVis);
    else if (uDebugView == 6) {
        vec3 cc[4] = vec3[4](vec3(1, 0.3, 0.3), vec3(0.3, 1, 0.3), vec3(0.3, 0.4, 1), vec3(1, 1, 0.3));
        color = (cascadeDbg >= 0 ? cc[cascadeDbg] : vec3(0.5)) * (0.3 + 0.7 * shadowVis);
    } else if (uDebugView == 7) color = emissive;
    FragColor = vec4(color, 1.0);
}
