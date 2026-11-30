#ifndef P2S_BRDF_GLSL
#define P2S_BRDF_GLSL
// brdf.glsl — physically based microfacet BRDF (Cook-Torrance).
//
//   f(l,v) = diffuse + D(h) * V(l,v) * F(v,h)
//   D: GGX / Trowbridge-Reitz normal distribution
//   V: height-correlated Smith visibility (Heitz 2014), V = G / (4 n.l n.v)
//   F: Schlick Fresnel
// Roughness is perceptual; alpha = roughness^2 (Burley / Karis).
#include "common.glsl"

float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float f = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / (PI * f * f + 1e-7);
}

float V_SmithGGXCorrelated(float NoV, float NoL, float a) {
    float a2 = a * a;
    float ggxL = NoV * sqrt((-NoL * a2 + NoL) * NoL + a2);
    float ggxV = NoL * sqrt((-NoV * a2 + NoV) * NoV + a2);
    return 0.5 / max(ggxV + ggxL, 1e-6);
}

vec3 F_Schlick(vec3 f0, float VoH) {
    float f = pow(1.0 - VoH, 5.0);
    return f + f0 * (1.0 - f);
}

vec3 F_SchlickRoughness(vec3 f0, float NoV, float roughness) {
    return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - NoV, 5.0);
}

// Burley (Disney) diffuse — retro-reflection at grazing angles for rough surfaces.
float Fd_Burley(float NoV, float NoL, float LoH, float roughness) {
    float f90 = 0.5 + 2.0 * roughness * LoH * LoH;
    float lightScatter = 1.0 + (f90 - 1.0) * pow(1.0 - NoL, 5.0);
    float viewScatter = 1.0 + (f90 - 1.0) * pow(1.0 - NoV, 5.0);
    return lightScatter * viewScatter * INV_PI;
}

// Evaluates one light. Returns outgoing radiance for unit-radiance light (multiply by
// light color * N.L * shadow outside).
vec3 evalBRDF(vec3 N, vec3 V, vec3 L, vec3 albedo, float roughness, float metallic,
              vec3 energyComp, out vec3 specOut) {
    vec3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoL = saturate(dot(N, L));
    float NoH = saturate(dot(N, H));
    float LoH = saturate(dot(L, H));
    float a = max(roughness * roughness, 0.002);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    vec3 F = F_Schlick(f0, LoH);
    float D = D_GGX(NoH, a);
    float Vis = V_SmithGGXCorrelated(NoV, NoL, a);
    specOut = D * Vis * F * energyComp;
    vec3 diffuseColor = albedo * (1.0 - metallic);
    return diffuseColor * Fd_Burley(NoV, NoL, LoH, roughness) * (1.0 - F);
}

#endif
