#ifndef P2S_ATMOSPHERE_GLSL
#define P2S_ATMOSPHERE_GLSL
// atmosphere.glsl — physically based sky (single scattering, Nishita 1993) with
// Rayleigh + Mie scattering and ozone absorption, plus a cheap multiple-scattering term.
//
//   L(x, v) = ∫ T(x, p) · σs(p) · P(θ) · T(p, sun) · E_sun dt
//
// Coefficients follow Bruneton 2017 / Hillaire 2020 (units: 1/m). The C++ side
// (Sky.cpp) integrates the same transmittance to color the directional light, so the
// sun disk, sky and lighting always agree.
#include "common.glsl"

const float R_PLANET = 6360e3;
const float R_ATMOS = 6460e3;
const vec3 BETA_R = vec3(5.802e-6, 13.558e-6, 33.1e-6);
const float BETA_M_SCA = 3.996e-6;
const float BETA_M_EXT = 4.440e-6;
const vec3 BETA_O = vec3(0.650e-6, 1.881e-6, 0.085e-6);
const float H_R = 8000.0;
const float H_M = 1200.0;
const float MIE_G = 0.80;
const float OBSERVER_ALT = 200.0;

uniform float uTurbidityScale;  // scales Mie density (haze), 1 = clear

vec2 raySphere(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - r * r;
    float d = b * b - c;
    if (d < 0.0) return vec2(1e9, -1e9);
    d = sqrt(d);
    return vec2(-b - d, -b + d);
}

vec3 atmoDensity(float h) {
    float ozone = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
    return vec3(exp(-h / H_R), exp(-h / H_M) * uTurbidityScale, ozone);
}

vec3 extinction(vec3 d) {
    return BETA_R * d.x + BETA_M_EXT * d.y + BETA_O * d.z;
}

// Transmittance from p toward the sun (6-step march to the atmosphere boundary).
vec3 sunTransmittance(vec3 p, vec3 sunDir) {
    vec2 tp = raySphere(p, sunDir, R_PLANET);
    if (tp.x > 0.0) return vec3(0.0);  // the planet blocks the sun
    float tEnd = raySphere(p, sunDir, R_ATMOS).y;
    const int N = 6;
    float dt = tEnd / float(N);
    vec3 od = vec3(0.0);
    for (int i = 0; i < N; ++i) {
        vec3 q = p + sunDir * (float(i) + 0.5) * dt;
        od += atmoDensity(length(q) - R_PLANET) * dt;
    }
    return exp(-extinction(od));
}

float phaseRayleigh(float mu) { return 3.0 / (16.0 * PI) * (1.0 + mu * mu); }
float phaseMie(float mu) {
    // Cornette-Shanks
    float g = MIE_G, g2 = g * g;
    return 3.0 / (8.0 * PI) * ((1.0 - g2) * (1.0 + mu * mu)) /
           ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

// Sky radiance along rd for a light of illuminance `lightE` from direction `lightDir`.
vec3 skyRadiance(vec3 rd, vec3 lightDir, vec3 lightE, int steps) {
    vec3 ro = vec3(0.0, R_PLANET + OBSERVER_ALT, 0.0);
    vec2 ta = raySphere(ro, rd, R_ATMOS);
    vec2 tg = raySphere(ro, rd, R_PLANET);
    bool hitGround = tg.x > 0.0;
    float tMax = hitGround ? tg.x : ta.y;
    float dt = tMax / float(steps);
    float mu = dot(rd, lightDir);
    float pR = phaseRayleigh(mu), pM = phaseMie(mu);

    vec3 T = vec3(1.0);
    vec3 L = vec3(0.0);
    for (int i = 0; i < steps; ++i) {
        // Quadratic step distribution: more samples near the observer.
        float t0 = tMax * sq(float(i) / float(steps));
        float t1 = tMax * sq(float(i + 1) / float(steps));
        float st = t1 - t0;
        vec3 p = ro + rd * (t0 + 0.5 * st);
        float h = length(p) - R_PLANET;
        vec3 d = atmoDensity(h);
        vec3 sigmaT = extinction(d);
        vec3 Tsun = sunTransmittance(p, lightDir);
        vec3 sR = BETA_R * d.x, sM = vec3(BETA_M_SCA * d.y);
        // single scattering + isotropic multiple-scattering approximation
        vec3 S = lightE * (Tsun * (sR * pR + sM * pM) + (sR + sM) * 0.08 * (0.3 + 0.7 * saturate(lightDir.y + 0.2)) / (4.0 * PI));
        vec3 Tstep = exp(-sigmaT * st);
        L += T * (S - S * Tstep) / max(sigmaT, vec3(1e-9));  // energy-conserving integration
        T *= Tstep;
    }
    if (hitGround) {
        vec3 p = ro + rd * tMax;
        vec3 n = normalize(p);
        vec3 groundAlbedo = vec3(0.10, 0.14, 0.07);
        L += T * groundAlbedo * INV_PI * lightE * sunTransmittance(p, lightDir) * saturate(dot(n, lightDir));
    }
    return L;
}

#endif
