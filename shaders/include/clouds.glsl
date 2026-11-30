#ifndef P2S_CLOUDS_GLSL
#define P2S_CLOUDS_GLSL
// clouds.glsl — 2.5D cloud layer at ~2 km: domain-warped fBm coverage, self-shadowing
// via a short march toward the sun, Beer-Powder lighting (Schneider 2015), dual-lobe
// Henyey-Greenstein phase. Also used to cast cloud shadows onto the ground.
#include "common.glsl"

uniform float uCloudCover;   // 0..1
uniform float uTime;
uniform vec2 uWind;          // m/s on the cloud plane

const float CLOUD_ALT = 1800.0;

float cloudDensity(vec2 p) {
    vec2 q = p * 0.00022 + uWind * uTime * 0.00022;
    vec2 warp = vec2(fbm2(q * 0.7 + 3.1, 3), fbm2(q * 0.7 + 7.7, 3));
    float n = fbm2(q + warp * 0.8, 6);
    float cover = uCloudCover;
    float d = (n - (1.0 - cover) * 0.75 - 0.18) / max(0.25 + 0.5 * cover, 0.05);
    float detail = fbm2(q * 6.0 + warp * 2.0, 3);
    d -= (1.0 - detail) * 0.18;
    return saturate(d);
}

// Returns premultiplied cloud color (rgb) and opacity (a).
vec4 cloudLayer(vec3 camPos, vec3 rd, vec3 sunDir, vec3 sunRadiance, vec3 ambient) {
    if (uCloudCover < 0.01 || rd.y < 0.012) return vec4(0.0);
    float t = (CLOUD_ALT - camPos.y) / rd.y;
    vec2 p = camPos.xz + rd.xz * t;
    float d = cloudDensity(p);
    if (d <= 0.001) return vec4(0.0);

    // Self-shadowing toward the sun.
    vec2 sstep = sunDir.xz / max(sunDir.y, 0.12) * 90.0;
    float od = 0.0;
    for (int i = 1; i <= 4; ++i) od += cloudDensity(p + sstep * float(i));
    float Tsun = exp(-od * 0.9);
    float powder = 1.0 - exp(-d * 5.0);
    float mu = dot(rd, sunDir);
    float phase = mix(phaseHG(mu, 0.65), phaseHG(mu, -0.25), 0.35) * 4.0 * PI;

    vec3 col = sunRadiance * Tsun * powder * phase * 0.35 + ambient * (0.75 - 0.35 * d);
    float alpha = 1.0 - exp(-d * 3.5);
    alpha *= smoothstep(0.012, 0.09, rd.y);           // fade toward the horizon
    alpha *= exp(-max(t - 25000.0, 0.0) * 0.00004);   // fade with distance
    return vec4(col * alpha, alpha);
}

// Fraction of sunlight passing through clouds at a ground position.
float cloudShadow(vec3 worldPos, vec3 sunDir) {
    if (uCloudCover < 0.01 || sunDir.y < 0.02) return 1.0;
    float t = (CLOUD_ALT - worldPos.y) / sunDir.y;
    float d = cloudDensity(worldPos.xz + sunDir.xz * t);
    return mix(1.0, exp(-d * 2.2), 0.85);
}

#endif
