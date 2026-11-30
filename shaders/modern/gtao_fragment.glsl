#version 410 core
// gtao_fragment.glsl — Ground-Truth Ambient Occlusion (Jimenez et al. 2016), half res.
// For each screen-space slice direction, find the two horizon angles by marching the
// depth buffer, clamp them to the hemisphere around the projected normal, then
// integrate the cosine-weighted visible arc analytically.
#include "common.glsl"

in vec2 vUV;
out float FragColor;

uniform sampler2D uDepth;
uniform sampler2D uNormal;     // G-buffer RT1 (octahedral world normal)
uniform mat4 uProj;
uniform mat4 uInvProj;
uniform mat4 uView;
uniform vec2 uResolution;      // AO target resolution
uniform float uRadius;         // world-space radius (m)
uniform float uFrame;
uniform int uSlices;
uniform int uSteps;

vec3 viewPos(vec2 uv) {
    float d = textureLod(uDepth, uv, 0.0).r;
    vec4 p = uInvProj * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}

void main() {
    float depth = textureLod(uDepth, vUV, 0.0).r;
    if (depth >= 1.0) { FragColor = 1.0; return; }
    vec3 P = viewPos(vUV);
    vec3 V = normalize(-P);
    vec3 N = normalize(mat3(uView) * octDecode(textureLod(uNormal, vUV, 0.0).xy));

    // Projected radius in pixels.
    float projScale = uProj[1][1] * 0.5 * uResolution.y;
    float radiusPx = min(uRadius * projScale / max(-P.z, 1e-3), 80.0);
    if (radiusPx < 1.0) { FragColor = 1.0; return; }

    vec2 pixel = vUV * uResolution;
    float noiseA = ign(pixel + uFrame * vec2(5.588238, 5.588238));
    float noiseB = hash12(pixel + uFrame * 13.17);
    float stepPx = radiusPx / float(uSteps);
    float falloffMul = -1.0 / (uRadius * uRadius);

    float vis = 0.0;
    for (int s = 0; s < 8; ++s) {
        if (s >= uSlices) break;
        float phi = (float(s) + noiseA) * PI / float(uSlices);
        vec2 omega = vec2(cos(phi), sin(phi));
        vec3 dirV = vec3(omega, 0.0);
        vec3 orthoDir = dirV - dot(dirV, V) * V;
        vec3 axis = normalize(cross(orthoDir, V));
        vec3 projN = N - axis * dot(N, axis);
        float projNLen = length(projN);
        float sgnN = sign(dot(orthoDir, projN));
        float cosN = saturate(dot(projN, V) / max(projNLen, 1e-4));
        float n = sgnN * acos(cosN);

        float hc0 = -1.0, hc1 = -1.0;
        for (int j = 0; j < 16; ++j) {
            if (j >= uSteps) break;
            float t = (float(j) + noiseB) * stepPx + 1.0;
            vec2 off = omega * t / uResolution;
            vec3 S0 = viewPos(vUV + off) - P;
            vec3 S1 = viewPos(vUV - off) - P;
            float l0 = dot(S0, S0), l1 = dot(S1, S1);
            float c0 = dot(S0, V) * inversesqrt(max(l0, 1e-8));
            float c1 = dot(S1, V) * inversesqrt(max(l1, 1e-8));
            float w0 = saturate(l0 * falloffMul + 1.0);
            float w1 = saturate(l1 * falloffMul + 1.0);
            hc0 = max(hc0, mix(-1.0, c0, w0));
            hc1 = max(hc1, mix(-1.0, c1, w1));
        }
        float h0 = -acos(clamp(hc1, -1.0, 1.0));
        float h1 = acos(clamp(hc0, -1.0, 1.0));
        h0 = n + clamp(h0 - n, -0.5 * PI, 0.5 * PI);
        h1 = n + clamp(h1 - n, -0.5 * PI, 0.5 * PI);
        float sinN = sin(n);
        float arc0 = (cosN + 2.0 * h0 * sinN - cos(2.0 * h0 - n)) * 0.25;
        float arc1 = (cosN + 2.0 * h1 * sinN - cos(2.0 * h1 - n)) * 0.25;
        vis += projNLen * (arc0 + arc1);
    }
    FragColor = saturate(vis / float(uSlices));
}
