#version 410 core
// prefilter_fragment.glsl — split-sum specular prefiltering (Karis 2013): GGX importance
// sampling of the lighting probe, one roughness per mip. Uses "filtered importance
// sampling" (Krivanek & Colbert 2008): each sample reads a mip chosen from its PDF to
// avoid fireflies with few samples.
#include "common.glsl"
#include "cubemap.glsl"

in vec2 vNdc;
out vec4 FragColor;
uniform samplerCube uEnv;
uniform int uFace;
uniform float uRoughness;
uniform float uEnvSize;

vec2 hammersley(uint i, uint n) {
    uint b = i;
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    return vec2(float(i) / float(n), float(b) * 2.3283064365386963e-10);
}

void main() {
    vec3 N = cubeDir(uFace, vNdc);
    vec3 V = N;
    float a = max(uRoughness * uRoughness, 1e-3);
    vec3 up = abs(N.y) < 0.999 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    vec3 tx = normalize(cross(up, N));
    vec3 ty = cross(N, tx);
    const uint COUNT = 96u;
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    for (uint i = 0u; i < COUNT; ++i) {
        vec2 xi = hammersley(i, COUNT);
        float phi = TWO_PI * xi.x;
        float cosT = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
        float sinT = sqrt(1.0 - cosT * cosT);
        vec3 H = normalize(tx * (sinT * cos(phi)) + ty * (sinT * sin(phi)) + N * cosT);
        vec3 L = normalize(2.0 * dot(V, H) * H - V);
        float NoL = dot(N, L);
        if (NoL > 0.0) {
            float NoH = saturate(dot(N, H));
            float a2 = a * a;
            float d = (NoH * a2 - NoH) * NoH + 1.0;
            float D = a2 / (PI * d * d);
            float pdf = D * 0.25 + 1e-4;  // D*NoH/(4 VoH) with N=V
            float saTexel = 4.0 * PI / (6.0 * uEnvSize * uEnvSize);
            float saSample = 1.0 / (float(COUNT) * pdf);
            float mip = uRoughness == 0.0 ? 0.0 : 0.5 * log2(saSample / saTexel) + 1.0;
            sum += textureLod(uEnv, L, mip).rgb * NoL;
            wsum += NoL;
        }
    }
    FragColor = vec4(sum / max(wsum, 1e-4), 1.0);
}
