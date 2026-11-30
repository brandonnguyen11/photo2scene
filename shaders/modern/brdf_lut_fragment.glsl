#version 410 core
// brdf_lut_fragment.glsl — split-sum DFG term: (A, B) such that
//   ∫ f_spec(l,v) (n·l) dl = F0 * A + B      for given (n·v, roughness).
#include "brdf.glsl"

in vec2 vUV;
out vec2 FragColor;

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
    float NoV = max(vUV.x, 1e-3);
    float roughness = vUV.y;
    float a = max(roughness * roughness, 1e-3);
    vec3 V = vec3(sqrt(1.0 - NoV * NoV), 0.0, NoV);
    float A = 0.0, B = 0.0;
    const uint COUNT = 512u;
    for (uint i = 0u; i < COUNT; ++i) {
        vec2 xi = hammersley(i, COUNT);
        float phi = TWO_PI * xi.x;
        float cosT = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
        float sinT = sqrt(1.0 - cosT * cosT);
        vec3 H = vec3(sinT * cos(phi), sinT * sin(phi), cosT);
        vec3 L = 2.0 * dot(V, H) * H - V;
        float NoL = saturate(L.z), NoH = saturate(H.z), VoH = saturate(dot(V, H));
        if (NoL > 0.0) {
            float Vis = V_SmithGGXCorrelated(NoV, NoL, a);
            float G = Vis * 4.0 * NoL * VoH / max(NoH, 1e-4);
            float Fc = pow(1.0 - VoH, 5.0);
            A += (1.0 - Fc) * G;
            B += Fc * G;
        }
    }
    FragColor = vec2(A, B) / float(COUNT);
}
