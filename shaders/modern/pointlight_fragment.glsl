#version 410 core
// pointlight_fragment.glsl — shades the G-buffer for one point light (additive).
// Physically based inverse-square falloff with a smooth window so the light reaches
// exactly zero at its radius (Karis 2013):
//   E = I / (d^2 + 1) * saturate(1 - (d/r)^4)^2
#include "brdf.glsl"

flat in vec4 vLight;
flat in vec3 vColor;
out vec4 FragColor;

uniform sampler2D gAlbedo;
uniform sampler2D gNormal;
uniform sampler2D gEmissive;
uniform sampler2D gDepth;
uniform mat4 uInvViewProj;
uniform vec3 uCameraPos;
uniform vec2 uResolution;

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float depth = textureLod(gDepth, uv, 0.0).r;
    if (depth >= 1.0) discard;
    vec3 P = worldFromDepth(uv, depth, uInvViewProj);
    vec3 toL = vLight.xyz - P;
    float d2 = dot(toL, toL);
    float r = vLight.w;
    if (d2 > r * r) discard;
    vec4 g0 = textureLod(gAlbedo, uv, 0.0);
    vec4 g1 = textureLod(gNormal, uv, 0.0);
    float flag = textureLod(gEmissive, uv, 0.0).a;
    vec3 albedo = g0.rgb * g0.rgb;
    vec3 N = octDecode(g1.xy);
    vec3 V = normalize(uCameraPos - P);
    vec3 L = toL * inversesqrt(max(d2, 1e-6));
    float win = saturate(1.0 - sq(sq(d2 / (r * r))));
    win *= win;
    float atten = win / (d2 + 1.0);
    float NoL = saturate(dot(N, L));
    vec3 spec;
    vec3 diff = evalBRDF(N, V, L, albedo, clamp(g1.z, 0.05, 1.0), g1.w, vec3(1.0), spec);
    vec3 c = (diff + spec) * NoL;
    if (flag > 0.5 && flag < 1.5 || flag > 2.5) c += albedo * saturate(-dot(N, L) * 0.5 + 0.3) * INV_PI;
    FragColor = vec4(c * vColor * atten, 0.0);
}
