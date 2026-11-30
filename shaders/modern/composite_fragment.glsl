#version 410 core
// composite_fragment.glsl — applies participating media to the HDR scene:
//   * near field: half-res volumetric result, depth-aware (bilateral) upsampled
//   * far field: analytic exponential height fog beyond the march distance, with
//     sun in-scattering (aerial perspective) so distant geometry melts into the sky.
#include "common.glsl"

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uScene;
uniform sampler2D uVolume;
uniform sampler2D uDepth;
uniform samplerCube uIrradiance;
uniform bool uVolumeOn;
uniform vec2 uVolumeRes;
uniform mat4 uInvViewProj;
uniform vec3 uCameraPos;
uniform float uNear;
uniform float uFar;
uniform float uFogDensity;
uniform float uFogFalloff;
uniform float uFogBase;
uniform float uMaxDistance;
uniform vec3 uSunDir;
uniform vec3 uSunRadiance;
uniform float uAnisotropy;

float linZ(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear));
}

vec4 upsampleVolume(float zc) {
    vec2 p = vUV * uVolumeRes - 0.5;
    vec2 f = fract(p);
    vec2 base = (floor(p) + 0.5) / uVolumeRes;
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            vec2 uv = base + vec2(x, y) / uVolumeRes;
            float z = linZ(textureLod(uDepth, uv, 0.0).r);
            float bil = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);
            float w = bil * exp(-abs(z - zc) / (0.05 * zc + 0.1)) + 1e-5;
            sum += textureLod(uVolume, uv, 0.0) * w;
            wsum += w;
        }
    return sum / wsum;
}

void main() {
    vec3 scene = textureLod(uScene, vUV, 0.0).rgb;
    float depth = textureLod(uDepth, vUV, 0.0).r;
    float zc = linZ(depth);
    vec3 color = scene;
    if (uVolumeOn) {
        vec4 v = upsampleVolume(zc);
        color = color * v.a + v.rgb;
    }
    // Far-field analytic height fog from uMaxDistance to the surface.
    vec3 P = worldFromDepth(vUV, min(depth, 0.999999), uInvViewProj);
    vec3 rd = normalize(P - uCameraPos);
    float dist = depth >= 1.0 ? 6000.0 : length(P - uCameraPos);
    float d0 = uVolumeOn ? uMaxDistance : 0.0;
    if (dist > d0) {
        vec3 o = uCameraPos + rd * d0;
        float len = dist - d0;
        float k = uFogFalloff;
        float ry = abs(rd.y) < 1e-4 ? 1e-4 : rd.y;
        float od = uFogDensity * exp(-(o.y - uFogBase) * k) * (1.0 - exp(-k * ry * len)) / (k * ry);
        od = max(od, 0.0);
        float Tf = exp(-od);
        vec3 amb = textureLod(uIrradiance, vec3(0, 1, 0), 0.0).rgb;
        vec3 inscat = amb * 0.7 +
                      uSunRadiance * phaseHG(dot(rd, uSunDir), uAnisotropy * 0.6) * 0.9;
        // the sky already contains atmospheric haze: apply only a fraction there
        float w = depth >= 1.0 ? 0.35 : 1.0;
        color = mix(color, color * Tf + inscat * (1.0 - Tf), w);
    }
    FragColor = vec4(color, 1.0);
}
