#version 410 core
// sky_probe_fragment.glsl — renders the physically based sky into one cube face.
// Two probes are built: the background sky (no clouds, sampled per pixel with clouds
// added at full resolution) and the lighting probe (with clouds) used for IBL.
#include "atmosphere.glsl"
#include "clouds.glsl"
#include "cubemap.glsl"

in vec2 vNdc;
out vec4 FragColor;

uniform int uFace;
uniform bool uWithClouds;
uniform vec3 uSunDir;
uniform vec3 uSunE;      // sun illuminance at the top of the atmosphere (rgb)
uniform vec3 uMoonDir;
uniform vec3 uMoonE;
uniform vec3 uCameraPos;

void main() {
    vec3 rd = cubeDir(uFace, vNdc);
    vec3 L = skyRadiance(rd, uSunDir, uSunE, 16);
    if (uMoonE.x > 0.0) L += skyRadiance(rd, uMoonDir, uMoonE, 8);
    L += vec3(0.0004, 0.0006, 0.0012);  // airglow / starlight floor
    if (uWithClouds) {
        vec3 sunRad = uSunE * sunTransmittance(vec3(0.0, R_PLANET + CLOUD_ALT, 0.0), uSunDir);
        vec3 amb = skyRadiance(vec3(0.0, 1.0, 0.0), uSunDir, uSunE, 8) * 2.5 + uMoonE * 0.02;
        vec4 c = cloudLayer(uCameraPos, rd, uSunDir, sunRad + uMoonE * 0.5, amb);
        L = L * (1.0 - c.a) + c.rgb;
    }
    FragColor = vec4(L, 1.0);
}
