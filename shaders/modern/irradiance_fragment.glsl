#version 410 core
// irradiance_fragment.glsl — diffuse irradiance convolution of the lighting probe:
//   E(n) = ∫_Ω L(ω) (n·ω) dω      (output is E/π so it multiplies albedo directly)
#include "common.glsl"
#include "cubemap.glsl"

in vec2 vNdc;
out vec4 FragColor;
uniform samplerCube uEnv;
uniform int uFace;

void main() {
    vec3 N = cubeDir(uFace, vNdc);
    vec3 up = abs(N.y) < 0.999 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    vec3 right = normalize(cross(up, N));
    up = cross(N, right);
    vec3 sum = vec3(0.0);
    float count = 0.0;
    const float dPhi = TWO_PI / 48.0;
    const float dTheta = 0.5 * PI / 16.0;
    for (float phi = 0.0; phi < TWO_PI; phi += dPhi) {
        for (float theta = 0.0; theta < 0.5 * PI; theta += dTheta) {
            vec3 t = vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
            vec3 dir = t.x * right + t.y * up + t.z * N;
            sum += textureLod(uEnv, dir, 3.0).rgb * cos(theta) * sin(theta);
            count += 1.0;
        }
    }
    FragColor = vec4(PI * sum / count, 1.0);
}
