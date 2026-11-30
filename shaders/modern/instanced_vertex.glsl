#version 410 core
// instanced_vertex.glsl — instanced forest trees (G-buffer and shadow passes).
// Per instance: position + scale, yaw, foliage tint, height scale. Canopies sway in the wind
// proportionally to height, with a per-tree phase.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in vec4 aColor;
layout(location = 4) in vec4 iPosScale;
layout(location = 5) in vec4 iParams;

uniform mat4 uViewProj;
uniform float uTime;
uniform float uWind;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec3 vColor;
flat out int vMaterial;

void main() {
    float c = cos(iParams.x), s = sin(iParams.x);
    vec3 scale = vec3(iPosScale.w, iPosScale.w * iParams.z, iPosScale.w);
    vec3 p = aPos * scale;
    p.xz = mat2(c, -s, s, c) * p.xz;
    vec3 n = aNormal / scale;
    n.xz = mat2(c, -s, s, c) * n.xz;
    float phase = iPosScale.x * 0.13 + iPosScale.z * 0.17;
    float sway = sin(uTime * 0.9 + phase) * 0.6 + sin(uTime * 2.3 + phase * 1.7) * 0.25;
    p.xz += vec2(0.8, 0.45) * sway * uWind * 0.035 * max(p.y - 2.0, 0.0);
    vec3 world = iPosScale.xyz + p;
    vWorldPos = world;
    vNormal = normalize(n);
    vUV = aUV;
    int mat = int(aColor.a * 255.0 + 0.5);
    vColor = aColor.rgb * ((mat == 17 || mat == 3) ? iParams.y : 1.0);
    vMaterial = mat;
    gl_Position = uViewProj * vec4(world, 1.0);
}
