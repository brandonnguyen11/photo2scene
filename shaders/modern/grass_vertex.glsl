#version 410 core
// grass_vertex.glsl — instanced grass clumps (G-buffer and shadow passes).
// Wind: a traveling gust field bends each blade along a quadratic curve so the tip
// moves most while the blade keeps (approximately) its length.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in vec4 aPosScale;  // xyz + scale
layout(location = 4) in float aYaw;
layout(location = 5) in float aPhase;

uniform mat4 uViewProj;
uniform vec3 uCameraPos;
uniform float uTime;
uniform float uWind;
uniform float uGrassFar;
uniform vec3 uGrassColor;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec3 vColor;
flat out int vMaterial;
out float vHeight01;
out float vTint;

void main() {
    vec3 root = aPosScale.xyz;
    float dist = length(root - uCameraPos);
    // Shrink with distance, then cull (degenerate) beyond uGrassFar.
    float fade = 1.0 - smoothstep(uGrassFar * 0.7, uGrassFar, dist);
    if (fade <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vWorldPos = root; vNormal = vec3(0, 1, 0); vUV = aUV; vColor = uGrassColor;
        vMaterial = 1; vHeight01 = 0.0; vTint = 0.0;
        return;
    }
    float c = cos(aYaw), s = sin(aYaw);
    mat2 rot = mat2(c, -s, s, c);
    vec3 local = aPos;
    local.xz = rot * local.xz;
    vec3 n = aNormal;
    n.xz = rot * n.xz;

    float h01 = clamp(aUV.y, 0.0, 1.0);
    float scale = aPosScale.w * fade;
    // Gust field travelling across the lawn + per-blade flutter.
    vec2 windDir = normalize(vec2(0.8, 0.45));
    float gust = sin(dot(root.xz, windDir) * 0.35 - uTime * (1.2 + uWind)) * 0.5 + 0.5;
    gust = gust * gust * (0.5 + 0.5 * sin(dot(root.xz, vec2(0.13, -0.21)) + uTime * 0.4));
    float flutter = sin(uTime * 4.7 + aPhase * 6.28) * 0.15;
    float bend = (gust * 0.9 + flutter + 0.15) * uWind;
    float curve = h01 * h01;
    vec3 world = root + local * scale;
    world.xz += windDir * bend * curve * 0.45 * scale;
    world.y -= bend * bend * curve * 0.12 * scale;

    vWorldPos = world;
    vNormal = normalize(n + vec3(windDir.x, 0.0, windDir.y) * bend * 0.3);
    vUV = aUV;
    vColor = uGrassColor;
    vMaterial = 1;
    vHeight01 = h01;
    vTint = fract(aPhase * 7.31);
    gl_Position = uViewProj * vec4(world, 1.0);
}
