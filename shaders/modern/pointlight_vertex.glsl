#version 410 core
// pointlight_vertex.glsl — instanced light volumes: one unit sphere per point light,
// scaled to the light's radius of influence. All lights draw in a single call.
layout(location = 0) in vec3 aPos;
layout(location = 3) in vec4 aPosRadius;
layout(location = 4) in vec4 aColor;   // linear rgb * intensity, a unused

uniform mat4 uViewProj;
flat out vec4 vLight;
flat out vec3 vColor;

void main() {
    vLight = aPosRadius;
    vColor = aColor.rgb;
    vec3 world = aPosRadius.xyz + aPos * aPosRadius.w * 1.15;  // icosphere is inscribed
    gl_Position = uViewProj * vec4(world, 1.0);
}
