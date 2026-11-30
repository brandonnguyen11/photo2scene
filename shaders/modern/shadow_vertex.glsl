#version 410 core
// shadow_vertex.glsl — depth-only pass for one shadow cascade.
layout(location = 0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uLightViewProj;
void main() {
    gl_Position = uLightViewProj * (uModel * vec4(aPos, 1.0));
}
