#version 410 core
// fullscreen_vertex.glsl — one oversized triangle from gl_VertexID (no buffers).
out vec2 vUV;
out vec2 vNdc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    vNdc = p;
    vUV = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
