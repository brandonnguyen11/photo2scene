#version 410 core
// gbuffer_vertex.glsl — static batches, terrain and the photo mesh.
// Location 3 carries sRGB base color + material id (normalized bytes). Meshes without
// that attribute use the generic value set with glVertexAttrib4f.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in vec4 aColor;

uniform mat4 uModel;
uniform mat3 uNormalMatrix;
uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec3 vColor;
flat out int vMaterial;

void main() {
    vec4 world = uModel * vec4(aPos, 1.0);
    vWorldPos = world.xyz;
    vNormal = normalize(uNormalMatrix * aNormal);
    vUV = aUV;
    vColor = aColor.rgb;
    vMaterial = int(aColor.a * 255.0 + 0.5);
    gl_Position = uViewProj * world;
}
