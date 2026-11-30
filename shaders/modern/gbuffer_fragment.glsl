#version 410 core
// gbuffer_fragment.glsl — writes the G-buffer:
//   RT0 RGBA8   : sqrt(albedo).rgb, material AO
//   RT1 RGBA16F : octahedral normal (xy), roughness, metallic
//   RT2 RGBA16F : emissive radiance (rgb), shading flag (a)
#include "materials.glsl"

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in vec3 vColor;
flat in int vMaterial;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oEmissive;

uniform sampler2D uAlbedoTex;
uniform bool uUseTexture;
uniform sampler2D uPhotoNormal;
uniform bool uUsePhotoNormal;
uniform mat3 uNormalMatrix;
uniform float uPhotoRoughness;
uniform float uNight;
uniform bool uTerrainSplat;

#ifdef GRASS
in float vHeight01;
in float vTint;
#endif

void main() {
    vec3 N = normalize(vNormal);
    Surface s;
#ifdef GRASS
    vec3 base = srgbToLinear(vColor);
    vec3 root = base * vec3(0.35, 0.42, 0.25);
    vec3 tip = base * mix(vec3(1.05, 1.15, 0.7), vec3(1.35, 1.2, 0.65), vTint);
    s.albedo = mix(root, tip, smoothstep(0.0, 1.0, vHeight01));
    if (!gl_FrontFacing) N = -N;
    // Lean the shading normal toward "up" so the lawn reads as a soft surface.
    s.N = normalize(mix(N, vec3(0.0, 1.0, 0.0), 0.55));
    s.roughness = 0.55;
    s.metallic = 0.0;
    s.emissive = vec3(0.0);
    s.flag = FLAG_GRASS;
    s.ao = mix(0.35, 1.0, vHeight01);
#else
    if (vMaterial == M_PHOTO) {
        vec3 alb = srgbToLinear(uUseTexture ? texture(uAlbedoTex, vUV).rgb : vColor);
        if (!gl_FrontFacing) N = -N;
        if (uUsePhotoNormal) {
            // Per-pixel normals derived from the full-resolution depth map (camera space).
            vec3 nCam = texture(uPhotoNormal, vUV).xyz * 2.0 - 1.0;
            vec3 nW = normalize(uNormalMatrix * nCam);
            if (!gl_FrontFacing) nW = -nW;
            // only on the photographed (front) surface: back/side walls keep geometric normals
            if (dot(N, nW) > 0.25) N = normalize(mix(N, nW, 0.85));
        }
        s.albedo = alb;
        s.N = N;
        s.roughness = uPhotoRoughness;
        s.metallic = 0.0;
        s.emissive = vec3(0.0);
        s.flag = FLAG_PHOTO;
        s.ao = 1.0;
    } else {
        // legacy meshes with inward winding stay lit; leaf cards keep their outward-bent normal
        if (!gl_FrontFacing && vMaterial != M_FOLIAGE) N = -N;
        s = evalMaterial(vMaterial, srgbToLinear(vColor), vWorldPos, N, uNight);
        if (uTerrainSplat) terrainZones(s, vWorldPos, vUV);
    }
#endif
    oAlbedo = vec4(sqrt(saturate(s.albedo)), s.ao);
    oNormal = vec4(octEncode(s.N), s.roughness, s.metallic);
    oEmissive = vec4(s.emissive, s.flag);
}
