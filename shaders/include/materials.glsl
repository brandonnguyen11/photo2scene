#ifndef P2S_MATERIALS_GLSL
#define P2S_MATERIALS_GLSL
// materials.glsl — procedural PBR materials for the G-buffer pass.
//
// Ids match include/Materials.h. Each material produces albedo, roughness, metallic,
// emissive, a translucency flag, a cavity AO term and a height field. The height is
// turned into a perturbed normal with screen-space derivatives ("bump mapping
// unparametrized surfaces", Mikkelsen 2010), so no tangents or textures are needed.
#include "common.glsl"

#define M_PLAIN 0
#define M_GRASS 1
#define M_GRAVEL 2
#define M_HEDGE 3
#define M_SAND 4
#define M_STONE 5
#define M_WATER 6
#define M_WOOD 7
#define M_STUCCO 8
#define M_BARK 9
#define M_MARBLE 10
#define M_GOLD 11
#define M_GLASS 12
#define M_SLATE 13
#define M_BRONZE 14
#define M_LAMPGLASS 15
#define M_FLOWERS 16
#define M_FOLIAGE 17
#define M_PHOTO 18
#define M_RUSTIC 19
#define M_PAINTED 20
#define M_IRON 21
#define M_BRICK 22
#define M_TERRACOTTA 23
#define M_ROCK 24
#define M_MOSSYROCK 25

#define FLAG_NONE 0.0
#define FLAG_FOLIAGE 1.0
#define FLAG_PHOTO 2.0
#define FLAG_GRASS 3.0

struct Surface {
    vec3 albedo;
    vec3 N;
    float roughness;
    float metallic;
    vec3 emissive;
    float flag;
    float ao;
};

vec3 bumpNormal(vec3 P, vec3 N, float h) {
    vec3 dpdx = dFdx(P), dpdy = dFdy(P);
    float dhdx = dFdx(h), dhdy = dFdy(h);
    vec3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    if (abs(det) < 1e-12) return N;
    vec3 grad = sign(det) * (dhdx * r1 + dhdy * r2);
    return normalize(abs(det) * N - grad);
}

// 2D coordinates on the dominant face plane (for patterns on vertical/horizontal faces).
vec2 faceUV(vec3 P, vec3 N) {
    vec3 a = abs(N);
    if (a.y > 0.7) return P.xz;
    if (a.x > a.z) return vec2(P.z, P.y);
    return vec2(P.x, P.y);
}

// Running-bond block pattern: returns (mortar mask 0..1, block id hash).
vec2 blocks(vec2 uv, vec2 size, float mortar) {
    vec2 g = uv / size;
    float row = floor(g.y);
    g.x += mod(row, 2.0) * 0.5;
    vec2 f = fract(g);
    vec2 id = vec2(floor(g.x), row);
    vec2 d = min(f, 1.0 - f) * size;
    float m = 1.0 - smoothstep(0.0, mortar, min(d.x, d.y));
    return vec2(m, hash12(id));
}

// Voronoi cell: (F1 distance, F2 - F1 edge distance, cell id hash)
vec3 voronoiCell(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    float d1 = 8.0, d2 = 8.0;
    vec2 best = vec2(0.0);
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            vec2 g = vec2(x, y);
            vec2 o = hash22(i + g);
            float d = length(g + o - f);
            if (d < d1) { d2 = d1; d1 = d; best = i + g; } else if (d < d2) { d2 = d; }
        }
    return vec3(d1, d2 - d1, hash12(best));
}

uniform float uSandTop;  // world height below which the shore region turns to sand

// Large-scale terrain zones driven by the terrain's splat UVs (see TerrainDesc::splatFn).
// splat.y: 0 meadow, 1 fields, 2 lawn, 3 vineyard, -1 shore region. The shore flag only
// marks where sand MAY appear; the sand edge itself is decided per pixel from the height,
// so it follows a smooth contour instead of the terrain's triangle grid.
void terrainZones(inout Surface s, vec3 P, vec2 splat) {
    float forest = saturate(splat.x);
    float lawn = 1.0 - smoothstep(0.2, 0.45, abs(splat.y - 2.0));
    float fields = 1.0 - smoothstep(0.2, 0.45, abs(splat.y - 1.0));
    float vineyard = 1.0 - smoothstep(0.2, 0.45, abs(splat.y - 3.0));
    float sand = saturate(-splat.y) * smoothstep(uSandTop + 0.2, uSandTop - 0.2, P.y + (fbm2(P.xz * 0.15, 3) - 0.5) * 0.3);
    float h = 0.0;
    // Patchwork of crop fields (~70 m cells) separated by hedgerows.
    if (fields > 0.01) {
        vec3 vc = voronoiCell(P.xz * 0.014);
        float id = vc.z;
        float ang = id * 6.2831;
        vec2 dir = vec2(cos(ang), sin(ang));
        float rows = sin(dot(P.xz, dir) * 2.6) * 0.5 + 0.5;
        vec3 col;
        if (id < 0.3) col = mix(vec3(0.55, 0.43, 0.17), vec3(0.66, 0.54, 0.24), rows);        // wheat
        else if (id < 0.55) col = mix(vec3(0.16, 0.30, 0.08), vec3(0.24, 0.40, 0.12), rows);  // young crops
        else if (id < 0.72) col = mix(vec3(0.20, 0.14, 0.09), vec3(0.30, 0.22, 0.14), rows);  // ploughed
        else if (id < 0.85) col = mix(vec3(0.42, 0.44, 0.16), vec3(0.50, 0.50, 0.20), rows);  // rapeseed / hay
        else col = linearToSrgb(s.albedo * vec3(1.05, 1.0, 0.85));                            // fallow meadow
        col = srgbToLinear(col) * (0.9 + 0.2 * fbm2(P.xz * 0.05, 3));
        float hedge = 1.0 - smoothstep(0.015, 0.03, vc.y);
        col = mix(col, srgbToLinear(vec3(0.07, 0.14, 0.05)), hedge);
        s.albedo = mix(s.albedo, col, fields);
        s.roughness = mix(s.roughness, 0.9, fields);
        h += (rows * 0.015 + hedge * 0.4) * fields;
    }
    // Mown formal lawn: alternating stripes from the mower passes.
    if (lawn > 0.01) {
        lawn *= 1.0;
        float stripe = step(0.5, fract(P.x / 5.0));
        s.albedo *= mix(1.0, mix(0.86, 1.1, stripe), lawn);
    }
    // Vineyard: soil between grassy rows (rows run along X).
    if (vineyard > 0.01) {
        float row = abs(fract(P.z / 2.2) - 0.5) * 2.0;
        float grassStrip = smoothstep(0.25, 0.45, row);
        vec3 soil = srgbToLinear(vec3(0.42, 0.33, 0.24)) * (0.85 + 0.3 * fbm2(P.xz * 1.5, 3));
        s.albedo = mix(s.albedo, mix(soil, s.albedo * 0.9, grassStrip), vineyard);
        h += (1.0 - grassStrip) * 0.03 * vineyard;
    }
    // River sand: pale, rippled, wet near the waterline.
    if (sand > 0.01) {
        vec3 sc = srgbToLinear(vec3(0.82, 0.74, 0.58)) * (0.9 + 0.15 * fbm2(P.xz * 0.8, 3));
        s.albedo = mix(s.albedo, sc, sand);
        s.roughness = mix(s.roughness, 0.85, sand);
        h += sin(P.x * 3.0 + fbm2(P.xz * 0.3, 2) * 6.0) * 0.004 * sand;
    }
    // Meadow: wildflower speckles.
    float meadow = (1.0 - fields) * (1.0 - lawn) * (1.0 - forest) * (1.0 - vineyard) * (1.0 - sand);
    if (meadow > 0.01) {
        vec2 w = worley2(P.xz * 3.0);
        float flower = (1.0 - smoothstep(0.05, 0.12, w.x)) * step(0.82, hash12(floor(P.xz * 3.0)));
        vec3 fc = hash12(floor(P.xz * 3.0) + 7.0) > 0.5 ? vec3(0.75, 0.62, 0.08) : vec3(0.7, 0.7, 0.75);
        s.albedo = mix(s.albedo, fc, flower * meadow * 0.8);
        s.albedo *= mix(1.0, 0.85 + 0.3 * fbm2(P.xz * 0.02, 3), meadow);
    }
    // Forest floor: leaf litter and moss.
    if (forest > 0.01) {
        float n = fbm2(P.xz * 0.6, 4);
        vec3 litter = srgbToLinear(mix(vec3(0.20, 0.16, 0.09), vec3(0.24, 0.27, 0.12), n));
        s.albedo = mix(s.albedo, litter, forest * 0.9);
        s.roughness = mix(s.roughness, 0.95, forest);
        s.ao *= mix(1.0, 0.7, forest);
        h += n * 0.03 * forest;
    }
    // steep slopes turn to rock, high peaks to snow
    float rocky = smoothstep(0.82, 0.62, s.N.y);
    if (rocky > 0.01) {
        float n = fbm2(P.xz * 0.15 + P.y * 0.1, 4);
        vec3 rc = srgbToLinear(mix(vec3(0.42, 0.40, 0.37), vec3(0.55, 0.52, 0.48), n));
        s.albedo = mix(s.albedo, rc, rocky);
        s.roughness = mix(s.roughness, 0.8, rocky);
        h += n * 0.15 * rocky;
    }
    float snow = smoothstep(150.0, 185.0, P.y + fbm2(P.xz * 0.02, 3) * 30.0) * smoothstep(0.45, 0.7, s.N.y);
    s.albedo = mix(s.albedo, vec3(0.86, 0.88, 0.92), snow);
    s.roughness = mix(s.roughness, 0.6, snow);
    s.N = bumpNormal(P, s.N, h);
}

Surface evalMaterial(int mat, vec3 baseLin, vec3 P, vec3 Ngeo, float night) {
    Surface s;
    s.albedo = baseLin;
    s.N = Ngeo;
    s.roughness = 0.6;
    s.metallic = 0.0;
    s.emissive = vec3(0.0);
    s.flag = FLAG_NONE;
    s.ao = 1.0;
    float h = 0.0;
    float bumpScale = 1.0;

    if (mat == M_GRASS) {
        float patches = fbm2(P.xz * 0.18, 4);
        float n = fbm2(P.xz * 0.9, 4);
        float blades = vnoise2(P.xz * 38.0) * 0.6 + vnoise2(P.xz * 81.0) * 0.4;
        vec3 lush = baseLin * vec3(0.85, 1.12, 0.72);
        vec3 dry = baseLin * vec3(1.25, 1.1, 0.62);
        s.albedo = mix(lush, dry, smoothstep(0.42, 0.78, patches) * 0.6);
        s.albedo = mix(s.albedo, vec3(0.06, 0.05, 0.03), smoothstep(0.66, 0.9, n) * 0.25);
        s.albedo *= mix(0.72, 1.18, blades);
        s.roughness = 0.92;
        h = blades * 0.012 + n * 0.02;
        s.ao = mix(0.75, 1.0, blades);
    } else if (mat == M_GRAVEL) {
        vec2 w = worley2(P.xz * 9.0);
        float peb = smoothstep(0.0, 0.45, w.y - w.x);
        float tint = hash12(floor(P.xz * 9.0 + 0.5));
        s.albedo = baseLin * mix(0.62, 1.25, tint) * mix(0.55, 1.0, peb);
        s.albedo *= mix(0.9, 1.1, fbm2(P.xz * 0.6, 3));
        s.roughness = 0.88;
        h = peb * 0.012;
        s.ao = mix(0.55, 1.0, peb);
    } else if (mat == M_HEDGE || mat == M_FOLIAGE) {
        float big = fbm3(P * 1.4, 3);
        vec2 w = worley2(P.xz * 7.0 + P.y * 5.3);
        vec2 w2 = worley2(vec2(P.x + P.z, P.y) * 8.0);
        float leaf = smoothstep(0.0, 0.5, min(w.y - w.x, w2.y - w2.x) + 0.08);
        float cav = smoothstep(0.25, 0.75, big);
        vec3 tip = baseLin * vec3(1.18, 1.25, 0.82);
        vec3 deep = baseLin * vec3(0.55, 0.62, 0.5);
        s.albedo = mix(deep, tip, cav * 0.7 + leaf * 0.3);
        s.albedo *= 0.85 + 0.3 * hash12(floor(P.xz * 7.0 + P.y * 5.3));
        s.roughness = 0.62 + 0.25 * (1.0 - leaf);
        h = leaf * 0.012 + big * 0.035;
        s.ao = mix(0.6, 1.0, cav * 0.6 + leaf * 0.4);
        s.flag = FLAG_FOLIAGE;
        if (mat == M_FOLIAGE) { h *= 2.0; s.ao *= 0.85; }
    } else if (mat == M_SAND) {
        float n = fbm2(P.xz * 1.4, 4);
        float fine = vnoise2(P.xz * 60.0);
        float rip = sin(P.x * 4.5 + n * 6.0 + P.z * 0.8);
        s.albedo = baseLin * mix(0.9, 1.12, fine) * mix(0.95, 1.05, n);
        float wet = smoothstep(0.28, 0.0, P.y - 0.12);
        s.albedo *= mix(1.0, 0.55, wet);
        s.roughness = mix(0.9, 0.35, wet);
        h = rip * 0.006 + fine * 0.002;
    } else if (mat == M_STONE || mat == M_RUSTIC) {
        vec2 uv = faceUV(P, Ngeo);
        vec2 b = mat == M_RUSTIC ? blocks(uv, vec2(1.8, 0.55), 0.06) : blocks(uv, vec2(1.25, 0.48), 0.012);
        float grain = fbm3(P * 6.0, 3);
        float stain = fbm3(P * 0.35 + 7.0, 4);
        s.albedo = baseLin * mix(0.86, 1.08, b.y) * mix(0.92, 1.06, grain);
        // weathering: darker streaks running down from ledges
        s.albedo *= mix(1.0, 0.82, smoothstep(0.55, 0.85, stain) * (0.5 + 0.5 * fbm2(vec2(P.x * 3.0, P.y * 0.3), 3)));
        s.albedo = mix(s.albedo, s.albedo * 0.72, b.x * 0.6);
        s.roughness = 0.72 + 0.12 * grain;
        h = -b.x * (mat == M_RUSTIC ? 0.05 : 0.008) + grain * 0.002;
        s.ao = mix(1.0, mat == M_RUSTIC ? 0.35 : 0.7, b.x);
    } else if (mat == M_STUCCO) {
        float n = fbm3(P * 3.0, 4);
        float speck = vnoise3(P * 40.0);
        s.albedo = baseLin * mix(0.93, 1.05, n) * mix(0.97, 1.02, speck);
        s.albedo *= mix(1.0, 0.86, smoothstep(0.6, 0.9, fbm3(P * 0.25 + 3.0, 3)));
        s.roughness = 0.82;
        h = speck * 0.0015 + n * 0.002;
    } else if (mat == M_MARBLE) {
        float t = fbm3(P * 1.3, 5);
        float veins = abs(sin(P.x * 2.1 + P.y * 1.3 + P.z * 1.7 + t * 9.0));
        veins = pow(1.0 - veins, 10.0);
        float cloud = fbm3(P * 4.0 + 5.0, 3);
        s.albedo = baseLin * mix(0.94, 1.03, cloud);
        s.albedo = mix(s.albedo, baseLin * vec3(0.42, 0.42, 0.45), veins * 0.75);
        s.roughness = 0.16 + 0.12 * cloud;
        h = veins * 0.0005;
    } else if (mat == M_GOLD) {
        float n = fbm3(P * 8.0, 3);
        s.albedo = baseLin * vec3(1.05, 1.0, 0.95);
        s.metallic = 1.0;
        s.roughness = 0.22 + 0.18 * n;
        h = n * 0.002;
        s.ao = mix(0.75, 1.0, n);
    } else if (mat == M_GLASS) {
        s.albedo = baseLin;
        s.roughness = 0.04;
        s.metallic = 0.0;
        // Rooms lit from inside at night, each window a little different.
        vec3 cell = floor(P * vec3(0.55, 0.45, 0.55));
        float on = step(0.22, hash13(cell));
        vec3 warm = mix(vec3(1.0, 0.62, 0.30), vec3(1.0, 0.78, 0.5), hash13(cell + 3.1));
        float flicker = 0.85 + 0.15 * hash13(cell + 9.0);
        s.emissive = warm * on * flicker * night * mix(1.2, 3.2, hash13(cell + 5.7));
    } else if (mat == M_SLATE) {
        vec2 uv = faceUV(P, Ngeo);
        vec2 b = blocks(vec2(uv.x, P.y), vec2(0.32, 0.22), 0.012);
        s.albedo = baseLin * mix(0.75, 1.15, b.y);
        s.roughness = 0.45 + 0.2 * b.y;
        h = -b.x * 0.01 + fract(P.y / 0.22) * 0.012;
        s.ao = mix(1.0, 0.6, b.x);
    } else if (mat == M_BRONZE) {
        float n = fbm3(P * 3.0, 4);
        float cav = smoothstep(0.35, 0.7, fbm3(P * 9.0, 3));
        vec3 bronze = vec3(0.62, 0.42, 0.24);
        vec3 patina = vec3(0.22, 0.48, 0.40);
        float pat = smoothstep(0.4, 0.75, n + (1.0 - cav) * 0.25);
        s.albedo = mix(bronze, patina, pat) * mix(0.7, 1.0, cav);
        s.metallic = mix(1.0, 0.0, pat);
        s.roughness = mix(0.32, 0.75, pat);
        h = cav * 0.003;
        s.ao = mix(0.6, 1.0, cav);
    } else if (mat == M_LAMPGLASS) {
        s.albedo = baseLin * 0.6;
        s.roughness = 0.15;
        s.emissive = vec3(1.0, 0.72, 0.42) * (0.15 + night * 22.0);
    } else if (mat == M_FLOWERS) {
        vec2 w = worley2(P.xz * 16.0);
        float petal = 1.0 - smoothstep(0.08, 0.32, w.x);
        float id = hash12(floor(P.xz * 16.0 + 0.5));
        vec3 leaf = vec3(0.07, 0.20, 0.05);
        vec3 bloom = baseLin * mix(0.75, 1.25, id);
        if (id > 0.82) bloom = vec3(0.92, 0.90, 0.85);
        s.albedo = mix(leaf, bloom, petal);
        s.roughness = 0.65;
        h = petal * 0.02 + vnoise2(P.xz * 30.0) * 0.01;
        s.flag = FLAG_FOLIAGE;
        s.ao = mix(0.5, 1.0, petal);
    } else if (mat == M_WOOD || mat == M_PAINTED) {
        float g = fbm2(vec2(P.x * 0.8 + P.z * 0.8, P.y * 6.0), 4);
        float rings = abs(sin((P.x + P.z) * 30.0 + g * 8.0));
        if (mat == M_PAINTED) {
            s.albedo = baseLin * mix(0.94, 1.03, g);
            s.roughness = 0.45;
            h = rings * 0.0006;
        } else {
            s.albedo = baseLin * mix(0.6, 1.2, rings) * mix(0.9, 1.1, g);
            s.roughness = 0.65;
            h = rings * 0.002;
        }
    } else if (mat == M_BARK) {
        float a = atan(P.z, P.x);
        float v = fbm2(vec2((P.x + P.z) * 9.0, P.y * 1.3), 4);
        float crack = smoothstep(0.55, 0.8, vnoise2(vec2(P.y * 3.0, a * 5.0)));
        s.albedo = baseLin * mix(0.55, 1.25, v) * mix(1.0, 0.55, crack);
        s.roughness = 0.9;
        h = -crack * 0.02 + v * 0.01;
        s.ao = mix(1.0, 0.5, crack);
    } else if (mat == M_IRON) {
        s.albedo = vec3(0.09, 0.09, 0.09) + baseLin * 0.3;
        s.metallic = 0.85;
        s.roughness = 0.42 + 0.15 * vnoise3(P * 12.0);
    } else if (mat == M_BRICK) {
        vec2 uv = faceUV(P, Ngeo);
        vec2 b = blocks(uv, vec2(0.24, 0.075), 0.008);
        s.albedo = mix(baseLin * mix(0.75, 1.2, b.y), vec3(0.6, 0.58, 0.54), b.x);
        s.roughness = 0.85;
        h = -b.x * 0.006;
        s.ao = mix(1.0, 0.7, b.x);
    } else if (mat == M_TERRACOTTA) {
        float n = fbm3(P * 5.0, 3);
        s.albedo = baseLin * mix(0.8, 1.1, n);
        s.roughness = 0.8;
        h = n * 0.002;
    } else if (mat == M_ROCK || mat == M_MOSSYROCK) {
        float strata = sin(P.y * 7.0 + fbm3(P * 0.8, 3) * 6.0) * 0.5 + 0.5;
        float n = fbm3(P * 2.5, 4);
        vec2 w = worley2(P.xz * 1.7 + P.y * 1.3);
        float crack = (1.0 - smoothstep(0.0, 0.035, w.y - w.x)) * smoothstep(0.35, 0.6, fbm3(P * 0.9, 2));
        s.albedo = baseLin * mix(0.7, 1.15, n) * mix(0.88, 1.08, strata);
        s.albedo *= mix(1.0, 0.6, crack);
        s.roughness = 0.82;
        h = n * 0.05 + strata * 0.02 - crack * 0.03;
        s.ao = mix(1.0, 0.45, crack);
        // wet + darker + algae near the waterline
        float wet = smoothstep(0.75, 0.1, P.y);
        s.albedo = mix(s.albedo, s.albedo * vec3(0.45, 0.48, 0.42), wet);
        s.roughness = mix(s.roughness, 0.25, wet);
        if (mat == M_MOSSYROCK) {
            float moss = smoothstep(0.35, 0.75, Ngeo.y + (fbm3(P * 1.2, 3) - 0.5) * 0.8);
            vec3 mc = srgbToLinear(vec3(0.20, 0.33, 0.10)) * mix(0.7, 1.2, vnoise3(P * 9.0));
            s.albedo = mix(s.albedo, mc, moss);
            s.roughness = mix(s.roughness, 0.95, moss);
            h += moss * vnoise3(P * 14.0) * 0.02;
        }
    } else if (mat == M_WATER) {
        s.albedo = baseLin * 0.3;
        s.roughness = 0.05;
    }

    s.N = bumpNormal(P, Ngeo, h * bumpScale);
    return s;
}

#endif
