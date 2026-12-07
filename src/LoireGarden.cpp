// LoireGarden.cpp — "Royal Garden": a Renaissance château and its gardens in the Loire Valley,
// modeled on the layout of Château de Villandry (Indre-et-Loire), with a French setting.
//
//   z  32..110  château: corps de logis + two wings around a cour d'honneur, medieval keep,
//               round towers, moat; north lawn runs down to the Loire (z ~ 185..335)
//   x -110..-10 Jardin d'ornement: four box-hedge squares on the themes of love
//   x  12..120  Jardin potager: nine squares of ornamental vegetables, rose standards,
//               rose arbors and fountains
//   z < -100    upper terrace (+5 m): water mirror, lime allées, hornbeam maze
//   around      village + church spire (east), vineyards on the south hills, forests,
//               poplars along the river, a stone bridge, hot-air balloons

#include "ArchKit.h"
#include "Nature.h"
#include "World.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr float kUpper = 5.0f;
constexpr float kRiverZ = 260.0f;
constexpr float kRiverLevel = -3.0f;

glm::mat4 T(const glm::vec3& t) { return glm::translate(glm::mat4(1.0f), t); }
glm::mat4 S(const glm::vec3& s) { return glm::scale(glm::mat4(1.0f), s); }
glm::mat4 Ry(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 1, 0}); }
float smooth(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

const glm::vec3 kTuffeau(0.91f, 0.87f, 0.77f);
const glm::vec3 kTuffeauLight(0.95f, 0.92f, 0.84f);
const glm::vec3 kSlate(0.27f, 0.30f, 0.35f);
const glm::vec3 kBox(0.18f, 0.31f, 0.12f);
const glm::vec3 kYew(0.11f, 0.21f, 0.09f);
const glm::vec3 kGravel(0.80f, 0.74f, 0.62f);
const glm::vec3 kRedGravel(0.62f, 0.36f, 0.26f);

float outskirts(float x, float z) {
    auto boxDist = [](float px, float pz, float x0, float x1, float z0, float z1) {
        const float dx = std::max({x0 - px, px - x1, 0.0f});
        const float dz = std::max({z0 - pz, pz - z1, 0.0f});
        return std::sqrt(dx * dx + dz * dz);
    };
    float d = boxDist(x, z, -140.0f, 140.0f, -225.0f, 175.0f);       // château + gardens
    d = std::min(d, boxDist(x, z, 140.0f, 430.0f, -80.0f, 175.0f));  // village
    return smooth(0.0f, 70.0f, d);
}

float riverDist(float z) { return std::abs(z - kRiverZ); }

}  // namespace

// ===========================================================================
// Terrain
// ===========================================================================
float loireHeight(float x, float z) {
    const float ax = std::abs(x);
    float h = 0.0f;
    // upper garden terrace
    const bool stairs = (x > -66.0f && x < -54.0f) || (x > 59.0f && x < 71.0f);
    if (ax < 135.0f && z < -100.0f && z > -225.0f) {
        if (stairs && z > -114.0f) h = kUpper * (-100.0f - z) / 14.0f;
        else h = kUpper * smooth(-100.0f, -101.5f, z);
    }
    // moat around the château (south and west)
    const bool moatS = x > -62.0f && x < 52.0f && z > 21.0f && z < 31.0f;
    const bool moatW = x > -62.0f && x < -52.0f && z > 21.0f && z < 112.0f;
    if (moatS || moatW) h = -2.6f;
    // gentle slope from the château lawn down to the Loire
    if (z > 112.0f && ax < 140.0f) h -= (z - 112.0f) * 0.03f;
    // countryside: hills to the south (vineyards) and north, rolling elsewhere
    const float out = outskirts(x, z);
    if (out > 0.0f) {
        const float n1 = arch::fbm3(glm::vec3(x * 0.004f, 0.0f, z * 0.004f), 4) - 0.5f;
        const float n2 = arch::fbm3(glm::vec3(x * 0.013f + 4.0f, 0.0f, z * 0.013f), 3) - 0.5f;
        h += out * (n1 * 10.0f + n2 * 2.5f);
        h += smooth(-230.0f, -700.0f, z) * (45.0f + n1 * 40.0f);
        h += smooth(420.0f, 1000.0f, z) * (35.0f + n1 * 35.0f);
        h += smooth(700.0f, 1300.0f, ax) * (30.0f + n2 * 30.0f);
    }
    // the Loire: wide, shallow, with sandbanks
    const float rd = riverDist(z);
    if (rd < 90.0f) {
        const float bed = -5.5f;
        float riverH = glm::mix(bed, h, smooth(62.0f, 90.0f, rd));
        const float sb = arch::fbm3(glm::vec3(x * 0.006f, 3.0f, z * 0.02f), 4);
        // sandbanks: blended smoothly out of the riverbed (no steep plateau edges)
        const float bank = kRiverLevel - 1.2f + (sb - 0.55f) * 14.0f;
        riverH = glm::mix(riverH, std::max(riverH, bank), smooth(0.52f, 0.68f, sb) * (1.0f - smooth(45.0f, 60.0f, rd)));
        h = riverH;
    }
    return h;
}

float loireForest(float x, float z) {
    const float out = outskirts(x, z);
    if (out <= 0.0f || riverDist(z) < 100.0f) return 0.0f;
    if (z < -280.0f && z > -700.0f && std::abs(x) < 600.0f) return 0.0f;  // vineyards
    const float n = arch::fbm3(glm::vec3(x * 0.004f - 2.0f, 5.0f, z * 0.004f + 1.0f), 4);
    return out * smooth(0.46f, 0.55f, n);
}

glm::vec2 loireSplat(float x, float z) {
    const float out = outskirts(x, z);
    float zone = 0.0f;
    const float f = loireForest(x, z);
    if (out > 0.4f && f < 0.2f) {
        const float n = arch::fbm3(glm::vec3(x * 0.003f, 7.0f, z * 0.003f), 3);
        zone = n > 0.47f ? 1.0f : 0.0f;
    }
    if (z < -280.0f && z > -700.0f && std::abs(x) < 600.0f) zone = 3.0f;  // vineyards
    const float rd = riverDist(z);
    if (rd < 95.0f) zone = -1.0f;  // river shore region: sand below uSandTop (per pixel)
    if (std::abs(x) < 140.0f && z > -225.0f && z < 175.0f) zone = 2.0f;      // garden lawns
    return {f, zone};
}

// ===========================================================================
// Builder helpers
// ===========================================================================
namespace {

// Renaissance window: rectangular opening with a stone cross (meneau + traverse).
void crossWindow(MeshSink& b, const glm::mat4& F, float x, float y, float w, float h) {
    arch::WindowSpec ws;
    ws.width = w;
    ws.height = h;
    ws.arched = false;
    ws.reveal = 0.05f;
    ws.frame = 0.22f;
    ws.keystone = false;
    ws.hood = true;
    ws.panesX = 4;
    ws.paneH = 0.42f;
    ws.wallCol = kTuffeau;
    ws.wallMat = matId(WorldMaterial::Stucco);
    ws.frameCol = kTuffeauLight;
    // sits proud of the wall mass (the wing is a solid block behind the façade)
    arch::bay(b, F * T({x, y, 0.04f}), w + 0.02f, h + 0.02f, 0.0f, ws, 0.05f);
    const glm::mat4 M = F * T({x, y, 0.02f});
    b.add(arch::box({-0.09f, 0.0f, 0.0f}, {0.09f, h, 0.14f}), M, kTuffeauLight, matId(WorldMaterial::Stone));
    b.add(arch::box({-w * 0.5f, h * 0.62f, 0.0f}, {w * 0.5f, h * 0.62f + 0.16f, 0.14f}), M, kTuffeauLight,
          matId(WorldMaterial::Stone));
    // carved tuffeau surround with pilasters (Renaissance)
    for (float sx : {-1.0f, 1.0f})
        b.add(arch::box({sx * (w * 0.5f + 0.3f) - 0.14f, -0.2f, 0.0f}, {sx * (w * 0.5f + 0.3f) + 0.14f, h + 0.3f, 0.16f}), M, kTuffeauLight,
              matId(WorldMaterial::Stone));
}

// Lucarne: stone dormer with a crossed window, scrolled pediment and finial.
void dormer(MeshSink& b, const glm::mat4& F, float x, float y, float w) {
    const float h = w * 1.6f;
    const glm::mat4 M = F * T({x, y, 0.0f});
    b.add(arch::box({-w * 0.6f, 0.0f, -1.2f}, {w * 0.6f, h, 0.25f}), M, kTuffeau, matId(WorldMaterial::Stucco));
    b.add(arch::box({-w * 0.42f, 0.25f, 0.2f}, {w * 0.42f, h - 0.3f, 0.3f}), M, {0.12f, 0.14f, 0.17f}, matId(WorldMaterial::Glass), false);
    b.add(arch::box({-0.06f, 0.25f, 0.28f}, {0.06f, h - 0.3f, 0.36f}), M, kTuffeauLight, matId(WorldMaterial::Stone));
    b.add(arch::box({-w * 0.42f, h * 0.6f, 0.28f}, {w * 0.42f, h * 0.6f + 0.1f, 0.36f}), M, kTuffeauLight, matId(WorldMaterial::Stone));
    // pilasters + triangular pediment
    for (float sx : {-1.0f, 1.0f})
        b.add(arch::box({sx * w * 0.6f - 0.12f, 0.0f, 0.2f}, {sx * w * 0.6f + 0.12f, h, 0.38f}), M, kTuffeauLight,
              matId(WorldMaterial::Stone));
    b.add(arch::box({-w * 0.7f, h, -1.2f}, {w * 0.7f, h + 0.18f, 0.42f}), M, kTuffeauLight, matId(WorldMaterial::Stone));
    b.add(arch::hippedRoof(w * 1.4f, 1.0f, w * 0.65f, 0.0f), M * T({0.0f, h + 0.18f, 0.0f}) * Ry(90.0f) * S({1.0f, 1.0f, 1.0f}),
          kTuffeauLight, matId(WorldMaterial::Stone));
    arch::urn(b, M * T({0.0f, h + 0.18f + w * 0.65f, 0.0f}), 0.55f, kTuffeauLight, matId(WorldMaterial::Stone));
    for (float sx : {-1.0f, 1.0f}) arch::urn(b, M * T({sx * w * 0.7f, h + 0.18f, 0.2f}), 0.4f, kTuffeauLight, matId(WorldMaterial::Stone));
}

void chimney(MeshSink& b, const glm::vec3& p, float h) {
    b.add(arch::box({p.x - 0.7f, p.y, p.z - 0.45f}, {p.x + 0.7f, p.y + h, p.z + 0.45f}), glm::mat4(1.0f), kTuffeau,
          matId(WorldMaterial::Stone));
    b.add(arch::box({p.x - 0.85f, p.y + h * 0.7f, p.z - 0.6f}, {p.x + 0.85f, p.y + h * 0.7f + 0.2f, p.z + 0.6f}), glm::mat4(1.0f),
          kTuffeauLight, matId(WorldMaterial::Stone));
    b.add(arch::box({p.x - 0.9f, p.y + h, p.z - 0.62f}, {p.x + 0.9f, p.y + h + 0.3f, p.z + 0.62f}), glm::mat4(1.0f), kTuffeauLight,
          matId(WorldMaterial::Stone));
}

ForestSpecies speciesFrom(const std::function<void(MeshSink&, int)>& fn) {
    ForestSpecies s;
    BatchBuilder b0(1e6f), b1(1e6f);
    fn(b0, 0);
    fn(b1, 1);
    s.lod0 = b0.build();
    s.lod1 = b1.build();
    return s;
}

ForestSpecies treeSpecies(const nature::TreeParams& p, float seed) {
    ForestSpecies s = speciesFrom([&](MeshSink& m, int l) { nature::branchingTree(m, glm::mat4(1.0f), p, seed, l); });
    BatchBuilder b2(1e6f);
    nature::treeFar(b2, p);
    s.lod2 = b2.build();
    return s;
}

// Hot-air balloon envelope with colored gores (vertical stripes).
void balloon(MeshSink& b, const glm::vec3* colors, int ncol) {
    const arch::Profile prof = arch::catmullRom({{0.9f, 0.0f}, {2.8f, 3.0f}, {7.2f, 8.5f}, {8.0f, 12.5f}, {7.0f, 16.0f},
                                                 {4.2f, 18.6f}, {0.0f, 19.4f}}, 6);
    const int gores = 12, segPer = 3;
    for (int g = 0; g < gores; ++g) {
        MeshData m;
        for (size_t j = 0; j < prof.size(); ++j)
            for (int k = 0; k <= segPer; ++k) {
                const float a = 2.0f * kPi * (g + static_cast<float>(k) / segPer) / gores;
                const float bulge = 1.0f + 0.04f * std::sin(static_cast<float>(k) / segPer * kPi);
                const glm::vec3 p(prof[j].x * bulge * std::cos(a), prof[j].y, prof[j].x * bulge * std::sin(a));
                m.vertices.push_back({p, glm::normalize(glm::vec3(std::cos(a), 0.3f, std::sin(a))), {0, 0}});
            }
        for (size_t j = 0; j + 1 < prof.size(); ++j)
            for (int k = 0; k < segPer; ++k) {
                const uint32_t a0 = static_cast<uint32_t>(j * (segPer + 1) + k), c0 = a0 + segPer + 1;
                m.indices.insert(m.indices.end(), {a0, c0, a0 + 1, a0 + 1, c0, c0 + 1});
            }
        m.computeNormals();
        arch::orientTriangles(m);
        // normals should point away from the axis
        bool flip = false;
        for (const Vertex& v : m.vertices)
            if (v.position.y > 6.0f && v.position.y < 14.0f) {
                flip = glm::dot(glm::vec2(v.normal.x, v.normal.z), glm::vec2(v.position.x, v.position.z)) < 0.0f;
                break;
            }
        if (flip) {
            for (Vertex& v : m.vertices) v.normal = -v.normal;
            for (size_t t = 0; t + 2 < m.indices.size(); t += 3) std::swap(m.indices[t + 1], m.indices[t + 2]);
        }
        m.computeBounds();
        b.add(m, glm::mat4(1.0f), colors[g % ncol], matId(WorldMaterial::Plain));
    }
    // basket, burner frame, ropes
    b.add(arch::box({-0.7f, -4.2f, -0.7f}, {0.7f, -3.1f, 0.7f}), glm::mat4(1.0f), {0.55f, 0.40f, 0.22f}, matId(WorldMaterial::Wood));
    for (float sx : {-0.6f, 0.6f})
        for (float sz : {-0.6f, 0.6f})
            b.add(nature::tube({{sx, -3.1f, sz}, {sx * 1.3f, 0.2f, sz * 1.3f}}, {0.02f, 0.02f}, 3, false), glm::mat4(1.0f),
                  {0.2f, 0.18f, 0.15f}, matId(WorldMaterial::Iron));
}

}  // namespace

// ===========================================================================
// Build
// ===========================================================================
void World::buildLoireGarden() {
    terrainMaterial_ = WorldMaterial::Grass;
    desc_.terrain.baseColor = {0.26f, 0.36f, 0.15f};
    grassColor_ = {0.26f, 0.42f, 0.15f};
    grassScale_ = 0.45f;
    BatchBuilder& b = builder_;
    std::mt19937 rng(1519);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    auto H = [](float x, float z) { return loireHeight(x, z); };

    auto pave = [&](float x0, float z0, float x1, float z1, float y, const glm::vec3& col, WorldMaterial m, float th = 0.3f) {
        b.add(arch::box({x0, y - th, z0}, {x1, y + 0.03f, z1}), glm::mat4(1.0f), col, matId(m), false);
    };

    // Instanced plant species: trees, vegetables, flowers, vines.
    std::vector<ForestSpecies> species;
    std::vector<std::vector<ForestInstance>> inst;
    auto addSpecies = [&](ForestSpecies s, float lodScale = 1.0f) {
        s.lodScale = lodScale;
        species.push_back(std::move(s));
        inst.emplace_back();
        return static_cast<int>(species.size() - 1);
    };
    auto place = [&](int sp, float x, float z, float scale, float y = -1e9f, float tint = 1.0f) {
        ForestInstance fi;
        fi.posScale = {x, y > -1e8f ? y : H(x, z) - 0.05f, z, scale};
        fi.params = {U(rng) * 6.2831f, tint, 0.9f + 0.2f * U(rng), 0.0f};
        inst[sp].push_back(fi);
    };
    nature::TreeParams oakP;
    oakP.kind = nature::TreeKind::Oak;
    oakP.height = 15.0f;
    nature::TreeParams beechP = oakP;
    beechP.kind = nature::TreeKind::Beech;
    beechP.leafColor = {0.20f, 0.34f, 0.12f};
    nature::TreeParams poplarP;
    poplarP.kind = nature::TreeKind::Poplar;
    poplarP.height = 22.0f;
    poplarP.leafColor = {0.22f, 0.36f, 0.13f};
    poplarP.barkColor = {0.55f, 0.52f, 0.46f};
    nature::TreeParams limeP;
    limeP.kind = nature::TreeKind::Lime;
    limeP.height = 11.0f;
    const int spOak = addSpecies(treeSpecies(oakP, 3.0f));
    const int spBeech = addSpecies(treeSpecies(beechP, 5.0f));
    const int spPoplar = addSpecies(treeSpecies(poplarP, 7.0f));
    const int spLime = addSpecies(treeSpecies(limeP, 11.0f));
    const int spVine = addSpecies(speciesFrom([&](MeshSink& s, int l) { nature::vine(s, glm::mat4(1.0f), 1.0f, l); }), 0.3f);
    const glm::vec3 flowerCols[5] = {{0.85f, 0.10f, 0.15f}, {0.95f, 0.45f, 0.65f}, {0.98f, 0.82f, 0.15f},
                                     {0.95f, 0.95f, 0.92f}, {0.55f, 0.25f, 0.75f}};
    int spFlower[5];
    for (int i = 0; i < 5; ++i)
        spFlower[i] = addSpecies(speciesFrom([&](MeshSink& s, int l) { nature::flowerClump(s, glm::mat4(1.0f), flowerCols[i], i * 3.0f, l); }), 0.25f);
    // vegetables: cabbages (green / red), lettuces, leeks, pumpkins
    auto cabbage = [](const glm::vec3& col) {
        ForestSpecies sp = speciesFrom([col](MeshSink& s, int l) {
            nature::shrub(s, glm::mat4(1.0f) * glm::scale(glm::mat4(1.0f), {1.0f, 0.7f, 1.0f}), 0.42f, col, col, 0.0f, col.r * 9.0f, l);
        });
        BatchBuilder b2(1e6f);
        b2.add(arch::icosphere(0), glm::translate(glm::mat4(1.0f), {0, 0.13f, 0}) * glm::scale(glm::mat4(1.0f), {0.24f, 0.16f, 0.24f}), col,
               matId(WorldMaterial::Foliage));
        sp.lod2 = b2.build();
        sp.lod1 = sp.lod2;
        return sp;
    };
    const int spCabG = addSpecies(cabbage({0.36f, 0.55f, 0.30f}), 0.22f);
    const int spCabR = addSpecies(cabbage({0.38f, 0.20f, 0.40f}), 0.22f);
    const int spLettuce = addSpecies(cabbage({0.55f, 0.72f, 0.25f}), 0.22f);
    const int spLeek = addSpecies(speciesFrom([](MeshSink& s, int l) {
        MeshData m;
        for (int k = 0; k < (l == 0 ? 6 : 3); ++k) {
            const float a = k * 1.05f;
            m = arch::lathe({{0.025f, 0.0f}, {0.02f, 0.25f}, {0.0f, 0.6f}}, 4);
            s.add(m, glm::rotate(glm::mat4(1.0f), a, {0, 1, 0}) * glm::rotate(glm::mat4(1.0f), 0.25f, {1, 0, 0}),
                  {0.30f, 0.45f, 0.38f}, matId(WorldMaterial::Foliage));
        }
    }), 0.22f);
    const int spPumpkin = addSpecies(speciesFrom([](MeshSink& s, int l) {
        s.add(arch::lathe(arch::catmullRom({{0.0f, 0.0f}, {0.22f, 0.04f}, {0.3f, 0.15f}, {0.22f, 0.28f}, {0.0f, 0.3f}}, 3), l == 0 ? 16 : 6,
                          [](float a, float, float r) { return r * (1.0f - 0.08f * std::pow(std::abs(std::cos(a * 4.0f)), 4.0f)); }),
              glm::mat4(1.0f), {0.92f, 0.45f, 0.08f}, matId(WorldMaterial::Plain));
        nature::shrub(s, glm::translate(glm::mat4(1.0f), {0.3f, 0.0f, 0.2f}), 0.4f, {0.25f, 0.42f, 0.15f}, {1, 1, 0}, 0.05f, 4.0f, l);
    }), 0.22f);

    // =====================================================================
    // 1. CHÂTEAU
    // =====================================================================
    const float wallTop = 13.0f;
    {
        // corps de logis (south wing, faces the gardens)
        auto wing = [&](float x0, float x1, float z0, float z1, bool faceSouth, bool faceNorth, bool faceEast, bool faceWest) {
            b.add(arch::box({x0, -0.5f, z0}, {x1, wallTop, z1}), glm::mat4(1.0f), kTuffeau, matId(WorldMaterial::Stucco));
            collideBox({x0, -1.0f, z0}, {x1, wallTop + 6.0f, z1});
            // string courses + cornice
            b.add(arch::box({x0 - 0.15f, 5.7f, z0 - 0.15f}, {x1 + 0.15f, 6.1f, z1 + 0.15f}), glm::mat4(1.0f), kTuffeauLight,
                  matId(WorldMaterial::Stone));
            b.add(arch::box({x0 - 0.35f, wallTop - 0.2f, z0 - 0.35f}, {x1 + 0.35f, wallTop + 0.4f, z1 + 0.35f}), glm::mat4(1.0f),
                  kTuffeauLight, matId(WorldMaterial::Stone));
            b.add(arch::box({x0 - 0.2f, -0.5f, z0 - 0.2f}, {x1 + 0.2f, 0.8f, z1 + 0.2f}), glm::mat4(1.0f), kTuffeauLight,
                  matId(WorldMaterial::Rustic));
            // steep hipped slate roof
            const float w = x1 - x0, d = z1 - z0;
            const float rh = std::min(w, d) * 0.85f;
            if (w >= d) b.add(arch::hippedRoof(w + 0.8f, d + 0.8f, rh, d * 0.5f), T({(x0 + x1) * 0.5f, wallTop + 0.4f, (z0 + z1) * 0.5f}),
                              kSlate, matId(WorldMaterial::Slate));
            else b.add(arch::hippedRoof(d + 0.8f, w + 0.8f, rh, w * 0.5f),
                       T({(x0 + x1) * 0.5f, wallTop + 0.4f, (z0 + z1) * 0.5f}) * Ry(90.0f), kSlate, matId(WorldMaterial::Slate));
            // windows + dormers on the requested faces
            auto face = [&](const glm::mat4& F, float len) {
                const int n = std::max(1, static_cast<int>(len / 6.5f));
                for (int i = 0; i < n; ++i) {
                    const float x = -len * 0.5f + len * (i + 0.5f) / n;
                    crossWindow(b, F, x, 1.6f, 1.9f, 3.4f);
                    crossWindow(b, F, x, 7.2f, 1.9f, 3.6f);
                    dormer(b, F * T({0.0f, 0.0f, -0.1f}), x, wallTop + 0.4f, 1.6f);
                }
            };
            if (faceSouth) face(T({(x0 + x1) * 0.5f, 0.0f, z0}) * Ry(180.0f), w);
            if (faceNorth) face(T({(x0 + x1) * 0.5f, 0.0f, z1}), w);
            if (faceEast) face(T({x1, 0.0f, (z0 + z1) * 0.5f}) * Ry(90.0f), d);
            if (faceWest) face(T({x0, 0.0f, (z0 + z1) * 0.5f}) * Ry(-90.0f), d);
            for (float cx = x0 + 5.0f; cx < x1 - 3.0f; cx += 13.0f) chimney(b, {cx, wallTop + 0.4f, (z0 + z1) * 0.5f}, rh + 3.0f);
        };
        wing(-40.0f, 40.0f, 38.0f, 52.0f, true, true, false, false);
        wing(-40.0f, -27.0f, 52.0f, 100.0f, false, false, true, true);
        wing(27.0f, 40.0f, 52.0f, 100.0f, false, false, true, true);
        // arcaded gallery along the inner courtyard
        for (float sx : {-1.0f, 1.0f})
            for (float z = 55.0f; z < 98.0f; z += 4.2f) {
                const float x = sx * 26.2f;
                arch::column(b, T({x, 0.0f, z}), 4.6f, 0.28f, kTuffeauLight, matId(WorldMaterial::Stone), false, 0);
            }
        // round towers with conical roofs at the north ends (Loire silhouette)
        for (float sx : {-1.0f, 1.0f}) {
            const glm::vec3 c(sx * 33.5f, 0.0f, 103.0f);
            b.add(arch::lathe({{6.4f, -0.5f}, {6.0f, 1.2f}, {5.8f, wallTop + 2.0f}}, 48), T(c), kTuffeau, matId(WorldMaterial::Stucco));
            b.add(arch::lathe({{6.3f, wallTop + 1.6f}, {6.3f, wallTop + 2.4f}}, 48, nullptr, false, false), T(c), kTuffeauLight,
                  matId(WorldMaterial::Stone));
            b.add(arch::lathe(arch::catmullRom({{6.6f, 0.0f}, {5.0f, 3.0f}, {2.4f, 8.0f}, {0.0f, 13.0f}}, 4), 48),
                  T(c + glm::vec3(0, wallTop + 2.4f, 0)), kSlate, matId(WorldMaterial::Slate));
            b.add(arch::lathe({{0.12f, 0.0f}, {0.05f, 2.4f}}, 6), T(c + glm::vec3(0, wallTop + 15.2f, 0)), {0.85f, 0.67f, 0.3f},
                  matId(WorldMaterial::Gold));
            collideCyl(c.x, c.z, 6.4f, -1.0f, wallTop + 12.0f);
            for (int k = 0; k < 6; ++k) {
                const float a = k / 6.0f * 2.0f * kPi + 0.3f;
                const glm::mat4 F = T(c + glm::vec3(std::cos(a) * 5.8f, 0, std::sin(a) * 5.8f)) * Ry(90.0f - glm::degrees(a));
                crossWindow(b, F, 0.0f, 7.5f, 1.2f, 2.6f);
            }
        }
        // medieval keep (donjon) at the south-west corner
        {
            const float x0 = -52.0f, x1 = -38.0f, z0 = 24.0f, z1 = 38.0f, top = 24.0f;
            b.add(arch::box({x0, -1.0f, z0}, {x1, top, z1}), glm::mat4(1.0f), {0.86f, 0.82f, 0.72f}, matId(WorldMaterial::Stone));
            collideBox({x0, -2.0f, z0}, {x1, top + 4.0f, z1});
            for (int k = 0; k < 28; ++k) {  // machicolation corbels
                const float t = (k + 0.5f) / 7.0f;
                const int side = k / 7;
                const float u = std::fmod(t, 1.0f);
                glm::vec3 p = side == 0 ? glm::vec3(glm::mix(x0, x1, u), top, z0) :
                              side == 1 ? glm::vec3(x1, top, glm::mix(z0, z1, u)) :
                              side == 2 ? glm::vec3(glm::mix(x1, x0, u), top, z1) : glm::vec3(x0, top, glm::mix(z1, z0, u));
                b.add(arch::box({p.x - 0.4f, p.y - 1.2f, p.z - 0.4f}, {p.x + 0.4f, p.y, p.z + 0.4f}), glm::mat4(1.0f), kTuffeauLight,
                      matId(WorldMaterial::Stone));
            }
            b.add(arch::box({x0 - 0.7f, top, z0 - 0.7f}, {x1 + 0.7f, top + 1.6f, z1 + 0.7f}), glm::mat4(1.0f), {0.86f, 0.82f, 0.72f},
                  matId(WorldMaterial::Stone));
            b.add(arch::hippedRoof(15.6f, 15.6f, 9.0f, 7.0f), T({(x0 + x1) * 0.5f, top + 1.6f, (z0 + z1) * 0.5f}), kSlate,
                  matId(WorldMaterial::Slate));
            for (float y : {5.0f, 11.0f, 17.0f}) {
                b.add(arch::box({-45.6f, y, z0 - 0.1f}, {-44.4f, y + 2.0f, z0 + 0.05f}), glm::mat4(1.0f), {0.08f, 0.09f, 0.1f},
                      matId(WorldMaterial::Glass), false);
                b.add(arch::box({x0 - 0.1f, y, 30.4f}, {x0 + 0.05f, y + 2.0f, 31.6f}), glm::mat4(1.0f), {0.08f, 0.09f, 0.1f},
                      matId(WorldMaterial::Glass), false);
            }
        }
        // moat: water, quay walls, bridge to the gardens
        const glm::vec3 deep(0.03f, 0.08f, 0.08f), shallow(0.10f, 0.20f, 0.17f);
        auto grid = [](float w, float d, int nx, int nz) {
            MeshData m;
            for (int j = 0; j <= nz; ++j)
                for (int i = 0; i <= nx; ++i)
                    m.vertices.push_back({{(i / static_cast<float>(nx) - 0.5f) * w, 0.0f, (j / static_cast<float>(nz) - 0.5f) * d}, {0, 1, 0},
                                          {0, 0}});
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nx; ++i) {
                    const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i), c = a + static_cast<uint32_t>(nx + 1);
                    m.indices.insert(m.indices.end(), {a, c, a + 1, a + 1, c, c + 1});
                }
            m.computeBounds();
            return m;
        };
        addWater(grid(114.0f, 10.0f, 114, 10), T({-5.0f, -1.0f, 26.0f}), -1.0f, 0.05f, deep, shallow, 0.25f);
        addWater(grid(10.0f, 81.0f, 10, 81), T({-57.0f, -1.0f, 71.5f}), -1.0f, 0.05f, deep, shallow, 0.25f);
        for (float z : {21.0f, 31.0f})
            b.add(arch::box({-62.0f, -2.8f, z - 0.5f}, {52.0f, 0.2f, z + 0.5f}), glm::mat4(1.0f), kTuffeau, matId(WorldMaterial::Stone));
        for (float x : {-62.0f, -52.0f})
            b.add(arch::box({x - 0.5f, -2.8f, 21.0f}, {x + 0.5f, 0.2f, 112.0f}), glm::mat4(1.0f), kTuffeau, matId(WorldMaterial::Stone));
        b.add(arch::box({-6.0f, -0.2f, 20.5f}, {6.0f, 0.25f, 31.5f}), glm::mat4(1.0f), kTuffeauLight, matId(WorldMaterial::Stone));
        collideBox({-6.0f, -0.2f, 20.5f}, {6.0f, 0.25f, 31.5f});
        for (float sx : {-6.0f, 6.0f}) arch::balustrade(b, {sx, 0.25f, 20.5f}, {sx, 0.25f, 31.5f}, 0.95f, kTuffeauLight, matId(WorldMaterial::Stone));
        pave(-26.0f, 52.0f, 26.0f, 100.0f, 0.0f, kGravel, WorldMaterial::Gravel);
        pave(-12.0f, 31.0f, 12.0f, 38.0f, 0.0f, kGravel, WorldMaterial::Gravel);
        // night: warm lights washing the façades
        for (float x = -36.0f; x <= 36.0f; x += 12.0f) lights_.push_back({{x, 0.6f, 34.5f}, {1.0f, 0.78f, 0.52f}, 40.0f, 20.0f, true});
    }

    // =====================================================================
    // 2. PARTERRES DE BRODERIE (in the manner of Versailles)
    //    four squares of scrolling box embroidery on coloured gravel, each framed by a
    //    raised flower border (plate-bande) punctuated with clipped yew cones, a round
    //    basin with a gilded figure and jet at the centre, statues and Medici vases around.
    // =====================================================================
    pave(-115.0f, -98.0f, 125.0f, 20.0f, 0.0f, kGravel, WorldMaterial::Gravel, 0.25f);
    const glm::vec3 kMarble(0.93f, 0.92f, 0.89f);
    const glm::vec3 kGold(1.0f, 0.78f, 0.36f);
    const float sq = 42.0f;
    const glm::vec2 orn[4] = {{-82.0f, -12.0f}, {-34.0f, -12.0f}, {-82.0f, -62.0f}, {-34.0f, -62.0f}};
    for (int q = 0; q < 4; ++q) {
        const glm::vec2 c = orn[q];
        const float hs = sq * 0.5f;
        b.add(arch::box({c.x - hs, -0.2f, c.y - hs}, {c.x + hs, 0.06f, c.y + hs}), glm::mat4(1.0f), kRedGravel,
              matId(WorldMaterial::Gravel), false);
        // plate-bande: raised flower border inside a low box edging, cones every 6 m
        const float bi = hs - 0.4f, bo = hs - 2.0f;
        for (float e : {bi, bo})
            arch::hedge(b, {{c.x + e, 0.05f, c.y - e}, {c.x - e, 0.05f, c.y - e}, {c.x - e, 0.05f, c.y + e}, {c.x + e, 0.05f, c.y + e}},
                        0.35f, 0.42f, kBox, matId(WorldMaterial::Hedge), true);
        for (int side = 0; side < 4; ++side)
            for (float t = -bi + 0.4f; t <= bi - 0.4f; t += 0.4f) {
                const float m = (bi + bo) * 0.5f;
                const glm::vec2 p = side == 0 ? glm::vec2(t, -m) : side == 1 ? glm::vec2(m, t) : side == 2 ? glm::vec2(-t, m) : glm::vec2(-m, -t);
                const int fc = (static_cast<int>((t + 30.0f) / 2.4f) + q) % 5;
                place(spFlower[fc], c.x + p.x + (U(rng) - 0.5f) * 0.3f, c.y + p.y + (U(rng) - 0.5f) * 0.3f, 1.3f + 0.4f * U(rng), 0.1f);
                if (std::fmod(t + bi, 6.0f) < 0.6f)
                    arch::topiaryCone(b, T({c.x + p.x, 0.05f, c.y + p.y}), 2.6f, 0.55f, kYew, 0);
            }
        b.add(arch::box({c.x - bi, 0.0f, c.y - bi}, {c.x + bi, 0.12f, c.y - bo}), glm::mat4(1.0f), {0.30f, 0.22f, 0.15f}, matId(WorldMaterial::Gravel), false);
        b.add(arch::box({c.x - bi, 0.0f, c.y + bo}, {c.x + bi, 0.12f, c.y + bi}), glm::mat4(1.0f), {0.30f, 0.22f, 0.15f}, matId(WorldMaterial::Gravel), false);
        b.add(arch::box({c.x - bi, 0.0f, c.y - bo}, {c.x - bo, 0.12f, c.y + bo}), glm::mat4(1.0f), {0.30f, 0.22f, 0.15f}, matId(WorldMaterial::Gravel), false);
        b.add(arch::box({c.x + bo, 0.0f, c.y - bo}, {c.x + bi, 0.12f, c.y + bo}), glm::mat4(1.0f), {0.30f, 0.22f, 0.15f}, matId(WorldMaterial::Gravel), false);
        // broderie: mirrored spirals, S-scrolls and palmettes (4-fold symmetry)
        const float y0 = 0.06f;
        for (float mx : {-1.0f, 1.0f})
            for (float mz : {-1.0f, 1.0f}) {
                std::vector<glm::vec3> spiral, scroll, palm;
                for (int k = 0; k <= 80; ++k) {
                    const float th = k / 80.0f * 3.4f * kPi;
                    const float r = 0.8f + 4.6f * (1.0f - k / 80.0f);
                    spiral.push_back({c.x + mx * (9.0f + std::cos(th) * r), y0, c.y + mz * (9.0f + std::sin(th) * r)});
                }
                for (int k = 0; k <= 60; ++k) {
                    const float t = k / 60.0f;
                    scroll.push_back({c.x + mx * (1.5f + 15.0f * t), y0, c.y + mz * (2.0f + 3.0f * std::sin(t * 2.0f * kPi) + 1.2f * t)});
                }
                for (int k = 0; k <= 40; ++k) {
                    const float t = k / 40.0f * kPi;
                    palm.push_back({c.x + mx * (3.0f + 2.5f * std::sin(t)), y0, c.y + mz * (12.0f + 4.0f * std::cos(t))});
                }
                arch::hedge(b, spiral, 0.3f, 0.36f, kBox);
                arch::hedge(b, scroll, 0.3f, 0.36f, kBox);
                arch::hedge(b, palm, 0.3f, 0.36f, kBox);
                // flowers in the spiral eyes
                for (int k = 0; k < 45 ; ++k) {
                    const float a2 = U(rng) * 2.0f * kPi, r2 = U(rng) * 2.1f;
                    place(spFlower[(q + k) % 5], c.x + mx * 9.0f + std::cos(a2) * r2, c.y + mz * 9.0f + std::sin(a2) * r2, 1.3f, 0.06f);
                } }
            
        // central basin with a gilded figure and a jet
        b.add(arch::lathe({{2.6f, -0.3f}, {2.6f, 0.4f}, {2.75f, 0.45f}, {2.75f, 0.55f}, {2.4f, 0.55f}, {2.4f, -0.3f}}, 48, nullptr, false, false),
              T({c.x, 0.0f, c.y}), kMarble, matId(WorldMaterial::Marble));
        addWater(makeDiscMesh(2.4f, 8, 48), T({c.x, 0.45f, c.y}), 0.45f, 0.05f, {0.025f, 0.10f, 0.12f}, {0.10f, 0.25f, 0.20f}, 0.2f);
        collideCyl(c.x, c.y, 2.8f, -0.3f, 0.6f);
        arch::statue(b, T({c.x, 0.3f, c.y}) * Ry(q * 90.0f), 1.6f, kGold, matId(WorldMaterial::Gold), q * 2.3f + 1.0f, false);
        FountainJet j;
        j.origin = {c.x, 2.1f, c.y};
        j.velocity = {0, 5.2f, 0};
        j.spread = 0.2f;
        j.size = 0.05f;
        j.count = 550;
        jets_.push_back(j);
        // statues and Medici vases at the corners of each square
        for (float mx : {-1.0f, 1.0f})
            for (float mz : {-1.0f, 1.0f}) {
                const glm::vec3 p(c.x + mx * (hs + 2.0f), 0.0f, c.y + mz * (hs + 2.0f));
                if ((q + (mx > 0) + (mz > 0)) % 2 == 0) {
                    arch::statue(b, T(p) * Ry(glm::degrees(std::atan2(-mx, -mz))), 2.0f, kMarble, matId(WorldMaterial::Marble), p.x + p.z, true);
                } else {
                    b.add(arch::box({p.x - 0.55f, 0.0f, p.z - 0.55f}, {p.x + 0.55f, 1.1f, p.z + 0.55f}), glm::mat4(1.0f), kMarble,
                          matId(WorldMaterial::Marble));
                    arch::urn(b, T(p + glm::vec3(0, 1.1f, 0)), 1.4f, kMarble, matId(WorldMaterial::Marble));
                }
                collideCyl(p.x, p.z, 0.75f, 0.0f, 2.5f);
            }
    }
    // the cross allée between the squares: statues alternating with vases, cones behind them
    for (float x = -104.0f; x <= -12.0f; x += 8.0f)
        for (float z : {-35.0f, -39.0f}) {
            if (std::abs(x + 58.0f) < 4.0f) continue;
            const bool st = static_cast<int>((x + 104.0f) / 8.0f) % 2 == 0;
            const glm::vec3 p(x, 0.0f, z);
            if (st) arch::statue(b, T(p) * Ry(z < -37.0f ? 0.0f : 180.0f), 1.8f, kMarble, matId(WorldMaterial::Marble), x * 0.7f + z, true);
            else arch::urn(b, T(p), 1.2f, kMarble, matId(WorldMaterial::Marble));
        }
    // orange trees in Versailles boxes along the château forecourt
    for (float x = -108.0f; x <= 118.0f; x += 9.0f) {
        if (std::abs(x) < 10.0f) continue;
        arch::orangeTreeBox(b, T({x, 0.0f, 15.0f}), x * 0.31f);
        collideBox({x - 0.7f, 0.0f, 14.3f}, {x + 0.7f, 1.1f, 15.7f});

        // adding flowers around the tree
        for (int j = 0; j < 20; j++) {
            const float angle = 2.0f *kPi * j / 20.0f;
            const float flower1 = x + std::cos(angle) * 1.9f;
            const float flower2 = 15.1f + std::sin(angle) * 1.9f;

            place(spFlower[j % 5], flower1, flower2, 1.9f);
        }
    }

    // =====================================================================
    // 3. JARDIN POTAGER — nine squares of ornamental vegetables
    // =====================================================================
    const int vegSp[5] = {spCabG, spCabR, spLettuce, spLeek, spPumpkin};
    for (int qx = 0; qx < 3; ++qx)
        for (int qz = 0; qz < 3; ++qz) {
            const glm::vec2 c(28.0f + qx * 37.0f, 7.0f - qz * 37.0f);
            const float hs = 16.0f;
            b.add(arch::box({c.x - hs, -0.2f, c.y - hs}, {c.x + hs, 0.05f, c.y + hs}), glm::mat4(1.0f), {0.40f, 0.30f, 0.21f},
                  matId(WorldMaterial::Gravel), false);
            // nine beds per square, each a vegetable in colored blocks (pattern varies per square)
            for (int bx = 0; bx < 3; ++bx)
                for (int bz = 0; bz < 3; ++bz) {
                    const glm::vec2 bc = c + glm::vec2((bx - 1) * 10.5f, (bz - 1) * 10.5f);
                    arch::hedge(b, {{bc.x + 4.6f, 0.05f, bc.y - 4.6f}, {bc.x - 4.6f, 0.05f, bc.y - 4.6f},
                                    {bc.x - 4.6f, 0.05f, bc.y + 4.6f}, {bc.x + 4.6f, 0.05f, bc.y + 4.6f}},
                                0.3f, 0.35f, kBox, matId(WorldMaterial::Hedge), true);
                    const int v = (bx + bz * 2 + qx + qz * 3) % 5;
                    const int v2 = (v + 2) % 5;
                    for (float x = -3.9f; x <= 3.9f; x += 0.55f)
                        for (float z = -3.9f; z <= 3.9f; z += 0.55f) {
                            const bool diag = ((qx + qz) % 2 == 0) ? (std::abs(x) + std::abs(z) < 3.0f) : (std::abs(x) < 1.4f || std::abs(z) < 1.4f);
                            const int sp = vegSp[diag ? v2 : v];
                            place(sp, bc.x + x + (U(rng) - 0.5f) * 0.1f, bc.y + z + (U(rng) - 0.5f) * 0.1f,
                                  0.85f + 0.3f * U(rng), 0.05f);
                        }
                    // rose standards at the bed corners
                    if (bx == 1 && bz == 1) continue;
                    const glm::vec3 rp(bc.x + 4.6f, 0.05f, bc.y + 4.6f);
                    b.add(nature::tube({rp, rp + glm::vec3(0, 1.4f, 0)}, {0.03f, 0.025f}, 4, false), glm::mat4(1.0f), {0.3f, 0.24f, 0.16f},
                          matId(WorldMaterial::Bark));
                    nature::shrub(b, T(rp + glm::vec3(0, 1.15f, 0)), 0.8f, {0.18f, 0.32f, 0.12f},
                                  ((qx + bz) % 2) ? glm::vec3(0.9f, 0.2f, 0.3f) : glm::vec3(0.98f, 0.7f, 0.75f), 0.35f,
                                  rp.x + rp.z, 0);
                }
            // rose arbor over the central crossing + fountain
            const glm::vec3 newRoses[5] = {
                {0.90f, 0.05f, 0.15f}, // red flower 
                {1.00f, 0.45f, 0.65f}, // pink flower
                {0.95f, 0.90f, 0.95f},  // white flower
                {1.00f, 0.47f, 0.05f},  // orange
                {0.10f, 0.35f, 0.92f}  // blue

            };

            for (int k = 0; k < 4; ++k) {
                std::vector<glm::vec3> arcP;
                const float ang = k * 0.5f * kPi;
                for (int i = 0; i <= 12; ++i) {
                    const float t = kPi * i / 12.0f;
                    const glm::vec2 o = glm::vec2(std::cos(ang), std::sin(ang)) * (2.6f + 1.2f * std::cos(t));
                    arcP.push_back({c.x + o.x, 0.05f + 2.8f * std::sin(t), c.y + o.y});
                }
                b.add(nature::tube(arcP, std::vector<float>(arcP.size(), 0.03f), 4, false), glm::mat4(1.0f), {0.12f, 0.13f, 0.12f},
                      matId(WorldMaterial::Iron));
                for (int i = 1; i <= 12; i += 1)
                    nature::shrub(b, T(arcP[i] - glm::vec3(0, 0.25f, 0)), 0.55f, {0.18f, 0.32f, 0.12f}, newRoses [(k + i / 2) % 5] , 0.3f,
                                  c.x + k * 7.0f + i, 0);
            }
            b.add(arch::lathe({{1.3f, 0.0f}, {1.3f, 0.45f}, {1.45f, 0.5f}, {1.45f, 0.6f}, {1.15f, 0.6f}, {1.15f, 0.1f}}, 32, nullptr, false, false),
                  T({c.x, 0.0f, c.y}), kTuffeauLight, matId(WorldMaterial::Stone));
            addWater(makeDiscMesh(1.15f, 6, 32), T({c.x, 0.5f, c.y}), 0.5f, 0.05f, {0.03f, 0.08f, 0.08f}, {0.1f, 0.2f, 0.18f}, 0.3f);
            collideCyl(c.x, c.y, 1.5f, -0.2f, 0.6f);
            FountainJet j;
            j.origin = {c.x, 0.65f, c.y};
            j.velocity = {0, 5.5f, 0};
            j.spread = 0.20f;
            j.size = 0.070f;
            j.count = 550;
            jets_.push_back(j);
        }

    // allée between the two gardens: clipped yew cones alternating with round-headed
    // standards (the "boules" of Versailles), a low box hedge at their feet
    {
        int k = 0;
        for (float z = -92.0f; z <= 16.0f; z += 6.0f, ++k)
            for (float x : {-4.0f, 6.0f}) {
                if (k % 2 == 0) {
                    arch::topiaryCone(b, T({x, 0.0f, z}), 5.2f, 1.25f, kYew, 0);
                    b.add(arch::icosphere(2), T({x, 5.35f, z}) * S(glm::vec3(0.35f)), kYew, matId(WorldMaterial::Hedge));
                } else {
                    b.add(nature::tube({{x, 0, z}, {x, 2.6f, z}}, {0.14f, 0.11f}, 8, false), glm::mat4(1.0f), {0.32f, 0.27f, 0.2f},
                          matId(WorldMaterial::Bark));
                    b.add(arch::blob(1.0f, 3, 0.05f, 3.0f, x + z), T({x, 3.7f, z}) * S(glm::vec3(1.35f)), {0.18f, 0.31f, 0.11f},
                          matId(WorldMaterial::Hedge));
                }
                collideCyl(x, z, k % 2 == 0 ? 1.2f : 0.25f, 0.0f, 3.0f);
            }
        for (float x : {-4.0f, 6.0f})
            arch::hedge(b, {{x, 0.05f, -95.0f}, {x, 0.05f, 19.0f}}, 0.5f, 0.55f, kBox);
    }

    // =====================================================================
    // 4. UPPER TERRACE: retaining wall, stairs, water mirror, maze
    // =====================================================================
    for (float x0 = -125.0f; x0 < 130.0f;) {
        float x1 = x0 + 10.0f;
        const bool inStairsA = x0 >= -70.0f && x0 < -50.0f, inStairsB = x0 >= 55.0f && x0 < 75.0f;
        if (!inStairsA && !inStairsB) {
            b.add(arch::box({x0, -0.5f, -101.6f}, {x1, kUpper + 0.05f, -100.0f}), glm::mat4(1.0f), kTuffeau, matId(WorldMaterial::Rustic));
            collideBox({x0, -0.5f, -101.6f}, {x1, kUpper + 0.05f, -100.0f});
            arch::balustrade(b, {x0, kUpper, -100.8f}, {x1, kUpper, -100.8f}, 1.0f, kTuffeauLight, matId(WorldMaterial::Stone), 0.32f, 10);
            collideBox({x0, kUpper, -101.0f}, {x1, kUpper + 1.0f, -100.6f});
        }
        x0 = x1;
    }
    for (float sx : {-60.0f, 65.0f})
        for (int i = 0; i < 20; ++i) {
            const float z0 = -100.0f - (i + 1) * 0.7f;
            const float y1 = (i + 1) * kUpper / 20.0f;
            b.add(arch::box({sx - 6.0f, -0.4f, z0}, {sx + 6.0f, y1, z0 + 0.7f}), glm::mat4(1.0f), kTuffeauLight, matId(WorldMaterial::Stone));
            collideBox({sx - 6.0f, -0.4f, z0}, {sx + 6.0f, y1, z0 + 0.7f});
        }
    pave(-130.0f, -222.0f, 130.0f, -114.0f, kUpper, kGravel, WorldMaterial::Gravel, 0.3f);
    {
        // water mirror (Louis XV mirror outline)
        std::vector<glm::vec2> outline;
        const float W = 34.0f, D = 18.0f;
        for (int i = 0; i < 64; ++i) {
            const float t = 2.0f * kPi * i / 64.0f;
            float rx = W * std::cos(t), rz = D * std::sin(t);
            rx = std::copysign(std::pow(std::abs(std::cos(t)), 0.35f) * W, rx);
            rz = std::copysign(std::pow(std::abs(std::sin(t)), 0.35f) * D, rz);
            outline.push_back({-25.0f + rx, -160.0f + rz});
        }
        MeshData water = arch::prism(outline, 0.0f, 0.001f);
        MeshData top;
        top.vertices = water.vertices;
        top.indices = water.indices;
        for (Vertex& v : top.vertices) v.position -= glm::vec3(-25.0f, 0.0f, -160.0f);
        top.computeBounds();
        addWater(top, T({-25.0f, kUpper + 0.55f, -160.0f}), kUpper + 0.55f, 0.06f, {0.02f, 0.07f, 0.09f}, {0.08f, 0.17f, 0.18f}, 0.2f);
        std::vector<glm::vec3> rim;
        for (int i = 63; i >= 0; --i) rim.push_back({outline[i].x, kUpper, outline[i].y});
        arch::Profile rp = {{1.0f, -0.3f}, {1.0f, 0.6f}, {0.95f, 0.72f}, {0.0f, 0.72f}, {0.0f, -0.5f}};
        b.add(arch::sweep(rp, rim, {0, 1, 0}, true, false), glm::mat4(1.0f), kTuffeauLight, matId(WorldMaterial::Stone));
        b.add(arch::prism(outline, kUpper - 0.4f, kUpper + 0.02f), glm::mat4(1.0f), {0.3f, 0.32f, 0.3f}, matId(WorldMaterial::Stone), false);
        collideEllipse({-25.0f, -160.0f}, {W + 1.0f, D + 1.0f}, kUpper - 1.0f, kUpper + 0.75f);

        // adding two stone benches at the opppsite ends of the water mirror 
        for (int side : {-1, 1}) {
            const float benchX = -25.0f + side * 38.5f;

            // adding the seat
            b.add(arch::box(
                {benchX - 0.55f, kUpper + .65f, -162.5f},
                {benchX + 0.55f, kUpper + .9f, -157.5f}
            ), glm::mat4(1.0f), kTuffeauLight,
            matId(WorldMaterial::Stone));

            // adding the legs of the bench
            for (float z : {-162.0f, -158.0f}) {
                b.add(arch::box (
                    {benchX - 0.45f, kUpper, z - 0.25f},
                    {benchX + 0.45f, kUpper + 0.65f, z + 0.25f}
                ), glm::mat4(1.0f), kTuffeau,
                matId(WorldMaterial::Stone));
        }

        // adding back part of the bench 
        const float backX = benchX + side * 0.55f;

        b.add(arch::box(
            {backX - 0.15f, kUpper + 0.9f, -162.5f},
            {backX + 0.15f, kUpper + 1.8f, -157.5f}
        ),  glm::mat4(1.0f), kTuffeauLight,
            matId(WorldMaterial::Stone));
        }

        // swans
        for (int s = 0; s < 6; ++s) {
            const glm::vec3 p(-36.0f + s * 6.0f, kUpper + 0.6f, -158.0f + (s % 2) * 6.0f);
            b.add(arch::blob(1.0f, 2, 0.08f, 2.0f, s), T(p) * S({0.35f, 0.2f, 0.55f}), {0.96f, 0.96f, 0.95f}, matId(WorldMaterial::Plain));
            b.add(nature::tube({p + glm::vec3(0, 0.1f, -0.35f), p + glm::vec3(0, 0.55f, -0.45f), p + glm::vec3(0, 0.72f, -0.62f)},
                               {0.06f, 0.05f, 0.04f}, 6, true), glm::mat4(1.0f), {0.96f, 0.96f, 0.95f}, matId(WorldMaterial::Plain));
        }
        // real lime trees framing the mirror, statues between them
        for (float x = -84.0f; x <= 34.0f; x += 9.0f)
            for (float z : {-128.0f, -192.0f}) {
                place(spLime, x, z, 0.95f + 0.1f * U(rng), kUpper - 0.05f);
                collideCyl(x, z, 0.4f, kUpper, kUpper + 3.0f);
                if (x + 4.5f <= 34.0f) {
                    const glm::vec3 p(x + 4.5f, kUpper, z + (z < -160.0f ? 3.0f : -3.0f));
                    arch::statue(b, T(p) * Ry(z < -160.0f ? 0.0f : 180.0f), 1.9f, kMarble, matId(WorldMaterial::Marble), p.x, true);
                    collideCyl(p.x, p.z, 0.75f, kUpper, kUpper + 2.5f);
                }
            }
    }
    {
        // hornbeam maze: recursive backtracker on a grid of 5 m cells
        const int W = 13, D = 15;
        const float cell = 5.0f, ox = 52.0f, oz = -212.0f, y = kUpper;
        std::vector<int> walls(W * D, 0xF);  // bit 0 N(+z) 1 E(+x) 2 S 3 W
        std::vector<bool> seen(W * D, false);
        std::vector<int> stack = {0};
        seen[0] = true;
        std::mt19937 mr(77);
        while (!stack.empty()) {
            const int c = stack.back();
            const int cx = c % W, cz = c / W;
            int nb[4], nn = 0;
            const int dx[4] = {0, 1, 0, -1}, dz[4] = {1, 0, -1, 0};
            for (int d = 0; d < 4; ++d) {
                const int x = cx + dx[d], z = cz + dz[d];
                if (x >= 0 && z >= 0 && x < W && z < D && !seen[z * W + x]) nb[nn++] = d;
            }
            if (nn == 0) {
                stack.pop_back();
                continue;
            }
            const int d = nb[mr() % nn];
            const int nx = cx + dx[d], nz = cz + dz[d];
            walls[c] &= ~(1 << d);
            walls[nz * W + nx] &= ~(1 << ((d + 2) % 4));
            seen[nz * W + nx] = true;
            stack.push_back(nz * W + nx);
        }
        walls[(D / 2) * W + 0] &= ~(1 << 3);  // entrance (west)
        const float hh = 2.4f, th = 0.8f;
        auto wall = [&](float x0, float z0, float x1, float z1) {
            const glm::vec3 a(std::min(x0, x1) - th * 0.5f, y - 0.2f, std::min(z0, z1) - th * 0.5f);
            const glm::vec3 c(std::max(x0, x1) + th * 0.5f, y + hh, std::max(z0, z1) + th * 0.5f);
            b.add(arch::box(a, c), glm::mat4(1.0f), {0.2f, 0.33f, 0.13f}, matId(WorldMaterial::Hedge));
            collideBox(a, c);
        };
        for (int z = 0; z < D; ++z)
            for (int x = 0; x < W; ++x) {
                const int w = walls[z * W + x];
                const float x0 = ox + x * cell, z0 = oz + z * cell;
                if (w & 4) wall(x0, z0, x0 + cell, z0);
                if (w & 8) wall(x0, z0, x0, z0 + cell);
                if (x == W - 1 && (w & 2)) wall(x0 + cell, z0, x0 + cell, z0 + cell);
                if (z == D - 1 && (w & 1)) wall(x0, z0 + cell, x0 + cell, z0 + cell);
            }
        // belvedere at the heart of the maze
        const glm::vec3 c(ox + W * cell * 0.5f, y, oz + D * cell * 0.5f);
        for (int k = 0; k < 6; ++k) {
            const float a = k / 6.0f * 2.0f * kPi;
            arch::column(b, T(c + glm::vec3(std::cos(a) * 1.8f, 0.0f, std::sin(a) * 1.8f)), 3.0f, 0.15f, kTuffeauLight,
                         matId(WorldMaterial::Stone), false, 0);
        }
        b.add(arch::lathe(arch::catmullRom({{2.3f, 0.0f}, {2.0f, 0.8f}, {1.0f, 1.7f}, {0.0f, 2.0f}}, 4), 24), T(c + glm::vec3(0, 3.0f, 0)),
              kSlate, matId(WorldMaterial::Slate));
    }

    // =====================================================================
    // 5. THE LOIRE: river, sandbanks, poplars, stone bridge
    // =====================================================================
    {
        auto grid = [](float w, float d, int nx, int nz) {
            MeshData m;
            for (int j = 0; j <= nz; ++j)
                for (int i = 0; i <= nx; ++i)
                    m.vertices.push_back({{(i / static_cast<float>(nx) - 0.5f) * w, 0.0f, (j / static_cast<float>(nz) - 0.5f) * d}, {0, 1, 0},
                                          {0, 0}});
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nx; ++i) {
                    const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i), c = a + static_cast<uint32_t>(nx + 1);
                    m.indices.insert(m.indices.end(), {a, c, a + 1, a + 1, c, c + 1});
                }
            m.computeBounds();
            return m;
        };
        addWater(grid(2800.0f, 190.0f, 700, 48), T({0.0f, kRiverLevel, kRiverZ}), kRiverLevel, 0.25f, {0.05f, 0.12f, 0.12f},
                 {0.25f, 0.33f, 0.25f}, 0.18f);
        for (float x = -1200.0f; x < 1200.0f; x += 9.0f)
            for (float z : {kRiverZ - 92.0f, kRiverZ + 92.0f})
                if (std::abs(x + 350.0f) > 14.0f && H(x, z) > kRiverLevel + 0.4f) place(spPoplar, x + (U(rng) - 0.5f) * 3.0f, z + (U(rng) - 0.5f) * 3.0f, 0.85f + 0.35f * U(rng));
        
        // adding benches along the river bank 
        for (float x = -300.0f; x <= 300.0f; x += 60.0f) {
            for (int side : {-1,1}) {
                const float benchX = x;
                const float benchZ = kRiverZ + side * 86.0f;
                const float y = H(benchX, benchZ);

                // adding the bench seat
                b.add(arch::box(
                    {benchX - 2.0f, y+ 1.0f, benchZ - 0.6f},
                    {benchX + 2.0f, y + 1.4f, benchZ + 0.6f}
                ), glm:: mat4(1.0f), kTuffeauLight, matId(WorldMaterial::Stone));

                // adding the legs of the bench
                for (float legX : {-1.5f, 1.5f}) {
                    b.add(arch::box(
                        {benchX + legX - 0.25f, y, benchZ - 0.5f},
                        {benchX + legX + 0.25f, y + 1.0f, benchZ + 0.5f}
                    ), glm::mat4(1.0f), kTuffeau, matId(WorldMaterial::Stone));
                }

                // adding the back portion of the bench 
                b.add(arch::box(
                    {benchX - 2.0f, y + 1.4f, benchZ + side * 0.6f - 0.2f},
                    {benchX + 2.0f, y + 2.5f, benchZ + side * 0.6f + .2f}
                ), glm::mat4(1.0f), kTuffeauLight, matId(WorldMaterial::Stone));
            }
        }
        // multi-arch stone bridge (like the old bridges of the Loire)
        const float bx = -350.0f, deck = 4.0f;
        const float z0 = kRiverZ - 100.0f, z1 = kRiverZ + 100.0f;
        const int arches = 10;
        const float span = (z1 - z0) / arches;
        for (int i = 0; i < arches; ++i) {
            const float zc = z0 + span * (i + 0.5f);
            // piers with cutwaters
            b.add(arch::box({bx - 5.5f, -6.0f, zc - span * 0.5f - 1.5f}, {bx + 5.5f, deck, zc - span * 0.5f + 1.5f}), glm::mat4(1.0f), kTuffeau,
                  matId(WorldMaterial::Stone));
            b.add(arch::lathe({{1.8f, 0.0f}, {1.8f, 7.0f}, {0.0f, 9.0f}}, 3, nullptr, true, false),
                  T({bx - 5.5f, -6.0f, zc - span * 0.5f}) * Ry(0.0f) * S({1.0f, 1.0f, 0.85f}), kTuffeau, matId(WorldMaterial::Stone));
            // arch barrel (half-cylinder vault under the deck)
            arch::Profile vault;
            for (int k = 0; k <= 12; ++k) {
                const float t = kPi * k / 12.0f;
                vault.push_back({std::cos(t) * (span * 0.5f - 1.5f), std::sin(t) * 3.5f});
            }
            b.add(arch::sweep(vault, {{bx - 5.5f, deck - 4.6f, zc}, {bx + 5.5f, deck - 4.6f, zc}}, {0, 1, 0}, false, false),
                  glm::mat4(1.0f), kTuffeau, matId(WorldMaterial::Stone));
            b.add(arch::box({bx - 5.5f, deck - 1.1f, zc - span * 0.5f}, {bx + 5.5f, deck, zc + span * 0.5f}), glm::mat4(1.0f), kTuffeau,
                  matId(WorldMaterial::Stone));
        }
        b.add(arch::box({bx - 5.5f, deck, z0}, {bx + 5.5f, deck + 0.2f, z1}), glm::mat4(1.0f), {0.5f, 0.48f, 0.45f}, matId(WorldMaterial::Gravel));
        collideBox({bx - 5.5f, deck - 1.0f, z0 - 10.0f}, {bx + 5.5f, deck + 0.2f, z1 + 10.0f});
        for (float sx : {-5.3f, 5.3f}) {
            arch::balustrade(b, {bx + sx, deck + 0.2f, z0}, {bx + sx, deck + 0.2f, z1}, 1.0f, kTuffeauLight, matId(WorldMaterial::Stone), 0.4f, 14);
            collideBox({bx + sx - 0.2f, deck, z0}, {bx + sx + 0.2f, deck + 1.2f, z1});
        }
        for (float z = z0; z <= z1; z += 40.0f) {
            const glm::vec3 lp = arch::lampPost(b, T({bx + 4.6f, deck + 0.2f, z}), 3.6f);
            lights_.push_back({lp, {1.0f, 0.72f, 0.42f}, 8.0f, 11.0f, true});
        }
    }

    // =====================================================================
    // 6. VILLAGE + CHURCH (east), vineyards (south hills), forests
    // =====================================================================
    {
        for (float x = 160.0f; x < 420.0f; x += 22.0f)
            for (float z = -60.0f; z < 160.0f; z += 26.0f) {
                if (std::abs(z - 50.0f) < 7.0f) continue;  // main street
                if (U(rng) < 0.18f) continue;
                const float w = 9.0f + U(rng) * 5.0f, d = 7.0f + U(rng) * 2.0f;
                const float hx = x + (U(rng) - 0.5f) * 3.0f, hz = z + (U(rng) - 0.5f) * 3.0f;
                const float gy = H(hx, hz);
                const float hh = 5.5f + std::floor(U(rng) * 2.0f) * 2.8f;
                const glm::mat4 M = T({hx, gy, hz}) * Ry(z < 50.0f ? 0.0f : 180.0f);
                b.add(arch::box({-w * 0.5f, -0.6f, -d * 0.5f}, {w * 0.5f, hh, d * 0.5f}), M, kTuffeau * (0.95f + 0.07f * U(rng)),
                      matId(WorldMaterial::Stucco));
                b.add(arch::hippedRoof(w + 0.6f, d + 0.6f, d * 0.75f, d * 0.4f), M * T({0, hh, 0}), kSlate, matId(WorldMaterial::Slate));
                for (float wx = -w * 0.3f; wx <= w * 0.3f + 0.01f; wx += w * 0.3f) {
                    b.add(arch::box({wx - 0.5f, 1.2f, d * 0.5f - 0.05f}, {wx + 0.5f, 2.6f, d * 0.5f + 0.04f}), M, {0.12f, 0.14f, 0.16f},
                          matId(WorldMaterial::Glass), false);
                    b.add(arch::box({wx - 0.65f, 1.0f, d * 0.5f - 0.02f}, {wx - 0.5f, 2.8f, d * 0.5f + 0.08f}), M, {0.35f, 0.45f, 0.42f},
                          matId(WorldMaterial::PaintedWood), false);
                    b.add(arch::box({wx + 0.5f, 1.0f, d * 0.5f - 0.02f}, {wx + 0.65f, 2.8f, d * 0.5f + 0.08f}), M, {0.35f, 0.45f, 0.42f},
                          matId(WorldMaterial::PaintedWood), false);
                }
                chimney(b, glm::vec3(M * glm::vec4(w * 0.3f, hh, 0.0f, 1.0f)), d * 0.75f + 1.0f);
                collideBox({hx - std::max(w, d) * 0.5f, gy - 1.0f, hz - std::max(w, d) * 0.5f},
                           {hx + std::max(w, d) * 0.5f, gy + hh + 3.0f, hz + std::max(w, d) * 0.5f});
            }
        // Romanesque church with a square tower and slate spire
        const glm::vec3 c(200.0f, H(200.0f, 70.0f), 70.0f);
        b.add(arch::box({-8.0f, -1.0f, -20.0f}, {8.0f, 13.0f, 20.0f}), T(c), kTuffeau, matId(WorldMaterial::Stone));
        b.add(arch::hippedRoof(41.0f, 17.0f, 8.0f, 0.0f), T(c + glm::vec3(0, 13.0f, 0)) * Ry(90.0f), kSlate, matId(WorldMaterial::Slate));
        b.add(arch::lathe({{6.0f, -1.0f}, {6.0f, 6.0f}}, 32), T(c + glm::vec3(0, 0, -20.0f)), kTuffeau, matId(WorldMaterial::Stone));
        b.add(arch::box({-4.5f, -1.0f, -4.5f}, {4.5f, 22.0f, 4.5f}), T(c + glm::vec3(0, 0, 24.0f)), kTuffeau, matId(WorldMaterial::Stone));
        b.add(arch::lathe({{4.6f, 0.0f}, {0.0f, 18.0f}}, 8), T(c + glm::vec3(0, 22.0f, 24.0f)), kSlate, matId(WorldMaterial::Slate));
        b.add(arch::box({-0.08f, 0.0f, -0.08f}, {0.08f, 2.2f, 0.08f}), T(c + glm::vec3(0, 40.0f, 24.0f)), {0.8f, 0.65f, 0.3f}, matId(WorldMaterial::Gold));
        b.add(arch::box({-0.7f, 0.0f, -0.08f}, {0.7f, 0.14f, 0.08f}), T(c + glm::vec3(0, 41.4f, 24.0f)), {0.8f, 0.65f, 0.3f}, matId(WorldMaterial::Gold));
        collideBox(c + glm::vec3(-8.0f, -1.0f, -26.0f), c + glm::vec3(8.0f, 20.0f, 29.0f));
        for (float x = 165.0f; x < 420.0f; x += 30.0f) {
            const glm::vec3 lp = arch::lampPost(b, T({x, H(x, 50.0f), 46.0f}), 3.4f);
            lights_.push_back({lp, {1.0f, 0.7f, 0.4f}, 8.0f, 12.0f, true});
        }

        // vineyard parcels on the south hills
        for (int p = 0; p < 14; ++p) {
            const float px = -520.0f + (p % 7) * 150.0f + (U(rng) - 0.5f) * 30.0f;
            const float pz = (p < 7 ? -360.0f : -520.0f) + (U(rng) - 0.5f) * 40.0f;
            for (float z = pz - 30.0f; z < pz + 30.0f; z += 2.2f)
                for (float x = px - 55.0f; x < px + 55.0f; x += 1.3f) place(spVine, x, z, 0.95f + 0.1f * U(rng));
        }
        // forests (oak + beech) and lone field trees
        for (float z = -1300.0f; z < 1300.0f; z += 8.0f)
            for (float x = -1300.0f; x < 1300.0f; x += 8.0f) {
                const float jx = x + (U(rng) - 0.5f) * 7.0f, jz = z + (U(rng) - 0.5f) * 7.0f;
                const float f = loireForest(jx, jz);
                const float keep = f > 0.1f ? f : 0.006f * outskirts(jx, jz) * (riverDist(jz) > 100.0f ? 1.0f : 0.0f);
                if (U(rng) > keep) continue;
                place(U(rng) < 0.55f ? spOak : spBeech, jx, jz, 0.8f + 0.5f * U(rng), -1e9f, 0.85f + 0.3f * U(rng));
            }
    }

    // hot-air balloons drifting over the valley
    {
        const glm::vec3 palettes[3][3] = {{{0.9f, 0.15f, 0.15f}, {0.98f, 0.85f, 0.2f}, {0.15f, 0.35f, 0.8f}},
                                          {{0.95f, 0.5f, 0.1f}, {0.95f, 0.95f, 0.9f}, {0.2f, 0.6f, 0.35f}},
                                          {{0.55f, 0.2f, 0.65f}, {0.98f, 0.8f, 0.3f}, {0.9f, 0.3f, 0.5f}}};
        for (int i = 0; i < 3; ++i) {
            BatchBuilder bb(1e6f);
            balloon(bb, palettes[i], 3);
            addAnimatedProp(bb.build(), 100 + i, {0, 8, 0}, 14.0f);
        }
    }

    uploadForest(species, inst, 64.0f);
    for (size_t sp : {static_cast<size_t>(spOak), static_cast<size_t>(spBeech), static_cast<size_t>(spPoplar)})
        for (const ForestInstance& fi : inst[sp]) collideCyl(fi.posScale.x, fi.posScale.z, 0.45f * fi.posScale.w, fi.posScale.y, fi.posScale.y + 4.0f);

    // lawns around the château and the water mirror
    buildGrass(desc_.grassCount, -140.0f, 140.0f, -222.0f, 175.0f, [](float x, float z) {
        if (z > -100.0f && z < 20.0f && x > -115.0f && x < 125.0f) return false;  // gardens
        if (z > 21.0f && z < 112.0f && x > -62.0f && x < 52.0f) return false;     // château + moat
        if (z < -100.0f && x > 50.0f && x < 120.0f) return false;                  // maze
        return loireHeight(x, z) > -0.5f || z < -100.0f;
    });

    desc_.photoSpots.clear();
    desc_.photoSpots.push_back({"Jardin d'ornement", {-58.0f, 0.0f, -37.0f}, 180.0f});
    desc_.photoSpots.push_back({"Potager", {65.0f, 0.0f, -30.0f}, 180.0f});
    desc_.photoSpots.push_back({"Water mirror", {-25.0f, kUpper, -135.0f}, 0.0f});
    desc_.photoSpots.push_back({"Loire bank", {0.0f, 0.0f, 165.0f}, 180.0f});
}
