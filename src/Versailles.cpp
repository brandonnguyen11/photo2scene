// Versailles.cpp — procedural Château de Versailles garden front and gardens.
//
// Layout (meters, +Z toward the palace, the main axis runs along X = 0 toward -Z / west):
//   z  96..130  palace garden front (corps central + avant-corps + north/south wings), y = 6
//   z  60..96   Parterre d'Eau terrace with its two great mirror pools, y = 6
//   z  46..60   Latona staircase down to the Latona parterre, y = 2
//   z -15..44   Latona fountain + broderie parterres
//   z -200..-20 Tapis Vert, statue allées, palisades, bosquets (slopes 2 -> 0)
//   z -215      Apollo basin
//   z < -245    Grand Canal (cross-shaped, arm at z = -760)
//
// Everything is generated with ArchKit primitives into the world's static batch.

#include "ArchKit.h"
#include "World.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr float kTerraceY = 6.0f;
constexpr float kLatonaY = 2.0f;
constexpr float kFacadeZ = 100.0f;

glm::mat4 T(const glm::vec3& t) { return glm::translate(glm::mat4(1.0f), t); }
glm::mat4 S(const glm::vec3& s) { return glm::scale(glm::mat4(1.0f), s); }
glm::mat4 Ry(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 1, 0}); }

float smooth(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// --- palette (sRGB) ---
const glm::vec3 kLimestone(0.86f, 0.80f, 0.68f);
const glm::vec3 kLimestoneLight(0.92f, 0.88f, 0.78f);
const glm::vec3 kRusticCol(0.80f, 0.74f, 0.62f);
const glm::vec3 kMarble(0.93f, 0.92f, 0.89f);
const glm::vec3 kGold(1.0f, 0.78f, 0.36f);
const glm::vec3 kBronze(0.55f, 0.42f, 0.28f);
const glm::vec3 kGravel(0.78f, 0.70f, 0.56f);
const glm::vec3 kHedge(0.20f, 0.34f, 0.12f);
const glm::vec3 kYew(0.11f, 0.22f, 0.09f);
const glm::vec3 kPaving(0.80f, 0.76f, 0.68f);
const glm::vec3 kBasinFloor(0.66f, 0.66f, 0.60f);  // pale limestone: the water, not the floor, gives the colour

// Meshes with real dimensions (water shaders animate in local units).
MeshData rectGrid(float w, float d, int nx, int nz) {
    MeshData m;
    for (int j = 0; j <= nz; ++j)
        for (int i = 0; i <= nx; ++i) {
            const float u = static_cast<float>(i) / nx, v = static_cast<float>(j) / nz;
            m.vertices.push_back({{(u - 0.5f) * w, 0.0f, (v - 0.5f) * d}, {0, 1, 0}, {u, v}});
        }
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nx; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
            const uint32_t b = a + 1, c = a + static_cast<uint32_t>(nx + 1), e = c + 1;
            m.indices.insert(m.indices.end(), {a, c, b, b, c, e});
        }
    m.computeBounds();
    return m;
}

MeshData ellipseDisc(float rx, float rz, int rings, int segs) {
    MeshData m = makeDiscMesh(1.0f, rings, segs);
    for (Vertex& v : m.vertices) {
        v.position.x *= rx;
        v.position.z *= rz;
    }
    m.computeBounds();
    return m;
}

// Basin coping profile (offset outward from the water edge, height above ground).
arch::Profile rimProfile(float base) {
    arch::Profile p;
    p.push_back({base + 0.75f, -0.4f});
    p.push_back({base + 0.75f, 0.42f});
    arch::arc(p, {base + 0.75f, 0.52f}, 0.10f, -90.0f, 0.0f, 3);
    p.push_back({base + 0.85f, 0.66f});
    arch::arc(p, {base + 0.75f, 0.66f}, 0.10f, 0.0f, 90.0f, 3);
    p.push_back({base + 0.05f, 0.76f});
    p.push_back({base + 0.0f, 0.70f});
    p.push_back({base + 0.0f, -0.6f});
    return p;
}

// Gabled roof: two slopes + two triangular gables, ridge along local X.
MeshData gableRoof(float w, float d, float h) {
    MeshData m;
    const float hw = w * 0.5f, hd = d * 0.5f;
    auto quad = [&](glm::vec3 a, glm::vec3 b2, glm::vec3 c, glm::vec3 e) {
        const glm::vec3 n = glm::normalize(glm::cross(b2 - a, c - a));
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        for (const glm::vec3& p : {a, b2, c, e}) m.vertices.push_back({p, n, {p.x, p.z}});
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    };
    quad({-hw, 0, hd}, {hw, 0, hd}, {hw, h, 0}, {-hw, h, 0});
    quad({hw, 0, -hd}, {-hw, 0, -hd}, {-hw, h, 0}, {hw, h, 0});
    for (float sx : {-1.0f, 1.0f}) {
        const glm::vec3 n(sx, 0, 0);
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back({{sx * hw, 0, -hd}, n, {0, 0}});
        m.vertices.push_back({{sx * hw, 0, hd}, n, {1, 0}});
        m.vertices.push_back({{sx * hw, h, 0}, n, {0.5f, 1}});
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2});
    }
    arch::orientTriangles(m);
    m.computeBounds();
    return m;
}

BatchData speciesData(const std::function<void(BatchBuilder&)>& fn) {
    BatchBuilder bb(1e6f);
    fn(bb);
    return bb.build();
}

const glm::vec3 kBark(0.28f, 0.22f, 0.16f);

ForestSpecies makeRoundTree() {
    ForestSpecies s;
    const glm::vec3 leaf(0.16f, 0.28f, 0.10f);
    s.lod0 = speciesData([&](BatchBuilder& b) {
        b.add(arch::lathe({{0.35f, 0.0f}, {0.28f, 3.0f}, {0.18f, 7.0f}}, 8), glm::mat4(1.0f), kBark, matId(WorldMaterial::Bark));
        const glm::vec4 blobs[4] = {{0, 8.5f, 0, 3.6f}, {1.8f, 7.2f, 0.6f, 2.6f}, {-1.5f, 7.6f, -1.0f, 2.8f}, {0.3f, 10.2f, 0.4f, 2.4f}};
        for (int i = 0; i < 4; ++i)
            b.add(arch::blob(1.0f, 1, 0.25f, 1.8f, i * 3.0f + 1.0f), T(glm::vec3(blobs[i])) * S(glm::vec3(blobs[i].w)), leaf,
                  matId(WorldMaterial::Foliage));
    });
    s.lod1 = speciesData([&](BatchBuilder& b) {
        b.add(arch::icosphere(0), T({0, 8.6f, 0}) * S({4.0f, 3.6f, 4.0f}), leaf, matId(WorldMaterial::Foliage));
        b.add(arch::box({-0.25f, 0.0f, -0.25f}, {0.25f, 5.5f, 0.25f}), glm::mat4(1.0f), kBark, matId(WorldMaterial::Bark));
    });
    return s;
}

ForestSpecies makePoplar() {
    ForestSpecies s;
    const glm::vec3 leaf(0.18f, 0.30f, 0.11f);
    const arch::Profile prof = arch::catmullRom({{0.4f, 0.0f}, {1.8f, 1.5f}, {2.1f, 5.0f}, {1.6f, 10.0f}, {0.6f, 14.0f}, {0.0f, 15.5f}}, 3);
    s.lod0 = speciesData([&](BatchBuilder& b) {
        b.add(arch::lathe({{0.3f, 0.0f}, {0.2f, 3.0f}}, 6), glm::mat4(1.0f), kBark, matId(WorldMaterial::Bark));
        b.add(arch::lathe(prof, 10, [](float a, float y, float r) { return r * (1.0f + 0.12f * std::sin(a * 5.0f + y * 1.3f)); }),
              T({0, 2.5f, 0}), leaf, matId(WorldMaterial::Foliage));
    });
    s.lod1 = speciesData([&](BatchBuilder& b) {
        b.add(arch::lathe({{0.4f, 0.0f}, {2.0f, 3.0f}, {1.4f, 11.0f}, {0.0f, 15.5f}}, 5), T({0, 2.5f, 0}), leaf,
              matId(WorldMaterial::Foliage));
    });
    return s;
}

ForestSpecies makeOak() {
    ForestSpecies s;
    const glm::vec3 leaf(0.15f, 0.25f, 0.09f);
    s.lod0 = speciesData([&](BatchBuilder& b) {
        b.add(arch::lathe({{0.55f, 0.0f}, {0.42f, 2.5f}, {0.3f, 5.5f}}, 8), glm::mat4(1.0f), kBark, matId(WorldMaterial::Bark));
        for (int i = 0; i < 5; ++i) {
            const float a = i * 1.26f;
            const glm::vec3 c = i == 0 ? glm::vec3(0, 7.5f, 0) : glm::vec3(std::cos(a) * 3.2f, 6.6f + (i % 2) * 0.8f, std::sin(a) * 3.2f);
            b.add(arch::blob(1.0f, 1, 0.3f, 1.7f, i * 2.0f + 7.0f), T(c) * S({3.3f, 2.4f, 3.3f}), leaf, matId(WorldMaterial::Foliage));
        }
    });
    s.lod1 = speciesData([&](BatchBuilder& b) {
        b.add(arch::icosphere(0), T({0, 7.2f, 0}) * S({5.8f, 3.2f, 5.8f}), leaf, matId(WorldMaterial::Foliage));
        b.add(arch::box({-0.35f, 0.0f, -0.35f}, {0.35f, 5.0f, 0.35f}), glm::mat4(1.0f), kBark, matId(WorldMaterial::Bark));
    });
    return s;
}

ForestSpecies makeConifer() {
    ForestSpecies s;
    const glm::vec3 leaf(0.08f, 0.17f, 0.08f);
    s.lod0 = speciesData([&](BatchBuilder& b) {
        b.add(arch::lathe({{0.3f, 0.0f}, {0.15f, 14.0f}}, 6), glm::mat4(1.0f), kBark, matId(WorldMaterial::Bark));
        for (int i = 0; i < 4; ++i) {
            const float r = 3.4f - i * 0.75f, y = 3.0f + i * 3.0f;
            b.add(arch::lathe({{r, 0.0f}, {r * 0.75f, 0.8f}, {0.0f, 5.0f}}, 9), T({0, y, 0}), leaf, matId(WorldMaterial::Foliage));
        }
    });
    s.lod1 = speciesData([&](BatchBuilder& b) {
        b.add(arch::lathe({{3.4f, 0.0f}, {0.0f, 14.0f}}, 6), T({0, 2.5f, 0}), leaf, matId(WorldMaterial::Foliage));
    });
    return s;
}

std::vector<glm::vec3> rectPathCW(float x0, float z0, float x1, float z1, float y) {
    // Clockwise seen from above: the sweep's "right" vector then points outward.
    return {{x1, y, z0}, {x0, y, z0}, {x0, y, z1}, {x1, y, z1}};
}

}  // namespace

// ===========================================================================
// Terrain
// ===========================================================================
float versaillesOutskirts(float x, float z);
float versaillesHeight(float x, float z) {
    const float ax = std::abs(x);
    float h;
    if (z >= 60.0f) {
        h = kTerraceY;
    } else if (z > 58.5f && ax >= 24.0f) {
        h = glm::mix(kLatonaY, kTerraceY, smooth(58.5f, 60.0f, z));
    } else if (z > 46.0f && ax < 24.0f) {
        h = kLatonaY + (kTerraceY - kLatonaY) * (z - 46.0f) / 14.0f;
    } else if (z > -20.0f) {
        h = kLatonaY;
    } else if (z > -200.0f) {
        h = kLatonaY * (1.0f - (-20.0f - z) / 180.0f);
    } else {
        h = 0.0f;
    }
    // Grand Canal (cross) carved below the water.
    const bool canalMain = ax < 32.0f && z < -246.0f && z > -1150.0f;
    const bool canalArm = std::abs(z + 760.0f) < 31.0f && ax < 520.0f;
    if (canalMain || canalArm) h = -2.6f;
    // Rolling countryside outside the formal gardens (kept flat along the canal and town).
    const float out = versaillesOutskirts(x, z);
    if (out > 0.0f) {
        const float n1 = arch::fbm3(glm::vec3(x * 0.0035f, 0.0f, z * 0.0035f), 4) - 0.5f;
        const float n2 = arch::fbm3(glm::vec3(x * 0.012f + 9.0f, 0.0f, z * 0.012f), 3) - 0.5f;
        h += out * (n1 * 14.0f + n2 * 3.0f + 3.0f);
    }
    // Wooded hills framing the far horizon.
    const float far = std::max(smooth(320.0f, 900.0f, ax), smooth(-1200.0f, -1700.0f, z));
    const float n = std::sin(x * 0.006f) * std::cos(z * 0.0047f) * 0.5f + 0.5f;
    h += far * (8.0f + 26.0f * n);
    return h;
}

// 0 inside the formal gardens / canal corridor / town, rising to 1 in the countryside.
float versaillesOutskirts(float x, float z) {
    const float ax = std::abs(x);
    auto boxDist = [](float px, float pz, float x0, float x1, float z0, float z1) {
        const float dx = std::max({x0 - px, px - x1, 0.0f});
        const float dz = std::max({z0 - pz, pz - z1, 0.0f});
        return std::sqrt(dx * dx + dz * dz);
    };
    float d = boxDist(ax, z, 0.0f, 215.0f, -262.0f, 150.0f);        // gardens + bosquets
    d = std::min(d, boxDist(ax, z, 0.0f, 75.0f, -1200.0f, -240.0f)); // canal corridor
    d = std::min(d, boxDist(ax, z, 0.0f, 560.0f, -840.0f, -680.0f)); // canal arm
    d = std::min(d, boxDist(ax, z, 0.0f, 520.0f, 60.0f, 640.0f));    // town
    return smooth(0.0f, 90.0f, d);
}

// Forest density (0..1) used for both tree placement and the forest-floor splat.
float versaillesForest(float x, float z) {
    const float out = versaillesOutskirts(x, z);
    if (out <= 0.0f) return 0.0f;
    const float n = arch::fbm3(glm::vec3(x * 0.0042f + 3.3f, 1.0f, z * 0.0042f - 1.7f), 4);
    return out * smooth(0.47f, 0.56f, n);
}

glm::vec2 versaillesSplat(float x, float z) {
    const float ax = std::abs(x);
    float zone = 0.0f;
    const float forest = versaillesForest(x, z);
    const float out = versaillesOutskirts(x, z);
    if (out > 0.5f && forest < 0.2f) {
        const float n = arch::fbm3(glm::vec3(x * 0.003f - 5.0f, 2.0f, z * 0.003f), 3);
        zone = n > 0.45f ? 1.0f : 0.0f;  // crop fields vs meadow
    }
    if (ax < 20.0f && z < -18.0f && z > -200.0f) zone = 2.0f;         // Tapis Vert
    if (ax > 30.0f && ax < 39.5f && z < -18.0f && z > -200.0f) zone = 2.0f;
    if (z > -18.0f && z < 58.0f && ax > 60.0f && ax < 215.0f) zone = 2.0f;  // lawns beside Latona
    return {forest, zone};
}

// ===========================================================================
// Builder
// ===========================================================================
void World::buildVersailles() {
    terrainMaterial_ = WorldMaterial::Grass;
    desc_.terrain.baseColor = {0.25f, 0.34f, 0.15f};
    grassColor_ = {0.24f, 0.42f, 0.14f};
    grassScale_ = 0.42f;  // mown lawn
    BatchBuilder& b = builder_;
    using arch::WindowSpec;
    std::mt19937 rng(1682);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);

    auto paveBox = [&](float x0, float z0, float x1, float z1, float y, const glm::vec3& col,
                       WorldMaterial m, float th = 0.3f) {
        b.add(arch::box({x0, y - th, z0}, {x1, y + 0.03f, z1}), glm::mat4(1.0f), col, matId(m), false);
        collideBox({x0, y - th, z0}, {x1, y + 0.03f, z1});
    };

    // =====================================================================
    // 1. PALACE — garden front
    // =====================================================================
    {
        const float gy = kTerraceY;
        const float bayW = 5.6f;
        const float gfH = 7.0f, pnH = 9.2f, entH = 2.0f, atH = 4.4f;
        const float yPN = gfH + 0.3f;           // piano nobile base (local)
        const float yEnt = yPN + pnH;            // entablature base
        const float yAt = yEnt + entH;           // attic base
        const float yTop = yAt + atH;            // attic cornice base
        // Façade frame: local +Z points out of the wall toward the garden (-Z world).
        auto frame = [&](float zFront) { return T({0.0f, gy, zFront}) * Ry(180.0f); };

        WindowSpec gfWin;
        gfWin.width = 2.3f;
        gfWin.height = 4.7f;
        gfWin.arched = true;
        gfWin.reveal = 0.55f;
        gfWin.frame = 0.0f;  // rusticated voussoirs instead of a molded frame
        gfWin.keystone = true;
        gfWin.wallCol = kRusticCol;
        gfWin.wallMat = matId(WorldMaterial::Rustic);
        gfWin.frameCol = kLimestoneLight;
        gfWin.panesX = 3;
        gfWin.paneH = 0.58f;

        WindowSpec pnWin;
        pnWin.width = 2.5f;
        pnWin.height = 6.4f;
        pnWin.arched = true;
        pnWin.reveal = 0.5f;
        pnWin.frame = 0.26f;
        pnWin.keystone = true;
        pnWin.wallCol = kLimestone;
        pnWin.wallMat = matId(WorldMaterial::Stone);
        pnWin.frameCol = kLimestoneLight;
        pnWin.panesX = 3;
        pnWin.paneH = 0.64f;

        WindowSpec atWin;
        atWin.width = 1.7f;
        atWin.height = 2.4f;
        atWin.arched = false;
        atWin.reveal = 0.35f;
        atWin.frame = 0.18f;
        atWin.keystone = false;
        atWin.hood = false;
        atWin.wallCol = kLimestone;
        atWin.wallMat = matId(WorldMaterial::Stone);
        atWin.frameCol = kLimestoneLight;
        atWin.panesX = 2;
        atWin.paneH = 0.6f;

        // One façade section from local x0..x1 (symmetric bays), front at world zFront.
        auto section = [&](float x0, float x1, float zFront, float depth, bool columns, bool urnRow) {
            const glm::mat4 F = frame(zFront);
            const int n = std::max(1, static_cast<int>(std::round((x1 - x0) / bayW)));
            const float bw = (x1 - x0) / n;
            for (int i = 0; i < n; ++i) {
                const float cx = x0 + bw * (i + 0.5f);
                WindowSpec pw = pnWin;
                pw.balcony = columns && (i == n / 2);
                arch::bay(b, F * T({cx, 0.0f, 0.0f}), bw, gfH, 0.5f, gfWin);
                arch::bay(b, F * T({cx, yPN, 0.0f}), bw, pnH, 0.9f, pw);
                arch::bay(b, F * T({cx, yAt, 0.0f}), bw, atH, 0.8f, atWin);
                // rusticated voussoirs around the ground-floor arch
                const float r = gfWin.width * 0.5f;
                const float spring = 0.5f + gfWin.height - r;
                for (int k = 0; k <= 8; ++k) {
                    const float a = kPi * k / 8.0f;
                    const glm::vec3 p(cx + std::cos(a) * (r + 0.32f), spring + std::sin(a) * (r + 0.32f), 0.08f);
                    const float rot = glm::degrees(a) - 90.0f;
                    const float len = k == 4 ? 0.9f : 0.62f;
                    b.add(arch::box({-0.18f, -len * 0.5f, -0.08f}, {0.18f, len * 0.5f, 0.08f}),
                          F * T(p) * glm::rotate(glm::mat4(1.0f), glm::radians(rot), {0, 0, 1}),
                          kLimestoneLight, matId(WorldMaterial::Stone));
                }
            }
            // String courses, pilasters, entablature, attic cornice, roof balustrade.
            const float len = x1 - x0;
            b.add(arch::box({x0, gfH - 0.05f, 0.0f}, {x1, gfH + 0.32f, 0.35f}), F, kLimestoneLight,
                  matId(WorldMaterial::Stone));
            b.add(arch::box({x0, -0.6f, 0.0f}, {x1, 0.5f, 0.45f}), F, kRusticCol, matId(WorldMaterial::Stone));
            // balustraded plinth under the piano-nobile windows
            for (int i = 0; i <= n; ++i) {
                const float px = x0 + bw * i;
                if (!columns) {
                    arch::pilaster(b, F * T({px, yPN, 0.0f}), pnH, 0.95f, 0.22f, kLimestoneLight,
                                   matId(WorldMaterial::Stone));
                    arch::pilaster(b, F * T({px, yAt, 0.0f}), atH - 0.1f, 0.8f, 0.15f, kLimestoneLight,
                                   matId(WorldMaterial::Stone));
                }
            }
            const float entZ = columns ? 1.9f : 0.0f;
            arch::entablature(b, F * T({0.0f, yEnt, entZ}), x0 - 0.3f, x1 + 0.3f, 0.92f, kLimestoneLight,
                              matId(WorldMaterial::Stone), true);
            arch::entablature(b, F * T({0.0f, yTop, 0.0f}), x0 - 0.2f, x1 + 0.2f, 0.42f, kLimestoneLight,
                              matId(WorldMaterial::Stone), false);
            if (columns) {
                // Freestanding Corinthian columns on pedestals carrying a projecting entablature.
                for (int i = 0; i <= n; ++i) {
                    const float px = x0 + bw * i;
                    const glm::mat4 base = F * T({px, yPN, 1.9f});
                    b.add(arch::box({-0.75f, -0.3f, -0.75f}, {0.75f, 0.9f, 0.75f}), base, kLimestoneLight,
                          matId(WorldMaterial::Stone));
                    arch::column(b, base * T({0.0f, 0.9f, 0.0f}), pnH - 0.9f, 0.46f, kLimestoneLight,
                                 matId(WorldMaterial::Stone), true);
                    arch::pilaster(b, F * T({px, yPN, 0.0f}), pnH, 0.95f, 0.22f, kLimestoneLight,
                                   matId(WorldMaterial::Stone));
                    arch::pilaster(b, F * T({px, yAt, 0.0f}), atH - 0.1f, 0.8f, 0.15f, kLimestoneLight,
                                   matId(WorldMaterial::Stone));
                    // statue above each column (allegories of the months)
                    arch::statue(b, F * T({px, yEnt + 2.0f, 1.9f}) * Ry(180.0f), 2.3f, kMarble,
                                 matId(WorldMaterial::Stone), px * 1.7f, false);
                }
                // entablature returns back to the wall
                for (float sx : {x0 - 0.3f, x1 + 0.3f})
                    b.add(arch::box({sx - 0.4f, yEnt, 0.0f}, {sx + 0.4f, yEnt + 2.0f, 1.9f}), F,
                          kLimestoneLight, matId(WorldMaterial::Stone));
            }
            // roof balustrade with urns and gilded trophies
            const float yb = yTop + 0.9f;
            arch::balustrade(b, glm::vec3(F * glm::vec4(x0, yb, 0.25f, 1.0f)),
                             glm::vec3(F * glm::vec4(x1, yb, 0.25f, 1.0f)), 1.15f, kLimestoneLight,
                             matId(WorldMaterial::Stone), 0.34f, 8);
            if (urnRow) {
                for (int i = 0; i <= n; ++i) {
                    const float px = x0 + bw * i;
                    const glm::mat4 m = F * T({px, yb + 1.17f, 0.25f});
                    if (i % 2 == 0) arch::urn(b, m, 1.5f, kLimestoneLight, matId(WorldMaterial::Stone), true, kGold,
                                              matId(WorldMaterial::Gold));
                    else arch::urn(b, m, 1.25f, kLimestoneLight, matId(WorldMaterial::Stone), false);
                }
            }
            // colliders: façade + building mass (world space; the frame is rotated 180 deg)
            collideBox({-x1, gy - 1.0f, zFront - (columns ? 2.8f : 0.6f)}, {-x0, gy + yTop + 3.0f, zFront + depth});
            // building mass behind the façade + flat lead roof
            b.add(arch::box({x0, -0.6f, -depth}, {x1, yTop + 0.9f, -0.6f}), F, kLimestone,
                  matId(WorldMaterial::Stone));
            b.add(arch::box({x0 + 1.0f, yTop + 0.9f, -depth + 1.0f}, {x1 - 1.0f, yTop + 2.4f, -1.5f}), F,
                  {0.36f, 0.38f, 0.42f}, matId(WorldMaterial::Slate));
            for (float cx = x0 + 6.0f; cx < x1 - 4.0f; cx += 14.0f)
                b.add(arch::box({cx - 0.6f, yTop + 2.4f, -depth * 0.5f - 0.5f}, {cx + 0.6f, yTop + 5.0f, -depth * 0.5f + 0.9f}),
                      F, kLimestone, matId(WorldMaterial::Stone));
            (void)len;
        };

        // Central avant-corps (projecting), corps central, set-back wings, end pavilions.
        section(-17.5f, 17.5f, kFacadeZ - 4.0f, 30.0f, true, true);
        section(-52.0f, -17.5f, kFacadeZ, 28.0f, false, true);
        section(17.5f, 52.0f, kFacadeZ, 28.0f, false, true);
        section(-148.0f, -58.0f, kFacadeZ + 14.0f, 22.0f, false, true);
        section(58.0f, 148.0f, kFacadeZ + 14.0f, 22.0f, false, true);
        section(-58.0f, -52.0f, kFacadeZ + 7.0f, 22.0f, false, false);
        section(52.0f, 58.0f, kFacadeZ + 7.0f, 22.0f, false, false);
        // Side returns closing the set-backs.
        for (float sx : {-1.0f, 1.0f}) {
            b.add(arch::box({sx * 52.0f - 0.6f, gy - 0.6f, kFacadeZ}, {sx * 52.0f + 0.6f, gy + yTop + 0.9f, kFacadeZ + 14.0f}),
                  glm::mat4(1.0f), kLimestone, matId(WorldMaterial::Stone));
            b.add(arch::box({sx * 17.5f - 0.6f, gy - 0.6f, kFacadeZ - 4.0f}, {sx * 17.5f + 0.6f, gy + yTop + 0.9f, kFacadeZ}),
                  glm::mat4(1.0f), kLimestone, matId(WorldMaterial::Stone));
            b.add(arch::box({sx * 148.0f, gy - 0.6f, kFacadeZ + 14.0f}, {sx * 149.5f, gy + yTop + 0.9f, kFacadeZ + 36.0f}),
                  glm::mat4(1.0f), kLimestone, matId(WorldMaterial::Stone));
        }
        // Floodlights washing the façade at night.
        for (float x = -144.0f; x <= 144.0f; x += 12.0f) {
            const float zf = std::abs(x) > 55.0f ? kFacadeZ + 14.0f : (std::abs(x) < 17.5f ? kFacadeZ - 4.0f : kFacadeZ);
            WorldLight L;
            L.position = {x, gy + 0.6f, zf - 3.5f};
            L.color = {1.0f, 0.78f, 0.52f};
            L.intensity = 60.0f;
            L.radius = 26.0f;
            lights_.push_back(L);
        }
    }

    // =====================================================================
    // 2. PARTERRE D'EAU terrace (y = 6)
    // =====================================================================
    // Paving stops at the pools (x 9..51 on each side, z 67..89): a slab a few cm under the
    // basin floor shadowed it in the coarser shadow cascades (half the pool went dark).
    paveBox(-150.0f, 60.0f, 150.0f, 67.0f, kTerraceY, kGravel, WorldMaterial::Gravel);
    paveBox(-150.0f, 89.0f, 150.0f, kFacadeZ + 14.0f, kTerraceY, kGravel, WorldMaterial::Gravel);
    paveBox(-150.0f, 67.0f, -51.0f, 89.0f, kTerraceY, kGravel, WorldMaterial::Gravel);
    paveBox(51.0f, 67.0f, 150.0f, 89.0f, kTerraceY, kGravel, WorldMaterial::Gravel);
    paveBox(-24.0f, 60.0f, 24.0f, 67.0f, kTerraceY + 0.02f, kPaving, WorldMaterial::Stone);
    paveBox(-24.0f, 89.0f, 24.0f, kFacadeZ - 4.0f, kTerraceY + 0.02f, kPaving, WorldMaterial::Stone);
    paveBox(-9.0f, 67.0f, 9.0f, 89.0f, kTerraceY + 0.02f, kPaving, WorldMaterial::Stone);
    for (float sx : {-1.0f, 1.0f}) {
        const float x0 = sx > 0 ? 9.0f : -51.0f, x1 = sx > 0 ? 51.0f : -9.0f;
        const float z0 = 67.0f, z1 = 89.0f;
        b.add(arch::sweep(rimProfile(0.0f), rectPathCW(x0, z0, x1, z1, kTerraceY), {0, 1, 0}, true, false),
              glm::mat4(1.0f), kMarble, matId(WorldMaterial::Marble));
        collideBox({x0 - 0.85f, kTerraceY - 1.0f, z0 - 0.85f}, {x1 + 0.85f, kTerraceY + 0.76f, z1 + 0.85f});
        b.add(arch::box({x0, kTerraceY - 0.5f, z0}, {x1, kTerraceY + 0.04f, z1}), glm::mat4(1.0f), kBasinFloor,
              matId(WorldMaterial::Stone), false);
        WaterBody& w = addWater(rectGrid(x1 - x0, z1 - z0, 84, 44),
                                T({(x0 + x1) * 0.5f, kTerraceY + 0.58f, (z0 + z1) * 0.5f}), kTerraceY + 0.58f,
                                0.05f, {0.02f, 0.06f, 0.07f}, {0.05f, 0.11f, 0.11f}, 0.1f);
        (void)w;
        // Reclining bronze river gods & nymphs around the pool rims.
        for (int k = 0; k < 4; ++k) {
            const float x = glm::mix(x0, x1, (k + 0.5f) / 4.0f);
            for (float z : {z0 - 1.3f, z1 + 1.3f}) {
                arch::statue(b, T({x, kTerraceY + 0.7f, z}) * Ry(z < 70 ? 0.0f : 180.0f) * S({1.3f, 0.55f, 0.9f}), 1.8f,
                             kBronze, matId(WorldMaterial::Bronze), x + z, false);
                b.add(arch::box({x - 1.3f, kTerraceY, z - 0.8f}, {x + 1.3f, kTerraceY + 0.72f, z + 0.8f}),
                      glm::mat4(1.0f), kMarble, matId(WorldMaterial::Marble));
            }
        }
        // Orange trees in Versailles boxes along the terrace edge.
        for (int k = 0; k < 7; ++k) {
            const float x = sx * (36.0f + k * 15.0f);
            arch::orangeTreeBox(b, T({x, kTerraceY, 63.0f}), U(rng) * 10.0f);
        }
    }
    // Retaining wall + balustrade + Latona staircase.
    for (float sx : {-1.0f, 1.0f}) {
        const float xa = sx * 24.0f, xb = sx * 150.0f;
        b.add(arch::box({std::min(xa, xb), kLatonaY - 0.5f, 58.6f}, {std::max(xa, xb), kTerraceY + 0.02f, 60.0f}),
              glm::mat4(1.0f), kLimestone, matId(WorldMaterial::Rustic));
        collideBox({std::min(xa, xb), kLatonaY - 0.5f, 58.6f}, {std::max(xa, xb), kTerraceY + 1.1f, 60.0f});
        collideBox({sx * 24.0f - 1.0f, kLatonaY - 0.5f, 46.0f}, {sx * 24.0f + 1.0f, kTerraceY + 0.9f, 60.0f});
        arch::balustrade(b, {xa, kTerraceY, 59.3f}, {xb, kTerraceY, 59.3f}, 1.05f, kLimestoneLight,
                         matId(WorldMaterial::Stone), 0.32f, 10);
        for (float x = 30.0f; x < 150.0f; x += 20.0f)
            arch::urn(b, T({sx * x, kTerraceY + 1.08f, 59.3f}), 1.2f, kMarble, matId(WorldMaterial::Marble));
        // stair cheek walls
        b.add(arch::box({sx * 24.0f - 1.0f, kLatonaY - 0.5f, 46.0f}, {sx * 24.0f + 1.0f, kTerraceY + 0.9f, 60.0f}),
              glm::mat4(1.0f), kLimestone, matId(WorldMaterial::Stone));
        arch::statue(b, T({sx * 24.0f, kTerraceY + 0.9f, 59.0f}), 2.2f, kMarble, matId(WorldMaterial::Marble),
                     sx * 3.0f, true);
        arch::urn(b, T({sx * 24.0f, kTerraceY + 0.9f, 47.0f}), 1.6f, kMarble, matId(WorldMaterial::Marble), true,
                  kGold, matId(WorldMaterial::Gold));
    }
    for (int i = 0; i < 16; ++i) {
        const float z0 = 46.0f + i * 0.875f;
        const float yTop = kLatonaY + (i + 1) * 0.25f;
        b.add(arch::box({-23.0f, kLatonaY - 0.6f, z0}, {23.0f, yTop, z0 + 0.875f}), glm::mat4(1.0f), kPaving,
              matId(WorldMaterial::Stone));
        collideBox({-23.0f, kLatonaY - 0.6f, z0}, {23.0f, yTop, z0 + 0.875f});
    }

    // =====================================================================
    // 3. LATONA parterre (y = 2)
    // =====================================================================
    paveBox(-60.0f, -18.0f, 60.0f, 46.0f, kLatonaY, kGravel, WorldMaterial::Gravel, 0.4f);
    {
        const glm::vec3 c(0.0f, kLatonaY, 22.0f);
        const float R = 15.0f;
        b.add(arch::lathe(rimProfile(R), 160, nullptr, false, false), T(c), kMarble, matId(WorldMaterial::Marble));
        collideCyl(c.x, c.z, R + 0.85f, c.y - 1.0f, c.y + 0.76f);
        b.add(makeDiscMesh(R, 4, 96), T(c + glm::vec3(0, 0.05f, 0)), kBasinFloor, matId(WorldMaterial::Stone), false);
        addWater(makeDiscMesh(R, 48, 160), T(c + glm::vec3(0, 0.58f, 0)), kLatonaY + 0.58f, 0.08f,
                 {0.02f, 0.06f, 0.07f}, {0.06f, 0.13f, 0.13f}, 0.12f);
        // Concentric marble tiers rising to the gilded statue of Latona.
        float y = 0.0f;
        const float radii[4] = {9.5f, 7.0f, 4.8f, 2.8f};
        for (int t = 0; t < 4; ++t) {
            const float r = radii[t];
            arch::Profile p;
            p.push_back({r + 0.3f, y});
            p.push_back({r + 0.3f, y + 0.9f});
            arch::arc(p, {r + 0.3f, y + 1.0f}, 0.1f, -90.0f, 90.0f, 3);
            p.push_back({r - 0.6f, y + 1.15f});
            p.push_back({0.0f, y + 1.15f});
            b.add(arch::lathe(p, 128), T(c), kMarble, matId(WorldMaterial::Marble));
            // gilded frogs & turtles spitting water toward the center
            const int count = 10 + t * 4;
            for (int k = 0; k < count; ++k) {
                const float a = 2.0f * kPi * k / count + t * 0.3f;
                const glm::vec3 fp = c + glm::vec3(std::cos(a) * (r + 0.1f), y + 1.25f, std::sin(a) * (r + 0.1f));
                b.add(arch::blob(0.32f, 1, 0.25f, 2.5f, k + t * 10.0f), T(fp) * S({1.0f, 0.65f, 1.0f}), kGold,
                      matId(WorldMaterial::Gold));
                if (k % 2 == 0) {
                    FountainJet j;
                    j.origin = fp + glm::vec3(0.0f, 0.2f, 0.0f);
                    const glm::vec3 inward = glm::normalize(glm::vec3(-std::cos(a), 0.0f, -std::sin(a)));
                    j.velocity = inward * (2.2f + t * 0.6f) + glm::vec3(0.0f, 4.0f + t, 0.0f);
                    j.spread = 0.04f;
                    j.size = 0.05f;
                    j.count = 140;
                    jets_.push_back(j);
                }
            }
            y += 1.15f;
        }
        arch::statue(b, T(c + glm::vec3(0.0f, y, 0.0f)) * Ry(180.0f), 3.2f, kGold, matId(WorldMaterial::Gold), 7.0f,
                     false);
        FountainJet center;
        center.origin = c + glm::vec3(0.0f, y + 3.4f, 0.0f);
        center.velocity = {0.0f, 11.0f, 0.0f};
        center.spread = 0.035f;
        center.size = 0.1f;
        center.count = 2600;
        jets_.push_back(center);

        // Broderie parterres flanking Latona.
        for (float sx : {-1.0f, 1.0f}) {
            const float cx = sx * 38.0f, cz = 14.0f, hw = 18.0f, hd = 26.0f;
            b.add(arch::box({cx - hw, kLatonaY - 0.2f, cz - hd}, {cx + hw, kLatonaY + 0.06f, cz + hd}), glm::mat4(1.0f),
                  {0.62f, 0.33f, 0.22f}, matId(WorldMaterial::Gravel), false);
            const float y0 = kLatonaY + 0.06f;
            // grass panels inside
            b.add(arch::box({cx - hw + 2.0f, kLatonaY, cz - hd + 2.0f}, {cx + hw - 2.0f, kLatonaY + 0.08f, cz + hd - 2.0f}),
                  glm::mat4(1.0f), {0.80f, 0.70f, 0.58f}, matId(WorldMaterial::Gravel), false);
            arch::hedge(b, rectPathCW(cx - hw + 0.6f, cz - hd + 0.6f, cx + hw - 0.6f, cz + hd - 0.6f, y0), 0.55f, 0.55f,
                        kHedge, matId(WorldMaterial::Hedge), true);
            // Embroidery: mirrored spirals, S-scrolls and medallions (4-fold symmetry).
            for (float mx : {-1.0f, 1.0f})
                for (float mz : {-1.0f, 1.0f}) {
                    std::vector<glm::vec3> spiral, scroll;
                    for (int k = 0; k <= 70; ++k) {
                        const float th = k / 70.0f * 3.2f * kPi;
                        const float r = 1.0f + 6.0f * (1.0f - k / 70.0f);
                        spiral.push_back({cx + mx * (hw * 0.5f + std::cos(th) * r * 0.85f), y0,
                                          cz + mz * (hd * 0.55f + std::sin(th) * r)});
                    }
                    for (int k = 0; k <= 50; ++k) {
                        const float t = k / 50.0f;
                        scroll.push_back({cx + mx * (2.0f + 12.0f * t), y0,
                                          cz + mz * (2.5f + 4.0f * std::sin(t * 2.0f * kPi) + 2.0f * t)});
                    }
                    arch::hedge(b, spiral, 0.32f, 0.38f, kHedge);
                    arch::hedge(b, scroll, 0.32f, 0.38f, kHedge);
                    arch::topiaryCone(b, T({cx + mx * (hw - 1.6f), y0, cz + mz * (hd - 1.6f)}), 3.6f, 0.95f, kYew, 3);
                }
            std::vector<glm::vec3> ring;
            for (int k = 0; k < 64; ++k) {
                const float a = 2.0f * kPi * k / 64.0f;
                ring.push_back({cx + std::cos(a) * 4.0f, y0, cz + std::sin(a) * 4.0f});
            }
            arch::hedge(b, ring, 0.35f, 0.4f, kHedge, matId(WorldMaterial::Hedge), true);
            b.add(makeDiscMesh(3.6f, 6, 64), T({cx, y0 + 0.08f, cz}), {0.75f, 0.2f, 0.25f}, matId(WorldMaterial::Flowers),
                  false);
            arch::urn(b, T({cx, y0, cz}), 1.4f, kMarble, matId(WorldMaterial::Marble), false);
        }
    }

    // =====================================================================
    // 4. TAPIS VERT, allées, statues, lanterns, palisades, bosquets
    // =====================================================================
    auto groundAt = [&](float x, float z) { return versaillesHeight(x, z); };
    for (float sx : {-1.0f, 1.0f}) {
        // gravel allées (follow the slope with short segments)
        for (float z = -200.0f; z < -18.0f; z += 10.0f) {
            const float y = groundAt(sx * 25.0f, z + 5.0f);
            paveBox(sx > 0 ? 20.0f : -30.0f, z, sx > 0 ? 30.0f : -20.0f, z + 10.05f, y, kGravel,
                    WorldMaterial::Gravel, 0.6f);
        }
        // statues and urns alternating, marble on pedestals
        int k = 0;
        for (float z = -190.0f; z < -25.0f; z += 16.0f, ++k) {
            const float x = sx * 20.8f;
            const float y = groundAt(x, z);
            collideCyl(x, z, 0.8f, y - 0.5f, y + 2.5f);
            if (k % 2 == 0) arch::statue(b, T({x, y, z}) * Ry(sx * -90.0f), 2.2f, kMarble, matId(WorldMaterial::Marble),
                                         z * 0.37f + sx, true);
            else {
                b.add(arch::box({x - 0.6f, y, z - 0.6f}, {x + 0.6f, y + 1.2f, z + 0.6f}), glm::mat4(1.0f), kMarble,
                      matId(WorldMaterial::Marble));
                arch::urn(b, T({x, y + 1.2f, z}), 1.5f, kMarble, matId(WorldMaterial::Marble), false);
            }
            // lanterns
            const float lx = sx * 29.4f;
            const glm::vec3 lp = arch::lampPost(b, T({lx, groundAt(lx, z + 8.0f), z + 8.0f}), 3.6f);
            lights_.push_back({lp, {1.0f, 0.72f, 0.42f}, 9.0f, 11.0f, true});
        }
        // clipped tree rows ("rideaux") and the tall palisade walls of the bosquets
        for (float z = -196.0f; z < -24.0f; z += 9.0f) {
            const float x = sx * 34.0f;
            arch::tree(b, {x, groundAt(x, z) - 0.1f, z}, 12.0f, 3.4f, z * 0.13f + sx, {0.15f, 0.28f, 0.10f},
                       {0.30f, 0.24f, 0.18f}, true);
            collideCyl(x, z, 0.5f, groundAt(x, z) - 1.0f, groundAt(x, z) + 4.0f);
        }
        for (float z0 = -200.0f; z0 < -24.0f; z0 += 58.0f) {
            const float z1 = std::min(z0 + 50.0f, -24.0f);
            const float x = sx * 40.0f;
            std::vector<glm::vec3> wall;
            for (float z = z0; z <= z1; z += 5.0f) wall.push_back({x, groundAt(x, z) - 0.3f, z});
            arch::hedge(b, wall, 1.8f, 7.5f, kYew);
            collideBox({x - 0.9f, groundAt(x, z0) - 1.0f, z0}, {x + 0.9f, groundAt(x, z1) + 7.5f, z1});
            // Bosquet groves: a clipped massif enclosed by palisades on every side, with the
            // tree crowns rooted into it (nothing floats), separated by gravel allées.
            for (int blk = 0; blk < 2; ++blk) {
                const float bx0 = blk == 0 ? 46.0f : 122.0f, bx1 = blk == 0 ? 114.0f : 200.0f;
                const float xa = sx * bx0, xb = sx * bx1;
                const float lo = std::min(xa, xb), hi = std::max(xa, xb);
                const float gy = groundAt(0.5f * (lo + hi), 0.5f * (z0 + z1));
                paveBox(lo - 4.0f, z0 - 4.0f, hi + 4.0f, z1 + 4.0f, gy, kGravel, WorldMaterial::Gravel, 1.2f);
                std::vector<glm::vec3> ring = rectPathCW(lo, z0, hi, z1, gy - 0.2f);
                arch::hedge(b, ring, 1.6f, 7.0f, kYew, matId(WorldMaterial::Hedge), true);
                collideBox({lo - 0.8f, gy - 1.0f, z0 - 0.8f}, {hi + 0.8f, gy + 7.0f, z1 + 0.8f});
                b.add(arch::box({lo + 0.6f, gy - 0.3f, z0 + 0.6f}, {hi - 0.6f, gy + 6.2f, z1 - 0.6f}), glm::mat4(1.0f),
                      kYew * 0.9f, matId(WorldMaterial::Hedge));
                for (float cz = z0 + 4.5f; cz < z1 - 2.0f; cz += 7.5f)
                    for (float cx = lo + 4.5f; cx < hi - 2.0f; cx += 7.5f) {
                        const float r = 5.0f + U(rng) * 2.0f;
                        const float jx = (U(rng) - 0.5f) * 3.0f, jz = (U(rng) - 0.5f) * 3.0f;
                        // crown center low enough that its lower half is inside the massif
                        b.add(arch::blob(1.0f, 2, 0.28f, 1.6f, U(rng) * 100.0f),
                              T({cx + jx, gy + 6.4f + r * 0.35f + U(rng) * 1.5f, cz + jz}) * S({r, r * 0.75f, r}),
                              glm::vec3(0.14f, 0.26f, 0.10f) * (0.85f + 0.3f * U(rng)),
                              matId(WorldMaterial::Foliage));
                    }
                // a trellised gateway on the Tapis Vert side
                const float gx = blk == 0 ? xa : xb;
                const float gz = 0.5f * (z0 + z1);
                for (float dz : {-2.0f, 2.0f}) {
                    b.add(arch::box({gx - 0.25f, gy, gz + dz - 0.25f}, {gx + 0.25f, gy + 4.0f, gz + dz + 0.25f}),
                          glm::mat4(1.0f), kLimestoneLight, matId(WorldMaterial::Stone));
                    arch::urn(b, T({gx, gy + 4.0f, gz + dz}), 1.1f, kLimestoneLight, matId(WorldMaterial::Stone));
                }
            }
        }
        // lateral basins (Bassins des Saisons-like) in the Latona parterre
        {
            const glm::vec3 c(sx * 38.0f, kLatonaY, -8.0f);
            b.add(arch::lathe(rimProfile(5.5f), 96, nullptr, false, false), T(c), kMarble, matId(WorldMaterial::Marble));
            collideCyl(c.x, c.z, 6.35f, c.y - 1.0f, c.y + 0.76f);
            b.add(makeDiscMesh(5.5f, 3, 48), T(c + glm::vec3(0, 0.05f, 0)), kBasinFloor, matId(WorldMaterial::Stone), false);
            addWater(makeDiscMesh(5.5f, 20, 72), T(c + glm::vec3(0, 0.58f, 0)), kLatonaY + 0.58f, 0.08f,
                     {0.02f, 0.06f, 0.07f}, {0.06f, 0.13f, 0.13f}, 0.12f);
            b.add(arch::blob(1.2f, 2, 0.3f, 1.5f, sx * 5.0f), T(c + glm::vec3(0, 0.8f, 0)) * S({1.0f, 0.7f, 1.0f}), kGold,
                  matId(WorldMaterial::Gold));
            FountainJet j;
            j.origin = c + glm::vec3(0, 1.5f, 0);
            j.velocity = {0.0f, 7.5f, 0.0f};
            j.spread = 0.05f;
            j.size = 0.07f;
            j.count = 900;
            jets_.push_back(j);
        }
    }

    // =====================================================================
    // 5. APOLLO basin
    // =====================================================================
    {
        const glm::vec3 c(0.0f, 0.0f, -216.0f);
        const float rx = 40.0f, rz = 27.0f;
        b.add(arch::lathe(rimProfile(rx), 192, nullptr, false, false), T(c) * S({1.0f, 1.0f, rz / rx}), kMarble,
              matId(WorldMaterial::Marble));
        collideEllipse({c.x, c.z}, {rx + 0.85f, rz + 0.85f}, c.y - 1.0f, c.y + 0.76f);
        b.add(ellipseDisc(rx, rz, 4, 96), T(c + glm::vec3(0, 0.05f, 0)), kBasinFloor, matId(WorldMaterial::Stone), false);
        addWater(ellipseDisc(rx, rz, 60, 192), T(c + glm::vec3(0, 0.58f, 0)), 0.58f, 0.1f, {0.03f, 0.10f, 0.13f},
                 {0.12f, 0.26f, 0.26f}, 0.1f);
        // Apollo's chariot rising from the water: gilded horses, chariot, god, tritons.
        const glm::mat4 G = T(c + glm::vec3(0.0f, 0.5f, 0.0f));
        b.add(arch::blob(1.0f, 2, 0.35f, 1.3f, 3.0f), G * S({5.0f, 1.2f, 3.5f}), {0.35f, 0.34f, 0.30f},
              matId(WorldMaterial::Stone));
        for (int i = 0; i < 4; ++i) {
            const float x = -3.0f + i * 2.0f;
            const glm::mat4 h = G * T({x, 1.6f, -2.8f}) * Ry(10.0f * (i - 1.5f));
            b.add(arch::blob(1.0f, 2, 0.12f, 2.0f, i * 3.0f), h * S({0.55f, 0.75f, 1.3f}), kGold, matId(WorldMaterial::Gold));
            b.add(arch::blob(1.0f, 2, 0.15f, 2.0f, i * 5.0f), h * T({0.0f, 0.9f, -1.2f}) * glm::rotate(glm::mat4(1.0f), 0.6f, {1, 0, 0}) *
                  S({0.28f, 0.7f, 0.35f}), kGold, matId(WorldMaterial::Gold));
            b.add(arch::blob(1.0f, 1, 0.12f, 2.0f, i * 7.0f), h * T({0.0f, 1.5f, -1.75f}) * S({0.24f, 0.28f, 0.45f}), kGold,
                  matId(WorldMaterial::Gold));
        }
        b.add(arch::lathe(arch::catmullRom({{1.4f, 0.0f}, {1.6f, 0.6f}, {1.5f, 1.2f}, {0.0f, 1.25f}}, 3), 32),
              G * T({0.0f, 1.0f, 1.5f}) * S({1.2f, 1.0f, 0.9f}), kGold, matId(WorldMaterial::Gold));
        arch::statue(b, G * T({0.0f, 2.2f, 1.6f}) * Ry(180.0f), 2.8f, kGold, matId(WorldMaterial::Gold), 1.3f, false);
        for (int i = 0; i < 4; ++i) {
            const float a = kPi * 0.25f + i * kPi * 0.5f;
            arch::statue(b, G * T({std::cos(a) * 6.0f, 0.2f, std::sin(a) * 4.5f}), 1.6f, kGold, matId(WorldMaterial::Gold),
                         i * 2.1f, false);
            FountainJet j;
            j.origin = c + glm::vec3(std::cos(a) * 6.0f, 2.0f, std::sin(a) * 4.5f);
            j.velocity = glm::vec3(std::cos(a) * 1.0f, 8.0f, std::sin(a) * 0.8f);
            j.spread = 0.06f;
            j.size = 0.08f;
            j.count = 900;
            jets_.push_back(j);
        }
        FountainJet main;
        main.origin = c + glm::vec3(0.0f, 4.5f, 1.6f);
        main.velocity = {0.0f, 14.0f, 0.0f};
        main.spread = 0.03f;
        main.size = 0.12f;
        main.count = 3200;
        jets_.push_back(main);
        // lanterns around the basin
        for (int i = 0; i < 12; ++i) {
            const float a = 2.0f * kPi * (i + 0.5f) / 12.0f;
            const glm::vec3 p(std::cos(a) * (rx + 6.0f), 0.0f, c.z + std::sin(a) * (rz + 6.0f));
            const glm::vec3 lp = arch::lampPost(b, T(p), 3.6f);
            lights_.push_back({lp, {1.0f, 0.72f, 0.42f}, 9.0f, 11.0f, true});
        }
        paveBox(-70.0f, -250.0f, 70.0f, -182.0f, 0.0f, kGravel, WorldMaterial::Gravel, 0.6f);
    }

    // =====================================================================
    // 6. GRAND CANAL
    // =====================================================================
    {
        const float level = -0.35f;
        const glm::vec3 deep(0.02f, 0.08f, 0.10f), shallow(0.08f, 0.18f, 0.18f);
        addWater(rectGrid(64.0f, 910.0f, 64, 600), T({0.0f, level, -700.0f}), level, 0.16f, deep, shallow, 0.5f);
        addWater(rectGrid(1050.0f, 64.0f, 520, 40), T({0.0f, level - 0.001f, -760.0f}), level, 0.16f, deep, shallow, 0.5f);
        // stone coping + quay walls
        for (float sx : {-1.0f, 1.0f}) {
            const float xa = sx > 0 ? 32.0f : -33.2f, xb = sx > 0 ? 33.2f : -32.0f;
            b.add(arch::box({xa, -2.8f, -1150.0f}, {xb, 0.15f, -246.0f}),
                  glm::mat4(1.0f), kLimestone, matId(WorldMaterial::Stone));
        }
        b.add(arch::box({-33.2f, -2.8f, -247.2f}, {33.2f, 0.15f, -246.0f}), glm::mat4(1.0f), kLimestone,
              matId(WorldMaterial::Stone));
        // tree allées along both banks (simplified canopies further away)
        for (float sx : {-1.0f, 1.0f})
            for (float z = -260.0f; z > -1140.0f; z -= 13.0f) {
                if (std::abs(z + 760.0f) < 36.0f) continue;
                arch::tree(b, {sx * 46.0f, 0.0f, z}, 14.0f, 4.2f, z * 0.07f + sx * 3.0f, {0.15f, 0.27f, 0.10f},
                           {0.30f, 0.24f, 0.18f}, false);
            }
        // gondola pavilions at the arm crossing ("Petite Venise")
        for (float sx : {-1.0f, 1.0f})
            for (float sz : {-1.0f, 1.0f}) {
                const glm::vec3 p(sx * 40.0f, 0.0f, -760.0f + sz * 40.0f);
                arch::statue(b, T(p), 2.4f, kMarble, matId(WorldMaterial::Marble), sx + sz * 2.0f, true);
            }
    }

    // =====================================================================
    // 7. COUNTRYSIDE: instanced forest + crop fields (terrain splat)
    // =====================================================================
    {
        std::vector<ForestSpecies> species = {makeRoundTree(), makePoplar(), makeOak(), makeConifer()};
        std::vector<std::vector<ForestInstance>> inst(species.size());
        const float cell = 8.0f;
        for (float z = -1500.0f; z < 1300.0f; z += cell)
            for (float x = -1300.0f; x < 1300.0f; x += cell) {
                const float jx = x + (U(rng) - 0.5f) * cell * 0.9f;
                const float jz = z + (U(rng) - 0.5f) * cell * 0.9f;
                if (jx * jx + (jz + 150.0f) * (jz + 150.0f) > 1350.0f * 1350.0f) continue;
                const float dens = versaillesForest(jx, jz);
                // Sparse field trees and hedgerow trees outside the woods.
                const float keep = dens > 0.1f ? dens : 0.012f * versaillesOutskirts(jx, jz);
                if (U(rng) > keep) continue;
                const float hgt = versaillesHeight(jx, jz);
                const float hill = std::clamp(hgt / 25.0f, 0.0f, 1.0f);
                const float pick = U(rng);
                int sp = pick < 0.45f ? 0 : pick < 0.62f ? 2 : pick < 0.75f ? 1 : 3;
                if (U(rng) < hill * 0.6f) sp = 3;  // conifers on the hills
                ForestInstance fi;
                fi.posScale = {jx, hgt - 0.2f, jz, 0.9f + 0.6f * U(rng)};
                fi.params = {U(rng) * 6.2831f, 0.8f + 0.4f * U(rng), 0.85f + 0.3f * U(rng), 0.0f};
                inst[sp].push_back(fi);
            }
        forest_.upload(species, inst, 96.0f);
        for (const auto& list : inst)
            for (const ForestInstance& fi : list)
                if (std::abs(fi.posScale.x) < 700.0f && std::abs(fi.posScale.z) < 900.0f)
                    collideCyl(fi.posScale.x, fi.posScale.z, 0.45f * fi.posScale.w, fi.posScale.y, fi.posScale.y + 4.0f);
    }

    // =====================================================================
    // 8. THE TOWN OF VERSAILLES (behind the palace)
    // =====================================================================
    {
        const glm::vec3 walls[5] = {{0.86f, 0.80f, 0.68f}, {0.82f, 0.72f, 0.58f}, {0.90f, 0.86f, 0.76f},
                                    {0.78f, 0.66f, 0.52f}, {0.88f, 0.82f, 0.70f}};
        const glm::vec3 slate(0.30f, 0.33f, 0.38f), tiles(0.58f, 0.32f, 0.22f);
        for (float bz = 190.0f; bz < 600.0f; bz += 52.0f)
            for (float bx = -480.0f; bx < 480.0f; bx += 64.0f) {
                if (std::abs(bx + 32.0f) < 40.0f) continue;          // Avenue de Paris
                if (bz < 240.0f && std::abs(bx + 32.0f) < 170.0f) continue;  // Place d'Armes
                // a city block ringed by houses
                for (int k = 0; k < 8; ++k) {
                    const bool alongX = k < 4;
                    const float t = (k % 4 + 0.5f) / 4.0f;
                    const float w = 9.0f + U(rng) * 5.0f, d = 9.0f + U(rng) * 3.0f;
                    const float floors = 2.0f + std::floor(U(rng) * 3.0f);
                    const float hgt = floors * 3.2f;
                    float hx, hz, yaw;
                    if (alongX) {
                        hx = bx + 4.0f + t * 48.0f;
                        hz = bz + (k % 2 == 0 ? 4.0f + d * 0.5f : 40.0f - d * 0.5f);
                        yaw = 0.0f;
                    } else {
                        hx = bx + (k % 2 == 0 ? 4.0f + d * 0.5f : 52.0f - d * 0.5f);
                        hz = bz + 4.0f + t * 36.0f;
                        yaw = 90.0f;
                    }
                    const float gy = versaillesHeight(hx, hz);
                    const glm::mat4 m = T({hx, gy, hz}) * Ry(yaw);
                    const glm::vec3 wc = walls[static_cast<int>(U(rng) * 4.99f)];
                    b.add(arch::box({-w * 0.5f, -0.5f, -d * 0.5f}, {w * 0.5f, hgt, d * 0.5f}), m, wc,
                          matId(WorldMaterial::Stucco));
                    {
                        const float ex = alongX ? w * 0.5f : d * 0.5f, ez = alongX ? d * 0.5f : w * 0.5f;
                        collideBox({hx - ex, gy - 1.0f, hz - ez}, {hx + ex, gy + hgt + 3.0f, hz + ez});
                    }
                    b.add(gableRoof(w + 0.6f, d + 0.6f, 2.5f + U(rng) * 1.5f), m * T({0.0f, hgt, 0.0f}),
                          U(rng) < 0.7f ? slate : tiles, matId(WorldMaterial::Slate));
                    // window rows (lit from inside at night)
                    for (int f = 0; f < static_cast<int>(floors); ++f)
                        for (float side : {-1.0f, 1.0f})
                            b.add(arch::box({-w * 0.38f, 1.2f + f * 3.2f, side * d * 0.5f - 0.04f},
                                            {w * 0.38f, 2.5f + f * 3.2f, side * d * 0.5f + 0.04f}),
                                  m, {0.12f, 0.14f, 0.16f}, matId(WorldMaterial::Glass), false);
                    b.add(arch::box({w * 0.2f, hgt, -0.5f}, {w * 0.2f + 0.8f, hgt + 3.5f, 0.5f}), m, wc,
                          matId(WorldMaterial::Stucco));
                }
                // street lamps at block corners
                if (U(rng) < 0.5f) {
                    const glm::vec3 lp = arch::lampPost(b, T({bx, versaillesHeight(bx, bz), bz}), 3.4f);
                    lights_.push_back({lp, {1.0f, 0.7f, 0.4f}, 8.0f, 12.0f, true});
                }
            }
        // Avenue de Paris: double row of trees leading away from the palace
        for (float z = 210.0f; z < 620.0f; z += 11.0f)
            for (float x : {-60.0f, -48.0f, -16.0f, -4.0f})
                arch::tree(b, {x, versaillesHeight(x, z) - 0.1f, z}, 11.0f, 3.2f, z * 0.3f + x, {0.15f, 0.27f, 0.10f},
                           {0.30f, 0.24f, 0.18f}, true);
        // Parish church (Notre-Dame) with a dome and lantern
        {
            const glm::vec3 c(-260.0f, versaillesHeight(-260.0f, 330.0f), 330.0f);
            b.add(arch::box({-14.0f, -0.5f, -30.0f}, {14.0f, 18.0f, 30.0f}), T(c), kLimestone, matId(WorldMaterial::Stone));
            b.add(gableRoof(29.0f, 61.0f, 7.0f), T(c + glm::vec3(0, 18.0f, 0)), slate, matId(WorldMaterial::Slate));
            arch::Profile dome = arch::catmullRom({{8.0f, 0.0f}, {8.0f, 4.0f}, {6.5f, 9.0f}, {3.0f, 12.5f}, {0.0f, 13.5f}}, 4);
            b.add(arch::lathe({{8.5f, 0.0f}, {8.5f, 8.0f}}, 48), T(c + glm::vec3(0, 18.0f, -22.0f)), kLimestone,
                  matId(WorldMaterial::Stone));
            b.add(arch::lathe(dome, 48), T(c + glm::vec3(0, 26.0f, -22.0f)), slate, matId(WorldMaterial::Slate));
            b.add(arch::lathe({{1.2f, 0.0f}, {1.2f, 3.0f}, {0.0f, 6.0f}}, 12), T(c + glm::vec3(0, 39.5f, -22.0f)), kGold,
                  matId(WorldMaterial::Gold));
        }
    }

    // =====================================================================
    // Water + grass + photo spots
    // =====================================================================
    // Lawn grass: Tapis Vert and the lawns around the bosquets (not on gravel/terraces/water).
    buildGrass(desc_.grassCount, -60.0f, 60.0f, -235.0f, 58.0f, [](float x, float z) {
        const float ax = std::abs(x);
        if (z > -18.0f) return false;
        if (z <= -18.0f && z > -200.0f) return ax < 19.5f || (ax > 30.5f && ax < 39.0f);
        if (z <= -200.0f) return false;
        return false;
    });

    desc_.photoSpots.clear();
    desc_.photoSpots.push_back({"Latona parterre", {0.0f, 0.0f, -14.0f}, 0.0f});
    desc_.photoSpots.push_back({"Parterre d'Eau", {0.0f, 0.0f, 64.0f}, 180.0f});
    desc_.photoSpots.push_back({"Tapis Vert", {0.0f, 0.0f, -110.0f}, 0.0f});
    desc_.photoSpots.push_back({"Apollo basin", {0.0f, 0.0f, -178.0f}, 180.0f});
}
