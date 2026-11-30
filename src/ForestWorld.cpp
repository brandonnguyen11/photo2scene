// ForestWorld.cpp — temperate forest: a sunlit clearing, rolling wooded hills, a lake with a
// cabin, distant snow-capped mountains, ~30k instanced trees (3 LODs) with fern/shrub
// undergrowth, mossy boulders and fallen logs — and a wandering, steam-puffing castle on
// legs strolling along the ridges (an affectionate easter egg).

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
const glm::vec2 kLake(70.0f, -235.0f);
const glm::vec2 kLakeR(80.0f, 52.0f);
constexpr float kLakeLevel = 1.0f;
const glm::vec2 kHill(-70.0f, -430.0f);   // the castle's hill

glm::mat4 T(const glm::vec3& t) { return glm::translate(glm::mat4(1.0f), t); }
glm::mat4 S(const glm::vec3& s) { return glm::scale(glm::mat4(1.0f), s); }
glm::mat4 Ry(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 1, 0}); }
glm::mat4 Rx(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {1, 0, 0}); }
glm::mat4 Rz(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 0, 1}); }
float smooth(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
float sq(float v) { return v * v; }
float lakeD(float x, float z) {
    const glm::vec2 q = (glm::vec2(x, z) - kLake) / kLakeR;
    return glm::length(q);
}

ForestSpecies species2(const std::function<void(MeshSink&, int)>& fn, const std::function<void(MeshSink&)>& far = nullptr) {
    ForestSpecies s;
    BatchBuilder b0(1e6f), b1(1e6f), b2(1e6f);
    fn(b0, 0);
    fn(b1, 1);
    s.lod0 = b0.build();
    s.lod1 = b1.build();
    if (far) {
        far(b2);
        s.lod2 = b2.build();
    }
    return s;
}

}  // namespace

// ===========================================================================
// Terrain
// ===========================================================================
float forestWorldHeight(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    const float n1 = arch::fbm3(glm::vec3(x * 0.006f, 0.0f, z * 0.006f), 5) - 0.5f;
    const float n2 = arch::fbm3(glm::vec3(x * 0.02f + 3.0f, 0.0f, z * 0.02f), 3) - 0.5f;
    const float ridge = 1.0f - std::abs(arch::fbm3(glm::vec3(x * 0.0018f, 1.0f, z * 0.0018f), 4) * 2.0f - 1.0f);
    float h = (n1 * 30.0f + n2 * 5.0f) * smooth(28.0f, 160.0f, r);
    h += smooth(250.0f, 700.0f, r) * ridge * 40.0f;
    // distant mountain range with snowy peaks
    h += smooth(800.0f, 1400.0f, r) * (90.0f + ridge * 160.0f + n1 * 60.0f);
    // the castle's hill: a broad, smooth green dome rising out of the woods
    const float hd = glm::length(glm::vec2(x, z) - kHill);
    const float dome = 52.0f * std::exp(-sq(hd / 160.0f)) + n2 * 2.0f;
    h = glm::mix(h, std::max(h * 0.4f, dome), 1.0f - smooth(170.0f, 330.0f, hd));
    // the lake: a bowl whose rim crosses the water level exactly at the shoreline
    const float ld = lakeD(x, z);
    if (ld < 2.4f) {
        const float natural = std::max(h, kLakeLevel + 1.1f);
        float bowl;
        if (ld < 1.0f) bowl = kLakeLevel - 0.3f - 1.2f * smooth(1.0f, 0.82f, ld) - 6.5f * smooth(0.85f, 0.25f, ld);  // shelf, then depth
        else bowl = kLakeLevel - 0.3f + (ld - 1.0f) * 9.0f;
        h = glm::mix(std::min(bowl, natural), natural, smooth(1.25f, 2.3f, ld));
        if (ld < 1.25f) h = bowl;
    }
    return h;
}

float forestDensityAt(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    if (r < 32.0f || lakeD(x, z) < 1.5f) return 0.0f;
    // keep the hill and the view from the clearing to it open
    const float hd = glm::length(glm::vec2(x, z) - kHill);
    if (hd < 250.0f) return 0.0f;
    if (z < -20.0f && z > -440.0f) {
        const float t = -z / 430.0f;
        const float cx = glm::mix(0.0f, kHill.x, t);
        if (std::abs(x - cx) < 55.0f + t * 90.0f) return 0.0f;
    }
    const float n = arch::fbm3(glm::vec3(x * 0.01f, 9.0f, z * 0.01f), 3);
    return 0.7f * smooth(32.0f, 60.0f, r) * smooth(0.32f, 0.44f, n) * (1.0f - smooth(1100.0f, 1300.0f, r)) *
           smooth(250.0f, 320.0f, hd);
}

glm::vec2 forestWorldSplat(float x, float z) {
    const float f = forestDensityAt(x, z);
    float zone = 0.0f;
    if (lakeD(x, z) < 1.6f) zone = -1.0f;  // shore region: sand below uSandTop (decided per pixel)
    return {std::clamp(f * 1.2f, 0.0f, 1.0f), zone};
}

// ===========================================================================
// The wandering castle (body + two legs, animated in World::updateAnimated)
// ===========================================================================
namespace {

void castleBody(MeshSink& b) {
    // A walking steam castle (homage): stacked riveted domes with porthole "eyes", ochre
    // bands, cottages and red roofs piled on top, chimneys, a lookout turret with a water
    // tank and antenna, side fins, a cannon and a striped awning.
    const glm::vec3 iron(0.32f, 0.30f, 0.30f), rust(0.48f, 0.32f, 0.22f), ochre(0.70f, 0.58f, 0.32f);
    const glm::vec3 plaster(0.86f, 0.80f, 0.68f), redRoof(0.62f, 0.22f, 0.16f), blueRoof(0.30f, 0.34f, 0.48f);
    const glm::vec3 brass(0.78f, 0.60f, 0.30f);
    const int im = matId(WorldMaterial::Iron);
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    auto dome = [&](glm::vec3 c, float r, float squash, const glm::vec3& col) {
        arch::Profile p = arch::catmullRom({{r * 0.95f, -r * 0.5f}, {r, 0.0f}, {r * 0.85f, r * 0.5f}, {r * 0.5f, r * 0.85f}, {0.0f, r}}, 4);
        b.add(arch::lathe(p, 40), T(c) * S({1.0f, squash, 1.0f}), col, im);
        // riveted band
        b.add(arch::lathe({{r * 1.03f, -0.35f}, {r * 1.06f, 0.0f}, {r * 1.03f, 0.35f}}, 48, nullptr, false, false), T(c), ochre, im);
        for (int k = 0; k < 28; ++k) {
            const float a = k / 28.0f * 2.0f * kPi;
            b.add(arch::icosphere(0), T(c + glm::vec3(std::cos(a) * r * 1.06f, 0.0f, std::sin(a) * r * 1.06f)) * S(glm::vec3(0.12f)), brass, im);
        }
    };
    dome({0.0f, 2.0f, 0.0f}, 7.5f, 0.85f, rust);
    dome({0.6f, 7.5f, -0.8f}, 6.6f, 0.9f, iron);
    dome({-0.4f, 12.5f, -0.4f}, 5.4f, 0.95f, iron);
    dome({4.8f, 9.5f, 2.5f}, 3.2f, 1.0f, rust);
    dome({-5.0f, 5.0f, 2.0f}, 3.6f, 1.0f, iron);
    // the "face": two porthole eyes and a toothed hatch mouth, facing -Z
    for (float sx : {-2.2f, 2.2f}) {
        const glm::vec3 e(sx + 0.6f, 9.0f, -7.0f);
        b.add(arch::lathe({{1.15f, 0.0f}, {1.35f, 0.3f}, {1.15f, 0.55f}}, 24, nullptr, false, false), T(e) * Rx(-90.0f), brass, im);
        b.add(arch::lathe({{1.0f, 0.0f}, {0.0f, 0.15f}}, 24, nullptr, true, false), T(e + glm::vec3(0, 0, -0.25f)) * Rx(-90.0f),
              {0.95f, 0.72f, 0.4f}, matId(WorldMaterial::LampGlass), false);
    }
    b.add(arch::box({-3.4f, 2.4f, -8.0f}, {3.4f, 4.2f, -6.0f}), glm::mat4(1.0f), {0.22f, 0.20f, 0.18f}, im);
    for (int k = 0; k < 7; ++k)
        b.add(arch::box({-3.0f + k * 0.95f - 0.3f, 2.0f, -8.3f}, {-3.0f + k * 0.95f + 0.3f, 2.9f, -7.6f}), glm::mat4(1.0f), ochre, im);
    // stacked cottages with red / blue tiled roofs and shuttered windows
    const glm::vec3 houses[8] = {{-3.5f, 16.0f, 1.0f}, {2.5f, 17.0f, 1.5f}, {-1.0f, 19.5f, 2.5f}, {-6.5f, 11.0f, 3.5f},
                                 {6.5f, 13.0f, 3.0f}, {-7.0f, 7.5f, -0.5f}, {7.0f, 6.5f, -1.0f}, {0.5f, 21.5f, 0.0f}};
    for (int i = 0; i < 8; ++i) {
        const float w = 3.2f + U(rng) * 2.0f, h = 2.8f + U(rng) * 1.6f;
        const glm::mat4 M = T(houses[i]) * Ry(U(rng) * 60.0f - 30.0f) * Rz((U(rng) - 0.5f) * 10.0f);
        b.add(arch::box({-w * 0.5f, 0.0f, -w * 0.4f}, {w * 0.5f, h, w * 0.4f}), M, plaster, matId(WorldMaterial::Stucco));
        b.add(arch::hippedRoof(w + 0.6f, w * 0.8f + 0.6f, w * 0.7f, w * 0.2f), M * T({0, h, 0}), i % 3 == 2 ? blueRoof : redRoof,
              matId(WorldMaterial::Slate));
        for (float sx : {-0.25f, 0.25f}) {
            b.add(arch::box({sx * w - 0.3f, h * 0.4f, -w * 0.4f - 0.05f}, {sx * w + 0.3f, h * 0.75f, -w * 0.4f + 0.02f}), M,
                  {0.12f, 0.13f, 0.15f}, matId(WorldMaterial::Glass), false);
            b.add(arch::box({sx * w - 0.45f, h * 0.4f, -w * 0.4f - 0.07f}, {sx * w - 0.32f, h * 0.75f, -w * 0.4f}), M,
                  {0.3f, 0.45f, 0.4f}, matId(WorldMaterial::PaintedWood), false);
        }
    }
    // striped awning
    for (int k = 0; k < 8; ++k)
        b.add(arch::box({-1.6f + k * 0.4f, 0.0f, 0.0f}, {-1.2f + k * 0.4f, 0.06f, 1.6f}),
              T({-4.5f, 13.5f, -4.8f}) * Rx(25.0f), k % 2 ? glm::vec3(0.85f, 0.18f, 0.16f) : glm::vec3(0.95f, 0.92f, 0.85f),
              matId(WorldMaterial::Plain));
    // chimneys (smoke attaches to their tops)
    const glm::vec4 chims[4] = {{-3.0f, 18.0f, -1.0f, 9.0f}, {-1.0f, 20.0f, -2.0f, 11.0f}, {1.5f, 19.0f, -1.5f, 7.0f}, {3.5f, 18.5f, -0.5f, 5.5f}};
    for (const glm::vec4& c : chims) {
        b.add(arch::lathe({{0.75f, 0.0f}, {0.6f, c.w}, {0.85f, c.w + 0.3f}, {0.85f, c.w + 0.8f}, {0.6f, c.w + 0.8f}}, 14),
              T(glm::vec3(c)), iron, im);
        b.add(arch::lathe({{0.8f, 0.0f}, {0.8f, 0.25f}}, 14, nullptr, false, false), T(glm::vec3(c) + glm::vec3(0, c.w * 0.5f, 0)), ochre, im);
    }
    // lookout turret with water tank and antenna lattice
    b.add(arch::lathe({{0.7f, 0.0f}, {0.6f, 12.0f}}, 12), T({4.0f, 13.0f, 0.5f}), iron, im);
    b.add(arch::lathe({{2.0f, 0.0f}, {2.0f, 1.6f}, {1.6f, 2.0f}, {0.0f, 2.1f}}, 20), T({4.0f, 25.0f, 0.5f}), rust, im);
    b.add(arch::lathe({{2.4f, 0.0f}, {2.4f, 0.15f}}, 20, nullptr, true, true), T({4.0f, 24.6f, 0.5f}), iron, im);
    for (int k = 0; k < 6; ++k) {
        const float y = 27.0f + k * 1.1f;
        b.add(nature::tube({{4.0f, y, 0.5f}, {7.5f + k * 0.2f, y - 0.6f, 0.5f}}, {0.05f, 0.04f}, 4, true), glm::mat4(1.0f), iron, im);
    }
    b.add(nature::tube({{4.0f, 27.0f, 0.5f}, {4.0f, 34.0f, 0.5f}}, {0.1f, 0.05f}, 6, true), glm::mat4(1.0f), iron, im);
    // cannon and pipes
    b.add(nature::tube({{6.5f, 10.0f, -3.0f}, {11.0f, 10.8f, -5.0f}}, {0.7f, 0.55f}, 14, true), glm::mat4(1.0f), iron, im);
    for (int i = 0; i < 6; ++i) {
        std::vector<glm::vec3> pp;
        const float a = i * 1.05f + 0.4f;
        for (int k = 0; k <= 8; ++k) {
            const float t = k / 8.0f;
            pp.push_back({std::cos(a) * (6.5f + t * 2.5f), 1.0f + t * 6.0f + std::sin(t * kPi) * 1.5f, std::sin(a) * (6.0f + t * 2.0f)});
        }
        b.add(nature::tube(pp, std::vector<float>(pp.size(), 0.35f), 8, true), glm::mat4(1.0f), brass, matId(WorldMaterial::Bronze));
    }
    // side fins (wing-like plates at the back)
    for (float sx : {-1.0f, 1.0f})
        for (int k = 0; k < 4; ++k)
            b.add(arch::box({0.0f, -2.5f, -0.08f}, {6.0f - k, 2.5f, 0.08f}),
                  T({sx * 6.0f, 6.0f + k * 1.2f, 4.5f + k * 0.4f}) * Ry(sx > 0 ? -35.0f - k * 6.0f : 215.0f + k * 6.0f) * Rz(sx * 10.0f),
                  k % 2 ? rust : iron, im);
    // underside: pistons
    for (int k = 0; k < 5; ++k) {
        const float a = k * 1.25f;
        b.add(nature::tube({{std::cos(a) * 4.0f, -3.0f, std::sin(a) * 3.0f}, {std::cos(a) * 2.5f, 0.5f, std::sin(a) * 2.0f}}, {0.4f, 0.3f}, 10, true),
              glm::mat4(1.0f), iron, im);
    }
}

void castleLeg(MeshSink& b) {
    const glm::vec3 iron(0.22f, 0.20f, 0.18f);
    // bird-like leg: thigh forward, shin back, splayed toes
    b.add(nature::tube({{0, 0, 0}, {0, -3.0f, -1.5f}, {0, -6.0f, -1.0f}}, {1.0f, 0.8f, 0.65f}, 10, false), glm::mat4(1.0f), iron,
          matId(WorldMaterial::Iron));
    b.add(nature::tube({{0, -6.0f, -1.0f}, {0, -8.0f, 1.0f}, {0, -10.0f, 0.4f}}, {0.65f, 0.5f, 0.4f}, 10, false), glm::mat4(1.0f), iron,
          matId(WorldMaterial::Iron));
    for (int k = 0; k < 3; ++k) {
        const float a = (k - 1) * 0.6f;
        b.add(nature::tube({{0, -10.0f, 0.4f}, {std::sin(a) * 1.6f, -10.3f, 0.4f - std::cos(a) * 1.6f}}, {0.25f, 0.08f}, 6, true),
              glm::mat4(1.0f), iron, matId(WorldMaterial::Iron));
    }
    b.add(arch::icosphere(1), T({0, -6.0f, -1.0f}) * S(glm::vec3(0.8f)), iron, matId(WorldMaterial::Iron));
}

}  // namespace

// ===========================================================================
// Build
// ===========================================================================
void World::buildForestV3() {
    terrainMaterial_ = WorldMaterial::Grass;
    desc_.terrain.baseColor = {0.24f, 0.36f, 0.14f};
    grassColor_ = {0.24f, 0.42f, 0.14f};
    grassScale_ = 0.9f;
    BatchBuilder& b = builder_;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    auto H = [](float x, float z) { return forestWorldHeight(x, z); };

    // ---- species
    nature::TreeParams oak;
    oak.kind = nature::TreeKind::Oak;
    oak.height = 17.0f;
    oak.leafColor = {0.14f, 0.28f, 0.08f};
    nature::TreeParams beech = oak;
    beech.kind = nature::TreeKind::Beech;
    beech.height = 20.0f;
    beech.leafColor = {0.17f, 0.31f, 0.09f};
    beech.barkColor = {0.48f, 0.46f, 0.42f};
    nature::TreeParams birch;
    birch.kind = nature::TreeKind::Birch;
    birch.height = 16.0f;
    birch.leafColor = {0.24f, 0.38f, 0.10f};
    birch.barkColor = {0.88f, 0.86f, 0.80f};
    birch.leafiness = 1.8f;
    nature::TreeParams spruce;
    spruce.kind = nature::TreeKind::Pine;
    spruce.height = 24.0f;
    spruce.leafColor = {0.08f, 0.17f, 0.09f};
    spruce.barkColor = {0.30f, 0.22f, 0.16f};
    std::vector<ForestSpecies> species;
    std::vector<std::vector<ForestInstance>> inst;
    auto add = [&](ForestSpecies s) {
        species.push_back(std::move(s));
        inst.emplace_back();
        return static_cast<int>(species.size()) - 1;
    };
    auto tree = [&](const nature::TreeParams& p, float seed) {
        const int id = add(species2([&](MeshSink& s, int l) { nature::branchingTree(s, glm::mat4(1.0f), p, seed, l); },
                                    [&](MeshSink& s) { nature::treeFar(s, p); }));
        species.back().lodScale = 0.65f;
        return id;
    };
    const int spOak = tree(oak, 2.0f), spOak2 = tree(oak, 9.0f);
    const int spBeech = tree(beech, 4.0f);
    const int spBirch = tree(birch, 6.0f);
    const int spSpruce = tree(spruce, 8.0f), spSpruce2 = tree(spruce, 13.0f);
    const int spFern = add(species2([](MeshSink& s, int l) { nature::fern(s, glm::mat4(1.0f), 1.0f, 3.0f, l); }));
    species.back().lodScale = 0.3f;
    const int spShrub = add(species2([](MeshSink& s, int l) {
        nature::shrub(s, glm::mat4(1.0f), 1.3f, {0.18f, 0.30f, 0.11f}, {1, 1, 1}, 0.0f, 2.0f, l);
    }));
    species.back().lodScale = 0.35f;
    const glm::vec3 wild[3] = {{0.95f, 0.95f, 0.92f}, {0.98f, 0.82f, 0.2f}, {0.6f, 0.35f, 0.85f}};
    int spFlower[3];
    for (int i = 0; i < 3; ++i)
        spFlower[i] = add(species2([&](MeshSink& s, int l) { nature::flowerClump(s, glm::mat4(1.0f), wild[i], i * 5.0f, l); })),
        species.back().lodScale = 0.25f;
    auto place = [&](int sp, float x, float z, float scale, float tint = 1.0f) {
        ForestInstance fi;
        fi.posScale = {x, H(x, z) - 0.15f, z, scale};
        fi.params = {U(rng) * 6.2831f, tint, 0.85f + 0.3f * U(rng), 0.0f};
        inst[sp].push_back(fi);
    };

    // ---- forest
    for (float z = -1150.0f; z < 1150.0f; z += 7.5f)
        for (float x = -1150.0f; x < 1150.0f; x += 7.5f) {
            const float jx = x + (U(rng) - 0.5f) * 6.5f, jz = z + (U(rng) - 0.5f) * 6.5f;
            const float d = forestDensityAt(jx, jz);
            if (U(rng) > d * 0.9f) continue;
            const float h = H(jx, jz);
            const float alt = std::clamp((h - 20.0f) / 60.0f, 0.0f, 1.0f);
            float pick = U(rng);
            int sp;
            if (U(rng) < alt * 0.8f + 0.12f) sp = pick < 0.5f ? spSpruce : spSpruce2;
            else sp = pick < 0.3f ? spOak : pick < 0.5f ? spOak2 : pick < 0.8f ? spBeech : spBirch;
            place(sp, jx, jz, 0.75f + 0.55f * U(rng), 0.85f + 0.3f * U(rng));
        }
    // clearing edge: birches; undergrowth near the clearing; wildflowers in the meadow
    for (int i = 0; i < 70; ++i) {
        const float a = U(rng) * 2.0f * kPi, r = 34.0f + U(rng) * 14.0f;
        place(spBirch, std::cos(a) * r, std::sin(a) * r, 0.8f + 0.4f * U(rng));
    }
    for (float z = -160.0f; z < 160.0f; z += 1.6f)
        for (float x = -160.0f; x < 160.0f; x += 1.6f) {
            const float jx = x + (U(rng) - 0.5f) * 1.5f, jz = z + (U(rng) - 0.5f) * 1.5f;
            const float r = std::sqrt(jx * jx + jz * jz);
            const float d = forestDensityAt(jx, jz);
            if (r < 30.0f && lakeD(jx, jz) > 1.2f) {
                if (U(rng) < 0.12f) place(spFlower[static_cast<int>(U(rng) * 2.99f)], jx, jz, 0.8f + 0.5f * U(rng));
                continue;
            }
            if (d > 0.2f && U(rng) < 0.18f) place(U(rng) < 0.7f ? spFern : spShrub, jx, jz, 0.7f + 0.6f * U(rng));
        }

    // ---- boulders + fallen logs
    for (int i = 0; i < 90; ++i) {
        const float a = U(rng) * 2.0f * kPi, r = 20.0f + U(rng) * 140.0f;
        const float x = std::cos(a) * r, z = std::sin(a) * r;
        if (lakeD(x, z) < 1.05f) continue;
        const float sz = 0.6f + std::pow(U(rng), 3.0f) * 3.5f;
        const float y = H(x, z);
        b.add(nature::rock(1.0f, i * 1.3f, 3), T({x, y - sz * 0.25f, z}) * Ry(U(rng) * 360.0f) * S({sz * 1.2f, sz * 0.8f, sz}),
              {0.52f, 0.50f, 0.46f}, matId(WorldMaterial::MossyRock));
        collideCyl(x, z, sz * 0.9f, y - 1.0f, y + sz * 0.6f);
    }
    for (int i = 0; i < 25; ++i) {
        const float a = U(rng) * 2.0f * kPi, r = 36.0f + U(rng) * 110.0f;
        const float x = std::cos(a) * r, z = std::sin(a) * r;
        if (lakeD(x, z) < 1.1f) continue;
        const float yaw = U(rng) * kPi, len = 6.0f + U(rng) * 6.0f;
        const glm::vec3 d(std::cos(yaw), 0.0f, std::sin(yaw));
        const glm::vec3 p0(x, H(x, z) + 0.25f, z), p1 = p0 + d * len;
        const glm::vec3 p1g(p1.x, H(p1.x, p1.z) + 0.2f, p1.z);
        b.add(nature::tube({p0, glm::mix(p0, p1g, 0.5f) + glm::vec3(0, 0.1f, 0), p1g}, {0.38f, 0.33f, 0.25f}, 10, true), glm::mat4(1.0f),
              {0.32f, 0.26f, 0.20f}, matId(WorldMaterial::Bark));
    }

    // ---- lake + cabin + dock
    {
        MeshData lake = makeDiscMesh(1.0f, 30, 96);
        for (Vertex& v : lake.vertices) {
            v.position.x *= kLakeR.x * 1.12f;
            v.position.z *= kLakeR.y * 1.12f;
        }
        lake.computeBounds();
        addWater(lake, T({kLake.x, kLakeLevel, kLake.y}), kLakeLevel, 0.1f, {0.02f, 0.07f, 0.10f}, {0.10f, 0.30f, 0.26f}, 0.6f);
        // lily pads
        for (int i = 0; i < 60; ++i) {
            const float a = U(rng) * 2.0f * kPi, r = 0.7f + U(rng) * 0.25f;
            const glm::vec2 p = kLake + glm::vec2(std::cos(a) * kLakeR.x, std::sin(a) * kLakeR.y) * r;
            b.add(makeDiscMesh(0.35f + U(rng) * 0.25f, 2, 14), T({p.x, kLakeLevel + 0.02f, p.y}), {0.20f, 0.40f, 0.14f},
                  matId(WorldMaterial::Foliage), false);
            if (U(rng) < 0.2f)
                b.add(arch::icosphere(1), T({p.x + 0.1f, kLakeLevel + 0.08f, p.y}) * S({0.12f, 0.06f, 0.12f}), {0.98f, 0.85f, 0.9f},
                      matId(WorldMaterial::Plain), false);
        }
        // cabin on the north shore
        const glm::vec3 c(kLake.x - 10.0f, 0.0f, kLake.y + kLakeR.y + 14.0f);
        const float cy = H(c.x, c.z);
        const glm::mat4 M = T({c.x, cy, c.z}) * Ry(180.0f);
        for (int i = 0; i < 9; ++i) {  // log walls
            const float y = 0.2f + i * 0.34f;
            for (int side = 0; side < 4; ++side) {
                const float len = side % 2 ? 6.6f : 8.6f;
                const glm::mat4 W = M * Ry(side * 90.0f) * T({0.0f, y, side % 2 ? 4.0f : 3.0f});
                b.add(nature::tube({{-len * 0.5f, 0, 0}, {len * 0.5f, 0, 0}}, {0.18f, 0.18f}, 8, true), W, {0.45f, 0.33f, 0.22f},
                      matId(WorldMaterial::Wood));
            }
        }
        b.add(arch::hippedRoof(9.6f, 7.6f, 2.8f, 0.0f), M * T({0, 3.3f, 0}), {0.26f, 0.22f, 0.18f}, matId(WorldMaterial::Wood));
        b.add(arch::box({-0.7f, 0.0f, -2.6f}, {0.7f, 6.4f, -1.4f}), M * T({3.4f, 0, 0}), {0.5f, 0.48f, 0.45f}, matId(WorldMaterial::Rock));
        b.add(arch::box({-0.6f, 0.4f, 2.95f}, {0.6f, 2.4f, 3.3f}), M, {0.25f, 0.17f, 0.10f}, matId(WorldMaterial::Wood));
        b.add(arch::box({-2.6f, 1.3f, 2.95f}, {-1.4f, 2.3f, 3.3f}), M, {0.12f, 0.14f, 0.16f}, matId(WorldMaterial::Glass), false);
        b.add(arch::box({1.4f, 1.3f, 2.95f}, {2.6f, 2.3f, 3.3f}), M, {0.12f, 0.14f, 0.16f}, matId(WorldMaterial::Glass), false);
        collideBox({c.x - 4.6f, cy - 1.0f, c.z - 4.2f}, {c.x + 4.6f, cy + 5.0f, c.z + 4.2f});
        const glm::vec3 chim(glm::vec3(M * glm::vec4(3.4f, 6.4f, -2.0f, 1.0f)));
        FountainJet smoke;
        smoke.origin = chim;
        smoke.velocity = {0.3f, 1.2f, 0.0f};
        smoke.spread = 0.35f;
        smoke.size = 0.35f;
        smoke.count = 140;
        smoke.gravity = -0.15f;
        smoke.tint = {0.55f, 0.55f, 0.58f};
        smoke.opacity = 0.18f;
        jets_.push_back(smoke);
        lights_.push_back({glm::vec3(M * glm::vec4(0.0f, 1.8f, 3.6f, 1.0f)), {1.0f, 0.7f, 0.4f}, 10.0f, 10.0f, true});
        // dock + canoe
        // The dock starts where the bank comes down to deck height (so it meets the ground flush,
        // no buried planks or steps) and reaches out over the water.
        float dz0 = c.z - 3.0f;
        while (dz0 > c.z - 30.0f && forestWorldHeight(c.x, dz0) > kLakeLevel + 0.45f) dz0 -= 0.25f;
        const glm::vec3 d0(c.x, kLakeLevel + 0.45f, dz0 + 0.6f);
        for (int i = 0; i < 14; ++i) {
            const float z = d0.z - i * 0.9f;
            b.add(arch::box({d0.x - 1.2f, d0.y, z - 0.42f}, {d0.x + 1.2f, d0.y + 0.08f, z + 0.42f}), glm::mat4(1.0f),
                  {0.50f, 0.38f, 0.26f}, matId(WorldMaterial::Wood));
            collideBox({d0.x - 1.2f, d0.y - 0.5f, z - 0.45f}, {d0.x + 1.2f, d0.y + 0.08f, z + 0.45f});
        }
        collideBox({d0.x - 1.2f, d0.y - 0.5f, d0.z - 13 * 0.9f - 0.45f}, {d0.x + 1.2f, d0.y + 0.08f, d0.z + 0.45f});
        for (const auto& s : landingSteps(d0.x, d0.z + 0.45f, 1.2f, d0.y + 0.08f, 1.0f)) {
            b.add(arch::box(s.first, s.second), glm::mat4(1.0f), {0.50f, 0.38f, 0.26f}, matId(WorldMaterial::Wood));
            collideBox(s.first, s.second);
        }
        for (int i = 0; i < 4; ++i)
            for (float sx : {-1.1f, 1.1f})
                b.add(nature::tube({{d0.x + sx, kLakeLevel - 3.0f, d0.z - i * 4.0f}, {d0.x + sx, d0.y + 0.4f, d0.z - i * 4.0f}}, {0.12f, 0.12f}, 6, true),
                      glm::mat4(1.0f), {0.35f, 0.26f, 0.18f}, matId(WorldMaterial::Wood));
        arch::Profile hull = arch::catmullRom({{0.0f, -2.4f}, {0.32f, -1.4f}, {0.42f, 0.0f}, {0.32f, 1.4f}, {0.0f, 2.4f}}, 4);
        MeshData canoe = arch::lathe(hull, 16, [](float a, float, float r) { return r * (std::sin(a) < 0.0f ? 1.0f : 0.15f); }, false, false);
        for (Vertex& v : canoe.vertices) std::swap(v.position.y, v.position.z);
        canoe.computeNormals();
        b.add(canoe, T({d0.x + 3.0f, kLakeLevel + 0.15f, d0.z - 5.0f}) * Ry(15.0f), {0.62f, 0.18f, 0.12f}, matId(WorldMaterial::PaintedWood));
    }

    // ---- the castle's hill: wildflowers, rock outcrops, a thatched cottage and sheep
    {
        const int spPink = add(species2([](MeshSink& s, int l) { nature::flowerClump(s, glm::mat4(1.0f), {0.95f, 0.35f, 0.55f}, 21.0f, l); }));
        species.back().lodScale = 0.4f;
        const int spRed = add(species2([](MeshSink& s, int l) { nature::flowerClump(s, glm::mat4(1.0f), {0.9f, 0.15f, 0.12f}, 23.0f, l); }));
        species.back().lodScale = 0.4f;
        const int spSheep = add(species2([](MeshSink& s, int l) {
            s.add(arch::blob(1.0f, l == 0 ? 2 : 1, 0.12f, 3.0f, 2.0f), glm::translate(glm::mat4(1.0f), {0, 0.75f, 0}) *
                      glm::scale(glm::mat4(1.0f), {0.42f, 0.36f, 0.62f}), {0.93f, 0.91f, 0.86f}, matId(WorldMaterial::Plain));
            s.add(arch::blob(1.0f, 1, 0.05f, 2.0f, 4.0f), glm::translate(glm::mat4(1.0f), {0, 0.85f, -0.62f}) *
                      glm::scale(glm::mat4(1.0f), {0.13f, 0.15f, 0.2f}), {0.15f, 0.13f, 0.12f}, matId(WorldMaterial::Plain));
            if (l == 0)
                for (float sx : {-0.2f, 0.2f})
                    for (float sz : {-0.35f, 0.35f})
                        s.add(nature::tube({{sx, 0.0f, sz}, {sx, 0.5f, sz}}, {0.04f, 0.045f}, 4, false), glm::mat4(1.0f), {0.15f, 0.13f, 0.12f},
                              matId(WorldMaterial::Plain));
        }));
        species.back().lodScale = 0.5f;
        for (int i = 0; i < 45000; ++i) {
            const float a = U(rng) * 2.0f * kPi, r = std::sqrt(U(rng)) * 230.0f;
            const float x = kHill.x + std::cos(a) * r, z = kHill.y + std::sin(a) * r;
            // drifts of colour on the slopes facing the clearing
            const float patch = arch::fbm3(glm::vec3(x * 0.03f, 2.0f, z * 0.03f), 3);
            if (patch < 0.5f || lakeD(x, z) < 1.3f) continue;
            place(U(rng) < 0.6f ? spPink : spRed, x, z, 1.6f + 0.8f * U(rng));
        }
        for (int i = 0; i < 70; ++i) {
            const float a = U(rng) * 2.0f * kPi, r = 40.0f + U(rng) * 190.0f;
            const float x = kHill.x + std::cos(a) * r, z = kHill.y + std::sin(a) * r;
            if (lakeD(x, z) < 1.3f) continue;
            const float sz = 0.5f + std::pow(U(rng), 2.0f) * 2.5f;
            b.add(nature::rock(1.0f, i * 2.1f + 50.0f, 2), T({x, H(x, z) - sz * 0.3f, z}) * Ry(U(rng) * 360.0f) * S({sz * 1.3f, sz * 0.6f, sz}),
                  {0.62f, 0.60f, 0.55f}, matId(WorldMaterial::MossyRock));
        }
        // cottage with a thatched roof, a stone barn and a dry-stone wall on the slope
        const glm::vec3 cot(kHill.x + 95.0f, 0.0f, kHill.y + 120.0f);
        const float cy = H(cot.x, cot.z);
        const glm::mat4 M = T({cot.x, cy, cot.z}) * Ry(20.0f);
        b.add(arch::box({-5.5f, -1.0f, -3.2f}, {5.5f, 2.8f, 3.2f}), M, {0.88f, 0.85f, 0.78f}, matId(WorldMaterial::Stucco));
        b.add(arch::hippedRoof(12.6f, 8.2f, 4.2f, 2.6f), M * T({0, 2.8f, 0}), {0.72f, 0.58f, 0.34f}, matId(WorldMaterial::Hedge));
        b.add(arch::box({3.6f, 2.0f, -0.5f}, {4.4f, 7.2f, 0.5f}), M, {0.6f, 0.58f, 0.54f}, matId(WorldMaterial::Rock));
        b.add(arch::box({-0.6f, 0.0f, 3.15f}, {0.6f, 2.1f, 3.3f}), M, {0.35f, 0.24f, 0.15f}, matId(WorldMaterial::Wood));
        for (float sx : {-3.0f, 2.5f})
            b.add(arch::box({sx - 0.6f, 1.0f, 3.15f}, {sx + 0.6f, 2.0f, 3.3f}), M, {0.12f, 0.13f, 0.15f}, matId(WorldMaterial::Glass), false);
        b.add(arch::box({-14.0f, -1.0f, -3.0f}, {-8.0f, 3.5f, 3.0f}), M, {0.62f, 0.55f, 0.48f}, matId(WorldMaterial::Wood));
        b.add(arch::hippedRoof(7.0f, 7.0f, 2.5f, 0.0f), M * T({-11.0f, 3.5f, 0}), {0.45f, 0.35f, 0.25f}, matId(WorldMaterial::Wood));
        for (int k = 0; k < 40; ++k) {
            const glm::vec3 wp(glm::vec3(M * glm::vec4(-20.0f + k * 1.0f, 0.0f, 10.0f, 1.0f)));
            b.add(nature::rock(1.0f, k * 0.7f, 1), T({wp.x, H(wp.x, wp.z) + 0.2f, wp.z}) * S({0.6f, 0.45f, 0.5f}), {0.6f, 0.58f, 0.53f},
                  matId(WorldMaterial::Rock));
        }
        collideBox({cot.x - 15.0f, cy - 1.0f, cot.z - 6.0f}, {cot.x + 6.0f, cy + 4.0f, cot.z + 6.0f});
        FountainJet smoke;
        smoke.origin = glm::vec3(M * glm::vec4(4.0f, 7.4f, 0.0f, 1.0f));
        smoke.velocity = {0.4f, 1.0f, 0.0f};
        smoke.spread = 0.3f;
        smoke.size = 0.3f;
        smoke.count = 90;
        smoke.gravity = -0.12f;
        smoke.tint = {0.6f, 0.6f, 0.62f};
        smoke.opacity = 0.15f;
        jets_.push_back(smoke);
        for (int i = 0; i < 46; ++i) {
            const float a = U(rng) * 2.0f * kPi, r = std::sqrt(U(rng)) * 26.0f;
            const float x = cot.x - 30.0f + std::cos(a) * r, z = cot.z - 25.0f + std::sin(a) * r;
            place(spSheep, x, z, 0.9f + 0.2f * U(rng));
        }
    }

    // ---- the wandering castle (easter egg)
    {
        BatchBuilder body(1e6f), leg(1e6f);
        castleBody(body);
        castleLeg(leg);
        BatchData legData = leg.build();
        addAnimatedProp(body.build(), 300, {0, 8, 0}, 24.0f);
        addAnimatedProp(legData, 301, {0, -5, 0}, 9.0f);
        addAnimatedProp(legData, 302, {0, -5, 0}, 9.0f);
        const glm::vec3 tops[4] = {{-3.0f, 27.8f, -1.0f}, {-1.0f, 31.8f, -2.0f}, {1.5f, 26.8f, -1.5f}, {3.5f, 24.8f, -0.5f}};
        for (int i = 0; i < 4; ++i) {
            attachedJetLocal_.push_back(tops[i]);
            FountainJet smoke;
            smoke.velocity = {0.6f, 2.5f, 0.0f};
            smoke.spread = 0.3f;
            smoke.size = 0.7f;
            smoke.count = 110;
            smoke.gravity = -0.25f;
            smoke.tint = {0.45f, 0.45f, 0.48f};
            smoke.opacity = 0.16f;
            smoke.ring = -1.0f;  // flagged: follows the castle
            jets_.push_back(smoke);
        }
    }

    uploadForest(species, inst, 80.0f);
    for (int sp : {spOak, spOak2, spBeech, spBirch, spSpruce, spSpruce2})
        for (const ForestInstance& fi : inst[sp]) {
            const float x = fi.posScale.x, z = fi.posScale.z;
            if (x * x + z * z > 400.0f * 400.0f) continue;
            collideCyl(x, z, 0.5f * fi.posScale.w, fi.posScale.y, fi.posScale.y + 5.0f);
        }

    buildGrass(desc_.grassCount, -60.0f, 60.0f, -60.0f, 60.0f, [](float x, float z) {
        return std::sqrt(x * x + z * z) < 40.0f && lakeD(x, z) > 1.15f;
    });
    desc_.photoSpots.clear();
    desc_.photoSpots.push_back({"Clearing", {0.0f, 0.0f, 0.0f}, 0.0f});
    desc_.photoSpots.push_back({"Lake shore", {kLake.x - 10.0f, 0.0f, kLake.y + kLakeR.y + 6.0f}, 180.0f});
    desc_.photoSpots.push_back({"The castle's hill", {kHill.x + 60.0f, 0.0f, kHill.y + 170.0f}, 200.0f});
}
