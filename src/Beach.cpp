// Beach.cpp — tropical resort coast (v3): realistic instanced palms, layered rocks and a
// breakwater, a skyline of designed hotels with pool decks, overwater villas on a boardwalk,
// caustics on the sea floor, and a straw-hat pirate caravel riding at anchor (easter egg).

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
constexpr float kSea = 0.12f;

glm::mat4 T(const glm::vec3& t) { return glm::translate(glm::mat4(1.0f), t); }
glm::mat4 S(const glm::vec3& s) { return glm::scale(glm::mat4(1.0f), s); }
glm::mat4 Ry(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 1, 0}); }
glm::mat4 Rx(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {1, 0, 0}); }
glm::mat4 Rz(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 0, 1}); }

std::vector<glm::vec2> ellipse(float rx, float rz, int n, glm::vec2 c = {0, 0}) {
    std::vector<glm::vec2> o;
    for (int i = 0; i < n; ++i) {
        const float a = 2.0f * kPi * i / n;
        o.push_back(c + glm::vec2(std::cos(a) * rx, std::sin(a) * rz));
    }
    return o;
}
std::vector<glm::vec2> rect(float x0, float z0, float x1, float z1) { return {{x0, z0}, {x1, z0}, {x1, z1}, {x0, z1}}; }

MeshData rectGridB(float w, float d, int nx, int nz) {
    MeshData m;
    for (int j = 0; j <= nz; ++j)
        for (int i = 0; i <= nx; ++i)
            m.vertices.push_back({{(i / static_cast<float>(nx) - 0.5f) * w, 0.0f, (j / static_cast<float>(nz) - 0.5f) * d}, {0, 1, 0}, {0, 0}});
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nx; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i), c = a + static_cast<uint32_t>(nx + 1);
            m.indices.insert(m.indices.end(), {a, c, a + 1, a + 1, c, c + 1});
        }
    m.computeBounds();
    return m;
}

const glm::vec3 kWhite(0.95f, 0.95f, 0.93f);
const glm::vec3 kGlass(0.16f, 0.26f, 0.32f);
const glm::vec3 kTeak(0.55f, 0.38f, 0.24f);
const glm::vec3 kThatch(0.66f, 0.52f, 0.30f);

// ---------------------------------------------------------------------------
// The straw-hat caravel (an affectionate homage, built from primitives)
// ---------------------------------------------------------------------------
void caravel(MeshSink& b) {
    const glm::vec3 hullCol(0.80f, 0.60f, 0.34f), deckCol(0.52f, 0.36f, 0.22f), dark(0.30f, 0.20f, 0.12f);
    // hull: rings along the length, pointed bow (+X), rounded raised stern (-X)
    MeshData hull;
    const int nl = 40, nc = 14;
    const float L = 11.0f;
    for (int i = 0; i <= nl; ++i) {
        const float t = static_cast<float>(i) / nl;  // 0 stern, 1 bow
        const float x = -L + 2.0f * L * t;
        const float w = 3.9f * std::pow(std::max(1.0f - std::pow(std::abs(2.0f * t - 0.85f) / 1.15f, 3.0f), 0.0f), 0.55f) + 0.05f;
        const float deck = 1.6f + 1.5f * std::pow(t, 4.0f) + 1.6f * std::pow(1.0f - t, 4.0f);
        const float keel = -2.4f * (0.4f + 0.6f * std::sin(kPi * std::min(t * 1.05f, 1.0f)));
        for (int k = 0; k <= nc; ++k) {
            const float a = kPi * static_cast<float>(k) / nc;  // 0 = starboard deck edge, pi = port
            const float s = std::sin(a), c = std::cos(a);
            const glm::vec3 p(x, deck + (keel - deck) * std::pow(s, 1.4f), w * c * (0.55f + 0.45f * std::pow(s, 0.25f)));
            hull.vertices.push_back({p, glm::normalize(glm::vec3(0.0f, -s, c) + glm::vec3(1e-4f)), {t, s}});
        }
    }
    for (int i = 0; i < nl; ++i)
        for (int k = 0; k < nc; ++k) {
            const uint32_t a = static_cast<uint32_t>(i * (nc + 1) + k), c2 = a + nc + 1;
            hull.indices.insert(hull.indices.end(), {a, c2, a + 1, a + 1, c2, c2 + 1});
        }
    hull.computeNormals();
    // make normals point outward (away from the hull centerline)
    if (hull.vertices[nc / 2].normal.y > 0.0f) {
        for (Vertex& v : hull.vertices) v.normal = -v.normal;
        for (size_t t = 0; t + 2 < hull.indices.size(); t += 3) std::swap(hull.indices[t + 1], hull.indices[t + 2]);
    }
    hull.computeBounds();
    b.add(hull, glm::mat4(1.0f), hullCol, matId(WorldMaterial::PaintedWood));
    // deck planking + rails + stern cabin
    b.add(arch::box({-L + 1.0f, 1.55f, -2.9f}, {L - 2.5f, 1.65f, 2.9f}), glm::mat4(1.0f), deckCol, matId(WorldMaterial::Wood));
    for (float sz : {-1.0f, 1.0f})
        b.add(arch::box({-L + 1.0f, 1.65f, sz * 2.95f - 0.1f}, {L - 3.0f, 2.5f, sz * 2.95f + 0.1f}), glm::mat4(1.0f), dark,
              matId(WorldMaterial::Wood));
    b.add(arch::box({-L + 1.0f, 1.6f, -2.6f}, {-L + 6.0f, 4.6f, 2.6f}), glm::mat4(1.0f), {0.92f, 0.88f, 0.78f}, matId(WorldMaterial::PaintedWood));
    b.add(arch::hippedRoof(5.6f, 5.8f, 1.4f, 2.0f), T({-L + 3.5f, 4.6f, 0.0f}), {0.62f, 0.24f, 0.16f}, matId(WorldMaterial::Wood));
    for (float sz : {-2.62f, 2.62f})
        for (float x : {-L + 2.2f, -L + 4.6f})
            b.add(arch::lathe({{0.4f, 0.0f}, {0.4f, 0.06f}, {0.0f, 0.07f}}, 16), T({x, 3.3f, sz}) * Rx(sz > 0 ? 90.0f : -90.0f),
                  {1.0f, 0.75f, 0.45f}, matId(WorldMaterial::LampGlass), false);
    // mast, yard, billowing square sail, jib
    b.add(nature::tube({{0.5f, 1.6f, 0}, {0.5f, 19.0f, 0}}, {0.32f, 0.2f}, 10, true), glm::mat4(1.0f), dark, matId(WorldMaterial::Wood));
    b.add(nature::tube({{0.5f, 14.5f, -6.0f}, {0.5f, 14.5f, 6.0f}}, {0.15f, 0.15f}, 8, true), glm::mat4(1.0f), dark, matId(WorldMaterial::Wood));
    MeshData sail;
    const int su = 16, sv = 12;
    for (int j = 0; j <= sv; ++j)
        for (int i = 0; i <= su; ++i) {
            const float u = static_cast<float>(i) / su, v = static_cast<float>(j) / sv;
            const float z = -5.6f + 11.2f * u * (1.0f - 0.12f * v) + 0.67f * v;
            const float y = 14.3f - 9.5f * v;
            const float billow = 1.6f * std::sin(kPi * u) * std::sin(kPi * std::min(v * 0.95f + 0.05f, 1.0f));
            sail.vertices.push_back({{0.5f + billow, y, z}, {1, 0, 0}, {u, v}});
        }
    for (int j = 0; j < sv; ++j)
        for (int i = 0; i < su; ++i) {
            const uint32_t a = static_cast<uint32_t>(j * (su + 1) + i), c2 = a + su + 1;
            sail.indices.insert(sail.indices.end(), {a, c2, a + 1, a + 1, c2, c2 + 1});
        }
    sail.computeNormals();
    sail.computeBounds();
    b.add(sail, glm::mat4(1.0f), {0.96f, 0.94f, 0.88f}, matId(WorldMaterial::Plain));
    // bowsprit + figurehead: a friendly ram's head with curled horns
    b.add(nature::tube({{L - 2.0f, 2.4f, 0}, {L + 3.5f, 4.2f, 0}}, {0.18f, 0.08f}, 8, true), glm::mat4(1.0f), dark, matId(WorldMaterial::Wood));
    const glm::vec3 head(L + 0.4f, 3.4f, 0.0f);
    b.add(arch::blob(1.0f, 3, 0.18f, 2.2f, 4.0f), T(head) * S({0.85f, 0.75f, 0.75f}), kWhite, matId(WorldMaterial::Plain));
    b.add(arch::blob(1.0f, 2, 0.05f, 2.0f, 2.0f), T(head + glm::vec3(0.55f, -0.15f, 0)) * S({0.45f, 0.35f, 0.38f}), {0.95f, 0.9f, 0.82f},
          matId(WorldMaterial::Plain));
    for (float sz : {-1.0f, 1.0f}) {
        std::vector<glm::vec3> horn;
        std::vector<float> hr;
        for (int k = 0; k <= 24; ++k) {
            const float t = k / 24.0f, a = t * 5.2f, r = 0.55f * (1.0f - t * 0.6f);
            horn.push_back(head + glm::vec3(-0.1f + std::cos(a) * r * 0.6f, 0.35f + std::sin(a) * r, sz * (0.55f + t * 0.35f)));
            hr.push_back(0.16f * (1.0f - t * 0.7f));
        }
        b.add(nature::tube(horn, hr, 8, true), glm::mat4(1.0f), {0.85f, 0.72f, 0.45f}, matId(WorldMaterial::PaintedWood));
        b.add(arch::icosphere(1), T(head + glm::vec3(0.62f, 0.2f, sz * 0.38f)) * S(glm::vec3(0.09f)), {0.05f, 0.05f, 0.05f},
              matId(WorldMaterial::Plain));
    }
    // Jolly Roger: skull wearing a straw hat
    const glm::vec3 fp(0.5f, 19.6f, 0.0f);
    b.add(arch::box({0.0f, 0.0f, -0.02f}, {3.2f, 2.0f, 0.02f}), T(fp) * Ry(-90.0f) * T({0, 0, 0}), {0.03f, 0.03f, 0.03f}, matId(WorldMaterial::Plain));
    b.add(arch::blob(1.0f, 2, 0.04f, 2.0f, 1.0f), T(fp + glm::vec3(0.06f, 0.95f, 1.6f)) * S({0.06f, 0.42f, 0.38f}), kWhite, matId(WorldMaterial::Plain));
    b.add(arch::lathe({{0.75f, 0.0f}, {0.75f, 0.03f}, {0.38f, 0.05f}, {0.36f, 0.32f}, {0.0f, 0.36f}}, 20), T(fp + glm::vec3(0.08f, 1.28f, 1.6f)) * Rz(-90.0f) * Rx(0.0f),
          {0.95f, 0.82f, 0.30f}, matId(WorldMaterial::Plain));
    b.add(arch::lathe({{0.39f, 0.0f}, {0.39f, 0.09f}}, 20, nullptr, false, false), T(fp + glm::vec3(0.09f, 1.32f, 1.6f)) * Rz(-90.0f),
          {0.8f, 0.1f, 0.1f}, matId(WorldMaterial::Plain));
    for (float sz : {-0.25f, 0.25f})
        b.add(nature::tube({fp + glm::vec3(0.07f, 0.35f, 1.6f - sz * 2.0f), fp + glm::vec3(0.07f, 0.35f + 0.5f, 1.6f + sz * 2.0f)}, {0.05f, 0.05f}, 4, true),
              glm::mat4(1.0f), kWhite, matId(WorldMaterial::Plain));
}

}  // namespace

float beachExtraHeight(float, float) { return 0.0f; }

void World::buildBeachV3() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    BatchBuilder& b = builder_;
    auto H = [&](float x, float z) { return terrain_.heightAt(x, z); };
    causticLevel_ = kSea;
    waterShallow_ = {0.10f, 0.70f, 0.66f};
    waterDeep_ = {0.01f, 0.16f, 0.34f};

    // ---- instanced vegetation: palms (3 shapes), dune shrubs, hibiscus
    std::vector<ForestSpecies> species;
    std::vector<std::vector<ForestInstance>> inst;
    auto addSp = [&](const std::function<void(MeshSink&, int)>& fn) {
        ForestSpecies s;
        BatchBuilder b0(1e6f), b1(1e6f);
        fn(b0, 0);
        fn(b1, 1);
        s.lod0 = b0.build();
        s.lod1 = b1.build();
        species.push_back(std::move(s));
        inst.emplace_back();
        return static_cast<int>(species.size()) - 1;
    };
    int spPalm[3];
    for (int i = 0; i < 3; ++i) spPalm[i] = addSp([i](MeshSink& s, int l) { nature::palm(s, glm::mat4(1.0f), 10.0f + i * 2.0f, 0.08f + i * 0.12f, i * 7.0f, l); });
    const int spShrub = addSp([](MeshSink& s, int l) { nature::shrub(s, glm::mat4(1.0f), 1.4f, {0.20f, 0.36f, 0.12f}, {1, 1, 1}, 0.0f, 3.0f, l); });
    const int spHibiscus = addSp([](MeshSink& s, int l) {
        nature::shrub(s, glm::mat4(1.0f), 1.2f, {0.16f, 0.32f, 0.10f}, {0.92f, 0.12f, 0.20f}, 0.25f, 5.0f, l);
    });
    auto place = [&](int sp, float x, float z, float scale, float y = -1e9f) {
        ForestInstance fi;
        fi.posScale = {x, y > -1e8f ? y : H(x, z) - 0.1f, z, scale};
        fi.params = {U(rng) * 6.2831f, 0.85f + 0.3f * U(rng), 0.85f + 0.3f * U(rng), 0.0f};
        inst[sp].push_back(fi);
        if (sp <= spPalm[2]) collideCyl(x, z, 0.35f * scale, fi.posScale.y, fi.posScale.y + 6.0f);
    };
    // palms in loose groves along the whole coast
    for (int g = 0; g < 120; ++g) {
        const float gx = -680.0f + g * 11.5f + (U(rng) - 0.5f) * 8.0f;
        const float gz = 6.0f + U(rng) * 40.0f;
        if (std::abs(gx) < 6.0f || (gx > 110.0f && gx < 130.0f && gz < 14.0f)) continue;
        const int n = 1 + static_cast<int>(U(rng) * 3.5f);
        for (int k = 0; k < n; ++k)
            place(spPalm[static_cast<int>(U(rng) * 2.99f)], gx + (U(rng) - 0.5f) * 6.0f, gz + (U(rng) - 0.5f) * 6.0f, 0.75f + 0.45f * U(rng));
    }
    for (int i = 0; i < 900; ++i) {
        const float x = (U(rng) - 0.5f) * 1300.0f, z = 14.0f + U(rng) * 50.0f;
        if (H(x, z) < 1.0f) continue;
        place(U(rng) < 0.8f ? spShrub : spHibiscus, x, z, 0.6f + 0.8f * U(rng));
    }

    // ---- rocks: shore clusters, a breakwater beside the pier, headland boulders
    auto addRock = [&](float x, float z, float size, float sink) {
        const float y = H(x, z);
        b.add(nature::rock(1.0f, x * 0.37f + z, 3), T({x, y - size * sink, z}) * Ry(U(rng) * 360.0f) * S({size * 1.25f, size * 0.75f, size}),
              glm::vec3(0.62f, 0.55f, 0.46f) * (0.85f + 0.25f * U(rng)), matId(WorldMaterial::Rock));
        collideCyl(x, z, size * 1.0f, y - 2.0f, y + size * 0.6f);
    };
    for (int i = 0; i < 26; ++i) addRock(-30.0f + (U(rng) - 0.5f) * 40.0f, -12.0f + U(rng) * 14.0f, 0.5f + std::pow(U(rng), 2.0f) * 2.6f, 0.3f);
    for (int i = 0; i < 40; ++i) addRock(-12.0f + (U(rng) - 0.5f) * 3.0f, -14.0f - i * 1.6f, 1.2f + U(rng) * 1.2f, 0.45f);  // breakwater
    for (int i = 0; i < 60; ++i) {
        const float side = i % 2 ? 1.0f : -1.0f;
        addRock(side * (560.0f + U(rng) * 120.0f), -20.0f + U(rng) * 50.0f, 2.0f + U(rng) * 6.0f, 0.3f);
    }

    // ---- hotels
    auto glassLight = [](float) {};
    (void)glassLight;
    // 1) elliptical "sail" tower with cantilevered floor plates and a sky fin
    auto sailTower = [&](float cx, float cz, int floors) {
        const float gy = H(cx, cz) + 0.3f;
        const float fh = 3.3f;
        b.add(arch::prism(ellipse(24.0f, 16.0f, 40, {cx, cz}), gy - 3.0f, gy + 1.2f), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Stucco));
        collideEllipse({cx, cz}, {24.0f, 16.0f}, gy - 3.0f, gy + 1.2f);
        for (int f = 0; f < floors; ++f) {
            const float y = gy + 1.2f + f * fh;
            const float k = 1.0f - 0.25f * std::pow(static_cast<float>(f) / floors, 2.0f);
            const float rx = 15.0f * k, rz = 9.0f;
            b.add(arch::prism(ellipse(rx + 1.6f, rz + 1.6f, 48, {cx, cz}), y, y + 0.32f), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Stucco));
            b.add(arch::prism(ellipse(rx, rz, 48, {cx, cz}), y + 0.32f, y + fh), glm::mat4(1.0f), kGlass, matId(WorldMaterial::Glass));
            // glass balustrade ring (thin) + vertical fins
            for (int i = 0; i < 24; ++i) {
                const float a = 2.0f * kPi * i / 24.0f;
                const glm::vec2 p(cx + std::cos(a) * (rx + 1.5f), cz + std::sin(a) * (rz + 1.5f));
                b.add(arch::box({p.x - 0.05f, y + 0.32f, p.y - 0.05f}, {p.x + 0.05f, y + 1.3f, p.y + 0.05f}), glm::mat4(1.0f), kWhite,
                      matId(WorldMaterial::Stucco), false);
            }
        }
        const float top = gy + 1.2f + floors * fh;
        collideEllipse({cx, cz}, {16.0f, 10.0f}, gy, top);
        b.add(arch::prism(ellipse(13.0f, 9.5f, 48, {cx, cz}), top, top + 0.6f), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Stucco));
        addWater(rectGridB(14.0f, 8.0f, 28, 16), T({cx, top + 0.5f, cz}), top + 0.5f, 0.04f, {0.02f, 0.25f, 0.45f}, {0.15f, 0.7f, 0.8f}, 1.4f);
        // the sail: a curved fin rising above the roof
        std::vector<glm::vec3> fin;
        for (int i = 0; i <= 10; ++i) {
            const float t = i / 10.0f;
            fin.push_back({cx - 10.0f + t * 18.0f, top + 0.6f + std::sin(t * kPi) * 18.0f, cz + 9.0f});
        }
        b.add(nature::tube(fin, std::vector<float>(fin.size(), 0.6f), 10, true), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Stucco));
        for (int i = 0; i <= 10; ++i)
            b.add(arch::box({fin[i].x - 0.06f, top + 0.6f, cz + 8.9f}, {fin[i].x + 0.06f, fin[i].y, cz + 9.1f}), glm::mat4(1.0f), kWhite,
                  matId(WorldMaterial::Stucco), false);
        lights_.push_back({{cx, top + 4.0f, cz}, {0.6f, 0.8f, 1.0f}, 50.0f, 30.0f, true});
    };
    // 2) terraced "hanging gardens" resort stepping up from the beach
    auto terraced = [&](float cx, float cz, float w) {
        const float gy = H(cx, cz);
        const int steps = 7;
        for (int s = 0; s < steps; ++s) {
            const float z0 = cz - 14.0f + s * 4.0f, y0 = gy + s * 3.4f;
            b.add(arch::box({cx - w * 0.5f, gy - 2.0f, z0}, {cx + w * 0.5f, y0 + 3.4f, cz + 16.0f}), glm::mat4(1.0f), {0.93f, 0.90f, 0.84f},
                  matId(WorldMaterial::Stucco));
            b.add(arch::box({cx - w * 0.5f + 0.5f, y0 + 0.5f, z0 - 0.05f}, {cx + w * 0.5f - 0.5f, y0 + 2.9f, z0 + 0.02f}), glm::mat4(1.0f), kGlass,
                  matId(WorldMaterial::Glass), false);
            // planters overflowing with greenery and bougainvillea
            b.add(arch::box({cx - w * 0.5f, y0 + 3.4f, z0 - 1.2f}, {cx + w * 0.5f, y0 + 4.1f, z0 + 0.4f}), glm::mat4(1.0f), {0.85f, 0.82f, 0.76f},
                  matId(WorldMaterial::Stucco));
            for (float x = cx - w * 0.5f + 1.0f; x < cx + w * 0.5f - 0.5f; x += 1.8f)
                nature::shrub(b, T({x, y0 + 3.9f, z0 - 0.4f}), 1.1f, {0.18f, 0.34f, 0.12f}, {0.85f, 0.15f, 0.55f}, 0.3f, x + s, 1);
        }
        collideBox({cx - w * 0.5f, gy - 2.0f, cz - 14.0f}, {cx + w * 0.5f, gy + steps * 3.4f + 4.0f, cz + 16.0f});
    };
    // 3) twin towers joined by a glass sky bridge with an infinity pool on top
    auto twin = [&](float cx, float cz) {
        const float gy = H(cx, cz) + 0.2f;
        for (float sx : {-1.0f, 1.0f}) {
            const float tx = cx + sx * 13.0f;
            const int floors = 18;
            for (int f = 0; f < floors; ++f) {
                const float y = gy + f * 3.3f;
                const float twist = f * 2.0f * sx;
                const glm::mat4 M = T({tx, y, cz}) * Ry(twist);
                b.add(arch::box({-7.5f, 0.0f, -7.5f}, {7.5f, 0.3f, 7.5f}), M, kWhite, matId(WorldMaterial::Stucco));
                b.add(arch::box({-6.5f, 0.3f, -6.5f}, {6.5f, 3.3f, 6.5f}), M, kGlass, matId(WorldMaterial::Glass));
            }
            b.add(arch::box({-7.5f, 0.0f, -7.5f}, {7.5f, 0.6f, 7.5f}), T({tx, gy + floors * 3.3f, cz}) * Ry(floors * 2.0f * sx), kWhite,
                  matId(WorldMaterial::Stucco));
            collideBox({tx - 7.5f, gy - 1.0f, cz - 7.5f}, {tx + 7.5f, gy + floors * 3.3f, cz + 7.5f});
        }
        const float by = gy + 14 * 3.3f;
        b.add(arch::box({cx - 6.0f, by, cz - 4.0f}, {cx + 6.0f, by + 0.6f, cz + 4.0f}), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Stucco));
        b.add(arch::box({cx - 6.0f, by + 0.6f, cz - 4.0f}, {cx + 6.0f, by + 3.6f, cz + 4.0f}), glm::mat4(1.0f), kGlass, matId(WorldMaterial::Glass));
        b.add(arch::box({cx - 6.0f, by + 3.6f, cz - 4.2f}, {cx + 6.0f, by + 4.4f, cz + 4.2f}), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Stucco));
        addWater(rectGridB(11.6f, 7.6f, 24, 16), T({cx, by + 4.3f, cz}), by + 4.3f, 0.04f, {0.02f, 0.25f, 0.45f}, {0.15f, 0.7f, 0.8f}, 1.4f);
    };
    // pool deck in front of each hotel
    auto poolDeck = [&](float cx, float cz, float w) {
        const float gy = H(cx, cz - 22.0f) + 0.25f;
        b.add(arch::box({cx - w * 0.5f, gy - 2.0f, cz - 34.0f}, {cx + w * 0.5f, gy, cz - 12.0f}), glm::mat4(1.0f), {0.90f, 0.86f, 0.78f},
              matId(WorldMaterial::Stone));
        collideBox({cx - w * 0.5f, gy - 2.0f, cz - 34.0f}, {cx + w * 0.5f, gy, cz - 12.0f});
        const float pw = w * 0.55f;
        b.add(arch::box({cx - pw * 0.5f - 0.4f, gy - 1.4f, cz - 28.4f}, {cx + pw * 0.5f + 0.4f, gy + 0.05f, cz - 17.6f}), glm::mat4(1.0f),
              {0.70f, 0.86f, 0.90f}, matId(WorldMaterial::Stone), false);
        addWater(rectGridB(pw, 10.0f, 40, 14), T({cx, gy - 0.12f, cz - 23.0f}), gy - 0.12f, 0.03f, {0.02f, 0.30f, 0.50f}, {0.20f, 0.80f, 0.85f}, 1.6f);
        collideBox({cx - pw * 0.5f, gy - 2.0f, cz - 28.0f}, {cx + pw * 0.5f, gy + 0.3f, cz - 18.0f});
        for (float x = cx - pw * 0.5f; x <= cx + pw * 0.5f; x += 3.0f)
            for (float z : {cz - 31.0f, cz - 14.5f}) {
                b.add(arch::box({x - 0.35f, gy, z - 0.9f}, {x + 0.35f, gy + 0.35f, z + 0.9f}), glm::mat4(1.0f), kWhite, matId(WorldMaterial::Plain), false);
                place(spPalm[0], x + 1.5f, z + (z < cz - 20.0f ? -1.5f : 1.5f), 0.7f, gy);
            }
        for (float x = cx - w * 0.5f + 2.0f; x < cx + w * 0.5f; x += 10.0f) {
            lights_.push_back({{x, gy + 0.5f, cz - 23.0f}, {0.4f, 0.8f, 1.0f}, 12.0f, 9.0f, true});
        }
    };
    sailTower(-260.0f, 66.0f, 16);
    poolDeck(-260.0f, 66.0f, 60.0f);
    terraced(-90.0f, 60.0f, 70.0f);
    poolDeck(-90.0f, 60.0f, 60.0f);
    twin(80.0f, 66.0f);
    poolDeck(80.0f, 66.0f, 50.0f);
    sailTower(260.0f, 70.0f, 12);
    poolDeck(260.0f, 70.0f, 60.0f);
    terraced(420.0f, 62.0f, 60.0f);
    twin(-420.0f, 68.0f);

    // ---- overwater villas on a boardwalk
    {
        const float x0 = 150.0f, deckY = 1.15f;
        auto plank = [&](float xa, float za, float xb, float zb) {
            b.add(arch::box({xa, deckY, za}, {xb, deckY + 0.1f, zb}), glm::mat4(1.0f), kTeak, matId(WorldMaterial::Wood));
            collideBox({xa, deckY - 0.5f, za}, {xb, deckY + 0.1f, zb});
        };
        plank(x0 - 1.2f, -70.0f, x0 + 1.2f, -4.0f);
        for (const auto& s : landingSteps(x0, -4.0f, 1.2f, deckY + 0.1f, 1.0f)) {
            b.add(arch::box(s.first, s.second), glm::mat4(1.0f), kTeak, matId(WorldMaterial::Wood));
            collideBox(s.first, s.second);
        }
        plank(x0 - 40.0f, -71.2f, x0 + 40.0f, -68.8f);
        for (float z = -66.0f; z > -71.0f; z -= 100.0f) (void)z;
        for (int i = 0; i < 10; ++i) {
            const float vx = x0 - 36.0f + i * 8.0f;
            const float vz = i % 2 ? -78.0f : -62.0f;
            const float dz = vz < -70.0f ? -1.0f : 1.0f;
            plank(vx - 0.9f, std::min(vz, -70.0f), vx + 0.9f, std::max(vz, -70.0f));
            const glm::vec3 c(vx, deckY, vz + dz * 4.0f);
            b.add(arch::box({c.x - 3.6f, deckY, c.z - 3.6f}, {c.x + 3.6f, deckY + 0.12f, c.z + 3.6f}), glm::mat4(1.0f), kTeak, matId(WorldMaterial::Wood));
            b.add(arch::box({c.x - 2.6f, deckY + 0.12f, c.z - 2.4f}, {c.x + 2.6f, deckY + 3.0f, c.z + 2.4f}), glm::mat4(1.0f), {0.85f, 0.78f, 0.64f},
                  matId(WorldMaterial::Wood));
            b.add(arch::box({c.x - 2.0f, deckY + 0.7f, c.z - 2.45f * dz - 0.03f}, {c.x + 2.0f, deckY + 2.6f, c.z - 2.45f * dz + 0.03f}),
                  glm::mat4(1.0f), kGlass, matId(WorldMaterial::Glass), false);
            b.add(arch::hippedRoof(7.6f, 7.0f, 3.2f, 1.8f), T({c.x, deckY + 3.0f, c.z}), kThatch, matId(WorldMaterial::Wood));
            collideBox({c.x - 3.6f, deckY - 0.5f, c.z - 3.6f}, {c.x + 3.6f, deckY + 0.12f, c.z + 3.6f});
            collideBox({c.x - 2.6f, deckY, c.z - 2.4f}, {c.x + 2.6f, deckY + 3.0f, c.z + 2.4f});
            for (float sx : {-3.3f, 3.3f})
                for (float sz : {-3.3f, 3.3f})
                    b.add(nature::tube({{c.x + sx, -3.0f, c.z + sz}, {c.x + sx, deckY, c.z + sz}}, {0.14f, 0.14f}, 6, true), glm::mat4(1.0f),
                          {0.36f, 0.27f, 0.18f}, matId(WorldMaterial::Wood));
            lights_.push_back({{c.x, deckY + 0.8f, c.z - 3.8f * dz}, {1.0f, 0.75f, 0.45f}, 8.0f, 8.0f, true});
        }
        for (float z = -6.0f; z > -70.0f; z -= 4.0f)
            for (float sx : {-1.1f, 1.1f})
                b.add(nature::tube({{x0 + sx, -3.0f, z}, {x0 + sx, deckY, z}}, {0.12f, 0.12f}, 6, true), glm::mat4(1.0f), {0.36f, 0.27f, 0.18f},
                      matId(WorldMaterial::Wood));
    }

    // ---- easter egg: the straw-hat caravel riding at anchor
    {
        BatchBuilder ship(1e6f);
        caravel(ship);
        addAnimatedProp(ship.build(), 200, {0, 6, 0}, 22.0f);
        collideEllipse({-34.0f, -95.0f}, {14.0f, 6.0f}, -3.0f, 4.0f);
    }

    uploadForest(species, inst, 64.0f);
}
