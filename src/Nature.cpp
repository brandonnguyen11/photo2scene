#include "Nature.h"

#include "ArchKit.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace nature {

namespace {

constexpr float kPi = 3.14159265358979f;

struct Rng {
    unsigned int s;
    explicit Rng(float seed) : s(static_cast<unsigned int>(std::abs(seed) * 7919.0f) * 2654435761u + 12345u) {}
    float next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (s & 0xFFFFFF) / static_cast<float>(0x1000000);
    }
    float range(float a, float b) { return a + (b - a) * next(); }
};

glm::vec3 anyPerp(const glm::vec3& t) {
    const glm::vec3 a = std::abs(t.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
    return glm::normalize(glm::cross(t, a));
}

glm::vec3 rotateAround(const glm::vec3& v, const glm::vec3& axis, float a) {
    return glm::vec3(glm::rotate(glm::mat4(1.0f), a, axis) * glm::vec4(v, 0.0f));
}

// Leaf card (diamond) whose front face points along `n`; shading normal bent outward.
void addLeaf(MeshData& m, const glm::vec3& c, const glm::vec3& dir, const glm::vec3& side, float len, float wid,
             const glm::vec3& shadeN) {
    const glm::vec3 base = c - dir * len * 0.5f, tip = c + dir * len * 0.5f;
    const glm::vec3 l = c - side * wid * 0.5f, r = c + side * wid * 0.5f;
    const uint32_t b = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back({base, shadeN, {0.5f, 0.0f}});
    m.vertices.push_back({r, shadeN, {1.0f, 0.5f}});
    m.vertices.push_back({tip, shadeN, {0.5f, 1.0f}});
    m.vertices.push_back({l, shadeN, {0.0f, 0.5f}});
    m.indices.insert(m.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
}

struct Branch {
    glm::vec3 start, dir;
    float length, radius;
    int depth;
};

}  // namespace

MeshData tube(const std::vector<glm::vec3>& path, const std::vector<float>& radii, int segs, bool capEnd) {
    MeshData m;
    const size_t n = path.size();
    if (n < 2) return m;
    segs = std::max(segs, 3);
    std::vector<glm::vec3> T(n);
    for (size_t i = 0; i < n; ++i) {
        const glm::vec3 d = i == 0 ? path[1] - path[0] : (i == n - 1 ? path[n - 1] - path[n - 2] : path[i + 1] - path[i - 1]);
        T[i] = glm::normalize(d + glm::vec3(1e-7f));
    }
    glm::vec3 N = anyPerp(T[0]);
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) {  // parallel transport
            const glm::vec3 axis = glm::cross(T[i - 1], T[i]);
            const float s = glm::length(axis);
            if (s > 1e-6f) N = rotateAround(N, axis / s, std::asin(std::min(s, 1.0f)));
            N = glm::normalize(N - T[i] * glm::dot(N, T[i]));
        }
        const glm::vec3 B = glm::cross(T[i], N);
        for (int k = 0; k <= segs; ++k) {
            const float a = 2.0f * kPi * k / segs;
            const glm::vec3 dirv = N * std::cos(a) + B * std::sin(a);
            m.vertices.push_back({path[i] + dirv * radii[i], dirv, {static_cast<float>(k) / segs, static_cast<float>(i)}});
        }
    }
    const int cols = segs + 1;
    for (size_t i = 0; i + 1 < n; ++i)
        for (int k = 0; k < segs; ++k) {
            const uint32_t a = static_cast<uint32_t>(i * cols + k), b = a + static_cast<uint32_t>(cols);
            m.indices.insert(m.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    if (capEnd) {
        const uint32_t c = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back({path[n - 1] + T[n - 1] * radii[n - 1] * 0.5f, T[n - 1], {0.5f, 0.5f}});
        const uint32_t ring = static_cast<uint32_t>((n - 1) * cols);
        for (int k = 0; k < segs; ++k) m.indices.insert(m.indices.end(), {ring + k, ring + k + 1, c});
    }
    arch::orientTriangles(m);
    m.computeBounds();
    return m;
}

// ===========================================================================
// Branching trees
// ===========================================================================
void branchingTree(MeshSink& s, const glm::mat4& xf, const TreeParams& p, float seed, int lod) {
    Rng rng(seed + 1.0f);
    const float H = p.height;
    const int barkMat = matId(WorldMaterial::Bark), leafMat = matId(WorldMaterial::Foliage);
    MeshData wood, leaves;
    std::vector<glm::vec3> clusterCenters;

    if (p.kind == TreeKind::Pine || p.kind == TreeKind::Cypress) {
        const float r0 = H * 0.022f;
        std::vector<glm::vec3> tp;
        std::vector<float> tr;
        for (int i = 0; i <= 8; ++i) {
            const float t = i / 8.0f;
            tp.push_back({std::sin(t * 3.0f + seed) * 0.08f, t * H, std::cos(t * 2.0f + seed) * 0.08f});
            tr.push_back(r0 * (1.0f - 0.85f * t) + 0.02f);
        }
        appendMesh(wood, tube(tp, tr, lod == 0 ? 8 : 5));
        const bool cypress = p.kind == TreeKind::Cypress;
        const float crownStart = cypress ? 0.08f : 0.35f;
        const float spacing = lod == 0 ? 0.55f : 1.6f;
        for (float y = H * crownStart; y < H * 0.97f; y += spacing) {
            const float t = (y - H * crownStart) / (H * (1.0f - crownStart));
            const float len = (cypress ? H * 0.12f * (1.0f - t * 0.6f) : H * 0.28f * (1.0f - t)) + 0.3f;
            const int nb = lod == 0 ? 5 : 3;
            for (int b = 0; b < nb; ++b) {
                const float az = 2.0f * kPi * (b + rng.next() * 0.5f) / nb + y;
                const glm::vec3 d = glm::normalize(glm::vec3(std::cos(az), cypress ? 0.9f : -0.18f - 0.2f * t, std::sin(az)));
                const glm::vec3 a(0.0f, y, 0.0f), e = a + d * len;
                if (lod == 0) {
                    appendMesh(wood, tube({a, (a + e) * 0.5f, e}, {0.035f, 0.025f, 0.012f}, 3, false));
                    const glm::vec3 side = glm::normalize(glm::cross(d, glm::vec3(0, 1, 0)) + glm::vec3(1e-4f));
                    const int needles = static_cast<int>(len * 16.0f);
                    for (int k = 0; k < needles; ++k) {
                        const float u = rng.range(0.15f, 1.0f);
                        const glm::vec3 c = a + d * len * u + glm::vec3(0, rng.range(-0.08f, 0.06f), 0);
                        const glm::vec3 nd = glm::normalize(d + side * rng.range(-1.2f, 1.2f) + glm::vec3(0, rng.range(-0.3f, 0.5f), 0));
                        const glm::vec3 ns = glm::normalize(glm::cross(nd, glm::vec3(0, 1, 0)) + glm::vec3(1e-4f));
                        const glm::vec3 shadeN = glm::normalize(glm::vec3(c.x, (c.y - H * 0.6f) * 0.3f, c.z) + glm::vec3(0, 0.6f, 0));
                        addLeaf(leaves, c, nd, ns, 0.55f, 0.16f, shadeN);
                    }
                } else {
                    clusterCenters.push_back(a + d * len * 0.6f);
                }
            }
        }
        if (lod != 0) {
            // LOD1: stacked cones
            const int tiers = cypress ? 1 : 4;
            for (int i = 0; i < tiers; ++i) {
                const float y0 = H * (crownStart + (1.0f - crownStart) * i / tiers * 0.85f);
                const float r = cypress ? H * 0.12f : H * 0.26f * (1.0f - 0.2f * i);
                const float h = cypress ? H * 0.92f : H * 0.32f;
                s.add(arch::lathe(cypress ? arch::Profile{{r * 0.6f, 0.0f}, {r, h * 0.3f}, {r * 0.7f, h * 0.7f}, {0.0f, h}}
                                          : arch::Profile{{r, 0.0f}, {r * 0.8f, h * 0.15f}, {0.0f, h}},
                                  7, nullptr, true, false),
                      xf * glm::translate(glm::mat4(1.0f), {0, y0, 0}), p.leafColor, leafMat);
            }
        }
        s.add(wood, xf, p.barkColor, barkMat);
        if (!leaves.empty()) {
            leaves.computeBounds();
            s.add(leaves, xf, p.leafColor, leafMat);
        }
        return;
    }

    // ---- broadleaf: recursive limbs
    float trunkFrac = 0.38f, spread = 0.95f, limbLen = 0.48f, leafSize = 0.24f;
    int limbs = 4, twigs = 5;
    if (p.kind == TreeKind::Beech) { trunkFrac = 0.32f; spread = 0.8f; leafSize = 0.18f; limbs = 5; }
    if (p.kind == TreeKind::Birch) { trunkFrac = 0.42f; spread = 0.45f; limbLen = 0.42f; leafSize = 0.14f; limbs = 6; twigs = 4; }
    if (p.kind == TreeKind::Lime) { trunkFrac = 0.30f; spread = 0.7f; limbLen = 0.42f; leafSize = 0.2f; limbs = 5; }
    if (p.kind == TreeKind::Poplar) { trunkFrac = 0.18f; spread = 0.22f; limbLen = 0.55f; leafSize = 0.16f; limbs = 8; twigs = 4; }
    const float r0 = H * (p.kind == TreeKind::Birch ? 0.018f : 0.028f);

    std::vector<Branch> stack;
    // trunk
    {
        std::vector<glm::vec3> tp;
        std::vector<float> tr;
        const float th = H * trunkFrac + H * 0.1f;
        for (int i = 0; i <= 6; ++i) {
            const float t = i / 6.0f;
            tp.push_back({std::sin(t * 2.5f + seed) * 0.15f, t * th, std::cos(t * 2.1f + seed) * 0.12f});
            tr.push_back(r0 * (1.0f - 0.35f * t) * (i == 0 ? 1.35f : 1.0f));
        }
        appendMesh(wood, tube(tp, tr, lod == 0 ? 10 : 6));
        for (int i = 0; i < limbs; ++i) {
            const float az = 2.0f * kPi * (i + rng.range(-0.2f, 0.2f)) / limbs + seed;
            const float el = (1.0f - spread) * 1.2f + rng.range(0.1f, 0.35f);
            const glm::vec3 d = glm::normalize(glm::vec3(std::cos(az), el + 0.25f, std::sin(az)));
            const float y = th * rng.range(0.78f, 1.0f);
            stack.push_back({glm::vec3(0.0f, y, 0.0f), d, H * limbLen * rng.range(0.85f, 1.1f), r0 * 0.62f, 1});
        }
        if (p.kind == TreeKind::Poplar || p.kind == TreeKind::Birch)
            stack.push_back({glm::vec3(0, th, 0), glm::vec3(0, 1, 0), H * (1.0f - trunkFrac) * 0.9f, r0 * 0.6f, 1});
    }
    const glm::vec3 crownC(0.0f, H * (trunkFrac + (1.0f - trunkFrac) * 0.55f), 0.0f);
    const int maxDepth = lod == 0 ? 3 : 1;
    while (!stack.empty()) {
        Branch b = stack.back();
        stack.pop_back();
        // curved limb: bend upward (phototropism) or droop (birch twigs)
        std::vector<glm::vec3> bp;
        std::vector<float> br;
        glm::vec3 pos = b.start, dir = b.dir;
        const int n = lod == 0 ? 5 : 3;
        for (int i = 0; i <= n; ++i) {
            const float t = static_cast<float>(i) / n;
            bp.push_back(pos);
            br.push_back(std::max(b.radius * (1.0f - 0.75f * t), 0.006f));
            const float droop = p.kind == TreeKind::Birch && b.depth >= 2 ? -0.35f : 0.12f;
            dir = glm::normalize(dir + glm::vec3(rng.range(-0.15f, 0.15f), droop, rng.range(-0.15f, 0.15f)) * 0.5f);
            pos += dir * (b.length / n);
        }
        if (b.radius > 0.012f || lod == 0) appendMesh(wood, tube(bp, br, lod == 0 ? (b.depth == 1 ? 6 : 4) : 4, true));
        if (b.depth < maxDepth) {
            const int kids = b.depth == 1 ? twigs : 4;
            for (int k = 0; k < kids; ++k) {
                const float t = rng.range(0.35f, 0.95f);
                const int seg = std::min(static_cast<int>(t * n), n - 1);
                const glm::vec3 at = glm::mix(bp[seg], bp[seg + 1], t * n - seg);
                const glm::vec3 pd = glm::normalize(bp[seg + 1] - bp[seg]);
                glm::vec3 side = anyPerp(pd);
                side = rotateAround(side, pd, rng.range(0.0f, 2.0f * kPi));
                const glm::vec3 d = glm::normalize(pd * 0.55f + side * rng.range(0.6f, 1.0f) + glm::vec3(0, 0.15f, 0));
                stack.push_back({at, d, b.length * rng.range(0.45f, 0.62f), br[seg] * 0.6f, b.depth + 1});
            }
        } else {
            clusterCenters.push_back(pos);
            clusterCenters.push_back(glm::mix(b.start, pos, 0.6f));
        }
    }
    if (lod == 0) {
        // leaf clusters around twig tips
        const int perCluster = static_cast<int>(15 * p.leafiness);
        const float cr = H * 0.07f;
        for (const glm::vec3& cc : clusterCenters) {
            for (int k = 0; k < perCluster; ++k) {
                glm::vec3 o(rng.range(-1, 1), rng.range(-0.7f, 1), rng.range(-1, 1));
                o = cc + o * cr;
                const glm::vec3 shadeN = glm::normalize(glm::normalize(o - crownC) + glm::vec3(0, 0.35f, 0));
                glm::vec3 d = glm::normalize(glm::vec3(rng.range(-1, 1), rng.range(-0.6f, 0.4f), rng.range(-1, 1)));
                glm::vec3 side = glm::normalize(glm::cross(d, shadeN) + glm::vec3(1e-4f));
                const float ls = leafSize * 1.4f * rng.range(0.75f, 1.25f);
                addLeaf(leaves, o, d, side, ls, ls * 0.6f, shadeN);
            }
        }
    } else {
        if (p.kind == TreeKind::Poplar) {
            s.add(arch::lathe(arch::catmullRom({{0.0f, 0.0f}, {H * 0.11f, H * 0.12f}, {H * 0.12f, H * 0.45f}, {H * 0.06f, H * 0.75f}, {0.0f, H * 0.82f}}, 3), 8),
                  xf * glm::translate(glm::mat4(1.0f), {0, H * 0.16f, 0}), p.leafColor, leafMat);
            s.add(wood, xf, p.barkColor, barkMat);
            return;
        }
        // LOD1: a few soft blobs where the twig clusters are
        const size_t step = std::max<size_t>(1, clusterCenters.size() / 6);
        for (size_t i = 0; i < clusterCenters.size(); i += step) {
            const float r = H * (p.kind == TreeKind::Poplar ? 0.11f : 0.17f);
            s.add(arch::icosphere(1), xf * glm::translate(glm::mat4(1.0f), clusterCenters[i]) *
                                          glm::scale(glm::mat4(1.0f), glm::vec3(r, r * 0.85f, r)),
                  p.leafColor, leafMat);
        }
    }
    s.add(wood, xf, p.barkColor, barkMat);
    if (!leaves.empty()) {
        arch::orientTriangles(leaves);
        leaves.computeBounds();
        s.add(leaves, xf, p.leafColor, leafMat);
    }
}

void treeFar(MeshSink& s, const TreeParams& p) {
    const float H = p.height;
    const bool conifer = p.kind == TreeKind::Pine || p.kind == TreeKind::Cypress;
    const bool slim = p.kind == TreeKind::Poplar || p.kind == TreeKind::Birch;
    if (conifer) {
        s.add(arch::lathe({{H * 0.25f, 0.0f}, {0.0f, H * 0.8f}}, 5, nullptr, true, false), glm::translate(glm::mat4(1.0f), {0, H * 0.18f, 0}),
              p.leafColor, matId(WorldMaterial::Foliage));
    } else {
        const float r = H * (slim ? 0.16f : 0.3f);
        s.add(arch::icosphere(0), glm::translate(glm::mat4(1.0f), {0, H * 0.62f, 0}) * glm::scale(glm::mat4(1.0f), {r, H * (slim ? 0.42f : 0.3f), r}),
              p.leafColor, matId(WorldMaterial::Foliage));
    }
    s.add(arch::box({-H * 0.02f, 0.0f, -H * 0.02f}, {H * 0.02f, H * 0.4f, H * 0.02f}), glm::mat4(1.0f), p.barkColor, matId(WorldMaterial::Bark));
}

// ===========================================================================
// Palms
// ===========================================================================
void palm(MeshSink& s, const glm::mat4& xf, float H, float lean, float seed, int lod) {
    Rng rng(seed + 3.0f);
    const glm::vec3 barkCol(0.47f, 0.40f, 0.31f);
    const glm::vec3 leafCol(0.20f, 0.38f, 0.12f);
    const glm::vec3 deadCol(0.50f, 0.38f, 0.22f);
    // trunk: quadratic bezier with a slight S, ringed
    const glm::vec3 P0(0.0f), P1(lean * H * 0.15f, H * 0.5f, 0.0f), P2(lean * H, H, lean * H * 0.08f);
    std::vector<glm::vec3> tp;
    std::vector<float> tr;
    const int n = lod == 0 ? 48 : 8;
    for (int i = 0; i <= n; ++i) {
        const float t = static_cast<float>(i) / n;
        const glm::vec3 p = (1 - t) * (1 - t) * P0 + 2 * (1 - t) * t * P1 + t * t * P2;
        tp.push_back(p);
        float r = glm::mix(0.30f, 0.19f, std::sqrt(t)) + 0.16f * std::exp(-t * 18.0f);  // flared base
        if (lod == 0) {
            const float ring = std::fmod(t * H / 0.24f, 1.0f);
            r *= 1.0f + 0.07f * std::pow(1.0f - ring, 4.0f);
        }
        tr.push_back(r);
    }
    s.add(tube(tp, tr, lod == 0 ? 10 : 5, false), xf, barkCol, matId(WorldMaterial::Bark));
    const glm::vec3 top = P2;
    s.add(arch::icosphere(lod == 0 ? 2 : 1),
          xf * glm::translate(glm::mat4(1.0f), top + glm::vec3(0, 0.2f, 0)) * glm::scale(glm::mat4(1.0f), {0.32f, 0.55f, 0.32f}),
          {0.32f, 0.36f, 0.18f}, matId(WorldMaterial::Bark));

    MeshData fronds, dead;
    const int count = lod == 0 ? 16 : 10;
    for (int f = 0; f < count + (lod == 0 ? 3 : 0); ++f) {
        const bool isDead = f >= count;
        const float az = f * 2.39996f + seed;
        const float el = isDead ? -1.35f : glm::mix(0.75f, -0.45f, static_cast<float>(f) / count) + rng.range(-0.1f, 0.1f);
        const float L = isDead ? 2.6f : rng.range(4.0f, 5.3f);
        const glm::vec3 d(std::cos(az) * std::cos(el), std::sin(el), std::sin(az) * std::cos(el));
        const float droop = isDead ? 0.1f : 0.55f;
        const int ns = lod == 0 ? 14 : 4;
        std::vector<glm::vec3> rp;
        for (int i = 0; i <= ns; ++i) {
            const float t = static_cast<float>(i) / ns;
            rp.push_back(top + d * L * t + glm::vec3(0, -droop * L * t * t, 0));
        }
        MeshData& target = isDead ? dead : fronds;
        if (lod == 0) {
            std::vector<float> rr(rp.size());
            for (size_t i = 0; i < rr.size(); ++i) rr[i] = 0.04f * (1.0f - static_cast<float>(i) / rr.size()) + 0.008f;
            appendMesh(target, tube(rp, rr, 3, false));
        }
        // leaflets: V-shaped, longest mid-frond, drooping at the tips
        const int nl = lod == 0 ? 34 : 6;
        for (int k = 1; k <= nl; ++k) {
            const float t = 0.1f + 0.9f * static_cast<float>(k) / nl;
            const float ft = t * ns;
            const int seg = std::min(static_cast<int>(ft), ns - 1);
            const glm::vec3 c = glm::mix(rp[seg], rp[seg + 1], ft - seg);
            const glm::vec3 tang = glm::normalize(rp[seg + 1] - rp[seg]);
            glm::vec3 side = glm::normalize(glm::cross(tang, glm::vec3(0, 1, 0)) + glm::vec3(1e-4f));
            const float ll = (lod == 0 ? 0.95f : 1.3f) * std::pow(std::sin(kPi * std::min(t * 1.05f, 1.0f)), 0.6f) + 0.18f;
            for (float sd : {-1.0f, 1.0f}) {
                glm::vec3 ld = glm::normalize(side * sd * 0.85f + tang * 0.45f + glm::vec3(0, -0.35f - 0.4f * t, 0));
                const glm::vec3 a = c, b2 = c + ld * ll;
                const glm::vec3 w = glm::normalize(glm::cross(ld, glm::vec3(0, 1, 0)) + glm::vec3(1e-4f)) * (lod == 0 ? 0.045f : 0.18f);
                const glm::vec3 shadeN = glm::normalize(glm::vec3(0, 1, 0) + ld * 0.3f);
                const uint32_t base = static_cast<uint32_t>(target.vertices.size());
                target.vertices.push_back({a - w, shadeN, {0, 0}});
                target.vertices.push_back({a + w, shadeN, {1, 0}});
                target.vertices.push_back({b2 + w * 0.2f, shadeN, {1, 1}});
                target.vertices.push_back({b2 - w * 0.2f, shadeN, {0, 1}});
                target.indices.insert(target.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            }
        }
    }
    arch::orientTriangles(fronds);
    fronds.computeBounds();
    s.add(fronds, xf, leafCol * rng.range(0.85f, 1.1f), matId(WorldMaterial::Foliage));
    if (!dead.empty()) {
        arch::orientTriangles(dead);
        dead.computeBounds();
        s.add(dead, xf, deadCol, matId(WorldMaterial::Foliage));
    }
    if (lod == 0) {
        MeshData nut = arch::icosphere(1);
        for (int i = 0; i < 6; ++i) {
            const float a = i * 1.1f + seed;
            s.add(nut, xf * glm::translate(glm::mat4(1.0f), top + glm::vec3(std::cos(a) * 0.32f, -0.25f - (i % 2) * 0.12f, std::sin(a) * 0.32f)) *
                           glm::scale(glm::mat4(1.0f), glm::vec3(0.13f)),
                  {0.35f, 0.33f, 0.14f}, matId(WorldMaterial::Wood));
        }
    }
}

// ===========================================================================
// Rocks
// ===========================================================================
MeshData rock(float size, float seed, int detail, float flatten) {
    MeshData m = arch::icosphere(detail);
    const glm::vec3 off(seed * 3.1f, seed * 1.7f, seed * 2.3f);
    for (Vertex& v : m.vertices) {
        const glm::vec3 p = v.position;
        const float n = arch::fbm3(p * 1.4f + off, 5) - 0.5f;
        const float ridge = 1.0f - std::abs(arch::fbm3(p * 2.6f + off + 11.0f, 3) * 2.0f - 1.0f);
        float r = 1.0f + n * 0.7f + ridge * 0.18f;
        glm::vec3 q = p * r;
        q.y += std::sin(q.y * 9.0f + n * 4.0f) * 0.025f;  // strata
        if (q.y < -flatten) q.y = -flatten + (q.y + flatten) * 0.15f;
        v.position = q * size;
    }
    m.computeNormals();
    m.computeBounds();
    return m;
}

// ===========================================================================
// Small plants
// ===========================================================================
void fern(MeshSink& s, const glm::mat4& xf, float size, float seed, int lod) {
    Rng rng(seed + 5.0f);
    MeshData m;
    const int fronds = lod == 0 ? 9 : 5;
    for (int f = 0; f < fronds; ++f) {
        const float az = 2.0f * kPi * f / fronds + rng.range(-0.2f, 0.2f);
        const float el = rng.range(0.6f, 1.0f);
        const glm::vec3 d(std::cos(az) * std::cos(el), std::sin(el), std::sin(az) * std::cos(el));
        const float L = size * rng.range(0.8f, 1.1f);
        const int np = lod == 0 ? 14 : 3;
        for (int k = 0; k < np; ++k) {
            const float t = 0.1f + 0.9f * static_cast<float>(k) / np;
            const glm::vec3 c = d * L * t + glm::vec3(0, -L * 0.6f * t * t, 0);
            const glm::vec3 tang = glm::normalize(d + glm::vec3(0, -1.2f * t, 0));
            const glm::vec3 side = glm::normalize(glm::cross(tang, glm::vec3(0, 1, 0)) + glm::vec3(1e-4f));
            const float pl = (lod == 0 ? 0.22f : 0.5f) * size * std::sin(kPi * t);
            const glm::vec3 up = glm::normalize(glm::vec3(0, 1, 0) + tang * 0.2f);
            if (lod == 0) {
                for (float sd : {-1.0f, 1.0f})
                    addLeaf(m, c + side * sd * pl * 0.5f, side * sd, tang, pl, pl * 0.35f, up);
            } else {
                addLeaf(m, c, tang, side, L * 0.4f, pl, up);
            }
        }
    }
    arch::orientTriangles(m);
    m.computeBounds();
    s.add(m, xf, {0.17f, 0.32f, 0.10f}, matId(WorldMaterial::Foliage));
}

void flowerClump(MeshSink& s, const glm::mat4& xf, const glm::vec3& bloom, float seed, int lod) {
    Rng rng(seed + 7.0f);
    MeshData leaves, petals, hearts;
    const int stems = lod == 0 ? 7 : 4;
    for (int i = 0; i < stems; ++i) {
        const float a = rng.range(0, 2 * kPi), r = rng.range(0.0f, 0.12f);
        const float h = rng.range(0.28f, 0.5f);
        const glm::vec3 base(std::cos(a) * r, 0.0f, std::sin(a) * r);
        const glm::vec3 head = base + glm::vec3(rng.range(-0.04f, 0.04f), h, rng.range(-0.04f, 0.04f));
        if (lod == 0) {
            appendMesh(leaves, tube({base, head}, {0.006f, 0.005f}, 3, false));
            addLeaf(leaves, base + glm::vec3(0, h * 0.25f, 0) + glm::vec3(std::cos(a), 0, std::sin(a)) * 0.05f,
                    glm::normalize(glm::vec3(std::cos(a), 0.8f, std::sin(a))), glm::vec3(-std::sin(a), 0, std::cos(a)), 0.16f, 0.05f,
                    glm::vec3(0, 1, 0));
        }
        const int np = lod == 0 ? 5 : 3;
        for (int k = 0; k < np; ++k) {
            const float pa = 2.0f * kPi * k / np + a;
            const glm::vec3 pd = glm::normalize(glm::vec3(std::cos(pa), 0.55f, std::sin(pa)));
            addLeaf(petals, head + pd * 0.03f, pd, glm::vec3(-std::sin(pa), 0, std::cos(pa)), 0.07f, 0.055f,
                    glm::normalize(pd + glm::vec3(0, 1, 0)));
        }
        if (lod == 0)
            appendMesh(hearts, transformMesh(arch::icosphere(0), glm::translate(glm::mat4(1.0f), head + glm::vec3(0, 0.01f, 0)) *
                                                                      glm::scale(glm::mat4(1.0f), glm::vec3(0.015f))));
    }
    if (!leaves.empty()) {
        arch::orientTriangles(leaves);
        leaves.computeBounds();
        s.add(leaves, xf, {0.16f, 0.32f, 0.10f}, matId(WorldMaterial::Foliage));
    }
    arch::orientTriangles(petals);
    petals.computeBounds();
    s.add(petals, xf, bloom, matId(WorldMaterial::Plain));
    if (!hearts.empty()) s.add(hearts, xf, {0.95f, 0.78f, 0.2f}, matId(WorldMaterial::Plain));
}

void vine(MeshSink& s, const glm::mat4& xf, float seed, int lod) {
    Rng rng(seed + 9.0f);
    const glm::vec3 leaf(0.22f, 0.36f, 0.12f);
    if (lod != 0) {
        s.add(arch::box({-0.55f, 0.35f, -0.22f}, {0.55f, 1.3f, 0.22f}), xf, leaf, matId(WorldMaterial::Foliage));
        return;
    }
    MeshData wood, leaves, grapes;
    appendMesh(wood, tube({{0, 0, 0}, {0.05f, 0.4f, 0.02f}, {0.0f, 0.8f, 0.0f}}, {0.05f, 0.04f, 0.035f}, 5, false));
    for (float sd : {-1.0f, 1.0f})
        appendMesh(wood, tube({{0, 0.8f, 0}, {sd * 0.3f, 0.85f, 0}, {sd * 0.6f, 0.82f, 0}}, {0.03f, 0.022f, 0.015f}, 4, true));
    for (int k = 0; k < 90; ++k) {
        const glm::vec3 c(rng.range(-0.65f, 0.65f), rng.range(0.75f, 1.35f), rng.range(-0.2f, 0.2f));
        const glm::vec3 n = glm::normalize(glm::vec3(rng.range(-0.3f, 0.3f), 0.6f, c.z * 4.0f + rng.range(-0.3f, 0.3f)));
        const glm::vec3 d = glm::normalize(glm::vec3(rng.range(-1, 1), rng.range(-0.5f, 0.5f), rng.range(-1, 1)));
        addLeaf(leaves, c, d, glm::normalize(glm::cross(d, n) + glm::vec3(1e-4f)), 0.14f, 0.12f, n);
    }
    MeshData berry = arch::icosphere(0);
    for (int b = 0; b < 4; ++b) {
        const glm::vec3 bc(rng.range(-0.5f, 0.5f), 0.68f, rng.range(-0.12f, 0.12f));
        for (int i = 0; i < 10; ++i)
            appendMesh(grapes, transformMesh(berry, glm::translate(glm::mat4(1.0f), bc + glm::vec3(rng.range(-0.04f, 0.04f), -i * 0.012f,
                                                                                                    rng.range(-0.04f, 0.04f))) *
                                                        glm::scale(glm::mat4(1.0f), glm::vec3(0.022f))));
    }
    s.add(wood, xf, {0.33f, 0.24f, 0.16f}, matId(WorldMaterial::Bark));
    arch::orientTriangles(leaves);
    leaves.computeBounds();
    s.add(leaves, xf, leaf, matId(WorldMaterial::Foliage));
    s.add(grapes, xf, {0.25f, 0.10f, 0.28f}, matId(WorldMaterial::Plain));
}

void shrub(MeshSink& s, const glm::mat4& xf, float size, const glm::vec3& leafCol, const glm::vec3& bloom, float bloomAmount,
           float seed, int lod) {
    Rng rng(seed + 11.0f);
    if (lod != 0) {
        s.add(arch::blob(size * 0.55f, 1, 0.2f, 2.0f, seed), xf * glm::translate(glm::mat4(1.0f), {0, size * 0.45f, 0}), leafCol,
              matId(WorldMaterial::Foliage));
        return;
    }
    MeshData leaves, blooms;
    const glm::vec3 c(0, size * 0.45f, 0);
    for (int k = 0; k < 220; ++k) {
        glm::vec3 o(rng.range(-1, 1), rng.range(-0.8f, 1), rng.range(-1, 1));
        if (glm::length(o) > 1.0f) continue;
        o = c + o * size * 0.55f;
        const glm::vec3 n = glm::normalize(o - c + glm::vec3(0, 0.2f, 0));
        const glm::vec3 d = glm::normalize(glm::vec3(rng.range(-1, 1), rng.range(-1, 1), rng.range(-1, 1)));
        const bool isBloom = rng.next() < bloomAmount && n.y > -0.2f;
        addLeaf(isBloom ? blooms : leaves, o + n * (isBloom ? 0.03f : 0.0f), d, glm::normalize(glm::cross(d, n) + glm::vec3(1e-4f)),
                isBloom ? 0.12f : 0.16f, isBloom ? 0.12f : 0.1f, n);
    }
    arch::orientTriangles(leaves);
    leaves.computeBounds();
    s.add(leaves, xf, leafCol, matId(WorldMaterial::Foliage));
    if (!blooms.empty()) {
        arch::orientTriangles(blooms);
        blooms.computeBounds();
        s.add(blooms, xf, bloom, matId(WorldMaterial::Plain));
    }
}

}  // namespace nature
