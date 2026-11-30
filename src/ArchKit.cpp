#include "ArchKit.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <map>

namespace arch {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

glm::mat4 T(const glm::vec3& t) { return glm::translate(glm::mat4(1.0f), t); }
glm::mat4 S(const glm::vec3& s) { return glm::scale(glm::mat4(1.0f), s); }
glm::mat4 Ry(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 1, 0}); }
glm::mat4 Rx(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {1, 0, 0}); }
glm::mat4 Rz(float deg) { return glm::rotate(glm::mat4(1.0f), glm::radians(deg), {0, 0, 1}); }

float hashf(float n) {
    const float s = std::sin(n * 12.9898f + 78.233f) * 43758.5453f;
    return s - std::floor(s);
}

struct Ring {
    float r, y, nr, ny, v;
};

// Converts a profile into rings with per-ring 2D normals, splitting sharp corners.
std::vector<Ring> profileRings(const Profile& p, float creaseDeg) {
    std::vector<Ring> rings;
    const size_t n = p.size();
    if (n < 2) return rings;
    std::vector<glm::vec2> segN(n - 1, glm::vec2(1, 0));
    std::vector<float> cum(n, 0.0f);
    for (size_t i = 0; i + 1 < n; ++i) {
        const glm::vec2 d = p[i + 1] - p[i];
        const float len = glm::length(d);
        if (len > 1e-7f) segN[i] = glm::vec2(d.y, -d.x) / len;
        else if (i > 0) segN[i] = segN[i - 1];
        cum[i + 1] = cum[i] + len;
    }
    const float cosC = std::cos(glm::radians(creaseDeg));
    for (size_t i = 0; i < n; ++i) {
        if (i == 0) {
            rings.push_back({p[i].x, p[i].y, segN[0].x, segN[0].y, cum[i]});
        } else if (i == n - 1) {
            rings.push_back({p[i].x, p[i].y, segN[n - 2].x, segN[n - 2].y, cum[i]});
        } else {
            const glm::vec2 a = segN[i - 1], b = segN[i];
            if (glm::dot(a, b) < cosC) {
                rings.push_back({p[i].x, p[i].y, a.x, a.y, cum[i]});
                rings.push_back({p[i].x, p[i].y, b.x, b.y, cum[i]});
            } else {
                glm::vec2 m = a + b;
                const float l = glm::length(m);
                m = l > 1e-6f ? m / l : a;
                rings.push_back({p[i].x, p[i].y, m.x, m.y, cum[i]});
            }
        }
    }
    return rings;
}

void addFan(MeshData& m, const std::vector<glm::vec3>& pts, const glm::vec3& n) {
    if (pts.size() < 3) return;
    glm::vec3 c(0.0f);
    for (const glm::vec3& p : pts) c += p;
    c /= static_cast<float>(pts.size());
    const uint32_t base = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back({c, n, {0.5f, 0.5f}});
    for (const glm::vec3& p : pts) m.vertices.push_back({p, n, {0.0f, 0.0f}});
    const uint32_t k = static_cast<uint32_t>(pts.size());
    for (uint32_t i = 0; i < k; ++i) {
        m.indices.insert(m.indices.end(), {base, base + 1 + i, base + 1 + (i + 1) % k});
    }
}

void add(MeshSink& s, const MeshData& m, const glm::mat4& xf, const glm::vec3& col, WorldMaterial mat,
         bool shadow = true) {
    s.add(m, xf, col, matId(mat), shadow);
}

}  // namespace

// ===========================================================================
// Noise
// ===========================================================================
float noise3(const glm::vec3& p) {
    const glm::vec3 i = glm::floor(p);
    const glm::vec3 f = p - i;
    const glm::vec3 u = f * f * (3.0f - 2.0f * f);
    auto h = [](const glm::vec3& q) {
        return hashf(q.x * 1.0f + q.y * 57.0f + q.z * 113.0f);
    };
    const float a = h(i), b = h(i + glm::vec3(1, 0, 0));
    const float c = h(i + glm::vec3(0, 1, 0)), d = h(i + glm::vec3(1, 1, 0));
    const float e = h(i + glm::vec3(0, 0, 1)), f1 = h(i + glm::vec3(1, 0, 1));
    const float g = h(i + glm::vec3(0, 1, 1)), k = h(i + glm::vec3(1, 1, 1));
    const float x0 = glm::mix(glm::mix(a, b, u.x), glm::mix(c, d, u.x), u.y);
    const float x1 = glm::mix(glm::mix(e, f1, u.x), glm::mix(g, k, u.x), u.y);
    return glm::mix(x0, x1, u.z);
}

float fbm3(glm::vec3 p, int octaves) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * noise3(p);
        norm += amp;
        p = p * 2.03f + glm::vec3(1.7f, 9.2f, 3.1f);
        amp *= 0.5f;
    }
    return sum / norm;
}

// ===========================================================================
// Profile helpers
// ===========================================================================
Profile catmullRom(const std::vector<glm::vec2>& c, int samples) {
    Profile out;
    if (c.size() < 2) return c;
    samples = std::max(samples, 1);
    for (size_t i = 0; i + 1 < c.size(); ++i) {
        const glm::vec2 p0 = c[i == 0 ? 0 : i - 1];
        const glm::vec2 p1 = c[i];
        const glm::vec2 p2 = c[i + 1];
        const glm::vec2 p3 = c[std::min(i + 2, c.size() - 1)];
        for (int k = 0; k < samples; ++k) {
            const float t = static_cast<float>(k) / samples;
            const float t2 = t * t, t3 = t2 * t;
            out.push_back(0.5f * ((2.0f * p1) + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                                  (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3));
        }
    }
    out.push_back(c.back());
    return out;
}

void arc(Profile& p, glm::vec2 center, float radius, float a0Deg, float a1Deg, int steps) {
    steps = std::max(steps, 1);
    for (int i = 0; i <= steps; ++i) {
        const float a = glm::radians(a0Deg + (a1Deg - a0Deg) * static_cast<float>(i) / steps);
        p.push_back(center + radius * glm::vec2(std::cos(a), std::sin(a)));
    }
}

Profile scaled(const Profile& p, float sx, float sy) {
    Profile out = p;
    for (glm::vec2& v : out) v *= glm::vec2(sx, sy);
    return out;
}

// ===========================================================================
// Primitives
// ===========================================================================
void orientTriangles(MeshData& m) {
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        const Vertex& a = m.vertices[m.indices[t]];
        const Vertex& b = m.vertices[m.indices[t + 1]];
        const Vertex& c = m.vertices[m.indices[t + 2]];
        const glm::vec3 fn = glm::cross(b.position - a.position, c.position - a.position);
        if (glm::dot(fn, a.normal + b.normal + c.normal) < 0.0f)
            std::swap(m.indices[t + 1], m.indices[t + 2]);
    }
}

MeshData lathe(const Profile& p, int segments, const RadiusFn& fn, bool capBottom, bool capTop,
               float creaseDeg) {
    MeshData m;
    const std::vector<Ring> rings = profileRings(p, creaseDeg);
    if (rings.size() < 2) return m;
    segments = std::max(segments, 3);
    const int cols = segments + 1;
    const float vmax = std::max(rings.back().v, 1e-4f);

    for (const Ring& r : rings) {
        for (int i = 0; i <= segments; ++i) {
            const float a = kTwoPi * static_cast<float>(i) / segments;
            const float ca = std::cos(a), sa = std::sin(a);
            float rad = r.r;
            if (fn) rad = fn(a, r.y, r.r);
            m.vertices.push_back({{rad * ca, r.y, rad * sa},
                                  glm::normalize(glm::vec3(r.nr * ca, r.ny, r.nr * sa)),
                                  {static_cast<float>(i) / segments, r.v / vmax}});
        }
    }
    for (size_t j = 0; j + 1 < rings.size(); ++j) {
        for (int i = 0; i < segments; ++i) {
            const uint32_t b0 = static_cast<uint32_t>(j * cols + i);
            const uint32_t t0 = static_cast<uint32_t>((j + 1) * cols + i);
            m.indices.insert(m.indices.end(), {b0, t0, b0 + 1, b0 + 1, t0, t0 + 1});
        }
    }
    orientTriangles(m);
    if (fn) {
        m.computeNormals();
        // Weld the seam normals (column 0 and column `segments` share a position).
        for (size_t j = 0; j < rings.size(); ++j) {
            Vertex& a = m.vertices[j * cols];
            Vertex& b = m.vertices[j * cols + segments];
            const glm::vec3 n = glm::normalize(a.normal + b.normal + glm::vec3(1e-9f));
            a.normal = b.normal = n;
        }
    }

    auto cap = [&](const Ring& r, float ny) {
        if (r.r <= 1e-4f) return;
        std::vector<glm::vec3> pts;
        for (int i = 0; i < segments; ++i) {
            const float a = kTwoPi * static_cast<float>(i) / segments;
            float rad = r.r;
            if (fn) rad = fn(a, r.y, r.r);
            pts.push_back({rad * std::cos(a), r.y, rad * std::sin(a)});
        }
        const size_t first = m.indices.size();
        addFan(m, pts, {0, ny, 0});
        for (size_t t = first; t + 2 < m.indices.size(); t += 3) {
            const glm::vec3& a = m.vertices[m.indices[t]].position;
            const glm::vec3& b = m.vertices[m.indices[t + 1]].position;
            const glm::vec3& c = m.vertices[m.indices[t + 2]].position;
            if (glm::cross(b - a, c - a).y * ny < 0.0f) std::swap(m.indices[t + 1], m.indices[t + 2]);
        }
    };
    if (capBottom) cap(rings.front(), -1.0f);
    if (capTop) cap(rings.back(), 1.0f);
    m.computeBounds();
    return m;
}

MeshData sweep(const Profile& p, const std::vector<glm::vec3>& path, const glm::vec3& up,
               bool closedPath, bool caps, float creaseDeg) {
    MeshData m;
    const std::vector<Ring> rings = profileRings(p, creaseDeg);
    const size_t K = path.size();
    if (rings.size() < 2 || K < 2) return m;

    std::vector<glm::vec3> tangents(K), rights(K), ups(K);
    std::vector<float> miter(K, 1.0f), along(K, 0.0f);
    for (size_t k = 0; k < K; ++k) {
        glm::vec3 dPrev(0.0f), dNext(0.0f);
        if (k > 0) dPrev = glm::normalize(path[k] - path[k - 1]);
        else if (closedPath) dPrev = glm::normalize(path[0] - path[K - 1]);
        if (k + 1 < K) dNext = glm::normalize(path[k + 1] - path[k]);
        else if (closedPath) dNext = glm::normalize(path[0] - path[K - 1]);
        glm::vec3 t = dPrev + dNext;
        if (glm::length(t) < 1e-6f) t = glm::length(dNext) > 0 ? dNext : dPrev;
        t = glm::normalize(t);
        tangents[k] = t;
        const glm::vec3 seg = glm::length(dNext) > 0 ? dNext : dPrev;
        miter[k] = 1.0f / std::max(glm::dot(t, seg), 0.35f);
        glm::vec3 r = glm::cross(t, up);
        if (glm::length(r) < 1e-6f) r = glm::vec3(1, 0, 0);
        rights[k] = glm::normalize(r);
        ups[k] = glm::cross(rights[k], t);
        if (k > 0) along[k] = along[k - 1] + glm::length(path[k] - path[k - 1]);
    }

    const int cols = static_cast<int>(rings.size());
    for (size_t k = 0; k < K; ++k) {
        for (const Ring& r : rings) {
            Vertex v;
            v.position = path[k] + rights[k] * (r.r * miter[k]) + ups[k] * r.y;
            v.normal = glm::normalize(rights[k] * r.nr + ups[k] * r.ny);
            v.uv = {along[k], r.v};
            m.vertices.push_back(v);
        }
    }
    const size_t segs = closedPath ? K : K - 1;
    for (size_t k = 0; k < segs; ++k) {
        const size_t k1 = (k + 1) % K;
        for (int j = 0; j + 1 < cols; ++j) {
            const uint32_t a = static_cast<uint32_t>(k * cols + j);
            const uint32_t b = static_cast<uint32_t>(k1 * cols + j);
            m.indices.insert(m.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    orientTriangles(m);

    if (caps && !closedPath) {
        for (int end = 0; end < 2; ++end) {
            const size_t k = end == 0 ? 0 : K - 1;
            std::vector<glm::vec3> pts;
            glm::vec2 last(1e9f);
            for (const glm::vec2& q : p) {
                if (glm::length(q - last) < 1e-6f) continue;
                last = q;
                pts.push_back(path[k] + rights[k] * (q.x * miter[k]) + ups[k] * q.y);
            }
            const glm::vec3 n = end == 0 ? -tangents[k] : tangents[k];
            const size_t first = m.indices.size();
            addFan(m, pts, n);
            for (size_t t = first; t + 2 < m.indices.size(); t += 3) {
                const glm::vec3& a = m.vertices[m.indices[t]].position;
                const glm::vec3& b = m.vertices[m.indices[t + 1]].position;
                const glm::vec3& c = m.vertices[m.indices[t + 2]].position;
                if (glm::dot(glm::cross(b - a, c - a), n) < 0.0f)
                    std::swap(m.indices[t + 1], m.indices[t + 2]);
            }
        }
    }
    m.computeBounds();
    return m;
}

MeshData icosphere(int subdivisions) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<glm::vec3> v = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
                                {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
                                {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (glm::vec3& p : v) p = glm::normalize(p);
    std::vector<uint32_t> f = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4,
                               11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8,
                               3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> cache;
        auto mid = [&](uint32_t a, uint32_t b) {
            const auto key = std::minmax(a, b);
            auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            v.push_back(glm::normalize(v[a] + v[b]));
            const uint32_t idx = static_cast<uint32_t>(v.size() - 1);
            cache[key] = idx;
            return idx;
        };
        std::vector<uint32_t> nf;
        nf.reserve(f.size() * 4);
        for (size_t i = 0; i < f.size(); i += 3) {
            const uint32_t a = f[i], b = f[i + 1], c = f[i + 2];
            const uint32_t ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
            nf.insert(nf.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        f.swap(nf);
    }
    MeshData m;
    for (const glm::vec3& p : v)
        m.vertices.push_back({p, p, {std::atan2(p.z, p.x) / kTwoPi + 0.5f, p.y * 0.5f + 0.5f}});
    m.indices = f;
    orientTriangles(m);
    m.computeBounds();
    return m;
}

MeshData blob(float radius, int subdivisions, float noiseAmp, float noiseFreq, float seed) {
    MeshData m = icosphere(subdivisions);
    const glm::vec3 off(seed * 13.1f, seed * 7.7f, seed * 3.3f);
    for (Vertex& v : m.vertices) {
        const float n = fbm3(v.position * noiseFreq + off, 4) * 2.0f - 1.0f;
        v.position *= radius * (1.0f + noiseAmp * n);
    }
    m.computeNormals();
    m.computeBounds();
    return m;
}

MeshData polygonXY(const std::vector<glm::vec2>& outline, float z) {
    MeshData m;
    std::vector<glm::vec3> pts;
    for (const glm::vec2& p : outline) pts.push_back({p.x, p.y, z});
    addFan(m, pts, {0, 0, 1});
    for (Vertex& v : m.vertices) v.uv = {v.position.x, v.position.y};
    orientTriangles(m);
    m.computeBounds();
    return m;
}

MeshData box(const glm::vec3& mn, const glm::vec3& mx) { return makeBoxMesh(mn, mx); }

// ===========================================================================
// Profiles
// ===========================================================================
Profile balusterProfile(float h) {
    // Classic double-belly vase baluster, normalized to height 1.
    std::vector<glm::vec2> c = {{0.090f, 0.00f}, {0.092f, 0.05f}, {0.070f, 0.08f}, {0.060f, 0.10f},
                                {0.085f, 0.20f}, {0.105f, 0.32f}, {0.090f, 0.44f}, {0.055f, 0.56f},
                                {0.042f, 0.64f}, {0.050f, 0.70f}, {0.075f, 0.74f}, {0.050f, 0.78f},
                                {0.045f, 0.84f}, {0.070f, 0.90f}, {0.095f, 0.95f}, {0.095f, 1.00f}};
    return scaled(catmullRom(c, 2), h, h);
}

Profile urnProfile(float h) {
    std::vector<glm::vec2> c = {{0.16f, 0.00f}, {0.17f, 0.04f}, {0.12f, 0.08f}, {0.07f, 0.12f},
                                {0.065f, 0.18f}, {0.12f, 0.24f}, {0.22f, 0.36f}, {0.26f, 0.50f},
                                {0.24f, 0.62f}, {0.16f, 0.72f}, {0.13f, 0.78f}, {0.17f, 0.84f},
                                {0.20f, 0.87f}, {0.12f, 0.90f}, {0.06f, 0.95f}, {0.03f, 1.0f},
                                {0.0f, 1.02f}};
    return scaled(catmullRom(c, 4), h, h);
}

Profile corniceProfile(float s) {
    Profile p;
    p.push_back({0.00f, 0.00f});
    p.push_back({0.06f, 0.00f});
    p.push_back({0.06f, 0.20f});   // fascia 1
    p.push_back({0.09f, 0.20f});
    p.push_back({0.09f, 0.40f});   // fascia 2
    p.push_back({0.12f, 0.40f});
    p.push_back({0.12f, 0.56f});   // fascia 3
    arc(p, {0.12f, 0.62f}, 0.06f, -90.0f, 0.0f, 4);  // ovolo
    p.push_back({0.18f, 0.66f});
    p.push_back({0.04f, 0.68f});   // back to the frieze plane
    p.push_back({0.04f, 1.30f});   // frieze
    arc(p, {0.04f, 1.38f}, 0.08f, -90.0f, 0.0f, 4);  // bed molding
    p.push_back({0.14f, 1.40f});
    p.push_back({0.30f, 1.42f});   // dentil band face
    p.push_back({0.30f, 1.58f});
    p.push_back({0.72f, 1.62f});   // soffit
    p.push_back({0.72f, 1.88f});   // corona
    p.push_back({0.76f, 1.90f});
    // cyma recta (S curve)
    arc(p, {0.76f, 2.00f}, 0.10f, -90.0f, 0.0f, 4);
    arc(p, {0.96f, 2.00f}, 0.10f, 180.0f, 90.0f, 4);
    p.push_back({0.96f, 2.14f});
    p.push_back({0.00f, 2.14f});
    return scaled(p, s, s);
}

Profile railProfile(float w, float h) {
    // Closed, counter-clockwise: right side up, across the top, down the left side.
    const float hw = w * 0.5f;
    Profile p;
    p.push_back({hw * 0.75f, 0.0f});
    p.push_back({hw * 0.75f, h * 0.15f});
    p.push_back({hw, h * 0.25f});
    p.push_back({hw, h * 0.55f});
    arc(p, {hw * 0.75f, h * 0.55f}, hw * 0.25f, 0.0f, 90.0f, 4);
    p.push_back({hw * 0.6f, h * 0.9f});
    arc(p, {0.0f, h * 0.55f}, hw * 0.62f, 35.0f, 145.0f, 6);
    p.push_back({-hw * 0.6f, h * 0.9f});
    arc(p, {-hw * 0.75f, h * 0.55f}, hw * 0.25f, 90.0f, 180.0f, 4);
    p.push_back({-hw, h * 0.25f});
    p.push_back({-hw * 0.75f, h * 0.15f});
    p.push_back({-hw * 0.75f, 0.0f});
    p.push_back({hw * 0.75f, 0.0f});
    return p;
}

Profile roundedRectProfile(float w, float h, float radius) {
    const float hw = w * 0.5f;
    radius = std::min({radius, hw, h});
    Profile p;
    p.push_back({hw, 0.0f});
    p.push_back({hw, h - radius});
    arc(p, {hw - radius, h - radius}, radius, 0.0f, 90.0f, 4);
    arc(p, {-hw + radius, h - radius}, radius, 90.0f, 180.0f, 4);
    p.push_back({-hw, 0.0f});
    return p;
}

// ===========================================================================
// Assemblies
// ===========================================================================
namespace {

// Wall region above an arched opening: rectangle [-r, r] x [springY, topY] minus the
// half-disc of radius r centered at (0, springY). Triangulated as a radial strip.
MeshData spandrel(float r, float springY, float topY, int steps) {
    MeshData m;
    topY = std::max(topY, springY + r + 1e-3f);
    const float thetaC = std::atan2(topY - springY, r);
    std::vector<float> th;
    const int n1 = std::max(2, steps / 4), n2 = std::max(2, steps / 2);
    for (int i = 0; i < n1; ++i) th.push_back(thetaC * i / n1);
    for (int i = 0; i < n2; ++i) th.push_back(thetaC + (kPi - 2.0f * thetaC) * i / n2);
    for (int i = 0; i <= n1; ++i) th.push_back(kPi - thetaC + thetaC * i / n1);
    const glm::vec3 n(0, 0, 1);
    for (float t : th) {
        const glm::vec2 d(std::cos(t), std::sin(t));
        const glm::vec2 a = glm::vec2(0.0f, springY) + r * d;
        float tt = 1e9f;
        if (std::abs(d.x) > 1e-6f) tt = std::min(tt, r / std::abs(d.x));
        if (d.y > 1e-6f) tt = std::min(tt, (topY - springY) / d.y);
        const glm::vec2 b = glm::vec2(0.0f, springY) + tt * d;
        m.vertices.push_back({{a.x, a.y, 0.0f}, n, a});
        m.vertices.push_back({{b.x, b.y, 0.0f}, n, b});
    }
    for (size_t k = 0; k + 1 < th.size(); ++k) {
        const uint32_t a0 = static_cast<uint32_t>(2 * k), b0 = a0 + 1, a1 = a0 + 2, b1 = a0 + 3;
        m.indices.insert(m.indices.end(), {a0, b0, a1, a1, b0, b1});
    }
    orientTriangles(m);
    m.computeBounds();
    return m;
}

// Opening outline: up the right jamb, over the arch (or lintel), down the left jamb.
std::vector<glm::vec3> openingPath(float w, float sillY, float springY, bool arched, float z,
                                   int arcSteps) {
    const float r = w * 0.5f;
    std::vector<glm::vec3> path;
    path.push_back({r, sillY, z});
    if (arched) {
        for (int i = 0; i <= arcSteps; ++i) {
            const float t = kPi * i / arcSteps;
            path.push_back({r * std::cos(t), springY + r * std::sin(t), z});
        }
    } else {
        path.push_back({r, springY, z});
        path.push_back({-r, springY, z});
    }
    path.push_back({-r, sillY, z});
    return path;
}

}  // namespace

void wallPanel(MeshSink& s, const glm::mat4& xf, float bw, float bh, const glm::vec3& col, int mat,
               float th) {
    s.add(box({-bw * 0.5f, 0.0f, -th}, {bw * 0.5f, bh, 0.0f}), xf, col, mat);
}

void bay(MeshSink& s, const glm::mat4& xf, float bw, float bh, float sillY, const WindowSpec& w,
         float th) {
    const float hw = w.width * 0.5f;
    const float top = sillY + w.height;
    const float springY = w.arched ? top - hw : top;
    const int arcSteps = 20;

    // --- wall around the opening
    s.add(box({-bw * 0.5f, 0.0f, -th}, {-hw, bh, 0.0f}), xf, w.wallCol, w.wallMat);
    s.add(box({hw, 0.0f, -th}, {bw * 0.5f, bh, 0.0f}), xf, w.wallCol, w.wallMat);
    if (sillY > 0.01f) s.add(box({-hw, 0.0f, -th}, {hw, sillY, 0.0f}), xf, w.wallCol, w.wallMat);
    if (w.arched) {
        s.add(spandrel(hw, springY, bh, arcSteps * 2), xf, w.wallCol, w.wallMat);
    } else if (bh > top) {
        s.add(box({-hw, top, -th}, {hw, bh, 0.0f}), xf, w.wallCol, w.wallMat);
    }

    // --- reveal (inner faces of the opening)
    {
        Profile rp = {{0.0f, 0.0f}, {0.0f, -w.reveal}};
        MeshData rev = sweep(rp, openingPath(w.width, sillY, springY, w.arched, 0.0f, arcSteps),
                             {0, 0, 1}, false, false);
        s.add(rev, xf, w.wallCol, w.wallMat);
        s.add(box({-hw, sillY - 0.02f, -w.reveal}, {hw, sillY, 0.0f}), xf, w.frameCol, w.frameMat);
    }

    // --- glass
    {
        std::vector<glm::vec2> outline;
        outline.push_back({hw, sillY});
        if (w.arched) {
            for (int i = 0; i <= arcSteps; ++i) {
                const float t = kPi * i / arcSteps;
                outline.push_back({hw * std::cos(t), springY + hw * std::sin(t)});
            }
        } else {
            outline.push_back({hw, top});
            outline.push_back({-hw, top});
        }
        outline.push_back({-hw, sillY});
        const float zg = -w.reveal + 0.06f;
        s.add(polygonXY(outline, zg), xf, w.glassCol, matId(WorldMaterial::Glass), false);

        // muntins (white-painted window bars)
        const float mz0 = zg, mz1 = zg + 0.05f, mt = 0.028f;
        for (int k = 1; k < w.panesX; ++k) {
            const float x = -hw + w.width * k / w.panesX;
            const float ytop = w.arched ? springY + std::sqrt(std::max(hw * hw - x * x, 0.0f)) : top;
            s.add(box({x - mt, sillY, mz0}, {x + mt, ytop, mz1}), xf, w.muntinCol,
                  matId(WorldMaterial::PaintedWood), false);
        }
        for (float y = sillY + w.paneH; y < top - 0.08f; y += w.paneH) {
            float half = hw;
            if (w.arched && y > springY) {
                const float dy = y - springY;
                half = std::sqrt(std::max(hw * hw - dy * dy, 0.0f));
            }
            if (half < 0.08f) continue;
            s.add(box({-half, y - mt, mz0}, {half, y + mt, mz1}), xf, w.muntinCol,
                  matId(WorldMaterial::PaintedWood), false);
        }
        // sash frame around the glass
        Profile sash = {{0.0f, 0.0f}, {0.0f, 0.07f}, {-0.08f, 0.07f}, {-0.08f, 0.0f}};
        MeshData sm = sweep(sash, openingPath(w.width - 0.02f, sillY, springY, w.arched, zg - 0.01f, arcSteps),
                            {0, 0, 1}, false, true);
        s.add(sm, xf, w.muntinCol, matId(WorldMaterial::PaintedWood), false);
    }

    // --- molded architrave around the opening
    {
        const float f = w.frame;
        Profile fp = {{f, 0.0f},           {f, 0.035f},          {f * 0.8f, 0.07f},
                      {f * 0.55f, 0.07f},  {f * 0.45f, 0.10f},   {f * 0.15f, 0.10f},
                      {f * 0.05f, 0.13f},  {-0.03f, 0.13f},      {-0.03f, 0.0f}};
        MeshData fm = sweep(fp, openingPath(w.width, sillY, springY, w.arched, 0.0f, arcSteps),
                            {0, 0, 1}, false, true);
        s.add(fm, xf, w.frameCol, w.frameMat);
    }

    // --- keystone, sill, hood
    if (w.arched && w.keystone) {
        const float kh = w.frame * 2.2f;
        MeshData k = box({-0.5f, 0.0f, 0.0f}, {0.5f, 1.0f, 1.0f});
        for (Vertex& v : k.vertices) v.position.x *= (0.75f + 0.5f * v.position.y);  // taper
        k.computeNormals();
        s.add(k, xf * T({0.0f, top - 0.08f, 0.0f}) * S({w.frame * 1.6f, kh, 0.2f}), w.frameCol,
              w.frameMat);
    }
    s.add(box({-hw - 0.18f, sillY - 0.16f, -0.02f}, {hw + 0.18f, sillY, 0.16f}), xf, w.frameCol,
          w.frameMat);
    s.add(box({-hw - 0.12f, sillY - 0.36f, -0.02f}, {-hw + 0.05f, sillY - 0.16f, 0.10f}), xf,
          w.frameCol, w.frameMat);
    s.add(box({hw - 0.05f, sillY - 0.36f, -0.02f}, {hw + 0.12f, sillY - 0.16f, 0.10f}), xf,
          w.frameCol, w.frameMat);
    if (w.hood && !w.arched) {
        s.add(box({-hw - 0.3f, top + w.frame, -0.02f}, {hw + 0.3f, top + w.frame + 0.12f, 0.28f}),
              xf, w.frameCol, w.frameMat);
        s.add(box({-hw - 0.22f, top + w.frame + 0.12f, -0.02f}, {hw + 0.22f, top + w.frame + 0.2f, 0.2f}),
              xf, w.frameCol, w.frameMat);
    }

    // --- gilded wrought-iron balcony
    if (w.balcony) {
        const float bx = hw + 0.25f, depth = 0.55f, rh = 1.0f;
        s.add(box({-bx, sillY - 0.12f, 0.0f}, {bx, sillY, depth}), xf, w.frameCol, w.frameMat);
        const glm::vec3 iron(0.10f, 0.10f, 0.11f);
        s.add(box({-bx, sillY + rh - 0.04f, depth - 0.06f}, {bx, sillY + rh, depth}), xf, w.metalCol,
              matId(WorldMaterial::Gold));
        int nb = static_cast<int>(2.0f * bx / 0.11f);
        for (int i = 0; i <= nb; ++i) {
            const float x = -bx + 2.0f * bx * i / nb;
            s.add(box({x - 0.012f, sillY, depth - 0.045f}, {x + 0.012f, sillY + rh, depth - 0.02f}), xf,
                  iron, matId(WorldMaterial::Iron), false);
        }
        // gilded scroll medallions
        MeshData ring = sweep(roundedRectProfile(0.03f, 0.03f, 0.012f),
                              [&] {
                                  std::vector<glm::vec3> p;
                                  for (int i = 0; i <= 16; ++i) {
                                      const float t = kTwoPi * i / 16;
                                      p.push_back({0.18f * std::cos(t), 0.18f * std::sin(t), 0.0f});
                                  }
                                  return p;
                              }(),
                              {0, 0, 1}, true, false);
        for (float x = -bx + 0.35f; x < bx - 0.2f; x += 0.5f)
            s.add(ring, xf * T({x, sillY + rh * 0.5f, depth - 0.035f}), w.metalCol,
                  matId(WorldMaterial::Gold), false);
        for (float side : {-1.0f, 1.0f}) {
            for (int i = 0; i <= 4; ++i) {
                const float z = depth * i / 4;
                s.add(box({side * bx - 0.012f, sillY, z}, {side * bx + 0.012f, sillY + rh, z + 0.02f}),
                      xf, iron, matId(WorldMaterial::Iron), false);
            }
            s.add(box({side * bx - 0.02f, sillY + rh - 0.04f, 0.0f}, {side * bx + 0.02f, sillY + rh, depth}),
                  xf, w.metalCol, matId(WorldMaterial::Gold));
        }
    }
}

void column(MeshSink& s, const glm::mat4& xf, float H, float R, const glm::vec3& col, int mat,
            bool fluted, int quality) {
    const int seg = quality >= 1 ? 144 : 48;
    // plinth
    s.add(box({-1.32f * R, 0.0f, -1.32f * R}, {1.32f * R, 0.45f * R, 1.32f * R}), xf, col, mat);
    float y = 0.45f * R;
    // Attic base: torus, scotia, torus
    {
        Profile p;
        p.push_back({1.22f * R, 0.0f});
        arc(p, {1.10f * R, 0.17f * R}, 0.17f * R, -90.0f, 90.0f, 8);
        p.push_back({1.02f * R, 0.36f * R});
        arc(p, {1.10f * R, 0.44f * R}, 0.08f * R, -90.0f, -200.0f, 6);
        p.push_back({1.03f * R, 0.52f * R});
        arc(p, {1.04f * R, 0.60f * R}, 0.09f * R, -90.0f, 90.0f, 6);
        p.push_back({1.0f * R, 0.70f * R});
        s.add(lathe(p, seg / 2), xf * T({0.0f, y, 0.0f}), col, mat);
        y += 0.70f * R;
    }
    const float capH = 1.45f * R;
    const float shaftH = std::max(H - y - capH, R);
    // shaft with entasis + fluting
    {
        Profile p;
        const int rings = 14;
        for (int i = 0; i <= rings; ++i) {
            const float t = static_cast<float>(i) / rings;
            const float taper = t < 0.33f ? 1.0f : 1.0f - 0.14f * std::pow((t - 0.33f) / 0.67f, 1.4f);
            p.push_back({R * taper, shaftH * t});
        }
        RadiusFn fn = nullptr;
        if (fluted) {
            fn = [R](float a, float, float r) {
                const float u = std::fmod(a * 24.0f / kTwoPi, 1.0f) * 2.0f - 1.0f;
                const float w = 0.82f;
                const float d = std::abs(u) < w ? std::sqrt(1.0f - (u / w) * (u / w)) : 0.0f;
                return r - R * 0.045f * d;
            };
        }
        s.add(lathe(p, seg, fn, false, false), xf * T({0.0f, y, 0.0f}), col, mat);
        y += shaftH;
    }
    // astragal + Corinthian bell with acanthus rows + abacus
    {
        Profile a;
        arc(a, {0.88f * R, 0.05f * R}, 0.06f * R, -90.0f, 90.0f, 6);
        s.add(lathe(a, seg / 2, nullptr, false, false), xf * T({0.0f, y - 0.06f * R, 0.0f}), col, mat);
        Profile bell = {{0.86f * R, 0.0f}, {0.90f * R, 0.4f * R}, {1.0f * R, 0.8f * R},
                        {1.18f * R, 1.12f * R}};
        RadiusFn leaves = [R](float ang, float yy, float r) {
            const float t = yy / (1.12f * R);
            const float row1 = std::pow(std::max(0.0f, std::cos(ang * 8.0f)), 2.0f) *
                               std::max(0.0f, std::sin(std::min(t / 0.55f, 1.0f) * kPi));
            const float row2 = std::pow(std::max(0.0f, std::cos(ang * 8.0f + kPi * 0.5f)), 2.0f) *
                               std::max(0.0f, std::sin(std::clamp((t - 0.3f) / 0.6f, 0.0f, 1.0f) * kPi));
            return r + R * (0.16f * row1 + 0.14f * row2);
        };
        Profile bellS = catmullRom(bell, 5);
        s.add(lathe(bellS, seg, leaves, false, false), xf * T({0.0f, y, 0.0f}), col, mat);
        const float ab = 1.38f * R;
        s.add(box({-ab, 1.12f * R, -ab}, {ab, 1.40f * R, ab}), xf * T({0.0f, y, 0.0f}), col, mat);
        // corner volutes
        MeshData vol = icosphere(1);
        for (float sx : {-1.0f, 1.0f})
            for (float sz : {-1.0f, 1.0f})
                s.add(vol, xf * T({sx * 1.15f * R, y + 1.0f * R, sz * 1.15f * R}) * S(glm::vec3(0.2f * R)),
                      col, mat);
    }
}

void pilaster(MeshSink& s, const glm::mat4& xf, float H, float W, float D, const glm::vec3& col,
              int mat) {
    const float hw = W * 0.5f;
    s.add(box({-hw * 1.25f, 0.0f, 0.0f}, {hw * 1.25f, 0.35f, D * 1.4f}), xf, col, mat);
    s.add(box({-hw * 1.12f, 0.35f, 0.0f}, {hw * 1.12f, 0.5f, D * 1.2f}), xf, col, mat);
    s.add(box({-hw, 0.5f, 0.0f}, {hw, H - 0.7f, D}), xf, col, mat);
    // flutes (shallow vertical grooves suggested by fillets)
    const int nf = 5;
    for (int i = 0; i < nf; ++i) {
        const float x = -hw + W * (i + 0.5f) / nf;
        s.add(box({x - 0.025f, 0.9f, D}, {x + 0.025f, H - 1.0f, D + 0.03f}), xf, col, mat, false);
    }
    // capital
    s.add(box({-hw * 1.05f, H - 0.7f, 0.0f}, {hw * 1.05f, H - 0.62f, D * 1.15f}), xf, col, mat);
    MeshData leaf = blob(1.0f, 1, 0.25f, 2.0f, 3.0f);
    for (int i = 0; i < 3; ++i) {
        const float x = -hw * 0.65f + hw * 0.65f * i;
        s.add(leaf, xf * T({x, H - 0.4f, D + 0.04f}) * S({hw * 0.32f, 0.22f, 0.1f}), col, mat);
    }
    s.add(box({-hw * 1.3f, H - 0.18f, 0.0f}, {hw * 1.3f, H, D * 1.45f}), xf, col, mat);
}

void balustrade(MeshSink& s, const glm::vec3& a, const glm::vec3& b, float h, const glm::vec3& col,
                int mat, float spacing, int postEvery) {
    const glm::vec3 d = b - a;
    const float L = glm::length(glm::vec3(d.x, 0.0f, d.z));
    if (L < 0.2f) return;
    const float yaw = glm::degrees(std::atan2(-d.z, d.x));
    const glm::mat4 frame = T(a) * Ry(yaw);  // local +X runs from a to b
    const float w = 0.34f * h;
    const float plinthH = 0.14f * h, railH = 0.16f * h;
    s.add(box({0.0f, 0.0f, -w * 0.5f}, {L, plinthH, w * 0.5f}), frame, col, mat);
    // rail swept along the run (profile in the local Y/Z plane)
    s.add(sweep(railProfile(w, railH), {{0.0f, h - railH, 0.0f}, {L, h - railH, 0.0f}}, {0, 1, 0},
                false, true),
          frame, col, mat);

    const MeshData bal = lathe(balusterProfile(h - plinthH - railH), 12, nullptr, true, true);
    const int n = std::max(1, static_cast<int>(L / spacing));
    const float step = L / n;
    for (int i = 0; i <= n; ++i) {
        const float x = i * step;
        const bool post = (i % postEvery) == 0 || i == n;
        if (post) {
            const float pw = w * 0.62f;
            s.add(box({x - pw, 0.0f, -pw}, {x + pw, h - railH * 0.2f, pw}), frame, col, mat);
            s.add(box({x - pw * 1.15f, h - railH * 0.2f, -pw * 1.15f}, {x + pw * 1.15f, h + 0.02f, pw * 1.15f}),
                  frame, col, mat);
        } else {
            s.add(bal, frame * T({x, plinthH, 0.0f}), col, mat);
        }
    }
}

void entablature(MeshSink& s, const glm::mat4& xf, float x0, float x1, float scale,
                 const glm::vec3& col, int mat, bool dentils) {
    s.add(sweep(corniceProfile(scale), {{x0, 0.0f, 0.0f}, {x1, 0.0f, 0.0f}}, {0, 1, 0}, false, true),
          xf, col, mat);
    if (dentils) {
        const float dw = 0.11f * scale, gap = 0.22f * scale;
        for (float x = x0 + gap * 0.5f; x < x1 - dw; x += gap) {
            s.add(box({x, 1.42f * scale, 0.0f}, {x + dw, 1.58f * scale, 0.42f * scale}), xf, col, mat,
                  false);
        }
        // modillions (scroll brackets under the corona)
        const MeshData mod = box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        for (float x = x0 + 0.5f * scale; x < x1 - 0.3f * scale; x += 0.9f * scale) {
            s.add(mod, xf * T({x, 1.58f * scale, 0.28f * scale}) * S({0.16f * scale, 0.07f * scale, 0.44f * scale}),
                  col, mat, false);
        }
    }
}

void urn(MeshSink& s, const glm::mat4& xf, float h, const glm::vec3& col, int mat, bool flame,
         const glm::vec3& flameCol, int flameMat) {
    // square foot
    s.add(box({-0.18f * h, 0.0f, -0.18f * h}, {0.18f * h, 0.06f * h, 0.18f * h}), xf, col, mat);
    RadiusFn gadroon = [h](float a, float y, float r) {
        const float t = y / h;
        const float band = (t > 0.34f && t < 0.62f) ? std::sin((t - 0.34f) / 0.28f * kPi) : 0.0f;
        return r * (1.0f + 0.06f * band * std::cos(a * 16.0f));
    };
    s.add(lathe(urnProfile(h), 48, gadroon), xf * T({0.0f, 0.06f * h, 0.0f}), col, mat);
    for (float sx : {-1.0f, 1.0f}) {
        Profile hp;
        arc(hp, {0.0f, 0.0f}, 0.03f * h, 0.0f, 360.0f, 6);
        std::vector<glm::vec3> path;
        for (int k = 0; k <= 10; ++k) {
            const float t = k / 10.0f * 3.6f;
            path.push_back({sx * (0.2f + 0.06f * std::sin(t)) * h, (0.78f - 0.16f * t / 3.6f + 0.05f * std::cos(t)) * h, 0.0f});
        }
        s.add(sweep({{0.02f * h, -0.02f * h}, {0.02f * h, 0.02f * h}, {-0.02f * h, 0.02f * h}, {-0.02f * h, -0.02f * h}, {0.02f * h, -0.02f * h}},
                    path, {0, 0, 1}, false, true),
              xf * T({0.0f, 0.06f * h, 0.0f}), col, mat);
    }
    if (flame) {
        Profile fp = catmullRom({{0.0f, 0.0f}, {0.07f, 0.06f}, {0.09f, 0.16f}, {0.06f, 0.28f},
                                 {0.03f, 0.38f}, {0.0f, 0.46f}},
                                4);
        RadiusFn twist = [](float a, float y, float r) {
            return r * (1.0f + 0.35f * std::sin(a * 5.0f + y * 40.0f));
        };
        s.add(lathe(scaled(fp, h, h), 32, twist), xf * T({0.0f, 1.06f * h, 0.0f}), flameCol, flameMat);
    }
}

void statue(MeshSink& s, const glm::mat4& xf, float h, const glm::vec3& col, int mat, float seed,
            bool pedestal) {
    glm::mat4 base = xf;
    if (pedestal) {
        // molded pedestal: plinth, base moldings, die with a recessed panel, cornice
        const float ph = h * 0.55f, pw = 0.25f * h;
        s.add(box({-pw * 1.3f, 0.0f, -pw * 1.3f}, {pw * 1.3f, ph * 0.1f, pw * 1.3f}), xf, col, mat);
        s.add(box({-pw * 1.18f, ph * 0.1f, -pw * 1.18f}, {pw * 1.18f, ph * 0.16f, pw * 1.18f}), xf, col, mat);
        s.add(box({-pw * 1.08f, ph * 0.16f, -pw * 1.08f}, {pw * 1.08f, ph * 0.2f, pw * 1.08f}), xf, col, mat);
        s.add(box({-pw, ph * 0.2f, -pw}, {pw, ph * 0.84f, pw}), xf, col, mat);
        for (int f = 0; f < 4; ++f)
            s.add(box({-pw * 0.7f, ph * 0.3f, pw - 0.005f}, {pw * 0.7f, ph * 0.74f, pw + 0.025f}),
                  xf * Ry(f * 90.0f), col, mat, false);
        s.add(box({-pw * 1.1f, ph * 0.84f, -pw * 1.1f}, {pw * 1.1f, ph * 0.9f, pw * 1.1f}), xf, col, mat);
        s.add(box({-pw * 1.22f, ph * 0.9f, -pw * 1.22f}, {pw * 1.22f, ph, pw * 1.22f}), xf, col, mat);
        base = xf * T({0.0f, ph, 0.0f});
    }
    // ---- a classical figure in contrapposto (all sizes relative to figure height h)
    auto rnd = [seed](float k) {
        const float v = std::sin(seed * 12.9898f + k * 78.233f) * 43758.5453f;
        return v - std::floor(v);
    };
    auto tube3 = [&](std::vector<glm::vec3> pts, std::vector<float> radii, int segs) {
        MeshData m;
        // reuse sweep-free tube: chain of lathe-like cylinders via short segments
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            const glm::vec3 a = pts[i] * h, b2 = pts[i + 1] * h;
            const glm::vec3 d = b2 - a;
            const float len = glm::length(d);
            if (len < 1e-5f) continue;
            const glm::vec3 y = d / len;
            const glm::vec3 x = glm::normalize(glm::cross(std::abs(y.y) < 0.95f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0), y));
            const glm::vec3 z = glm::cross(x, y);
            glm::mat4 M(1.0f);
            M[0] = glm::vec4(x, 0.0f);
            M[1] = glm::vec4(y, 0.0f);
            M[2] = glm::vec4(z, 0.0f);
            M[3] = glm::vec4(a, 1.0f);
            Profile p = {{radii[i] * h, 0.0f}, {radii[i + 1] * h, len}};
            appendMesh(m, transformMesh(lathe(p, segs, nullptr, i == 0, true), M));
            // joint sphere
            appendMesh(m, transformMesh(icosphere(1), T(b2) * S(glm::vec3(radii[i + 1] * h))));
        }
        return m;
    };
    const bool robe = rnd(1.0f) < 0.55f;
    const float lean = (rnd(2.0f) - 0.5f) * 0.05f;
    const float side = rnd(3.0f) < 0.5f ? 1.0f : -1.0f;  // which leg carries the weight
    MeshData fig;
    // legs: weight leg straight, free leg bent forward
    for (float sx : {-1.0f, 1.0f}) {
        const bool free = sx == side;
        const glm::vec3 hip(sx * 0.055f, 0.49f, 0.0f);
        const glm::vec3 knee(sx * 0.062f, 0.265f, free ? 0.045f : 0.0f);
        const glm::vec3 ankle(sx * 0.07f, 0.04f, free ? -0.01f : 0.0f);
        appendMesh(fig, tube3({hip, knee, ankle}, {0.05f, 0.036f, 0.022f}, 10));
        appendMesh(fig, transformMesh(blob(1.0f, 1, 0.05f, 2.0f, sx), T(ankle * h + glm::vec3(0, -0.02f * h, 0.04f * h)) *
                                                                    S(glm::vec3(0.028f, 0.018f, 0.07f) * h)));
    }
    // torso (flattened front-to-back), shoulders, neck
    {
        Profile tp = catmullRom({{0.082f, 0.47f}, {0.088f, 0.52f}, {0.07f, 0.6f}, {0.086f, 0.70f}, {0.098f, 0.77f},
                                 {0.07f, 0.81f}, {0.03f, 0.83f}, {0.026f, 0.86f}},
                                3);
        MeshData torso = lathe(scaled(tp, h, h), 20, nullptr, true, true);
        appendMesh(fig, transformMesh(torso, T({lean * h, 0.0f, 0.0f}) * S({1.0f, 1.0f, 0.68f})));
    }
    // head with hair
    const glm::vec3 headC(lean * 0.5f, 0.905f, 0.005f);
    appendMesh(fig, transformMesh(blob(1.0f, 2, 0.04f, 2.5f, seed), T(headC * h) * S(glm::vec3(0.048f, 0.06f, 0.055f) * h)));
    appendMesh(fig, transformMesh(blob(1.0f, 2, 0.25f, 5.0f, seed + 3.0f),
                                  T((headC + glm::vec3(0, 0.022f, -0.012f)) * h) * S(glm::vec3(0.054f, 0.05f, 0.056f) * h)));
    // arms: one raised (torch / laurel / staff), one lowered holding the drapery
    {
        const float up = 0.35f + rnd(4.0f) * 0.5f;
        const glm::vec3 sh1(side * 0.105f, 0.785f, 0.0f), sh2(-side * 0.105f, 0.785f, 0.0f);
        const glm::vec3 el1 = sh1 + glm::vec3(side * 0.07f, 0.06f * up, 0.05f);
        const glm::vec3 wr1 = el1 + glm::vec3(side * 0.03f, 0.13f * up + 0.02f, 0.04f);
        const glm::vec3 el2 = sh2 + glm::vec3(-side * 0.035f, -0.14f, 0.02f);
        const glm::vec3 wr2 = el2 + glm::vec3(side * 0.01f, -0.12f, 0.06f);
        appendMesh(fig, tube3({sh1, el1, wr1}, {0.03f, 0.024f, 0.017f}, 8));
        appendMesh(fig, tube3({sh2, el2, wr2}, {0.03f, 0.024f, 0.017f}, 8));
        appendMesh(fig, transformMesh(blob(1.0f, 1, 0.1f, 2.0f, seed), T(wr1 * h) * S(glm::vec3(0.022f, 0.03f, 0.02f) * h)));
        appendMesh(fig, transformMesh(blob(1.0f, 1, 0.1f, 2.0f, seed + 1.0f), T(wr2 * h) * S(glm::vec3(0.022f, 0.03f, 0.02f) * h)));
        const float attr = rnd(5.0f);
        if (attr < 0.35f) {  // staff / spear
            appendMesh(fig, tube3({wr1 + glm::vec3(0, -0.45f, 0), wr1 + glm::vec3(0, 0.25f, 0)}, {0.008f, 0.008f}, 6));
        } else if (attr < 0.65f) {  // torch
            appendMesh(fig, tube3({wr1 + glm::vec3(0, -0.06f, 0), wr1 + glm::vec3(0, 0.1f, 0)}, {0.01f, 0.018f}, 6));
            appendMesh(fig, transformMesh(blob(1.0f, 1, 0.4f, 3.0f, seed), T((wr1 + glm::vec3(0, 0.14f, 0)) * h) * S(glm::vec3(0.03f, 0.05f, 0.03f) * h)));
        } else {  // laurel wreath held high
            std::vector<glm::vec3> ring;
            for (int k = 0; k <= 12; ++k) {
                const float a = k / 12.0f * 6.2831853f;
                ring.push_back(wr1 + glm::vec3(std::cos(a) * 0.04f, 0.05f + std::sin(a) * 0.04f, 0.0f));
            }
            appendMesh(fig, tube3(ring, std::vector<float>(ring.size(), 0.007f), 5));
        }
    }
    // drapery: a long robe with folds, or a cloak falling from one shoulder
    if (robe) {
        Profile rp = catmullRom({{0.10f, 0.03f}, {0.115f, 0.12f}, {0.105f, 0.3f}, {0.095f, 0.45f}, {0.08f, 0.6f}, {0.0f, 0.62f}}, 3);
        const float sd = seed;
        RadiusFn folds = [sd, h](float a, float y, float r) {
            const float t = y / h;
            return r * (1.0f + 0.07f * std::sin(a * 9.0f + t * 6.0f + sd) * (0.65f - t) + 0.04f * std::sin(a * 23.0f + sd));
        };
        MeshData rm = lathe(scaled(rp, h, h), 36, folds, false, false);
        appendMesh(fig, transformMesh(rm, S({1.0f, 1.0f, 0.8f})));
    } else {
        std::vector<glm::vec3> cloak = {{-side * 0.09f, 0.78f, -0.03f}, {-side * 0.07f, 0.6f, -0.06f}, {-side * 0.02f, 0.42f, -0.07f},
                                        {side * 0.05f, 0.3f, -0.05f}};
        appendMesh(fig, tube3(cloak, {0.04f, 0.05f, 0.055f, 0.03f}, 10));
        Profile lp = {{0.09f, 0.4f}, {0.088f, 0.5f}, {0.0f, 0.52f}};
        appendMesh(fig, lathe(scaled(lp, h, h), 20, nullptr, false, false));
    }
    s.add(fig, base, col, mat);
}

glm::vec3 lampPost(MeshSink& s, const glm::mat4& xf, float h) {
    const glm::vec3 iron(0.08f, 0.09f, 0.08f);
    const glm::vec3 gold(0.85f, 0.67f, 0.32f);
    std::vector<glm::vec2> c = {{0.16f, 0.0f}, {0.16f, 0.12f}, {0.11f, 0.2f}, {0.07f, 0.3f},
                                {0.055f, 0.6f}, {0.045f, 1.0f}, {0.04f, h - 0.95f},
                                {0.07f, h - 0.85f}, {0.09f, h - 0.78f}, {0.0f, h - 0.75f}};
    Profile post;
    post.push_back({0.2f, 0.0f});
    post.push_back({0.2f, 0.12f});
    for (size_t i = 1; i < c.size(); ++i) post.push_back(c[i]);
    s.add(lathe(post, 24), xf, iron, matId(WorldMaterial::Iron));
    // lantern: hexagonal glass with an iron cage and roof
    const float y0 = h - 0.75f;
    Profile glass = {{0.13f, 0.0f}, {0.19f, 0.45f}, {0.0f, 0.46f}};
    s.add(lathe(glass, 6, nullptr, true, false), xf * T({0.0f, y0, 0.0f}), {1.0f, 0.86f, 0.62f},
          matId(WorldMaterial::LampGlass), false);
    Profile roof = {{0.23f, 0.0f}, {0.21f, 0.05f}, {0.08f, 0.22f}, {0.03f, 0.3f}, {0.0f, 0.31f}};
    s.add(lathe(roof, 6), xf * T({0.0f, y0 + 0.45f, 0.0f}), iron, matId(WorldMaterial::Iron));
    for (int i = 0; i < 6; ++i) {
        const float a = kTwoPi * (i + 0.5f) / 6.0f;
        const glm::mat4 m = xf * T({0.0f, y0, 0.0f}) * glm::rotate(glm::mat4(1.0f), -a, {0, 1, 0}) *
                            T({0.155f, 0.0f, 0.0f}) * Rz(7.5f);
        s.add(box({-0.012f, 0.0f, -0.012f}, {0.012f, 0.46f, 0.012f}), m, iron, matId(WorldMaterial::Iron));
    }
    s.add(icosphere(1), xf * T({0.0f, y0 + 0.82f, 0.0f}) * S(glm::vec3(0.06f)), gold,
          matId(WorldMaterial::Gold));
    return glm::vec3(xf * glm::vec4(0.0f, y0 + 0.23f, 0.0f, 1.0f));
}

void tree(MeshSink& s, const glm::vec3& base, float height, float spread, float seed,
          const glm::vec3& leafCol, const glm::vec3& barkCol, bool clipped) {
    const float trunkH = height * (clipped ? 0.38f : 0.45f);
    const float tr = 0.06f * height * 0.35f + 0.08f;
    Profile tp = {{tr * 1.5f, 0.0f}, {tr * 1.1f, 0.3f}, {tr, trunkH * 0.5f}, {tr * 0.75f, trunkH + 0.6f}};
    const float sd = seed;
    RadiusFn gnarl = [sd](float a, float y, float r) {
        return r * (1.0f + 0.12f * std::sin(a * 3.0f + y * 1.7f + sd) + 0.06f * std::sin(a * 7.0f + sd));
    };
    s.add(lathe(tp, 12, gnarl), T(base), barkCol, matId(WorldMaterial::Bark));
    // branches
    for (int i = 0; i < 4; ++i) {
        const float a = seed * 3.0f + i * 1.7f;
        Profile bp = {{tr * 0.55f, 0.0f}, {tr * 0.25f, height * 0.3f}};
        s.add(lathe(bp, 6, nullptr, false, true),
              T(base + glm::vec3(0.0f, trunkH * (0.7f + 0.1f * i), 0.0f)) *
                  glm::rotate(glm::mat4(1.0f), a, {0, 1, 0}) * Rz(35.0f + 10.0f * i),
              barkCol, matId(WorldMaterial::Bark));
    }
    // canopy
    const int blobs = clipped ? 5 : 7;
    const glm::vec3 c0 = base + glm::vec3(0.0f, trunkH + (height - trunkH) * 0.5f, 0.0f);
    for (int i = 0; i < blobs; ++i) {
        const float h1 = hashf(seed * 17.0f + i * 3.1f), h2 = hashf(seed * 5.0f + i * 7.3f);
        const float h3 = hashf(seed * 11.0f + i * 1.9f);
        const float ang = kTwoPi * (i / static_cast<float>(blobs) + h1 * 0.3f);
        const float rr = i == 0 ? 0.0f : spread * (0.45f + 0.25f * h2);
        glm::vec3 off(std::cos(ang) * rr, (h3 - 0.35f) * (height - trunkH) * 0.45f, std::sin(ang) * rr);
        if (i == 0) off.y = (height - trunkH) * 0.12f;
        const float br = spread * (i == 0 ? 0.85f : 0.55f + 0.2f * h3);
        MeshData b = blob(1.0f, 2, clipped ? 0.12f : 0.28f, 1.6f, seed * 10.0f + i);
        glm::vec3 sc(br, br * (clipped ? 1.0f : 0.82f), br);
        s.add(b, T(c0 + off) * S(sc), leafCol * (0.88f + 0.24f * h2), matId(WorldMaterial::Foliage));
    }
}

void hedge(MeshSink& s, const std::vector<glm::vec3>& path, float width, float height,
           const glm::vec3& col, int mat, bool closed) {
    s.add(sweep(roundedRectProfile(width, height, std::min(width, height) * 0.35f), path, {0, 1, 0},
                closed, true),
          glm::mat4(1.0f), col, mat);
}

void topiaryCone(MeshSink& s, const glm::mat4& xf, float h, float r, const glm::vec3& col, int tiers) {
    if (tiers <= 0) {
        std::vector<glm::vec2> c = {{r, 0.0f}, {r * 0.98f, h * 0.1f}, {r * 0.7f, h * 0.45f},
                                    {r * 0.3f, h * 0.82f}, {0.0f, h}};
        s.add(lathe(catmullRom(c, 5), 40), xf, col, matId(WorldMaterial::Hedge));
        return;
    }
    // Stacked tiers (Versailles "pyramids" with separated layers)
    float y = 0.0f;
    for (int i = 0; i < tiers; ++i) {
        const float t = static_cast<float>(i) / tiers;
        const float tr = r * (1.0f - 0.75f * t);
        const float th = h / tiers;
        Profile p = catmullRom({{tr * 0.55f, 0.0f}, {tr, th * 0.25f}, {tr * 0.85f, th * 0.65f},
                                {tr * 0.45f, th * 0.95f}, {0.0f, th}},
                               4);
        s.add(lathe(p, 32), xf * T({0.0f, y, 0.0f}), col, matId(WorldMaterial::Hedge));
        y += th * 0.82f;
    }
    s.add(icosphere(2), xf * T({0.0f, y + r * 0.12f, 0.0f}) * S(glm::vec3(r * 0.22f)), col,
          matId(WorldMaterial::Hedge));
}

void topiaryBall(MeshSink& s, const glm::mat4& xf, float stemH, float r, const glm::vec3& col,
                 const glm::vec3& potCol) {
    Profile pot = catmullRom({{0.22f, 0.0f}, {0.26f, 0.05f}, {0.3f, 0.35f}, {0.34f, 0.45f}, {0.3f, 0.48f}}, 3);
    s.add(lathe(pot, 24, nullptr, true, true), xf, potCol, matId(WorldMaterial::Terracotta));
    s.add(lathe(Profile{{0.04f, 0.0f}, {0.03f, stemH}}, 8), xf * T({0.0f, 0.45f, 0.0f}),
          {0.32f, 0.22f, 0.14f}, matId(WorldMaterial::Bark));
    s.add(blob(r, 3, 0.04f, 3.0f, xf[3][0] + xf[3][2]), xf * T({0.0f, 0.45f + stemH + r * 0.8f, 0.0f}),
          col, matId(WorldMaterial::Hedge));
}

void orangeTreeBox(MeshSink& s, const glm::mat4& xf, float seed) {
    // "Caisse de Versailles": green-painted planter with cast-iron corner posts + ball finials.
    const glm::vec3 green(0.16f, 0.30f, 0.22f);
    const glm::vec3 iron(0.09f, 0.10f, 0.10f);
    const float w = 0.55f, h = 0.95f;
    s.add(box({-w, 0.05f, -w}, {w, h, w}), xf, green, matId(WorldMaterial::PaintedWood));
    for (float sx : {-1.0f, 1.0f})
        for (float sz : {-1.0f, 1.0f}) {
            s.add(box({sx * w - 0.06f, 0.0f, sz * w - 0.06f}, {sx * w + 0.06f, h + 0.05f, sz * w + 0.06f}), xf,
                  iron, matId(WorldMaterial::Iron));
            s.add(icosphere(1), xf * T({sx * w, h + 0.12f, sz * w}) * S(glm::vec3(0.08f)), iron,
                  matId(WorldMaterial::Iron));
        }
    s.add(box({-w * 0.95f, h - 0.02f, -w * 0.95f}, {w * 0.95f, h, w * 0.95f}), xf, {0.24f, 0.18f, 0.12f},
          matId(WorldMaterial::Gravel));
    s.add(lathe(Profile{{0.07f, 0.0f}, {0.05f, 1.1f}}, 8), xf * T({0.0f, h, 0.0f}), {0.30f, 0.22f, 0.14f},
          matId(WorldMaterial::Bark));
    s.add(blob(0.75f, 3, 0.1f, 2.5f, seed), xf * T({0.0f, h + 1.65f, 0.0f}), {0.20f, 0.36f, 0.14f},
          matId(WorldMaterial::Foliage));
    // oranges
    MeshData fruit = icosphere(1);
    for (int i = 0; i < 9; ++i) {
        const float a = seed * 3.0f + i * 2.4f;
        const float yy = 0.2f * std::sin(i * 1.3f + seed);
        s.add(fruit,
              xf * T({std::cos(a) * 0.7f, h + 1.65f + yy, std::sin(a) * 0.7f}) * S(glm::vec3(0.055f)),
              {0.95f, 0.45f, 0.06f}, matId(WorldMaterial::Plain), false);
    }
}

MeshData hippedRoof(float w, float d, float h, float inset) {
    MeshData m;
    const float hw = w * 0.5f, hd = d * 0.5f;
    inset = std::min(inset, hw);
    const glm::vec3 a(-hw, 0, -hd), b(hw, 0, -hd), c(hw, 0, hd), e(-hw, 0, hd);
    const glm::vec3 r0(-hw + inset, h, 0), r1(hw - inset, h, 0);
    auto tri = [&](glm::vec3 p0, glm::vec3 p1, glm::vec3 p2) {
        const glm::vec3 n = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        for (const glm::vec3& p : {p0, p1, p2}) m.vertices.push_back({p, n, {p.x, p.z + p.y}});
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2});
    };
    tri(e, c, r1); tri(e, r1, r0);   // +Z slope
    tri(b, a, r0); tri(b, r0, r1);   // -Z slope
    tri(c, b, r1);                    // +X hip
    tri(a, e, r0);                    // -X hip
    for (Vertex& v : m.vertices) (void)v;
    // outward normals: every face should point away from the footprint center
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        Vertex& v0 = m.vertices[m.indices[t]];
        Vertex& v1 = m.vertices[m.indices[t + 1]];
        Vertex& v2 = m.vertices[m.indices[t + 2]];
        const glm::vec3 cen = (v0.position + v1.position + v2.position) / 3.0f;
        glm::vec3 n = glm::normalize(glm::cross(v1.position - v0.position, v2.position - v0.position));
        if (glm::dot(n, cen - glm::vec3(0, -h, 0)) < 0.0f) {
            std::swap(m.indices[t + 1], m.indices[t + 2]);
            n = -n;
        }
        v0.normal = v1.normal = v2.normal = n;
    }
    m.computeBounds();
    return m;
}

MeshData prism(const std::vector<glm::vec2>& o, float y0, float y1) {
    MeshData m;
    const size_t n = o.size();
    if (n < 3) return m;
    glm::vec2 c(0.0f);
    for (const glm::vec2& p : o) c += p;
    c /= static_cast<float>(n);
    for (size_t i = 0; i < n; ++i) {
        const glm::vec2 a = o[i], b = o[(i + 1) % n];
        glm::vec2 e = b - a;
        glm::vec3 nrm = glm::normalize(glm::vec3(e.y, 0.0f, -e.x));
        if (glm::dot(glm::vec2(nrm.x, nrm.z), (a + b) * 0.5f - c) < 0.0f) nrm = -nrm;
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back({{a.x, y0, a.y}, nrm, {0, 0}});
        m.vertices.push_back({{b.x, y0, b.y}, nrm, {1, 0}});
        m.vertices.push_back({{b.x, y1, b.y}, nrm, {1, 1}});
        m.vertices.push_back({{a.x, y1, a.y}, nrm, {0, 1}});
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    for (int cap = 0; cap < 2; ++cap) {
        const float y = cap ? y1 : y0;
        const glm::vec3 nrm(0, cap ? 1.0f : -1.0f, 0);
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back({{c.x, y, c.y}, nrm, {0.5f, 0.5f}});
        for (const glm::vec2& p : o) m.vertices.push_back({{p.x, y, p.y}, nrm, {p.x, p.y}});
        for (uint32_t i = 0; i < n; ++i)
            m.indices.insert(m.indices.end(), {base, base + 1 + i, base + 1 + static_cast<uint32_t>((i + 1) % n)});
    }
    orientTriangles(m);
    m.computeBounds();
    return m;
}

}  // namespace arch
