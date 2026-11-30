#include "BatchBuilder.h"

#include <algorithm>
#include <cmath>

namespace {
uint8_t toByte(float v) {
    return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}
}  // namespace

MeshData transformMesh(const MeshData& mesh, const glm::mat4& model) {
    MeshData out = mesh;
    const glm::mat3 nm = glm::transpose(glm::inverse(glm::mat3(model)));
    for (Vertex& v : out.vertices) {
        v.position = glm::vec3(model * glm::vec4(v.position, 1.0f));
        const glm::vec3 n = nm * v.normal;
        const float len = glm::length(n);
        v.normal = len > 1e-12f ? n / len : glm::vec3(0, 1, 0);
    }
    // A mirroring transform flips triangle orientation; keep CCW-outward winding.
    if (glm::determinant(glm::mat3(model)) < 0.0f) {
        for (size_t t = 0; t + 2 < out.indices.size(); t += 3)
            std::swap(out.indices[t + 1], out.indices[t + 2]);
    }
    out.computeBounds();
    return out;
}

void appendMesh(MeshData& a, const MeshData& b) {
    const uint32_t base = static_cast<uint32_t>(a.vertices.size());
    a.vertices.insert(a.vertices.end(), b.vertices.begin(), b.vertices.end());
    a.indices.reserve(a.indices.size() + b.indices.size());
    for (uint32_t i : b.indices) a.indices.push_back(base + i);
}

void BatchBuilder::add(const MeshData& mesh, const glm::mat4& model, const glm::vec3& colorSrgb,
                       int material, bool castsShadow) {
    if (mesh.empty()) return;
    const glm::mat3 nm = glm::transpose(glm::inverse(glm::mat3(model)));
    const bool flip = glm::determinant(glm::mat3(model)) < 0.0f;

    // Bucket by the transformed bounds center.
    glm::vec3 c(0.0f);
    {
        glm::vec3 lo(1e30f), hi(-1e30f);
        for (const Vertex& v : mesh.vertices) {
            const glm::vec3 p = glm::vec3(model * glm::vec4(v.position, 1.0f));
            lo = glm::min(lo, p);
            hi = glm::max(hi, p);
        }
        c = 0.5f * (lo + hi);
        if (onSolid && castsShadow) onSolid(lo, hi, material);
    }
    const Key key{static_cast<int>(std::floor(c.x / cellSize_)),
                  static_cast<int>(std::floor(c.z / cellSize_)), castsShadow};
    Bucket& b = buckets_[key];

    const uint32_t base = static_cast<uint32_t>(b.vertices.size());
    const uint8_t col[4] = {toByte(colorSrgb.r), toByte(colorSrgb.g), toByte(colorSrgb.b),
                            static_cast<uint8_t>(std::clamp(material, 0, 255))};
    b.vertices.reserve(b.vertices.size() + mesh.vertices.size());
    for (const Vertex& v : mesh.vertices) {
        WorldVertex w;
        w.position = glm::vec3(model * glm::vec4(v.position, 1.0f));
        const glm::vec3 n = nm * v.normal;
        const float len = glm::length(n);
        w.normal = len > 1e-12f ? n / len : glm::vec3(0, 1, 0);
        w.uv = v.uv;
        for (int k = 0; k < 4; ++k) w.color[k] = col[k];
        b.boundsMin = glm::min(b.boundsMin, w.position);
        b.boundsMax = glm::max(b.boundsMax, w.position);
        b.vertices.push_back(w);
    }
    b.indices.reserve(b.indices.size() + mesh.indices.size());
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const uint32_t i0 = base + mesh.indices[t];
        const uint32_t i1 = base + mesh.indices[t + 1];
        const uint32_t i2 = base + mesh.indices[t + 2];
        b.indices.push_back(i0);
        b.indices.push_back(flip ? i2 : i1);
        b.indices.push_back(flip ? i1 : i2);
    }
    triangles_ += mesh.indices.size() / 3;
}

BatchData BatchBuilder::build() const {
    BatchData out;
    size_t nv = 0, ni = 0;
    for (const auto& [key, b] : buckets_) {
        nv += b.vertices.size();
        ni += b.indices.size();
    }
    out.vertices.reserve(nv);
    out.indices.reserve(ni);
    for (const auto& [key, b] : buckets_) {
        if (b.indices.empty()) continue;
        BatchChunk chunk;
        chunk.firstIndex = static_cast<uint32_t>(out.indices.size());
        chunk.indexCount = static_cast<uint32_t>(b.indices.size());
        chunk.boundsMin = b.boundsMin;
        chunk.boundsMax = b.boundsMax;
        chunk.castsShadow = std::get<2>(key);
        const uint32_t base = static_cast<uint32_t>(out.vertices.size());
        out.vertices.insert(out.vertices.end(), b.vertices.begin(), b.vertices.end());
        for (uint32_t i : b.indices) out.indices.push_back(base + i);
        out.chunks.push_back(chunk);
    }
    return out;
}

void BatchBuilder::clear() {
    buckets_.clear();
    triangles_ = 0;
}
