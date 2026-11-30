#include "InstancedForest.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <utility>

namespace {

void uploadLod(const BatchData& d, GLuint instVbo, GLuint& vao, GLuint& vbo, GLuint& ibo, GLsizei& count) {
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ibo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(d.vertices.size() * sizeof(WorldVertex)),
                 d.vertices.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(d.indices.size() * sizeof(uint32_t)),
                 d.indices.data(), GL_STATIC_DRAW);
    const GLsizei stride = sizeof(WorldVertex);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, uv)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, color)));
    glBindBuffer(GL_ARRAY_BUFFER, instVbo);
    glEnableVertexAttribArray(4);
    glVertexAttribDivisor(4, 1);
    glEnableVertexAttribArray(5);
    glVertexAttribDivisor(5, 1);
    glBindVertexArray(0);
    count = static_cast<GLsizei>(d.indices.size());
}

}  // namespace

void InstancedForest::upload(const std::vector<ForestSpecies>& species,
                             const std::vector<std::vector<ForestInstance>>& instances, float cellSize) {
    destroy();
    if (species.empty()) return;
    std::vector<ForestInstance> all;
    species_.resize(species.size());
    for (size_t s = 0; s < species.size(); ++s) {
        // Bucket this species' instances into cells, then lay them out contiguously.
        std::map<std::pair<int, int>, std::vector<ForestInstance>> cells;
        if (s < instances.size())
            for (const ForestInstance& fi : instances[s])
                cells[{static_cast<int>(std::floor(fi.posScale.x / cellSize)),
                       static_cast<int>(std::floor(fi.posScale.z / cellSize))}]
                    .push_back(fi);
        for (auto& [key, list] : cells) {
            Chunk c;
            c.first = static_cast<uint32_t>(all.size());
            c.count = static_cast<uint32_t>(list.size());
            for (const ForestInstance& fi : list) {
                const glm::vec3 p(fi.posScale);
                const float r = 8.0f * fi.posScale.w;  // generous canopy radius
                const float h = 22.0f * fi.posScale.w * fi.params.z;
                c.mn = glm::min(c.mn, p - glm::vec3(r, 1.0f, r));
                c.mx = glm::max(c.mx, p + glm::vec3(r, h, r));
                all.push_back(fi);
            }
            species_[s].chunks.push_back(c);
        }
    }
    glGenBuffers(1, &instVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, instVbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(all.size() * sizeof(ForestInstance)), all.data(),
                 GL_STATIC_DRAW);
    for (size_t s = 0; s < species.size(); ++s) {
        uploadLod(species[s].lod0, instVbo_, species_[s].lod[0].vao, species_[s].lod[0].vbo, species_[s].lod[0].ibo,
                  species_[s].lod[0].count);
        uploadLod(species[s].lod1, instVbo_, species_[s].lod[1].vao, species_[s].lod[1].vbo, species_[s].lod[1].ibo,
                  species_[s].lod[1].count);
        species_[s].lodScale = species[s].lodScale;
        const BatchData& far = species[s].lod2.empty() ? species[s].lod1 : species[s].lod2;
        uploadLod(far, instVbo_, species_[s].lod[2].vao, species_[s].lod[2].vbo, species_[s].lod[2].ibo,
                  species_[s].lod[2].count);
    }
    instances_ = all.size();
}

void InstancedForest::destroy() {
    for (SpeciesGpu& s : species_)
        for (Lod& l : s.lod) {
            if (l.ibo) glDeleteBuffers(1, &l.ibo);
            if (l.vbo) glDeleteBuffers(1, &l.vbo);
            if (l.vao) glDeleteVertexArrays(1, &l.vao);
            l = Lod{};
        }
    species_.clear();
    if (instVbo_) glDeleteBuffers(1, &instVbo_);
    instVbo_ = 0;
    instances_ = 0;
}

void InstancedForest::bindInstances(uint32_t first) const {
    const size_t base = static_cast<size_t>(first) * sizeof(ForestInstance);
    glBindBuffer(GL_ARRAY_BUFFER, instVbo_);
    glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, sizeof(ForestInstance), reinterpret_cast<void*>(base));
    glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(ForestInstance),
                          reinterpret_cast<void*>(base + sizeof(glm::vec4)));
}

size_t InstancedForest::draw(const Frustum& f, const glm::vec3& eye, float lod0Distance, float lod1Distance,
                             bool shadowPass) const {
    size_t tris = 0;
    for (const SpeciesGpu& s : species_) {
        if (shadowPass && s.lodScale < 0.5f) continue;  // small plants don't cast cascade shadows
        for (int pass = 0; pass < 3; ++pass) {
            const Lod& lod = s.lod[pass];
            if (!lod.vao || lod.count == 0) continue;
            bool bound = false;
            for (const Chunk& c : s.chunks) {
                if (!f.intersects(c.mn, c.mx)) continue;
                const glm::vec3 center = 0.5f * (c.mn + c.mx);
                const float dx = std::max(std::abs(eye.x - center.x) - 0.5f * (c.mx.x - c.mn.x), 0.0f);
                const float dz = std::max(std::abs(eye.z - center.z) - 0.5f * (c.mx.z - c.mn.z), 0.0f);
                const float d2 = dx * dx + dz * dz;
                const float l0 = lod0Distance * s.lodScale, l1 = lod1Distance * s.lodScale;
                const int want = (lod0Distance > 0.0f && d2 < l0 * l0) ? 0 : (d2 < l1 * l1 ? 1 : 2);
                if (want != pass) continue;
                if (!bound) {
                    glBindVertexArray(lod.vao);
                    bound = true;
                }
                bindInstances(c.first);
                glDrawElementsInstanced(GL_TRIANGLES, lod.count, GL_UNSIGNED_INT, nullptr,
                                        static_cast<GLsizei>(c.count));
                tris += static_cast<size_t>(lod.count / 3) * c.count;
            }
        }
    }
    glBindVertexArray(0);
    return tris;
}
