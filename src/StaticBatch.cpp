#include "StaticBatch.h"

#include <cstddef>

Frustum Frustum::fromMatrix(const glm::mat4& m) {
    // Gribb & Hartmann plane extraction (column-major GLM: m[col][row]).
    Frustum f;
    const glm::vec4 r0(m[0][0], m[1][0], m[2][0], m[3][0]);
    const glm::vec4 r1(m[0][1], m[1][1], m[2][1], m[3][1]);
    const glm::vec4 r2(m[0][2], m[1][2], m[2][2], m[3][2]);
    const glm::vec4 r3(m[0][3], m[1][3], m[2][3], m[3][3]);
    f.planes[0] = r3 + r0;
    f.planes[1] = r3 - r0;
    f.planes[2] = r3 + r1;
    f.planes[3] = r3 - r1;
    f.planes[4] = r3 + r2;
    f.planes[5] = r3 - r2;
    for (glm::vec4& p : f.planes) p /= glm::length(glm::vec3(p));
    return f;
}

bool Frustum::intersects(const glm::vec3& mn, const glm::vec3& mx) const {
    for (const glm::vec4& p : planes) {
        // Positive vertex test.
        const glm::vec3 v(p.x >= 0 ? mx.x : mn.x, p.y >= 0 ? mx.y : mn.y, p.z >= 0 ? mx.z : mn.z);
        if (glm::dot(glm::vec3(p), v) + p.w < 0.0f) return false;
    }
    return true;
}

bool StaticBatch::upload(const BatchData& data) {
    destroy();
    if (data.empty()) return false;
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glGenBuffers(1, &ibo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(data.vertices.size() * sizeof(WorldVertex)),
                 data.vertices.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(data.indices.size() * sizeof(uint32_t)),
                 data.indices.data(), GL_STATIC_DRAW);
    const GLsizei stride = sizeof(WorldVertex);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, uv)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, reinterpret_cast<void*>(offsetof(WorldVertex, color)));
    glBindVertexArray(0);
    chunks_ = data.chunks;
    triangles_ = data.triangleCount();
    bytes_ = data.vertices.size() * sizeof(WorldVertex) + data.indices.size() * sizeof(uint32_t);
    return true;
}

void StaticBatch::destroy() {
    if (ibo_) glDeleteBuffers(1, &ibo_);
    if (vbo_) glDeleteBuffers(1, &vbo_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
    vao_ = vbo_ = ibo_ = 0;
    chunks_.clear();
    triangles_ = bytes_ = 0;
}

size_t StaticBatch::draw(const Frustum& f, bool shadowOnly) const {
    if (!vao_) return 0;
    glBindVertexArray(vao_);
    size_t drawn = 0;
    // Merge consecutive visible chunks into one draw (they are contiguous in the IBO).
    uint32_t runStart = 0, runCount = 0;
    auto flush = [&]() {
        if (runCount == 0) return;
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(runCount), GL_UNSIGNED_INT,
                       reinterpret_cast<void*>(static_cast<size_t>(runStart) * sizeof(uint32_t)));
        drawn += runCount / 3;
        runCount = 0;
    };
    for (const BatchChunk& c : chunks_) {
        const bool visible = (!shadowOnly || c.castsShadow) && f.intersects(c.boundsMin, c.boundsMax);
        if (!visible) {
            flush();
            continue;
        }
        if (runCount > 0 && runStart + runCount == c.firstIndex) {
            runCount += c.indexCount;
        } else {
            flush();
            runStart = c.firstIndex;
            runCount = c.indexCount;
        }
    }
    flush();
    glBindVertexArray(0);
    return drawn;
}

size_t StaticBatch::drawAll() const {
    if (!vao_) return 0;
    glBindVertexArray(vao_);
    size_t total = 0;
    for (const BatchChunk& c : chunks_) total += c.indexCount;
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(total), GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
    return total / 3;
}
