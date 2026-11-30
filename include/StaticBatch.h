#pragma once
// StaticBatch.h — GPU side of BatchBuilder: one VBO/IBO for an entire world, drawn as
// chunk ranges that survive frustum culling (camera or shadow cascade).

#include "BatchBuilder.h"

#include <glad/gl.h>
#include <glm/glm.hpp>

#include <vector>

struct Frustum {
    glm::vec4 planes[6];
    static Frustum fromMatrix(const glm::mat4& viewProj);
    bool intersects(const glm::vec3& mn, const glm::vec3& mx) const;
};

class StaticBatch {
public:
    StaticBatch() = default;
    ~StaticBatch() { destroy(); }
    StaticBatch(const StaticBatch&) = delete;
    StaticBatch& operator=(const StaticBatch&) = delete;

    bool upload(const BatchData& data);
    void destroy();

    // Draws every chunk intersecting the frustum. Returns the number of triangles drawn.
    size_t draw(const Frustum& f, bool shadowCastersOnly) const;
    size_t drawAll() const;

    bool valid() const { return vao_ != 0; }
    size_t triangleCount() const { return triangles_; }
    size_t chunkCount() const { return chunks_.size(); }
    size_t gpuBytes() const { return bytes_; }

private:
    GLuint vao_ = 0, vbo_ = 0, ibo_ = 0;
    std::vector<BatchChunk> chunks_;
    size_t triangles_ = 0;
    size_t bytes_ = 0;
};
