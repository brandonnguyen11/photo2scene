#pragma once
// InstancedForest.h — thousands of trees with hardware instancing + LOD.
//
// Each species has two meshes (LOD0 detailed, LOD1 a few dozen triangles). Instances are
// grouped into spatial chunks; per frame every chunk is frustum-culled and drawn with
// LOD0 when near the camera, LOD1 otherwise (and always LOD1 into shadow cascades).
// GL 4.1 has no base-instance draws, so the per-instance attribute pointers are
// re-specified at each chunk's offset before its instanced draw.

#include "BatchBuilder.h"
#include "StaticBatch.h"

#include <glad/gl.h>
#include <glm/glm.hpp>

#include <vector>

struct ForestInstance {
    glm::vec4 posScale{0.0f, 0.0f, 0.0f, 1.0f};  // xyz + uniform scale
    glm::vec4 params{0.0f, 1.0f, 1.0f, 0.0f};    // yaw, tint, height scale, unused
};

struct ForestSpecies {
    BatchData lod0;
    BatchData lod1;
    BatchData lod2;  // optional far silhouette (falls back to lod1)
    float lodScale = 1.0f;  // multiplies the LOD distances (small plants switch sooner)
};

class InstancedForest {
public:
    InstancedForest() = default;
    ~InstancedForest() { destroy(); }
    InstancedForest(const InstancedForest&) = delete;
    InstancedForest& operator=(const InstancedForest&) = delete;

    void upload(const std::vector<ForestSpecies>& species,
                const std::vector<std::vector<ForestInstance>>& instances, float cellSize = 96.0f);
    void destroy();

    // Returns triangles drawn. LOD0 within lod0Distance, LOD1 within lod1Distance, else LOD2.
    // lod0Distance <= 0 skips LOD0 (shadow passes).
    size_t draw(const Frustum& f, const glm::vec3& eye, float lod0Distance, float lod1Distance = 1e9f,
                bool shadowPass = false) const;
    bool valid() const { return !species_.empty(); }
    size_t instanceCount() const { return instances_; }

private:
    struct Lod {
        GLuint vao = 0, vbo = 0, ibo = 0;
        GLsizei count = 0;
    };
    struct Chunk {
        glm::vec3 mn{1e30f}, mx{-1e30f};
        uint32_t first = 0, count = 0;
    };
    struct SpeciesGpu {
        Lod lod[3];
        std::vector<Chunk> chunks;
        float lodScale = 1.0f;
    };
    void bindInstances(uint32_t first) const;

    GLuint instVbo_ = 0;
    std::vector<SpeciesGpu> species_;
    size_t instances_ = 0;
};
