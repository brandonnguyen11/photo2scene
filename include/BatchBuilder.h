#pragma once
// BatchBuilder.h — CPU-side static batching (no OpenGL).
//
// Hundreds of thousands of small props (balusters, window frames, hedges...) would
// cost one draw call each. Instead, every static mesh is transformed into world
// space and appended to a spatial bucket (a grid cell). Each bucket becomes one
// "chunk": a contiguous index range with an AABB, so the GPU side can frustum-cull
// per chunk (camera and each shadow cascade) and draw the survivors.
//
// Per-vertex color carries the sRGB base color (rgb) and the material id (a), so a
// single shader and a single draw call can render many different materials.

#include "MeshData.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <vector>

struct WorldVertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec2 uv{0.0f};
    uint8_t color[4] = {255, 255, 255, 0};  // sRGB rgb + material id
};

struct BatchChunk {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    glm::vec3 boundsMin{0.0f};
    glm::vec3 boundsMax{0.0f};
    bool castsShadow = true;
};

struct BatchData {
    std::vector<WorldVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<BatchChunk> chunks;
    size_t triangleCount() const { return indices.size() / 3; }
    bool empty() const { return indices.empty(); }
};

// Anything that accepts transformed, colored meshes (implemented by BatchBuilder).
class MeshSink {
public:
    virtual ~MeshSink() = default;
    virtual void add(const MeshData& mesh, const glm::mat4& model, const glm::vec3& colorSrgb,
                     int material, bool castsShadow = true) = 0;
};

class BatchBuilder : public MeshSink {
public:
    explicit BatchBuilder(float cellSize = 32.0f) : cellSize_(cellSize) {}

    void add(const MeshData& mesh, const glm::mat4& model, const glm::vec3& colorSrgb,
             int material, bool castsShadow = true) override;

    BatchData build() const;
    size_t triangleCount() const { return triangles_; }
    // Called for every shadow-casting piece with its world-space bounds and material
    // (the world uses it to give solid props colliders automatically).
    std::function<void(const glm::vec3& mn, const glm::vec3& mx, int material)> onSolid;
    void clear();

private:
    struct Bucket {
        std::vector<WorldVertex> vertices;
        std::vector<uint32_t> indices;
        glm::vec3 boundsMin{1e30f};
        glm::vec3 boundsMax{-1e30f};
    };
    using Key = std::tuple<int, int, bool>;
    float cellSize_;
    std::map<Key, Bucket> buckets_;
    size_t triangles_ = 0;
};

// Applies a transform to a mesh (positions by M, normals by the inverse transpose).
MeshData transformMesh(const MeshData& mesh, const glm::mat4& model);
// Concatenates b into a.
void appendMesh(MeshData& a, const MeshData& b);
