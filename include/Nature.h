#pragma once
// Nature.h — procedural vegetation and rocks (no OpenGL).
//
//   branchingTree: recursive branching (trunk -> limbs -> twigs) built from tapered tubes with
//     parallel-transport frames; leaves are small double-sided cards clustered on the twigs,
//     with normals bent outward from the crown center so the canopy shades as a soft volume.
//   palm: bezier-curved ringed trunk, arching fronds with drooping leaflets, coconuts, dead fronds.
//   rock: subdivided icosahedron with fBm + ridged displacement, strata and a flattened base.
// Each has a detailed LOD0 and a cheap LOD1 for instancing.

#include "BatchBuilder.h"
#include "Materials.h"
#include "MeshData.h"

#include <glm/glm.hpp>

#include <vector>

namespace nature {

enum class TreeKind { Oak, Beech, Birch, Pine, Lime, Poplar, Cypress };

struct TreeParams {
    TreeKind kind = TreeKind::Oak;
    float height = 14.0f;
    glm::vec3 leafColor{0.18f, 0.32f, 0.11f};
    glm::vec3 barkColor{0.30f, 0.24f, 0.18f};
    float leafiness = 1.0f;
};

// Tapered tube along a polyline (radius per point).
MeshData tube(const std::vector<glm::vec3>& path, const std::vector<float>& radii, int segments,
              bool capEnd = true);

void branchingTree(MeshSink& s, const glm::mat4& xf, const TreeParams& p, float seed, int lod);
// Far-distance silhouette (~30 triangles).
void treeFar(MeshSink& s, const TreeParams& p);
void palm(MeshSink& s, const glm::mat4& xf, float height, float lean, float seed, int lod);
MeshData rock(float size, float seed, int detail, float flatten = 0.35f);
void fern(MeshSink& s, const glm::mat4& xf, float size, float seed, int lod);
void flowerClump(MeshSink& s, const glm::mat4& xf, const glm::vec3& bloom, float seed, int lod);
void vine(MeshSink& s, const glm::mat4& xf, float seed, int lod);
void shrub(MeshSink& s, const glm::mat4& xf, float size, const glm::vec3& leaf, const glm::vec3& bloom,
           float bloomAmount, float seed, int lod);

}  // namespace nature
