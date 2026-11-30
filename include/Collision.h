#pragma once
// Collision.h — lightweight character collision for walk mode (no OpenGL).
//
// Colliders are solid volumes: axis-aligned boxes and vertical elliptic cylinders. The same
// rule makes walls, floors and stairs work: a collider whose top is within `stepHeight` of the
// player's feet is something you step ONTO (a stair, a pier plank, a terrace); a taller one is
// an obstacle the player's circle is pushed out of. A uniform spatial hash keeps queries O(1).

#include <glm/glm.hpp>

#include <functional>
#include <unordered_map>
#include <vector>

struct ColliderShape {
    enum Kind { Box, Cylinder } kind = Box;
    glm::vec3 mn{0.0f}, mx{0.0f};  // box bounds, or cylinder bounds (y range used for both)
    glm::vec2 center{0.0f};        // cylinder center (x, z)
    glm::vec2 radii{0.0f};         // cylinder radii (x, z) — ellipses allowed
};

class CollisionWorld {
public:
    explicit CollisionWorld(float cellSize = 16.0f) : cell_(cellSize) {}

    void clear();
    void addBox(const glm::vec3& mn, const glm::vec3& mx);
    void addCylinder(const glm::vec2& centerXZ, float radius, float y0, float y1);
    void addEllipse(const glm::vec2& centerXZ, const glm::vec2& radii, float y0, float y1);
    size_t size() const { return shapes_.size(); }

    // Highest walkable surface under (x, z) that is at most feetY + stepHeight
    // (terrain is supplied by the caller and always counts).
    float groundHeight(float x, float z, float feetY, float stepHeight, float terrainY) const;

    // Pushes a circle (radius r) at xz out of every obstacle overlapping [feetY + step, headY].
    glm::vec2 pushOut(glm::vec2 xz, float radius, float feetY, float headY, float stepHeight) const;

    // True if the point lies inside any collider footprint that rises above feetY + step.
    bool blocked(glm::vec2 xz, float radius, float feetY, float headY, float stepHeight) const;

private:
    using Key = long long;
    Key key(int ix, int iz) const { return (static_cast<Key>(ix) << 32) ^ static_cast<unsigned int>(iz); }
    void insert(size_t index);
    template <typename Fn>
    void forNearby(float x, float z, float r, Fn&& fn) const;

    float cell_;
    std::vector<ColliderShape> shapes_;
    std::unordered_map<Key, std::vector<unsigned int>> grid_;
    mutable std::vector<unsigned int> stamp_;
    mutable unsigned int query_ = 0;
};
