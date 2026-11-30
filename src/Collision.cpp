#include "Collision.h"

#include <algorithm>
#include <cmath>

void CollisionWorld::clear() {
    shapes_.clear();
    grid_.clear();
    stamp_.clear();
    query_ = 0;
}

void CollisionWorld::insert(size_t index) {
    const ColliderShape& s = shapes_[index];
    const int x0 = static_cast<int>(std::floor(s.mn.x / cell_)), x1 = static_cast<int>(std::floor(s.mx.x / cell_));
    const int z0 = static_cast<int>(std::floor(s.mn.z / cell_)), z1 = static_cast<int>(std::floor(s.mx.z / cell_));
    for (int ix = x0; ix <= x1; ++ix)
        for (int iz = z0; iz <= z1; ++iz) grid_[key(ix, iz)].push_back(static_cast<unsigned int>(index));
    stamp_.push_back(0);
}

void CollisionWorld::addBox(const glm::vec3& mn, const glm::vec3& mx) {
    ColliderShape s;
    s.kind = ColliderShape::Box;
    s.mn = glm::min(mn, mx);
    s.mx = glm::max(mn, mx);
    shapes_.push_back(s);
    insert(shapes_.size() - 1);
}

void CollisionWorld::addCylinder(const glm::vec2& c, float r, float y0, float y1) { addEllipse(c, {r, r}, y0, y1); }

void CollisionWorld::addEllipse(const glm::vec2& c, const glm::vec2& radii, float y0, float y1) {
    ColliderShape s;
    s.kind = ColliderShape::Cylinder;
    s.center = c;
    s.radii = glm::max(radii, glm::vec2(1e-3f));
    s.mn = {c.x - radii.x, std::min(y0, y1), c.y - radii.y};
    s.mx = {c.x + radii.x, std::max(y0, y1), c.y + radii.y};
    shapes_.push_back(s);
    insert(shapes_.size() - 1);
}

template <typename Fn>
void CollisionWorld::forNearby(float x, float z, float r, Fn&& fn) const {
    ++query_;
    const int x0 = static_cast<int>(std::floor((x - r) / cell_)), x1 = static_cast<int>(std::floor((x + r) / cell_));
    const int z0 = static_cast<int>(std::floor((z - r) / cell_)), z1 = static_cast<int>(std::floor((z + r) / cell_));
    for (int ix = x0; ix <= x1; ++ix)
        for (int iz = z0; iz <= z1; ++iz) {
            auto it = grid_.find(key(ix, iz));
            if (it == grid_.end()) continue;
            for (unsigned int i : it->second) {
                if (stamp_[i] == query_) continue;
                stamp_[i] = query_;
                fn(shapes_[i]);
            }
        }
}

static bool containsPoint(const ColliderShape& s, float x, float z, float pad) {
    if (s.kind == ColliderShape::Box)
        return x >= s.mn.x - pad && x <= s.mx.x + pad && z >= s.mn.z - pad && z <= s.mx.z + pad;
    const float dx = (x - s.center.x) / (s.radii.x + pad), dz = (z - s.center.y) / (s.radii.y + pad);
    return dx * dx + dz * dz <= 1.0f;
}

float CollisionWorld::groundHeight(float x, float z, float feetY, float step, float terrainY) const {
    float g = terrainY;
    forNearby(x, z, 0.0f, [&](const ColliderShape& s) {
        // Rails, pickets and balusters (< 25 cm across) are never somewhere to stand.
        if (s.kind == ColliderShape::Box && std::min(s.mx.x - s.mn.x, s.mx.z - s.mn.z) < 0.25f) return;
        if (s.mx.y <= feetY + step && s.mx.y > g && containsPoint(s, x, z, 0.0f)) g = s.mx.y;
    });
    return g;
}

glm::vec2 CollisionWorld::pushOut(glm::vec2 p, float r, float feetY, float headY, float step) const {
    for (int iter = 0; iter < 3; ++iter) {
        bool moved = false;
        forNearby(p.x, p.y, r, [&](const ColliderShape& s) {
            if (s.mx.y <= feetY + step || s.mn.y >= headY) return;  // walkable or overhead
            if (s.kind == ColliderShape::Box) {
                const glm::vec2 q(std::clamp(p.x, s.mn.x, s.mx.x), std::clamp(p.y, s.mn.z, s.mx.z));
                glm::vec2 d = p - q;
                const float len = glm::length(d);
                if (len > 1e-5f) {
                    if (len < r) {
                        p = q + d / len * r;
                        moved = true;
                    }
                } else {  // center inside: exit through the nearest face
                    const float dl = p.x - s.mn.x, dr = s.mx.x - p.x, db = p.y - s.mn.z, df = s.mx.z - p.y;
                    const float m = std::min({dl, dr, db, df});
                    if (m == dl) p.x = s.mn.x - r;
                    else if (m == dr) p.x = s.mx.x + r;
                    else if (m == db) p.y = s.mn.z - r;
                    else p.y = s.mx.z + r;
                    moved = true;
                }
            } else {
                // Ellipse: scale to a unit circle, push to the (radius-inflated) boundary.
                const glm::vec2 rad = s.radii + glm::vec2(r);
                glm::vec2 q = (p - s.center) / rad;
                const float len = glm::length(q);
                if (len < 1.0f) {
                    q = len > 1e-5f ? q / len : glm::vec2(1.0f, 0.0f);
                    p = s.center + q * rad * 1.0001f;
                    moved = true;
                }
            }
        });
        if (!moved) break;
    }
    return p;
}

bool CollisionWorld::blocked(glm::vec2 p, float r, float feetY, float headY, float step) const {
    bool hit = false;
    forNearby(p.x, p.y, r, [&](const ColliderShape& s) {
        if (hit || s.mx.y <= feetY + step || s.mn.y >= headY) return;
        if (containsPoint(s, p.x, p.y, r)) hit = true;
    });
    return hit;
}
