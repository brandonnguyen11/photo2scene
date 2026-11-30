#include "Reconstruction.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>

void gridSizeFor(int w, int h, int resolution, int& cols, int& rows) {
    resolution = std::max(resolution, 2);
    if (w >= h) {
        cols = std::min(resolution, w);
        rows = static_cast<int>(std::lround(static_cast<double>(cols) * h / w));
    } else {
        rows = std::min(resolution, h);
        cols = static_cast<int>(std::lround(static_cast<double>(rows) * w / h));
    }
    cols = std::max(cols, 2);
    rows = std::max(rows, 2);
}

float mapDepthToDistance(float d, const ReconstructionSettings& s) {
    d = std::clamp(d, 0.0f, 1.0f);
    if (s.invertDepth) d = 1.0f - d;
    const float zNear = std::max(s.nearDistance, 1e-3f);
    const float zFar = std::max(s.farDistance, zNear + 1e-3f);
    if (s.mapping == DepthMapping::Disparity) {
        // Interpolate in inverse-depth space: d=1 -> near, d=0 -> far.
        const float inv = (1.0f / zFar) + d * ((1.0f / zNear) - (1.0f / zFar));
        return 1.0f / inv;
    }
    return zFar + d * (zNear - zFar);
}

std::vector<float> resampleBilinear(const DepthImage& depth, int cols, int rows) {
    std::vector<float> out(static_cast<size_t>(cols) * rows);
    for (int j = 0; j < rows; ++j) {
        // Map grid row j to the source image so the first/last samples land on
        // the first/last pixel centers.
        const float sy = rows > 1 ? static_cast<float>(j) * (depth.height - 1) / (rows - 1) : 0.0f;
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, depth.height - 1);
        const float fy = sy - y0;
        for (int i = 0; i < cols; ++i) {
            const float sx = cols > 1 ? static_cast<float>(i) * (depth.width - 1) / (cols - 1) : 0.0f;
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(x0 + 1, depth.width - 1);
            const float fx = sx - x0;
            const float top = depth.at(x0, y0) * (1 - fx) + depth.at(x1, y0) * fx;
            const float bot = depth.at(x0, y1) * (1 - fx) + depth.at(x1, y1) * fx;
            out[static_cast<size_t>(j) * cols + i] = top * (1 - fy) + bot * fy;
        }
    }
    return out;
}

void bilateralSmooth(std::vector<float>& grid, int cols, int rows, float rangeSigma,
                     int iterations) {
    if (iterations <= 0 || rangeSigma <= 0.0f) return;
    constexpr int kRadius = 2;
    constexpr float kSpatialSigma = 1.5f;
    const float invTwoSpatial = 1.0f / (2.0f * kSpatialSigma * kSpatialSigma);
    const float invTwoRange = 1.0f / (2.0f * rangeSigma * rangeSigma);

    float spatial[2 * kRadius + 1][2 * kRadius + 1];
    for (int dy = -kRadius; dy <= kRadius; ++dy)
        for (int dx = -kRadius; dx <= kRadius; ++dx)
            spatial[dy + kRadius][dx + kRadius] =
                std::exp(-static_cast<float>(dx * dx + dy * dy) * invTwoSpatial);

    std::vector<float> tmp(grid.size());
    for (int it = 0; it < iterations; ++it) {
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const float center = grid[static_cast<size_t>(y) * cols + x];
                float sum = 0.0f, wsum = 0.0f;
                for (int dy = -kRadius; dy <= kRadius; ++dy) {
                    const int yy = std::clamp(y + dy, 0, rows - 1);
                    for (int dx = -kRadius; dx <= kRadius; ++dx) {
                        const int xx = std::clamp(x + dx, 0, cols - 1);
                        const float v = grid[static_cast<size_t>(yy) * cols + xx];
                        const float diff = v - center;
                        const float w = spatial[dy + kRadius][dx + kRadius] *
                                        std::exp(-diff * diff * invTwoRange);
                        sum += w * v;
                        wsum += w;
                    }
                }
                tmp[static_cast<size_t>(y) * cols + x] = wsum > 0.0f ? sum / wsum : center;
            }
        }
        grid.swap(tmp);
    }
}

namespace {

// Two-pass chamfer distance transform (3-4 metric) over valid grid cells: distance
// (in grid steps) from each valid cell to the nearest invalid one / grid border.
std::vector<float> distanceToSilhouette(const std::vector<char>& valid, int cols, int rows) {
    const float INF = 1e9f;
    std::vector<float> d(valid.size());
    for (size_t i = 0; i < valid.size(); ++i) d[i] = valid[i] ? INF : 0.0f;
    auto at = [&](int x, int y) -> float {
        if (x < 0 || y < 0 || x >= cols || y >= rows) return 0.0f;
        return d[static_cast<size_t>(y) * cols + x];
    };
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            float& v = d[static_cast<size_t>(y) * cols + x];
            if (v == 0.0f) continue;
            v = std::min({v, at(x - 1, y) + 1.0f, at(x, y - 1) + 1.0f, at(x - 1, y - 1) + 1.4142f,
                          at(x + 1, y - 1) + 1.4142f});
        }
    for (int y = rows - 1; y >= 0; --y)
        for (int x = cols - 1; x >= 0; --x) {
            float& v = d[static_cast<size_t>(y) * cols + x];
            if (v == 0.0f) continue;
            v = std::min({v, at(x + 1, y) + 1.0f, at(x, y + 1) + 1.0f, at(x + 1, y + 1) + 1.4142f,
                          at(x - 1, y + 1) + 1.4142f});
        }
    return d;
}

// Inflation field over the silhouette: solve the Poisson equation  lap(h) = -1  inside,
// h = 0 outside (SOR), and return r = sqrt(2h). For a strip of half-width R the solution
// is h = (R^2 - y^2) / 2, so r = sqrt(R^2 - y^2): an exact semicircle. Arms and legs
// therefore get round cross-sections sized by their own width, and the torso a broad one,
// without any skeleton or template (cf. Teddy / Monster Mash style sketch inflation).
std::vector<float> inflationRadius(const std::vector<char>& inside, int cols, int rows,
                                   const std::vector<float>& dist) {
    int x0 = cols, y0 = rows, x1 = -1, y1 = -1;
    float dmax = 1.0f;
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            if (inside[static_cast<size_t>(y) * cols + x]) {
                x0 = std::min(x0, x); x1 = std::max(x1, x);
                y0 = std::min(y0, y); y1 = std::max(y1, y);
                dmax = std::max(dmax, dist[static_cast<size_t>(y) * cols + x]);
            }
    std::vector<float> h(inside.size(), 0.0f);
    if (x1 < 0) return h;
    for (size_t k = 0; k < h.size(); ++k)
        if (inside[k]) h[k] = 0.5f * dist[k] * dist[k];  // under-estimate, SOR raises it
    auto at = [&](int x, int y) -> float {
        if (x < 0 || y < 0 || x >= cols || y >= rows) return 0.0f;
        return h[static_cast<size_t>(y) * cols + x];
    };
    const int iters = 40 + static_cast<int>(6.0f * dmax);
    constexpr float kOmega = 1.85f;
    for (int it = 0; it < iters; ++it)
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const size_t k = static_cast<size_t>(y) * cols + x;
                if (!inside[k]) continue;
                const float gs = 0.25f * (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) + 1.0f);
                h[k] += kOmega * (gs - h[k]);
            }
    for (float& v : h) v = std::sqrt(std::max(2.0f * v, 0.0f));
    return h;
}

// Gaussian blur restricted to the mask (normalized convolution): values outside never leak in.
std::vector<float> maskedBlur(const std::vector<float>& v, const std::vector<char>& m, int cols, int rows,
                              float sigma, const std::vector<float>* weight = nullptr) {
    const int R = std::max(1, static_cast<int>(std::ceil(2.5f * sigma)));
    std::vector<float> wk(2 * R + 1);
    for (int i = -R; i <= R; ++i) wk[i + R] = std::exp(-0.5f * i * i / (sigma * sigma));
    std::vector<float> num(v.size()), den(v.size()), tn(v.size()), td(v.size());
    for (size_t k = 0; k < v.size(); ++k) {
        den[k] = m[k] ? (weight ? (*weight)[k] : 1.0f) : 0.0f;
        num[k] = den[k] * v[k];
    }
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            float a = 0, b = 0;
            for (int i = -R; i <= R; ++i) {
                const int xx = std::clamp(x + i, 0, cols - 1);
                const size_t k = static_cast<size_t>(y) * cols + xx;
                a += wk[i + R] * num[k];
                b += wk[i + R] * den[k];
            }
            tn[static_cast<size_t>(y) * cols + x] = a;
            td[static_cast<size_t>(y) * cols + x] = b;
        }
    std::vector<float> out(v);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            const size_t k = static_cast<size_t>(y) * cols + x;
            if (!m[k]) continue;
            float a = 0, b = 0;
            for (int i = -R; i <= R; ++i) {
                const size_t kk = static_cast<size_t>(std::clamp(y + i, 0, rows - 1)) * cols + x;
                a += wk[i + R] * tn[kk];
                b += wk[i + R] * td[kk];
            }
            if (b > 1e-6f) out[k] = a / b;
        }
    return out;
}

}  // namespace

ImageRGBA computeDepthNormalMap(const DepthImage& depth, const ReconstructionSettings& s, int maxSide) {
    ImageRGBA out;
    if (depth.empty()) return out;
    int cols = 0, rows = 0;
    gridSizeFor(depth.width, depth.height, maxSide, cols, rows);
    std::vector<float> g = resampleBilinear(depth, cols, rows);
    bilateralSmooth(g, cols, rows, 0.02f, 1);
    const float aspect = static_cast<float>(depth.width) / depth.height;
    const float halfH = std::tan(glm::radians(std::clamp(s.fovYDeg, 5.0f, 150.0f)) * 0.5f);
    const float halfW = halfH * aspect;
    auto P = [&](int x, int y) {
        x = std::clamp(x, 0, cols - 1);
        y = std::clamp(y, 0, rows - 1);
        const float u = static_cast<float>(x) / (cols - 1), v = static_cast<float>(y) / (rows - 1);
        const float z = mapDepthToDistance(g[static_cast<size_t>(y) * cols + x], s);
        return glm::vec3((2.0f * u - 1.0f) * halfW * z, (1.0f - 2.0f * v) * halfH * z, -z);
    };
    out.width = cols;
    out.height = rows;
    out.pixels.resize(static_cast<size_t>(cols) * rows * 4);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            const glm::vec3 dx = P(x + 1, y) - P(x - 1, y);
            const glm::vec3 dy = P(x, y - 1) - P(x, y + 1);  // image rows grow downward
            glm::vec3 n = glm::cross(dx, dy);
            const float len = glm::length(n);
            n = len > 1e-12f ? n / len : glm::vec3(0, 0, 1);
            if (n.z < 0.0f) n = -n;  // face the camera
            unsigned char* px = &out.pixels[(static_cast<size_t>(y) * cols + x) * 4];
            px[0] = static_cast<unsigned char>(std::lround((n.x * 0.5f + 0.5f) * 255.0f));
            px[1] = static_cast<unsigned char>(std::lround((n.y * 0.5f + 0.5f) * 255.0f));
            px[2] = static_cast<unsigned char>(std::lround((n.z * 0.5f + 0.5f) * 255.0f));
            px[3] = 255;
        }
    return out;
}

ReconstructionResult reconstructMesh(const DepthImage& depth, const ReconstructionSettings& s,
                                     const DepthImage* mask) {
    const auto t0 = std::chrono::steady_clock::now();
    ReconstructionResult result;

    if (depth.empty() || depth.width < 2 || depth.height < 2) {
        result.error = "Depth map is empty or too small.";
        return result;
    }

    int cols = 0, rows = 0;
    gridSizeFor(depth.width, depth.height, s.gridResolution, cols, rows);

    // 1) Resample to grid resolution and clean invalid values.
    std::vector<float> grid = resampleBilinear(depth, cols, rows);
    for (float& v : grid) v = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;

    // 2) Edge-preserving smoothing (reduces noise without blurring silhouettes).
    if (!s.flatPlane) bilateralSmooth(grid, cols, rows, s.smoothRangeSigma, s.smoothIterations);

    // 3) Back-project every grid sample through the pinhole camera.
    const float aspect = static_cast<float>(depth.width) / static_cast<float>(depth.height);
    const float halfH = std::tan(glm::radians(std::clamp(s.fovYDeg, 5.0f, 150.0f)) * 0.5f);
    const float halfW = halfH * aspect;
    const float flatZ = 0.5f * (s.nearDistance + s.farDistance);

    const size_t n = static_cast<size_t>(cols) * rows;
    std::vector<Vertex> verts(n);
    std::vector<float> zs(n);
    std::vector<char> valid(n, 1);
    const bool useMask = mask && !mask->empty() && s.isolateSubject && !s.flatPlane;
    std::vector<float> maskGrid;
    if (useMask) maskGrid = resampleBilinear(*mask, cols, rows);

    for (int j = 0; j < rows; ++j) {
        const float v = static_cast<float>(j) / (rows - 1);  // 0 = top row of the photo
        for (int i = 0; i < cols; ++i) {
            const float u = static_cast<float>(i) / (cols - 1);
            const size_t k = static_cast<size_t>(j) * cols + i;
            float d = grid[k];
            if (s.invertDepth) d = 1.0f - d;
            if (s.backgroundClip > 0.0f && !s.flatPlane && d < s.backgroundClip) valid[k] = 0;
            if (useMask && maskGrid[k] < s.maskThreshold) valid[k] = 0;

            const float z = s.flatPlane ? flatZ : mapDepthToDistance(grid[k], s);
            zs[k] = z;
            verts[k].position = glm::vec3((2.0f * u - 1.0f) * halfW * z, (1.0f - 2.0f * v) * halfH * z, -z);
            verts[k].uv = glm::vec2(u, v);
        }
    }

    // 4) Triangulate neighboring samples, skipping triangles that straddle a
    //    depth discontinuity (they would stretch into long "rubber sheets").
    std::vector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(cols - 1) * (rows - 1) * 6);
    size_t dropped = 0;

    auto tryTriangle = [&](size_t a, size_t b, size_t c) {
        if (!valid[a] || !valid[b] || !valid[c]) {
            ++dropped;
            return;
        }
        if (s.cutDiscontinuities && !s.flatPlane) {
            const float zmin = std::min({zs[a], zs[b], zs[c]});
            const float zmax = std::max({zs[a], zs[b], zs[c]});
            if (zmax / zmin - 1.0f > s.discontinuityThreshold) {
                ++dropped;
                return;
            }
        }
        // Counter-clockwise as seen from the original camera.
        indices.push_back(static_cast<uint32_t>(a));
        indices.push_back(static_cast<uint32_t>(b));
        indices.push_back(static_cast<uint32_t>(c));
    };

    for (int j = 0; j < rows - 1; ++j) {
        for (int i = 0; i < cols - 1; ++i) {
            const size_t i00 = static_cast<size_t>(j) * cols + i;
            const size_t i10 = i00 + 1;
            const size_t i01 = i00 + cols;
            const size_t i11 = i01 + 1;
            tryTriangle(i00, i01, i10);
            tryTriangle(i10, i01, i11);
        }
    }

    if (indices.empty()) {
        result.error = "All triangles were removed. Lower the background clip or raise the edge threshold.";
        return result;
    }

    // 5) Solidify (optional): inflate a back surface behind the visible one and stitch the
    //    silhouette with side walls, so the subject becomes a closed volume that casts
    //    believable shadows and can be orbited. Each part is as deep as it is wide (scaled by
    //    `thickness`), from a Poisson inflation of the silhouette.
    std::vector<Vertex> backVerts;
    std::vector<uint32_t> backIdx, sideIdx;
    std::vector<Vertex> sideVerts;
    const bool solid = s.solidify && useMask && !s.flatPlane;
    if (solid) {
        std::vector<char> used(n, 0);
        for (uint32_t i : indices) used[i] = 1;
        const std::vector<float> dist = distanceToSilhouette(used, cols, rows);
        // Body = mid-surface +/- local radius. The mid-surface is the model's depth smoothed
        // inside the matte (keeps the pose: a leg stepping forward, arms in front), the radius
        // comes from the silhouette alone (Poisson inflation), and the model's fine relief
        // (face, folds) rides on the front. Both surfaces are re-projected through the same
        // pixel, so from the photo camera the silhouette is unchanged.
        const std::vector<float> rpix = inflationRadius(used, cols, rows, dist);
        const float cellPerZ = 2.0f * halfH / static_cast<float>(rows - 1);  // cell size / distance
        // Rim pixels carry the background's depth (the model blurs across silhouettes), which
        // drags narrow parts like the head backwards. Trust the interior: weight by distance
        // from the rim, so the rim inherits its depth from inside the body.
        std::vector<float> wIn(n, 0.0f);
        for (size_t k = 0; k < n; ++k)
            if (used[k]) {
                const float t = std::clamp((dist[k] - 1.5f) / 5.0f, 0.0f, 1.0f);
                wIn[k] = 1e-3f + t * t;
            }
        std::vector<float> zmid = maskedBlur(zs, used, cols, rows, std::max(2.5f, rows / 45.0f), &wIn);
        {
            // Depth maps tilt subjects with the floor (feet near, head far). Remove most of the
            // vertical lean (fit z = a + b*row) and cap the remaining spread to a plausible
            // fraction of the subject's height, so a standing person stays upright.
            double sw = 0, sv = 0, sz = 0, svv = 0, svz = 0;
            int r0 = rows, r1 = -1;
            std::vector<float> zsorted;
            for (size_t k = 0; k < n; ++k)
                if (used[k]) {
                    const double wv = wIn[k], v = static_cast<double>(k / cols);
                    sw += wv; sv += wv * v; sz += wv * zmid[k]; svv += wv * v * v; svz += wv * v * zmid[k];
                    r0 = std::min(r0, static_cast<int>(k / cols));
                    r1 = std::max(r1, static_cast<int>(k / cols));
                    zsorted.push_back(zmid[k]);
                }
            if (sw > 0 && !zsorted.empty()) {
                const double vm = sv / sw, zm = sz / sw;
                const double var = svv / sw - vm * vm;
                const double slope = var > 1e-9 ? (svz / sw - vm * zm) / var : 0.0;
                std::nth_element(zsorted.begin(), zsorted.begin() + zsorted.size() / 2, zsorted.end());
                const float zmed = zsorted[zsorted.size() / 2];
                const float heightW = static_cast<float>(r1 - r0 + 1) * cellPerZ * zmed;
                const float cap = 0.16f * heightW;
                for (size_t k = 0; k < n; ++k)
                    if (used[k]) {
                        const float detilt = static_cast<float>(slope * (static_cast<double>(k / cols) - vm)) ;  // full: residual pose depth is kept below
                        const float dz = zmid[k] - detilt - zmed;
                        zmid[k] = zmed + cap * std::tanh(dz / cap);  // soft clamp
                    }
            }
        }
        auto project = [&](size_t k, float z) {
            const float u = static_cast<float>(k % cols) / (cols - 1);
            const float v = static_cast<float>(k / cols) / (rows - 1);
            return glm::vec3((2.0f * u - 1.0f) * halfW * z, (1.0f - 2.0f * v) * halfH * z, -z);
        };
        backVerts.resize(n);
        for (size_t k = 0; k < n; ++k) {
            backVerts[k] = verts[k];
            if (!used[k]) continue;
            const float zc = zmid[k];
            const float r = std::max(rpix[k], 0.35f) * cellPerZ * zc * s.thickness;
            const float detail = std::clamp(zs[k] - zc, -0.4f * r, 0.4f * r);
            const float zf = std::max(zc - r + detail, 1e-3f);
            const float zb = zc + r;
            verts[k].position = project(k, zf);
            backVerts[k].position = project(k, zb);
            zs[k] = zf;
        }
        // back faces: reversed winding
        for (size_t t = 0; t + 2 < indices.size(); t += 3) {
            backIdx.push_back(indices[t]);
            backIdx.push_back(indices[t + 2]);
            backIdx.push_back(indices[t + 1]);
        }
        // boundary edges (used by exactly one triangle) -> side walls
        std::map<std::pair<uint32_t, uint32_t>, int> edgeCount;
        for (size_t t = 0; t + 2 < indices.size(); t += 3)
            for (int e = 0; e < 3; ++e) {
                uint32_t a = indices[t + e], b = indices[t + (e + 1) % 3];
                edgeCount[std::minmax(a, b)]++;
            }
        for (size_t t = 0; t + 2 < indices.size(); t += 3)
            for (int e = 0; e < 3; ++e) {
                const uint32_t a = indices[t + e], b = indices[t + (e + 1) % 3];
                if (edgeCount[std::minmax(a, b)] != 1) continue;
                const uint32_t base = static_cast<uint32_t>(sideVerts.size());
                Vertex fa = verts[a], fb = verts[b], ba = backVerts[a], bb = backVerts[b];
                sideVerts.insert(sideVerts.end(), {fa, fb, bb, ba});
                // front triangle is CCW from the camera: walking a->b keeps the interior on
                // the left, so (a, b, b', a') reversed faces outward.
                sideIdx.insert(sideIdx.end(), {base, base + 3, base + 2, base, base + 2, base + 1});
                const glm::vec3 cTri = (verts[indices[t]].position + verts[indices[t + 1]].position +
                                        verts[indices[t + 2]].position) / 3.0f;
                const glm::vec3 mid = 0.5f * (fa.position + fb.position);
                const glm::vec3 view = glm::normalize(mid);
                glm::vec3 outward = mid - cTri;
                outward -= view * glm::dot(outward, view);
                const glm::vec3 fn = glm::cross(ba.position - fa.position, bb.position - fa.position);
                if (glm::dot(fn, outward) < 0.0f) {
                    const size_t k = sideIdx.size() - 6;
                    std::swap(sideIdx[k + 1], sideIdx[k + 2]);
                    std::swap(sideIdx[k + 4], sideIdx[k + 5]);
                }
            }
    }

    // 6) Compact: drop vertices no triangle uses.
    std::vector<uint32_t> remap(n, std::numeric_limits<uint32_t>::max());
    MeshData& mesh = result.mesh;
    mesh.vertices.reserve(n);
    for (uint32_t& idx : indices) {
        if (remap[idx] == std::numeric_limits<uint32_t>::max()) {
            remap[idx] = static_cast<uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(verts[idx]);
        }
        idx = remap[idx];
    }
    mesh.indices = std::move(indices);
    if (solid) {
        std::vector<uint32_t> remapB(n, std::numeric_limits<uint32_t>::max());
        for (uint32_t idx : backIdx) {
            if (remapB[idx] == std::numeric_limits<uint32_t>::max()) {
                remapB[idx] = static_cast<uint32_t>(mesh.vertices.size());
                mesh.vertices.push_back(backVerts[idx]);
            }
            mesh.indices.push_back(remapB[idx]);
        }
        const uint32_t sideBase = static_cast<uint32_t>(mesh.vertices.size());
        mesh.vertices.insert(mesh.vertices.end(), sideVerts.begin(), sideVerts.end());
        for (uint32_t i : sideIdx) mesh.indices.push_back(sideBase + i);
    }

    // 7) Normals + bounds (front, back and sides share no vertices: creases stay sharp).
    mesh.computeNormals();
    mesh.computeBounds();

    result.ok = true;
    result.stats.gridCols = cols;
    result.stats.gridRows = rows;
    result.stats.vertexCount = mesh.vertices.size();
    result.stats.triangleCount = mesh.triangleCount();
    result.stats.droppedTriangles = dropped;
    result.stats.usedMask = useMask;
    result.stats.solid = solid;
    result.stats.timeMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
}
