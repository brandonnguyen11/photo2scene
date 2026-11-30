// test_main.cpp — dependency-free unit tests for the non-GL core.
// Run with:  ctest --test-dir build --output-on-failure   (or ./build/p2s_tests)

#include "ArchKit.h"
#include "BatchBuilder.h"
#include "ImageLoader.h"

#include <map>
#include "MeshData.h"
#include "Reconstruction.h"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <tuple>
#include <cstdio>
#include <filesystem>
#include <string>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                    \
    } while (0)

static bool near(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) <= eps; }

static DepthImage makeDepth(int w, int h, float value) {
    DepthImage d;
    d.width = w;
    d.height = h;
    d.values.assign(static_cast<size_t>(w) * h, value);
    return d;
}

static void testDepthMapping() {
    std::printf("depth mapping\n");
    ReconstructionSettings s;
    s.nearDistance = 1.0f;
    s.farDistance = 4.0f;
    CHECK(near(mapDepthToDistance(1.0f, s), 1.0f));  // 1 = nearest
    CHECK(near(mapDepthToDistance(0.0f, s), 4.0f));  // 0 = farthest
    // Disparity interpolates in 1/z: halfway is 1 / ((1/4 + 1/1) / 2) = 1.6
    CHECK(near(mapDepthToDistance(0.5f, s), 1.6f));
    s.mapping = DepthMapping::Linear;
    CHECK(near(mapDepthToDistance(0.5f, s), 2.5f));
    s.invertDepth = true;
    CHECK(near(mapDepthToDistance(1.0f, s), 4.0f));
    // Monotonic: larger value -> closer.
    s = ReconstructionSettings{};
    float prev = 1e9f;
    for (int i = 0; i <= 10; ++i) {
        const float z = mapDepthToDistance(i / 10.0f, s);
        CHECK(z < prev);
        prev = z;
    }
}

static void testGridSize() {
    std::printf("grid size\n");
    int c = 0, r = 0;
    gridSizeFor(1920, 1080, 384, c, r);
    CHECK(c == 384 && r == 216);
    gridSizeFor(1080, 1920, 384, c, r);
    CHECK(r == 384 && c == 216);
    gridSizeFor(100, 50, 384, c, r);  // never upsample beyond the image
    CHECK(c == 100 && r == 50);
}

static void testFlatDepth() {
    std::printf("flat depth -> planar mesh facing the camera\n");
    ReconstructionSettings s;
    s.gridResolution = 33;
    s.smoothIterations = 0;
    const ReconstructionResult r = reconstructMesh(makeDepth(64, 64, 0.5f), s);
    CHECK(r.ok);
    CHECK(r.stats.gridCols == 33 && r.stats.gridRows == 33);
    CHECK(r.stats.triangleCount == 2u * 32u * 32u);
    CHECK(r.stats.droppedTriangles == 0);
    const float z = mapDepthToDistance(0.5f, s);
    bool allFacing = true, allOnPlane = true;
    for (const Vertex& v : r.mesh.vertices) {
        allFacing &= near(v.normal.z, 1.0f, 1e-3f);
        allOnPlane &= near(v.position.z, -z, 1e-4f);
    }
    CHECK(allFacing);
    CHECK(allOnPlane);
    // The image center projects onto the optical axis.
    bool foundCenter = false;
    for (const Vertex& v : r.mesh.vertices)
        if (near(v.uv.x, 0.5f) && near(v.uv.y, 0.5f))
            foundCenter = near(v.position.x, 0.0f) && near(v.position.y, 0.0f);
    CHECK(foundCenter);
    // Top row of the image (v = 0) is above the bottom row.
    CHECK(r.mesh.boundsMax.y > 0.0f && r.mesh.boundsMin.y < 0.0f);
}

static void testFrustumMatchesFov() {
    std::printf("vertices lie on the camera frustum\n");
    ReconstructionSettings s;
    s.gridResolution = 17;
    s.fovYDeg = 60.0f;
    s.smoothIterations = 0;
    const ReconstructionResult r = reconstructMesh(makeDepth(32, 32, 0.3f), s);
    CHECK(r.ok);
    const float halfH = std::tan(30.0f * 3.14159265f / 180.0f);
    bool ok = true;
    for (const Vertex& v : r.mesh.vertices) {
        const float projectedY = v.position.y / -v.position.z;  // y / z
        const float expected = (1.0f - 2.0f * v.uv.y) * halfH;
        ok &= near(projectedY, expected, 1e-4f);
    }
    CHECK(ok);
}

static void testDiscontinuityCut() {
    std::printf("depth edges are cut, not stretched\n");
    DepthImage d = makeDepth(64, 64, 0.1f);
    for (int y = 0; y < 64; ++y)
        for (int x = 32; x < 64; ++x) d.values[static_cast<size_t>(y) * 64 + x] = 0.95f;

    ReconstructionSettings s;
    s.gridResolution = 64;
    s.smoothIterations = 0;
    s.cutDiscontinuities = true;
    const ReconstructionResult cut = reconstructMesh(d, s);
    CHECK(cut.ok);
    CHECK(cut.stats.droppedTriangles > 0);

    s.cutDiscontinuities = false;
    const ReconstructionResult kept = reconstructMesh(d, s);
    CHECK(kept.ok);
    CHECK(kept.stats.droppedTriangles == 0);
    CHECK(kept.stats.triangleCount > cut.stats.triangleCount);
}

static void testBackgroundClipAndErrors() {
    std::printf("background clip and error handling\n");
    ReconstructionSettings s;
    s.backgroundClip = 0.5f;
    const ReconstructionResult all = reconstructMesh(makeDepth(16, 16, 0.2f), s);
    CHECK(!all.ok);  // everything clipped -> clear error, no crash
    CHECK(!all.error.empty());

    const ReconstructionResult empty = reconstructMesh(DepthImage{}, ReconstructionSettings{});
    CHECK(!empty.ok);

    DepthImage nan = makeDepth(8, 8, std::nanf(""));
    const ReconstructionResult r = reconstructMesh(nan, ReconstructionSettings{});
    CHECK(r.ok);  // invalid values are sanitized
}

static void testBilateralPreservesEdges() {
    std::printf("bilateral smoothing keeps edges\n");
    const int n = 20;
    std::vector<float> grid(n * n, 0.0f);
    for (int y = 0; y < n; ++y)
        for (int x = n / 2; x < n; ++x) grid[y * n + x] = 1.0f;
    grid[5 * n + 3] = 0.02f;  // small noise on the flat side
    bilateralSmooth(grid, n, n, 0.05f, 2);
    CHECK(grid[5 * n + 3] < 0.02f);                  // noise reduced
    CHECK(grid[5 * n + (n / 2 - 1)] < 0.05f);        // left of edge stays low
    CHECK(grid[5 * n + (n / 2)] > 0.95f);            // right of edge stays high
}

static void testImageIO() {
    std::printf("image I/O round trip\n");
    ImageRGBA img;
    img.width = 32;
    img.height = 16;
    img.pixels.resize(32 * 16 * 4);
    for (size_t i = 0; i < img.pixels.size(); i += 4) {
        const unsigned char v = static_cast<unsigned char>((i / 4) % 256);
        img.pixels[i] = img.pixels[i + 1] = img.pixels[i + 2] = v;
        img.pixels[i + 3] = 255;
    }
    const std::string path = (std::filesystem::temp_directory_path() / "p2s_test.png").string();
    CHECK(ImageLoader::savePNG(path, img));

    std::string err;
    int w = 0, h = 0;
    CHECK(ImageLoader::validateImageFile(path, &err, &w, &h));
    CHECK(w == 32 && h == 16);

    DepthImage d;
    CHECK(ImageLoader::loadDepth(path, d, &err));
    CHECK(d.width == 32 && d.height == 16);
    CHECK(near(d.values[5], 5.0f / 255.0f, 1e-3f));

    CHECK(!ImageLoader::validateImageFile("missing_file.png", &err));
    CHECK(!ImageLoader::validateImageFile("notes.txt", &err));
    std::filesystem::remove(path);
}

// Every triangle's winding must agree with its vertex normals, and normals must point
// away from the axis (lathe) / to the right of the path (sweep).
static bool windingMatchesNormals(const MeshData& m) {
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        const Vertex& a = m.vertices[m.indices[t]];
        const Vertex& b = m.vertices[m.indices[t + 1]];
        const Vertex& c = m.vertices[m.indices[t + 2]];
        const glm::vec3 fn = glm::cross(b.position - a.position, c.position - a.position);
        if (glm::length(fn) < 1e-9f) continue;
        if (glm::dot(fn, a.normal + b.normal + c.normal) < 0.0f) return false;
    }
    return true;
}

static void testArchKit() {
    std::printf("arch kit\n");
    const MeshData col = arch::lathe({{1.0f, 0.0f}, {1.0f, 2.0f}}, 32, nullptr, true, true);
    CHECK(!col.empty());
    CHECK(windingMatchesNormals(col));
    bool outward = true;
    for (const Vertex& v : col.vertices) {
        const glm::vec2 radial(v.position.x, v.position.z);
        if (glm::length(radial) > 0.5f && v.position.y > 0.01f && v.position.y < 1.99f &&
            glm::dot(radial, glm::vec2(v.normal.x, v.normal.z)) <= 0.0f)
            outward = false;
    }
    CHECK(outward);
    CHECK(near(col.boundsMax.y, 2.0f) && near(col.boundsMax.x, 1.0f, 1e-2f));

    // Fluted lathe stays consistent after numeric normals.
    const MeshData fl = arch::lathe({{1.0f, 0.0f}, {1.0f, 3.0f}}, 96,
                                    [](float a, float, float r) { return r * (1.0f - 0.05f * std::cos(24.0f * a)); },
                                    false, false);
    CHECK(windingMatchesNormals(fl));

    // Sweep of a closed rectangle path: rail-like profile normals point outward.
    const MeshData sw = arch::sweep(arch::roundedRectProfile(0.4f, 0.5f, 0.1f),
                                    {{0, 0, 0}, {4, 0, 0}, {4, 0, 4}}, {0, 1, 0}, false, true);
    CHECK(!sw.empty());
    CHECK(windingMatchesNormals(sw));

    const MeshData ico = arch::icosphere(2);
    CHECK(ico.vertices.size() == 162);
    CHECK(ico.triangleCount() == 320);
    CHECK(windingMatchesNormals(ico));
}

static void testBatchBuilder() {
    std::printf("batch builder\n");
    BatchBuilder b(10.0f);
    const MeshData box = makeBoxMesh({-0.5f, 0, -0.5f}, {0.5f, 1, 0.5f});
    b.add(box, glm::translate(glm::mat4(1.0f), glm::vec3(1, 0, 1)), {1, 0, 0}, 5, true);
    b.add(box, glm::translate(glm::mat4(1.0f), glm::vec3(2, 0, 2)), {0, 1, 0}, 7, true);
    b.add(box, glm::translate(glm::mat4(1.0f), glm::vec3(55, 0, 1)), {0, 0, 1}, 3, false);
    const BatchData d = b.build();
    CHECK(d.chunks.size() == 2);  // two cells (same-cell boxes merged)
    CHECK(d.triangleCount() == 3 * box.triangleCount());
    size_t sum = 0;
    for (const BatchChunk& c : d.chunks) sum += c.indexCount;
    CHECK(sum == d.indices.size());
    bool matsOk = true;
    for (const WorldVertex& v : d.vertices)
        if (v.color[3] != 5 && v.color[3] != 7 && v.color[3] != 3) matsOk = false;
    CHECK(matsOk);
    // Mirroring transform keeps outward winding.
    const MeshData mir = transformMesh(box, glm::scale(glm::mat4(1.0f), glm::vec3(-1, 1, 1)));
    CHECK(windingMatchesNormals(mir));
}

static void testObjLoader() {
    std::printf("OBJ loader\n");
    const std::string path = "test_quad.obj";
    {
        std::FILE* f = std::fopen(path.c_str(), "w");
        std::fputs("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                   "vn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n", f);
        std::fclose(f);
    }
    MeshData m;
    std::string err;
    CHECK(loadObjMesh(path, m, &err));
    CHECK(m.triangleCount() == 2 && m.vertices.size() == 4);
    CHECK(std::abs(m.vertices[0].uv.y - 1.0f) < 1e-6f);  // vt flipped: v = 0 at the image top
    CHECK(std::abs(m.vertices[2].normal.z - 1.0f) < 1e-6f);
    CHECK(!loadObjMesh("does_not_exist.obj", m, &err));
    std::remove(path.c_str());
}

static void testSolidify() {
    std::printf("subject matte + solidify\n");
    DepthImage depth = makeDepth(64, 64, 0.2f);
    DepthImage mask = makeDepth(64, 64, 0.0f);
    for (int y = 16; y < 48; ++y)
        for (int x = 16; x < 48; ++x) {
            depth.values[static_cast<size_t>(y) * 64 + x] = 0.8f;
            mask.values[static_cast<size_t>(y) * 64 + x] = 1.0f;
        }
    ReconstructionSettings s;
    s.gridResolution = 64;
    s.smoothIterations = 0;
    s.solidify = false;
    ReconstructionResult open = reconstructMesh(depth, s, &mask);
    CHECK(open.ok && open.stats.usedMask && !open.stats.solid);
    // Only the masked square survives (about a quarter of the grid).
    CHECK(open.stats.triangleCount < 2u * 63u * 63u / 3u);

    s.solidify = true;
    ReconstructionResult solid = reconstructMesh(depth, s, &mask);
    CHECK(solid.ok && solid.stats.solid);
    CHECK(solid.mesh.triangleCount() > 2 * open.mesh.triangleCount());
    // Closed shell: every edge (by position) is shared by exactly two triangles.
    std::map<std::pair<std::tuple<int, int, int>, std::tuple<int, int, int>>, int> edges;
    auto key = [](const glm::vec3& p) {
        return std::make_tuple(static_cast<int>(std::lround(p.x * 1e4f)), static_cast<int>(std::lround(p.y * 1e4f)),
                               static_cast<int>(std::lround(p.z * 1e4f)));
    };
    const MeshData& m = solid.mesh;
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3)
        for (int e = 0; e < 3; ++e) {
            auto a = key(m.vertices[m.indices[t + e]].position);
            auto b = key(m.vertices[m.indices[t + (e + 1) % 3]].position);
            if (a == b) continue;
            edges[std::minmax(a, b)]++;
        }
    int open1 = 0;
    for (const auto& kv : edges)
        if (kv.second == 1) ++open1;
    CHECK(open1 == 0);
    // Back surface lies behind the front (farther from the camera at the origin).
    float frontMax = 0.0f, allMax = 0.0f;
    for (const Vertex& v : open.mesh.vertices) frontMax = std::max(frontMax, glm::length(v.position));
    for (const Vertex& v : m.vertices) allMax = std::max(allMax, glm::length(v.position));
    CHECK(allMax > frontMax);

    // Normal map of a fronto-parallel plane points straight at the camera.
    const ImageRGBA nm = computeDepthNormalMap(makeDepth(32, 32, 0.5f), s, 32);
    CHECK(nm.width == 32 && nm.height == 32);
    CHECK(nm.pixels[(16 * 32 + 16) * 4 + 2] > 250);
}

int main() {
    testDepthMapping();
    testGridSize();
    testFlatDepth();
    testFrustumMatchesFov();
    testDiscontinuityCut();
    testBackgroundClipAndErrors();
    testBilateralPreservesEdges();
    testImageIO();
    testArchKit();
    testBatchBuilder();
    testSolidify();
    testObjLoader();
    std::printf("\n%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
