#pragma once
// ArchKit.h — procedural architecture & landscape kit (no OpenGL).
//
// Primitives:
//   lathe()  — surface of revolution from a 2D profile (r, y). Columns, balusters,
//              urns, basins, statues, lamp posts. Optional radius modulation r(angle, y)
//              gives fluting, acanthus leaves and drapery folds.
//   sweep()  — extrudes a 2D profile (offset, height) along a 3D polyline with mitered
//              joints. Cornices, entablatures, window architraves, hedges.
//   icosphere()/blob() — subdivided icosahedra with fBm displacement (tree canopies).
//
// Profiles are traversed so that the solid lies to the LEFT of the direction of travel;
// the outward normal is then (dy, -dx). Sharp profile corners (> creaseDeg) are split
// into separate vertex rings, so creases stay crisp while curves stay smooth.
//
// Assemblies write into a MeshSink (usually a BatchBuilder) with a world transform.
// Local convention for façade pieces: X along the façade, Y up, +Z out of the wall.

#include "BatchBuilder.h"
#include "Materials.h"
#include "MeshData.h"

#include <glm/glm.hpp>

#include <functional>
#include <vector>

namespace arch {

using Profile = std::vector<glm::vec2>;
using RadiusFn = std::function<float(float angle, float y, float r)>;

// ---- profile helpers ------------------------------------------------------
Profile catmullRom(const std::vector<glm::vec2>& ctrl, int samplesPerSegment);
void arc(Profile& p, glm::vec2 center, float radius, float a0Deg, float a1Deg, int steps);
Profile scaled(const Profile& p, float sx, float sy);

// ---- primitives ------------------------------------------------------------
MeshData lathe(const Profile& p, int segments, const RadiusFn& fn = nullptr, bool capBottom = true,
               bool capTop = true, float creaseDeg = 40.0f);
MeshData sweep(const Profile& p, const std::vector<glm::vec3>& path, const glm::vec3& up,
               bool closedPath = false, bool caps = true, float creaseDeg = 40.0f);
MeshData icosphere(int subdivisions);
MeshData blob(float radius, int subdivisions, float noiseAmp, float noiseFreq, float seed);
MeshData polygonXY(const std::vector<glm::vec2>& outline, float z = 0.0f);  // convex, +Z normal
MeshData box(const glm::vec3& mn, const glm::vec3& mx);

// Flips triangles whose winding disagrees with their vertex normals.
void orientTriangles(MeshData& m);

float noise3(const glm::vec3& p);
float fbm3(glm::vec3 p, int octaves);

// ---- common profiles --------------------------------------------------------
Profile balusterProfile(float h);
Profile urnProfile(float h);
Profile corniceProfile(float s);       // full entablature: architrave, frieze, cornice
Profile railProfile(float w, float h); // balustrade hand rail (closed, symmetric)
Profile roundedRectProfile(float w, float h, float radius);  // hedges

// ---- assemblies --------------------------------------------------------------
struct WindowSpec {
    float width = 1.7f;
    float height = 4.2f;
    bool arched = true;
    float reveal = 0.45f;
    float frame = 0.22f;
    bool keystone = true;
    bool balcony = false;
    bool hood = false;          // small cornice above a square-headed window
    int panesX = 3;
    float paneH = 0.62f;
    glm::vec3 wallCol{0.92f, 0.87f, 0.77f};
    int wallMat = matId(WorldMaterial::Stucco);
    glm::vec3 frameCol{0.95f, 0.92f, 0.85f};
    int frameMat = matId(WorldMaterial::Stone);
    glm::vec3 muntinCol{0.93f, 0.92f, 0.88f};
    glm::vec3 glassCol{0.10f, 0.13f, 0.16f};
    glm::vec3 metalCol{0.83f, 0.66f, 0.30f};
};

// One façade bay: wall with a real (recessed) window opening, reveal, glass, muntins,
// molded architrave, keystone, sill, optional gilded balcony.
void bay(MeshSink& s, const glm::mat4& xf, float bayWidth, float bayHeight, float sillY,
         const WindowSpec& w, float wallThickness = 0.6f);
// Plain wall bay without a window.
void wallPanel(MeshSink& s, const glm::mat4& xf, float bayWidth, float bayHeight,
               const glm::vec3& col, int mat, float wallThickness = 0.6f);

void column(MeshSink& s, const glm::mat4& xf, float height, float radius, const glm::vec3& col,
            int mat, bool fluted = true, int quality = 1);
void pilaster(MeshSink& s, const glm::mat4& xf, float height, float width, float depth,
              const glm::vec3& col, int mat);
void balustrade(MeshSink& s, const glm::vec3& a, const glm::vec3& b, float height,
                const glm::vec3& col, int mat, float spacing = 0.30f, int postEvery = 9);
void entablature(MeshSink& s, const glm::mat4& xf, float x0, float x1, float scale,
                 const glm::vec3& col, int mat, bool dentils = true);
void urn(MeshSink& s, const glm::mat4& xf, float h, const glm::vec3& col, int mat,
         bool flame = false, const glm::vec3& flameCol = {0.85f, 0.68f, 0.30f},
         int flameMat = matId(WorldMaterial::Gold));
void statue(MeshSink& s, const glm::mat4& xf, float h, const glm::vec3& col, int mat, float seed,
            bool pedestal = true);
// Returns the lantern center (world space) for a point light.
glm::vec3 lampPost(MeshSink& s, const glm::mat4& xf, float h);
void tree(MeshSink& s, const glm::vec3& base, float height, float spread, float seed,
          const glm::vec3& leafCol, const glm::vec3& barkCol, bool clipped = false);
void hedge(MeshSink& s, const std::vector<glm::vec3>& path, float width, float height,
           const glm::vec3& col, int mat = matId(WorldMaterial::Hedge), bool closed = false);
void topiaryCone(MeshSink& s, const glm::mat4& xf, float h, float r, const glm::vec3& col,
                 int tiers = 0);
void topiaryBall(MeshSink& s, const glm::mat4& xf, float stemH, float r, const glm::vec3& col,
                 const glm::vec3& potCol);
void orangeTreeBox(MeshSink& s, const glm::mat4& xf, float seed);

// Roof prisms (ridge along local X), sitting on y = 0 over a w x d footprint.
MeshData hippedRoof(float w, float d, float h, float hipInset);
// Extruded convex polygon (XZ outline) from y0 to y1 with caps.
MeshData prism(const std::vector<glm::vec2>& outline, float y0, float y1);

}  // namespace arch
