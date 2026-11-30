#pragma once
// World.h — data-driven immersive world (terrain, props, water, grass, sky defaults)

#include "BatchBuilder.h"
#include "Collision.h"
#include "InstancedForest.h"
#include "Materials.h"
#include "Mesh.h"
#include "Sky.h"
#include "StaticBatch.h"
#include "Terrain.h"

#include <glad/gl.h>
#include <glm/glm.hpp>

#include <functional>
#include <string>
#include <vector>

struct PhotoSpot {
    std::string name;
    glm::vec3 position{0.0f};
    float facingYawDeg = 0.0f;
};

struct WorldObject {
    std::string name;
    Mesh mesh;
    glm::mat4 model{1.0f};
    glm::vec3 baseColor{0.7f};
    WorldMaterial material = WorldMaterial::Plain;
    bool castsShadow = true;
    bool visible = true;
    bool twoSided = false;
};

// A body of water (rendered by the water shader).
struct WaterBody {
    Mesh mesh;
    glm::mat4 model{1.0f};
    float level = 0.0f;
    float waveScale = 0.2f;
    float clipRadius = 0.0f;     // >0: circular clip in local XZ
    float shoreZ = 1e6f;         // discard inland of this world Z (beach)
    float clarity = 1.0f;
    glm::vec3 deepColor{0.02f, 0.12f, 0.22f};     // sRGB
    glm::vec3 shallowColor{0.15f, 0.45f, 0.48f};  // sRGB
    glm::vec3 boundsMin{0.0f}, boundsMax{0.0f};   // local mesh bounds (walk-mode water test)
};

// A separately transformed batch animated every frame (e.g. a walking castle).
struct AnimatedProp {
    StaticBatch batch;
    glm::mat4 model{1.0f};
    glm::vec3 localCenter{0.0f};
    float radius = 10.0f;
    int kind = 0;  // world-specific animation id
};

// Point light placed by the world (lanterns). Brightness scales with night.
struct WorldLight {
    glm::vec3 position{0.0f};
    glm::vec3 color{1.0f, 0.75f, 0.45f};  // linear
    float intensity = 8.0f;
    float radius = 9.0f;
    bool nightOnly = true;
};

// GPU-simulated fountain jet (stateless particles).
struct FountainJet {
    glm::vec3 origin{0.0f};
    glm::vec3 velocity{0.0f, 6.0f, 0.0f};
    float spread = 0.06f;
    float size = 0.06f;
    float ring = 0.0f;
    int count = 600;
    float gravity = 9.81f;           // negative = buoyant (smoke)
    glm::vec3 tint{1.0f};
    float opacity = 0.9f;
};

struct GrassInstance {
    glm::vec4 posScale{0, 0, 0, 1};  // xyz + uniform scale
    float yaw = 0.0f;
    float phase = 0.0f;
};

struct WorldDesc {
    std::string name = "World";
    std::string id = "world";
    std::string builder;  // royal_garden | beach | forest
    TerrainDesc terrain;
    SkySettings sky;
    std::vector<PhotoSpot> photoSpots;
    bool hasWater = false;
    glm::vec3 waterCenter{0.0f};
    float waterSize = 80.0f;
    float waterLevel = 0.0f;
    float waterWaveScale = 1.0f;   // ocean ~1, calm pool ~0.2
    float waterRadius = 0.0f;      // >0 → circular pool (disc + clip)
    float waterShoreZ = 1e6f;      // discard water inland of this Z (beach)
    bool waterCircular = false;
    int grassCount = 60000;
    float grassFar = 70.0f;
};

// Height field used by the Versailles world (terraces stepping down to the canal).
float versaillesHeight(float x, float z);
float loireHeight(float x, float z);
glm::vec2 loireSplat(float x, float z);
float forestWorldHeight(float x, float z);
glm::vec2 forestWorldSplat(float x, float z);
float beachExtraHeight(float x, float z);
glm::vec2 versaillesSplat(float x, float z);
MeshData makeGrassClumpMesh();

class World {
public:
    bool loadFromFile(const std::string& path, std::string* error);
    bool loadFromDesc(const WorldDesc& desc, std::string* error);
    void shutdown();

    void update(float timeSeconds, float dt);

    const WorldDesc& desc() const { return desc_; }
    Terrain& terrain() { return terrain_; }
    const Terrain& terrain() const { return terrain_; }
    Sky& sky() { return sky_; }
    const Sky& sky() const { return sky_; }

    const std::vector<WorldObject>& objects() const { return objects_; }
    const StaticBatch& staticBatch() const { return batch_; }
    const CollisionWorld& collision() const { return collision_; }
    const std::vector<AnimatedProp>& animated() const { return animated_; }
    // Walk mode: is (x, z) water deeper than wading depth?
    bool waterTooDeep(float x, float z, float groundY, float maxDepth = 1.05f) const;
    // Uploads instanced trees/rocks/plants and makes every solid one a collider: a cylinder
    // around the species' base footprint (trunk, rock, bush). Instances under 0.6 m tall
    // (flowers, grass tufts, low vegetables) stay soft.
    // Collider for a solid static prop (statue, vase, fountain tier, bench, rock, wall piece...).
    void autoCollider(const glm::vec3& mn, const glm::vec3& mx, int material);
    void uploadForest(const std::vector<ForestSpecies>& species, const std::vector<std::vector<ForestInstance>>& inst,
                      float cellSize);
    // Boxes for steps joining a deck's shore end to the terrain: the deck spans x in
    // [xc - halfW, xc + halfW] and ends at z = endZ, with land toward +dirZ. Steps go down to
    // the ground if the deck is higher, or up from the deck if the bank is higher. Empty if
    // the two already meet within a comfortable step.
    std::vector<std::pair<glm::vec3, glm::vec3>> landingSteps(float xc, float endZ, float halfW, float deckTop,
                                                             float dirZ) const;
    const InstancedForest& forest() const { return forest_; }
    bool terrainSplat() const { return terrainSplat_; }
    float causticLevel() const { return causticLevel_; }
    float sandTop() const { return sandTop_; }
    const std::vector<WaterBody>& waters() const { return waters_; }
    const std::vector<WorldLight>& lights() const { return lights_; }
    const std::vector<FountainJet>& jets() const { return jets_; }
    size_t triangleCount() const { return batch_.triangleCount(); }
    float grassFar() const { return desc_.grassFar; }
    glm::vec3 grassColor() const { return grassColor_; }
    const Mesh& terrainMesh() const { return terrainGpu_; }
    const Mesh& backdropMesh() const { return backdropGpu_; }
    const Mesh& waterMesh() const { return waterGpu_; }
    const Mesh& grassMesh() const { return grassGpu_; }
    bool hasGrass() const { return grassGpu_.instanceCount() > 0; }
    bool hasWater() const { return !waters_.empty(); }

    glm::vec3 center() const { return center_; }
    float radius() const { return radius_; }
    const std::vector<PhotoSpot>& photoSpots() const { return desc_.photoSpots; }

    glm::vec3 terrainColor() const { return desc_.terrain.baseColor; }
    WorldMaterial terrainMaterial() const { return terrainMaterial_; }
    glm::vec3 backdropColor() const { return backdropColor_; }
    glm::vec3 waterDeepColor() const { return waterDeep_; }
    glm::vec3 waterShallowColor() const { return waterShallow_; }

    float timeSeconds() const { return timeSeconds_; }
    float windStrength() const { return sky_.settings.windStrength; }

private:
    void buildRoyalGarden();
    void buildBeach();
    void buildForest();
    void buildVersailles();
    void buildLoireGarden();
    void addAnimatedProp(const BatchData& data, int kind, const glm::vec3& localCenter, float radius);
    void collideBox(const glm::vec3& mn, const glm::vec3& mx) { collision_.addBox(mn, mx); }
    void collideCyl(float x, float z, float r, float y0, float y1) { collision_.addCylinder({x, z}, r, y0, y1); }
    void collideEllipse(glm::vec2 c, glm::vec2 r, float y0, float y1) { collision_.addEllipse(c, r, y0, y1); }
    void buildBeachV3();
    void buildForestV3();
    WaterBody& addWater(MeshData mesh, const glm::mat4& model, float level, float waveScale,
                        const glm::vec3& deep, const glm::vec3& shallow, float clarity = 1.0f);
    void buildGrass(int count, float minX, float maxX, float minZ, float maxZ,
                    const std::function<bool(float, float)>& mask);
    void addBox(const std::string& name, const glm::vec3& minC, const glm::vec3& maxC,
                const glm::vec3& color, bool castShadow = true,
                WorldMaterial material = WorldMaterial::Plain);
    void addMesh(const std::string& name, MeshData data, const glm::mat4& model,
                 const glm::vec3& color, bool castShadow = true,
                 WorldMaterial material = WorldMaterial::Plain);
    void finishBounds();
    void updateAnimated(float t);

    WorldDesc desc_;
    Terrain terrain_;
    Sky sky_;
    Mesh terrainGpu_;
    Mesh backdropGpu_;
    Mesh waterGpu_;
    Mesh grassGpu_;
    std::vector<WorldObject> objects_;
    BatchBuilder builder_{28.0f};
    StaticBatch batch_;
    InstancedForest forest_;
    CollisionWorld collision_{16.0f};
    std::vector<AnimatedProp> animated_;
    std::vector<ForestInstance> forestColliderSource_;
    std::vector<glm::vec3> attachedJetLocal_;  // local offsets of emitters riding the castle
    bool terrainSplat_ = false;
    float causticLevel_ = -1e4f;
    float sandTop_ = -1e4f;
    std::vector<WaterBody> waters_;
    std::vector<WorldLight> lights_;
    std::vector<FountainJet> jets_;
    glm::vec3 grassColor_{0.28f, 0.58f, 0.20f};
    float grassScale_ = 1.0f;
    glm::vec3 center_{0.0f, 1.0f, 0.0f};
    float radius_ = 40.0f;
    WorldMaterial terrainMaterial_ = WorldMaterial::Grass;
    glm::vec3 backdropColor_{0.35f, 0.45f, 0.28f};
    glm::vec3 waterDeep_{0.02f, 0.12f, 0.22f};
    glm::vec3 waterShallow_{0.15f, 0.45f, 0.48f};
    float timeSeconds_ = 0.0f;
};
