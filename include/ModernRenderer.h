#pragma once
// ModernRenderer.h — HDR deferred PBR pipeline ("Renderer v3").
//
// Frame graph (render resolution = window * renderScale):
//   sky probes (on change) ─► cascaded shadow maps ─► G-buffer (batches, terrain, grass, photo)
//   ─► GTAO (½ res) + bilateral blur ─► deferred lighting (sun, IBL, sky) ─► point-light volumes
//   ─► scene copy ─► water (SSR + refraction) ─► fountain particles ─► volumetric fog (½ res)
//   ─► composite (+ analytic aerial perspective) ─► TAA ─► auto-exposure ─► bloom
//   ─► display transform (tonemap, grade, sharpen, grain) at window resolution.
//
// OpenGL 4.1 core only (macOS), no compute shaders: everything is a raster pass.

#include "Camera.h"
#include "Lighting.h"
#include "Scene.h"
#include "Shader.h"
#include "World.h"

#include <glad/gl.h>
#include <glm/glm.hpp>

#include <string>
#include <vector>

struct GraphicsSettings {
    int preset = 2;  // 0 Low, 1 Medium, 2 High, 3 Ultra
    float renderScale = 0.75f;

    // Anti-aliasing / reconstruction
    bool taa = true;
    float taaFeedback = 0.92f;
    float sharpen = 0.4f;

    // Shadows
    bool shadows = true;
    int shadowRes = 2048;
    int cascades = 4;
    float shadowDistance = 180.0f;
    float cascadeLambda = 0.82f;
    bool pcss = true;
    float sunSoftness = 1.0f;
    bool contactShadows = true;
    bool cloudShadows = true;
    bool grassShadows = false;
    bool shadowThrottle = false;  // update far cascades every other frame

    // Ambient
    bool ibl = true;
    float iblIntensity = 1.0f;
    bool ao = true;
    float aoRadius = 1.4f;
    int aoSlices = 2;
    int aoSteps = 6;

    // Atmosphere & media
    bool volumetrics = true;
    float fogDensity = 0.0035f;
    float fogHeight = 18.0f;     // scale height (m)
    float anisotropy = 0.72f;
    float volIntensity = 1.0f;
    int volSteps = 24;
    float volDistance = 220.0f;
    float sunScale = 1.0f;

    // Surfaces
    bool ssr = true;
    bool pointLights = true;
    bool particles = true;
    float grassDistanceScale = 1.0f;
    float treeLodDistance = 260.0f;

    // Camera / post
    bool bloom = true;
    float bloomIntensity = 0.05f;
    bool autoExposure = true;
    float exposureComp = 0.0f;   // EV
    float minEV = -3.5f;
    float maxEV = 6.0f;
    int tonemapper = 0;          // 0 AgX, 1 ACES, 2 PBR Neutral, 3 Reinhard
    float contrast = 1.05f;
    float saturation = 1.05f;
    float temperature = 0.0f;
    float tint = 0.0f;
    float vignette = 0.28f;
    float grain = 0.025f;
    float chromatic = 0.0f;

    // Depth of field (camera / photo mode)
    bool dof = false;
    float focusDistance = 20.0f;  // m
    float fStop = 2.8f;
    float dofMaxCoc = 20.0f;      // px at 1080p
    bool focusProbe = false;      // read back the scene depth at the screen center (autofocus)

    int debugView = 0;  // see UI
};

struct FrameStats {
    size_t trianglesMain = 0;
    size_t trianglesShadow = 0;
    int renderW = 0, renderH = 0;
    int pointLights = 0;
    int probeUpdates = 0;
};

class ModernRenderer {
public:
    bool init(const std::string& shaderDir, std::string* error);
    bool reloadShaders(std::string* error);
    void shutdown();

    void render(const World& world, const Scene* photoScene, bool showPhoto, const Camera& camera,
                const LightingSystem& lighting, float timeSeconds, float dt, GLuint outFbo, int outW,
                int outH);

    void applyPreset(int preset);
    void resetHistory() { historyValid_ = false; exposureValid_ = false; }
    void invalidateProbes() { probeDirty_ = true; }
    size_t gpuBytes() const;

    GraphicsSettings settings;
    FrameStats stats;
    GLuint photoNormalTex = 0;
    float focusProbeDistance = -1.0f;  // result of settings.focusProbe (m), -1 = sky
    float photoRoughness = 0.65f;

private:
    struct Targets {
        int w = 0, h = 0;
        GLuint gAlbedo = 0, gNormal = 0, gEmissive = 0, gDepth = 0, fboG = 0;
        GLuint hdrA = 0, fboHdrA = 0, hdrB = 0, fboHdrB = 0;
        GLuint sceneCopy = 0, depthCopy = 0, fboCopy = 0;
        GLuint history[2] = {0, 0}, fboHistory[2] = {0, 0};
        GLuint aoRaw = 0, aoBlur = 0, fboAoRaw = 0, fboAoBlur = 0;
        GLuint vol = 0, fboVol = 0;
        GLuint dofA = 0, dofB = 0, fboDofA = 0, fboDofB = 0;
        static constexpr int kBloomLevels = 6;
        GLuint bloom[kBloomLevels] = {}, fboBloom[kBloomLevels] = {};
        int bloomW[kBloomLevels] = {}, bloomH[kBloomLevels] = {};
    };

    bool loadShaders(std::string* error);
    void createStatic();
    void ensureTargets(int w, int h);
    void destroyTargets();
    void ensureShadowMap();
    void updateProbes(const SkyState& sky, const SkySettings& ss, float time);
    void computeCascades(const Camera& camera, float aspect, const glm::vec3& lightDir);
    void setShadowUniforms(const Shader& sh, int unitCmp, int unitRaw) const;
    void setSkyUniforms(const Shader& sh, const SkySettings& ss, float time) const;
    void drawFullscreen() const;

    std::string shaderDir_;
    Shader forestG_, forestShadow_, dofCoc_, dofBlur_, dofComposite_;
    Shader gbuffer_, gbufferGrass_, shadow_, shadowGrass_, skyProbe_, irradiance_, prefilter_,
        brdfLut_, gtao_, aoBlur_, lighting_, pointLight_, water_, particles_, volumetric_,
        composite_, taa_, luminance_, exposure_, bloomDown_, bloomUp_, final_;

    Targets t_;
    GLuint emptyVao_ = 0;
    GLuint whiteTex_ = 0;

    // IBL
    static constexpr int kSkySize = 128;
    static constexpr int kIrrSize = 32;
    static constexpr int kPrefilterMips = 6;
    GLuint skyCube_ = 0, envCube_ = 0, irrCube_ = 0, prefCube_ = 0, brdfLutTex_ = 0, cubeFbo_ = 0;
    bool probeDirty_ = true;
    glm::vec3 probeSunDir_{0.0f};
    float probeCloud_ = -1.0f, probeTurb_ = -1.0f, probeTime_ = -100.0f;

    // Shadows
    GLuint shadowTex_ = 0, shadowFbo_ = 0, samplerCmp_ = 0, samplerRaw_ = 0;
    int shadowSize_ = 0;
    glm::mat4 cascadeMat_[4];
    float cascadeSplit_[4] = {};
    float cascadeTexel_[4] = {};
    float cascadeDepth_[4] = {};

    // Exposure
    GLuint lumTex_ = 0, lumFbo_ = 0, expTex_[2] = {0, 0}, expFbo_[2] = {0, 0};
    int expIndex_ = 0;
    bool exposureValid_ = false;

    // Light volumes
    GLuint lightVao_ = 0, lightVbo_ = 0, lightIbo_ = 0, lightInstVbo_ = 0;
    GLsizei lightIndexCount_ = 0;

    // Temporal state
    unsigned frame_ = 0;
    int historyIndex_ = 0;
    bool historyValid_ = false;
    glm::mat4 prevViewProj_{1.0f};
};
