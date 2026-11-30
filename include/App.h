#pragma once
// App.h — application shell and integration (Member 5: UI, Integration, Testing)
//
// Owns the window, the main loop and every subsystem, and wires the pipeline:
//   upload -> validate -> Python depth (async) -> reconstruction -> render.

#include "Camera.h"
#include "DepthEstimator.h"
#include "Image.h"
#include "Lighting.h"
#include "PhotoMode.h"
#include "WalkMode.h"
#include "Reconstruction.h"
#include "Renderer.h"
#include "Scene.h"
#include "Texture.h"
#include "World.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <filesystem>
#include <string>
#include <vector>

struct AppPaths {
    std::filesystem::path root;
    std::filesystem::path shaders;
    std::filesystem::path aiScript;
    std::filesystem::path cacheDir;
    std::filesystem::path outputDir;
};

enum class StatusLevel { Info, Busy, Success, Error };

struct AppOptions {
    int width = 1600;
    int height = 900;
    std::string imagePath;       // optional image to load on start
    std::string depthPath;       // optional precomputed depth map
    std::string screenshotPath;  // if set: render a few frames, save, exit (CI / smoke test)
    std::string worldId;         // royal_garden | beach | forest
    bool dummyDepth = false;     // use synthetic depth instead of the model
    float yawDeg = 0.0f;         // initial camera orbit (for --screenshot comparisons)
    float pitchDeg = 0.0f;
    bool exportOriginalView = false;  // with --screenshot: also export PSNR/SSIM renders
    float timeOfDay = -1.0f;          // --time H
    int debugView = 0;                // --debug N
    int preset = -1;                  // --preset 0..3
    bool classic = false;             // --classic
    bool hasCam = false;              // --cam tx,ty,tz,yawDeg,pitchDeg,dist
    float cam[6] = {0, 0, 0, 0, 0, 10};
    int warmupFrames = 8;
    float photoDemo = -2.0f;
    bool walk = false;
    bool hasPlace = false;            // --place x,z,yawDeg: put the subject there (placement test)
    float place[3] = {0, 0, 0};
    bool pickCenter = false;          // --pickcenter: place the subject where the screen centre points (pick test)
    bool walkForward = false;         // --walkfwd: scripted sprint forward (collision test)                // --walk: start in first-person walk mode          // --photo D: enter drone mode (D<0 HUD only; 0..1 print development)
};

class App {
public:
    bool init(const AppOptions& options);
    void run();
    void shutdown();

    void onFileDrop(int count, const char** paths);

private:
    // ---- Pipeline ----
    void loadDemoScene();
    bool loadWorld(const std::string& worldId);
    void frameWorldView();
    bool loadImage(const std::string& path);
    void startDepthEstimation();
    void pollDepthJob();
    bool loadDepthFile(const std::string& path);
    void applyDepth(DepthImage depth);
    void showFlatPlaceholder();
    void rebuildMesh();
    void placePhotoInWorld();
    void frameOriginalView();
    void resetAll();
    static std::string normalizeDroppedPath(const char* raw);

    // ---- Frame ----
    void handleInput(float dt);
    void drawUI();
    void drawControlPanel();
    void drawPreviewPanel();
    void drawImageSection();
    void drawReconstructionSection();
    void drawCameraSection();
    void drawLightingSection();
    void drawEnvironmentSection();
    void drawWorldSection();
    void drawPerformanceSection();
    void drawGraphicsSection();

    // ---- Tools (experiments) ----
    void saveScreenshot(int fbWidth, int fbHeight, const std::string& path);
    void exportOriginalViewRenders();
    void updateBenchmark(double frameMs);
    std::string timestamp() const;
    void setStatus(StatusLevel level, const std::string& text);

    GLFWwindow* window_ = nullptr;
    AppOptions options_;
    AppPaths paths_;

    Camera camera_;
    Scene scene_;
    World world_;
    Renderer renderer_;
    LightingSystem lighting_;
    DepthEstimator depthEstimator_;
    PhotoMode photoMode_;
    WalkMode walkMode_;
    void togglePhotoMode();
    void toggleWalkMode();
    bool immersiveMode_ = true;
    std::string currentWorldId_ = "versailles";
    bool showPhotoInWorld_ = true;  // drop/load should appear in the world
    float photoHeightM_ = 1.70f;

    // Inputs
    std::string photoName_ = "demo";
    std::string currentImagePath_;   // validated photo on disk ("" for the demo)
    std::string imagePathInput_;
    std::string depthPathInput_;
    ImageRGBA photo_;     // texture source (Python-preprocessed when available)
    DepthImage depth_;
    DepthImage photoMask_;     // subject matte in use (empty if unavailable)
    DepthImage photoMaskMain_; // soft matte of the main subject from Python
    DepthImage photoPeople_;   // instance labels (value * 255 = subject rank, 0 = background)
    int subjectCount_ = 0;
    int subjectChoice_ = 1;    // 1..N = that ranked subject, 0 = everyone detected
    void applySubjectChoice();
    void keepCameraAboveGround();
    // Interactive placement (M): drag the subject over the scene, wheel turns it, Shift+wheel scales.
    bool placeMode_ = false;
    bool customPlace_ = false;   // subject stands at placePos_ instead of the world's photo spot
    bool placeSnapY_ = false;    // placePos_.y still has to be found (set from --place)
    glm::vec3 placePos_{0.0f};
    float placeYawDeg_ = 0.0f;
    glm::vec3 placedPos_{0.0f};  // where placePhotoInWorld last put the subject
    float placedYawDeg_ = 0.0f;
    void togglePlaceMode();
    // Slides the subject's footprint out of rocks/walls/trees; false if no room at all there.
    bool fitSubjectAt(glm::vec3& feet) const;
    bool pickSurface(float mouseX, float mouseY, glm::vec3& hit) const;
    float waterSurfaceAt(float x, float z) const;  // highest water level over (x, z), or -inf
    void drawPlaceHud();
    // Full-3D completion (TripoSR): predicted 360-degree mesh of the main subject.
    MeshData full3dMesh_;
    Texture2D full3dTex_;
    bool full3dReady_ = false;
    bool useFull3d_ = true;    // use the AI mesh instead of the depth relief when available
    bool full3dActive() const;  // orbit camera never dips under terrain / water / ground plane
    ImageRGBA photoAlbedo_;    // intrinsic albedo (empty if unavailable)
    bool useDelit_ = true;     // relight the shading-free albedo instead of the raw photo
    GLuint activePhotoTexture() const;
    bool autoEstimate_ = true;

    // GPU textures
    Texture2D photoTexture_;
    Texture2D originalPreview_;
    Texture2D depthPreview_;
    Texture2D photoAlbedoTex_;
    Texture2D photoNormalTex_;

    // Reconstruction
    ReconstructionSettings recon_;
    ReconstructionStats reconStats_;
    bool rebuildRequested_ = false;

    // Status
    StatusLevel statusLevel_ = StatusLevel::Info;
    std::string statusText_ = "Ready.";
    std::string lastLog_;

    // Performance
    double cpuFrameMs_ = 0.0;
    double depthSeconds_ = 0.0;
    bool vsync_ = true;
    bool showUI_ = true;
    bool screenshotRequested_ = false;
    struct Benchmark {
        bool running = false;
        int targetFrames = 300;
        std::vector<double> cpuMs;
        std::vector<double> gpuMs;
        std::string summary;
    } bench_;
};
