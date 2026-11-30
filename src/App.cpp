#include "App.h"

#include "ImageLoader.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>

namespace fs = std::filesystem;

#ifndef P2S_SOURCE_DIR
#define P2S_SOURCE_DIR "."
#endif

namespace {

// Finds the folder that contains shaders/ (works from the build dir or the repo root).
fs::path findProjectRoot() {
    const fs::path cwd = fs::current_path();
    const fs::path candidates[] = {cwd, cwd / "..", cwd / ".." / "..", fs::u8path(P2S_SOURCE_DIR)};
    for (const fs::path& c : candidates) {
        std::error_code ec;
        if (fs::exists(c / "shaders" / "fragment.glsl", ec)) return fs::weakly_canonical(c, ec);
    }
    return cwd;
}

void glfwErrorCallback(int code, const char* description) {
    std::fprintf(stderr, "GLFW error %d: %s\n", code, description);
}

// Procedural demo input so the renderer and lighting can be developed before the
// AI pipeline exists (Weeks 1-4). Flat colors with no baked shading.
void makeDemoInputs(ImageRGBA& rgb, DepthImage& depth) {
    const int w = 640, h = 440;
    rgb.width = depth.width = w;
    rgb.height = depth.height = h;
    rgb.pixels.assign(static_cast<size_t>(w) * h * 4, 255);
    depth.values.assign(static_cast<size_t>(w) * h, 0.0f);

    const float sphereCx = 0.36f * w, sphereCy = 0.52f * h, sphereR = 0.24f * h;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t k = static_cast<size_t>(y) * w + x;
            const float fy = static_cast<float>(y) / h;
            // Background wall (far) with a floor that comes closer toward the bottom.
            float d = fy < 0.7f ? 0.12f : 0.12f + (fy - 0.7f) / 0.3f * 0.55f;
            unsigned char r = 70, g = 110, b = 150;
            if (fy >= 0.7f) {
                const bool tile = (((x / 40) + (y / 20)) & 1) != 0;
                r = tile ? 190 : 160;
                g = tile ? 170 : 140;
                b = tile ? 140 : 115;
            } else if ((x / 16) % 2 == 0) {
                r = 80; g = 120; b = 160;
            }
            // Box on the right (flat front face, medium depth).
            if (x > 0.62f * w && x < 0.86f * w && y > 0.32f * h && y < 0.78f * h) {
                d = 0.55f;
                const bool stripe = ((y / 12) % 2) == 0;
                r = stripe ? 220 : 200; g = stripe ? 120 : 95; b = 60;
            }
            // Sphere (closest), depth follows the sphere's surface.
            const float dx = (x - sphereCx) / sphereR, dy = (y - sphereCy) / sphereR;
            const float rr = dx * dx + dy * dy;
            if (rr < 1.0f) {
                d = 0.7f + 0.28f * std::sqrt(1.0f - rr);
                const bool check = ((static_cast<int>((dx + 1) * 4) + static_cast<int>((dy + 1) * 4)) & 1) != 0;
                r = check ? 235 : 90; g = check ? 235 : 190; b = check ? 235 : 120;
            }
            depth.values[k] = d;
            rgb.pixels[k * 4 + 0] = r;
            rgb.pixels[k * 4 + 1] = g;
            rgb.pixels[k * 4 + 2] = b;
        }
    }
}

}  // namespace

// ===========================================================================
// Lifecycle
// ===========================================================================
bool App::init(const AppOptions& options) {
    options_ = options;

    paths_.root = findProjectRoot();
    paths_.shaders = paths_.root / "shaders";
    paths_.aiScript = paths_.root / "ai" / "depth_estimation.py";
    paths_.cacheDir = paths_.root / "cache";
    paths_.outputDir = paths_.root / "outputs";
    std::error_code ec;
    fs::create_directories(paths_.cacheDir, ec);
    fs::create_directories(paths_.outputDir, ec);

    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW\n");
        return false;
    }

    // OpenGL 4.1 core: the highest version macOS supports, also fine on Windows/Linux.
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);  // required on macOS
    // No MSAA on the default framebuffer: the modern pipeline renders off-screen with TAA.

    window_ = glfwCreateWindow(options.width, options.height, "Photo2Scene", nullptr, nullptr);
    if (!window_) {
        std::fprintf(stderr, "Failed to create an OpenGL 4.1 core window. Update your GPU driver.\n");
        glfwTerminate();
        return false;
    }
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(vsync_ ? 1 : 0);

    if (!gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress))) {
        std::fprintf(stderr, "Failed to load OpenGL functions (GLAD)\n");
        return false;
    }
    std::printf("OpenGL %s | %s\n", reinterpret_cast<const char*>(glGetString(GL_VERSION)),
                reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
    std::printf("Project root: %s\n", paths_.root.u8string().c_str());

    glfwSetWindowUserPointer(window_, this);
    glfwSetDropCallback(window_, [](GLFWwindow* w, int count, const char** paths) {
        static_cast<App*>(glfwGetWindowUserPointer(w))->onFileDrop(count, paths);
    });

    // Dear ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;  // always start from the default layout (predictable demos)
    ImGui::StyleColorsDark();
    ImGui::GetStyle().WindowRounding = 6.0f;
    ImGui::GetStyle().FrameRounding = 4.0f;
    ImGui_ImplGlfw_InitForOpenGL(window_, true);
    ImGui_ImplOpenGL3_Init("#version 410");

    glEnable(GL_MULTISAMPLE);

    std::string error;
    if (!renderer_.init(paths_.shaders.u8string(), &error)) {
        std::fprintf(stderr, "Renderer init failed:\n%s\n", error.c_str());
        return false;
    }
    if (!photoMode_.init(paths_.shaders.u8string(), paths_.outputDir / "polaroids", &error)) {
        std::fprintf(stderr, "Photo mode init failed:\n%s\n", error.c_str());
        return false;
    }
    scene_.init();
    lighting_.resetDefaults();
    // Immersive worlds use the analytic sun; keep fill lights off by default.
    for (auto& p : lighting_.settings.points) p.enabled = false;

    depthEstimator_.config.pythonExe = defaultPythonExecutable(paths_.root.u8string());
    depthEstimator_.config.scriptPath = paths_.aiScript.u8string();
    depthEstimator_.config.outputDir = paths_.cacheDir.u8string();
    depthEstimator_.config.dummy = options.dummyDepth;

    if (!options.worldId.empty()) currentWorldId_ = options.worldId;
    if (!loadWorld(currentWorldId_)) {
        std::fprintf(stderr, "Falling back to v1 demo scene.\n");
        immersiveMode_ = false;
        loadDemoScene();
    }
    if (!options.screenshotPath.empty()) showUI_ = false;
    if (options.timeOfDay >= 0.0f) world_.sky().settings.timeOfDayHours = options.timeOfDay;
    if (options.preset >= 0) renderer_.modern.applyPreset(options.preset);
    renderer_.modern.settings.debugView = options.debugView;
    renderer_.settings.modern = !options.classic;
    if (options.hasCam) {
        camera_.setHome({options.cam[0], options.cam[1], options.cam[2]}, options.cam[5],
                        glm::radians(options.cam[3]), glm::radians(options.cam[4]), 55.0f);
        camera_.reset();
    }
    if (options.hasPlace) {
        customPlace_ = placeSnapY_ = true;
        placePos_ = {options.place[0], 0.0f, options.place[1]};
        placeYawDeg_ = options.place[2];
    }
    if (options.walk) {
        toggleWalkMode();
        walkMode_.autoForward = options.walkForward;
    }
    if (options.photoDemo > -1.5f) {
        togglePhotoMode();
        if (options.photoDemo >= 0.0f) photoMode_.debugShoot(options.photoDemo);
    }

    if (!options.imagePath.empty()) {
        if (!options.depthPath.empty()) autoEstimate_ = false;
        loadImage(options.imagePath);
    }
    if (!options.depthPath.empty()) loadDepthFile(options.depthPath);
    return true;
}

void App::shutdown() {
    photoTexture_.destroy();
    photoAlbedoTex_.destroy();
    photoNormalTex_.destroy();
    originalPreview_.destroy();
    depthPreview_.destroy();
    photoMode_.shutdown();
    world_.shutdown();
    scene_.shutdown();
    renderer_.shutdown();
    if (window_) {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }
    glfwTerminate();
}

void App::run() {
    double last = glfwGetTime();
    int smokeFrames = 0;

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window_, &fbW, &fbH);
        if (fbW == 0 || fbH == 0) {  // minimized
            glfwWaitEventsTimeout(0.1);
            continue;
        }

        const double now = glfwGetTime();
        const float dt = static_cast<float>(now - last);
        cpuFrameMs_ = (now - last) * 1000.0;
        last = now;

        pollDepthJob();
        world_.update(static_cast<float>(now), dt);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        handleInput(dt);
        if (!walkMode_.active() && !photoMode_.active()) keepCameraAboveGround();
        if (walkMode_.active()) {
            walkMode_.update(dt, static_cast<float>(now), camera_, world_, window_);
            walkMode_.drawHud(static_cast<float>(now));
        } else if (photoMode_.active()) {
            photoMode_.update(dt, static_cast<float>(now), camera_, world_.terrain(), renderer_.modern.settings,
                              renderer_.modern.focusProbeDistance);
            photoMode_.drawOverlay(static_cast<float>(now));
            const std::string st = photoMode_.takeStatus();
            if (!st.empty()) setStatus(StatusLevel::Info, st);
        } else if (showUI_) {
            drawUI();
        }
        drawPlaceHud();
        if (rebuildRequested_) {
            rebuildRequested_ = false;
            rebuildMesh();
        }
        ImGui::Render();

        RenderTarget target;
        target.width = fbW;
        target.height = fbH;
        renderer_.settings.showPhotoMesh = showPhotoInWorld_;
        if (immersiveMode_) {
            renderer_.renderWorld(world_, &scene_, camera_, lighting_, static_cast<float>(now),
                                  target, dt);
        } else {
            renderer_.render(scene_, camera_, lighting_, target);
        }

        photoMode_.afterSceneRender(fbW, fbH, static_cast<float>(now));

        if (screenshotRequested_) {  // scene only, without UI
            screenshotRequested_ = false;
            const std::string path = (paths_.outputDir / ("screenshot_" + timestamp() + ".png")).u8string();
            saveScreenshot(fbW, fbH, path);
        }

        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        // Smoke-test mode: wait for any depth job, render a few frames, save, quit.
        if (!options_.screenshotPath.empty() && !depthEstimator_.busy()) {
            if (smokeFrames == 0 && (!immersiveMode_ || options_.yawDeg != 0.0f ||
                                    options_.pitchDeg != 0.0f)) {
                // Only override orbit when explicitly requested (keeps world framing).
                camera_.yaw = glm::radians(options_.yawDeg);
                camera_.pitch = glm::radians(options_.pitchDeg);
            }
            if (++smokeFrames == options_.warmupFrames) {
                saveScreenshot(fbW, fbH, options_.screenshotPath);
                if (walkMode_.active())
                    std::printf("[walk] feet at (%.2f, %.2f, %.2f)\n", walkMode_.feet().x, walkMode_.feet().y, walkMode_.feet().z);
                const FrameStats& st = renderer_.modern.stats;
                std::printf("[perf] gpu %.2f ms | cpu %.2f ms | render %dx%d | tris main %zu shadow %zu | "
                            "world %zu tris | lights %d | colliders %zu\n",
                            renderer_.gpuFrameMs(), cpuFrameMs_, st.renderW, st.renderH, st.trianglesMain,
                            st.trianglesShadow, world_.triangleCount(), st.pointLights, world_.collision().size());
                if (scene_.photo().visible && immersiveMode_)
                    std::printf("[subject] feet at (%.2f, %.2f, %.2f)\n", placedPos_.x, placedPos_.y, placedPos_.z);
                if (options_.exportOriginalView) exportOriginalViewRenders();
                glfwSetWindowShouldClose(window_, GLFW_TRUE);
            }
        }

        glfwSwapBuffers(window_);
        updateBenchmark(cpuFrameMs_);
    }
}

// ===========================================================================
// Pipeline
// ===========================================================================
void App::setStatus(StatusLevel level, const std::string& text) {
    statusLevel_ = level;
    statusText_ = text;
    std::printf("[status] %s\n", text.c_str());
}

void App::loadDemoScene() {
    ImageRGBA rgb;
    DepthImage depth;
    makeDemoInputs(rgb, depth);
    photoName_ = "demo";
    currentImagePath_.clear();
    originalPreview_.create(rgb, false);
    photo_ = std::move(rgb);
    photoTexture_.create(photo_);
    applyDepth(std::move(depth));
    setStatus(StatusLevel::Info, "Demo scene loaded. Drop a photo onto the window to begin.");
}

bool App::loadWorld(const std::string& worldId) {
    const fs::path path = paths_.root / "assets" / "worlds" / (worldId + ".json");
    std::string error;
    if (!world_.loadFromFile(path.u8string(), &error)) {
        setStatus(StatusLevel::Error, error);
        return false;
    }
    currentWorldId_ = worldId;
    immersiveMode_ = true;
    placeMode_ = false;
    customPlace_ = false;
    scene_.showGround = false;  // world provides terrain
    lighting_.settings.specularStrength = 0.12f;
    for (auto& p : lighting_.settings.points) p.enabled = false;
    frameWorldView();
    setStatus(StatusLevel::Success, "Loaded world: " + world_.desc().name);
    return true;
}

void App::frameWorldView() {
    // Eye-level-ish view with enough sky in frame for the analytic atmosphere.
    glm::vec3 target(0.0f, 1.5f, 0.0f);
    float dist = 24.0f;
    float yaw = glm::radians(-28.0f);
    float pitch = glm::radians(8.0f);
    if (currentWorldId_ == "beach") {
        target = {2.0f, 1.4f, -4.0f};
        dist = 22.0f;
        yaw = glm::radians(200.0f);  // look toward the ocean (−Z)
        pitch = glm::radians(4.0f);
    } else if (currentWorldId_ == "versailles") {
        // Latona parterre looking back up the staircase at the garden front.
        target = {0.0f, 9.0f, 60.0f};
        dist = 95.0f;
        yaw = glm::radians(180.0f);
        pitch = glm::radians(4.0f);
    } else if (currentWorldId_ == "forest") {
        // from the clearing toward the lake and the castle's hill
        target = {-15.0f, 9.0f, -190.0f};
        dist = 200.0f;
        yaw = glm::radians(6.0f);
        pitch = glm::radians(1.5f);
    } else if (currentWorldId_ == "royal_garden") {
        // from the ornamental garden toward the château, the Loire beyond
        target = {-34.0f, 9.0f, -37.0f};
        dist = 150.0f;
        yaw = glm::radians(205.0f);
        pitch = glm::radians(14.0f);
    } else {
        // yaw=180 puts the eye on −Z looking toward +Z (palace / fountain axis).
        target = {0.0f, 1.8f, 6.0f};
        dist = 28.0f;
        yaw = glm::radians(180.0f);
        pitch = glm::radians(7.0f);
    }
    if (currentWorldId_ != "versailles" && currentWorldId_ != "royal_garden" && currentWorldId_ != "forest")
        target.y = world_.terrain().heightAt(target.x, target.z) + 1.6f;
    camera_.setHome(target, dist, yaw, pitch, 55.0f);
    camera_.farPlane = currentWorldId_ == "beach" ? 2500.0f : 3200.0f;
    camera_.nearPlane = 0.1f;
    camera_.reset();
}

bool App::loadImage(const std::string& path) {
    if (depthEstimator_.busy()) {
        setStatus(StatusLevel::Error, "Please wait for the current depth estimation to finish.");
        return false;
    }
    std::string error;
    int w = 0, h = 0;
    if (!ImageLoader::validateImageFile(path, &error, &w, &h)) {
        setStatus(StatusLevel::Error, error);
        return false;
    }
    ImageRGBA img;
    if (!ImageLoader::loadRGBA(path, img, &error)) {
        setStatus(StatusLevel::Error, error);
        return false;
    }

    currentImagePath_ = path;
    imagePathInput_ = path;
    photoName_ = fs::u8path(path).stem().u8string();
    originalPreview_.create(img, false);
    photo_ = std::move(img);
    photoTexture_.create(photo_);
    depth_ = DepthImage{};
    photoMask_ = DepthImage{};
    photoAlbedo_ = ImageRGBA{};
    photoAlbedoTex_.destroy();
    photoNormalTex_.destroy();
    renderer_.modern.photoNormalTex = 0;
    depthPreview_.destroy();
    showFlatPlaceholder();

    if (immersiveMode_) {
        showPhotoInWorld_ = true;
        placePhotoInWorld();
        setStatus(StatusLevel::Info, "Loaded " + photoName_ + " into the world. Estimating depth...");
    } else {
        setStatus(StatusLevel::Info, "Loaded " + photoName_ + " (" + std::to_string(w) + "x" +
                                         std::to_string(h) + ").");
    }
    if (autoEstimate_) startDepthEstimation();
    return true;
}

void App::showFlatPlaceholder() {
    // Until depth arrives, show the photo on a flat plane (Experiment 5 baseline).
    DepthImage flat;
    flat.width = std::max(2, photo_.width / 8);
    flat.height = std::max(2, photo_.height / 8);
    flat.values.assign(static_cast<size_t>(flat.width) * flat.height, 0.5f);
    ReconstructionSettings s = recon_;
    s.flatPlane = true;
    s.gridResolution = 8;
    ReconstructionResult r = reconstructMesh(flat, s);
    if (r.ok) {
        scene_.setReconstruction(r.mesh, photoTexture_.id());
        reconStats_ = r.stats;
        if (immersiveMode_) placePhotoInWorld();
        else frameOriginalView();
    }
}

void App::placePhotoInWorld() {
    if (!scene_.hasReconstruction()) return;

    // Reconstruction is in photo-camera space (origin looking down −Z). Scale to a
    // human height, plant the feet on a photo spot, and face the spot's yaw.
    PhotoSpot spot;
    const auto& spots = world_.photoSpots();
    if (!spots.empty()) spot = spots.front();
    else {
        spot.position = {0.0f, 0.0f, -8.0f};
        spot.facingYawDeg = 0.0f;
    }

    glm::vec3 pos = spot.position;
    float yawDeg = spot.facingYawDeg;
    if (customPlace_) {
        pos = placePos_;
        yawDeg = placeYawDeg_;
    }
    // Stand on whatever is there: terrain, or a deck / terrace / step within 3 m above it
    // (the beach spot is on the pier; terrain height alone would bury the subject in it).
    // A position picked with the mouse already lies on the surface that was clicked.
    if (!customPlace_ || placeSnapY_) {
        const float t = world_.terrain().heightAt(pos.x, pos.z);
        pos.y = world_.collision().groundHeight(pos.x, pos.z, t + 2.5f, 0.5f, t);
    }
    {
        glm::vec3 fitted = pos;  // never inside a rock, wall, trunk or statue
        if (fitSubjectAt(fitted)) pos = fitted;
    }
    placedPos_ = pos;
    placedYawDeg_ = yawDeg;

    const float height = std::max(scene_.boundsMax().y - scene_.boundsMin().y, 0.15f);
    const float scale = photoHeightM_ / height;
    const glm::vec3 pivot(0.5f * (scene_.boundsMin().x + scene_.boundsMax().x),
                          scene_.boundsMin().y,
                          0.5f * (scene_.boundsMin().z + scene_.boundsMax().z));

    glm::mat4 model = glm::translate(glm::mat4(1.0f), pos);
    model = glm::rotate(model, glm::radians(yawDeg), glm::vec3(0, 1, 0));
    // Recon "front" faces the camera (+Z); flip so the person faces along the spot yaw.
    model = glm::rotate(model, glm::radians(180.0f), glm::vec3(0, 1, 0));
    model = glm::scale(model, glm::vec3(scale));
    model = glm::translate(model, -pivot);

    scene_.photo().model = model;
    scene_.photo().visible = true;
    scene_.showGround = false;
    showPhotoInWorld_ = true;
}

void App::startDepthEstimation() {
    if (currentImagePath_.empty()) {
        setStatus(StatusLevel::Error, "Load a photo first (the demo scene has no file on disk).");
        return;
    }
    if (!depthEstimator_.start(currentImagePath_)) {
        setStatus(StatusLevel::Error, "A depth estimation job is already running.");
        return;
    }
    setStatus(StatusLevel::Busy, "Estimating depth for " + photoName_ + "...");
}

void App::pollDepthJob() {
    DepthJobResult r;
    if (!depthEstimator_.poll(r)) return;

    lastLog_ = r.log;
    if (r.full3d) {
        if (!r.ok) {
            setStatus(StatusLevel::Error, "Full-3D completion failed (depth relief kept): " + r.error);
            return;
        }
        std::string e;
        ImageRGBA tex;
        if (!loadObjMesh(r.objPath, full3dMesh_, &e) || !ImageLoader::loadRGBA(r.texPath, tex, &e)) {
            setStatus(StatusLevel::Error, "Could not load the full-3D mesh: " + e);
            return;
        }
        full3dTex_.create(tex);
        full3dReady_ = true;
        rebuildMesh();
        char buf[160];
        std::snprintf(buf, sizeof(buf), "AI full-3D model ready (%zu triangles, %.1f s). Toggle it under Subject & solid body.",
                      full3dMesh_.triangleCount(), r.seconds);
        setStatus(StatusLevel::Success, buf);
        return;
    }
    depthSeconds_ = r.seconds;
    if (!r.ok) {
        setStatus(StatusLevel::Error, "Depth estimation failed: " + r.error);
        return;
    }

    ImageRGBA rgb;
    DepthImage depth;
    std::string error;
    if (!ImageLoader::loadRGBA(r.rgbPath, rgb, &error) ||
        !ImageLoader::loadDepth(r.depthPath, depth, &error)) {
        setStatus(StatusLevel::Error, error);
        return;
    }
    // Use Python's preprocessed RGB as the texture: it has the same orientation
    // (EXIF applied) and resolution as the depth map, so they line up exactly.
    photo_ = std::move(rgb);
    photoTexture_.create(photo_);
    photoMask_ = DepthImage{};
    photoMaskMain_ = DepthImage{};
    photoPeople_ = DepthImage{};
    subjectCount_ = 0;
    subjectChoice_ = 1;
    photoAlbedo_ = ImageRGBA{};
    photoAlbedoTex_.destroy();
    if (!r.maskPath.empty()) {
        std::string e2;
        if (!ImageLoader::loadDepth(r.maskPath, photoMaskMain_, &e2)) photoMaskMain_ = DepthImage{};
    }
    if (!r.peoplePath.empty()) {
        std::string e2;
        if (ImageLoader::loadDepth(r.peoplePath, photoPeople_, &e2)) {
            for (float v : photoPeople_.values) subjectCount_ = std::max(subjectCount_, static_cast<int>(std::lround(v * 255.0f)));
        } else {
            photoPeople_ = DepthImage{};
        }
    }
    applySubjectChoice();
    if (!r.albedoPath.empty()) {
        std::string e2;
        if (ImageLoader::loadRGBA(r.albedoPath, photoAlbedo_, &e2)) photoAlbedoTex_.create(photoAlbedo_);
        else photoAlbedo_ = ImageRGBA{};
    }
    full3dReady_ = false;
    full3dMesh_ = MeshData{};
    full3dTex_.destroy();
    depthPathInput_ = r.depthPath;
    applyDepth(std::move(depth));

    char buf[160];
    std::snprintf(buf, sizeof(buf), "Depth estimated in %.1f s.", r.seconds);
    setStatus(StatusLevel::Success, buf);
    // Then let TripoSR predict the hidden back of the main subject (shown when it is ready).
    if (depthEstimator_.config.full3d && !depthEstimator_.config.dummy && !r.maskPath.empty()) {
        std::string stem = fs::u8path(r.rgbPath).filename().u8string();
        if (stem.size() > 8) stem = stem.substr(0, stem.size() - 8);  // strip "_rgb.png"
        if (depthEstimator_.startFull3D(r.rgbPath, r.maskPath, stem))
            setStatus(StatusLevel::Busy, std::string(buf) + " Predicting the full 3D shape (TripoSR)...");
    }
}

bool App::loadDepthFile(const std::string& path) {
    std::string error;
    if (!ImageLoader::validateImageFile(path, &error)) {
        setStatus(StatusLevel::Error, error);
        return false;
    }
    DepthImage depth;
    if (!ImageLoader::loadDepth(path, depth, &error)) {
        setStatus(StatusLevel::Error, error);
        return false;
    }
    std::string note;
    if (!photo_.empty()) {
        const float a1 = static_cast<float>(photo_.width) / photo_.height;
        const float a2 = static_cast<float>(depth.width) / depth.height;
        if (std::abs(a1 - a2) / a1 > 0.02f) note = " Warning: aspect ratio differs from the photo.";
    }
    depthPathInput_ = path;
    applyDepth(std::move(depth));
    setStatus(note.empty() ? StatusLevel::Success : StatusLevel::Error,
              "Loaded depth map " + fs::u8path(path).filename().u8string() + "." + note);
    return true;
}

void App::applyDepth(DepthImage depth) {
    depth_ = std::move(depth);
    depthPreview_.create(ImageLoader::colorizeDepth(depth_), false);
    rebuildMesh();
    if (immersiveMode_ && options_.pickCenter) {  // scripted test of the mouse-drag ray pick
        const ImGuiIO& io = ImGui::GetIO();
        glm::vec3 hit;
        if (pickSurface(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f, hit)) {
            placePos_ = hit;
            customPlace_ = true;
            placeSnapY_ = false;
            std::printf("[pick] centre ray hit (%.2f, %.2f, %.2f)\n", hit.x, hit.y, hit.z);
        }
    }
    if (immersiveMode_) {
        placePhotoInWorld();
        // Orbit the planted photo instead of jumping back to the v1 photo camera.
        const glm::vec3 focus = scene_.photo().model * glm::vec4(scene_.center(), 1.0f);
        // The photographed side faces the spot's yaw + 180: orbit from that side, a bit off-axis.
        const float faceYaw = world_.photoSpots().empty() ? 0.0f : world_.photoSpots().front().facingYawDeg;
        camera_.setHome(focus + glm::vec3(0.0f, photoHeightM_ * 0.45f, 0.0f), photoHeightM_ * 3.2f,
                        glm::radians(faceYaw + 180.0f + 28.0f), glm::radians(8.0f), 50.0f);
        camera_.farPlane = currentWorldId_ == "versailles" ? 3000.0f : 1500.0f;
        if (options_.hasCam)  // scripted view (--cam, target relative to the planted photo) wins
            camera_.setHome(focus + glm::vec3(options_.cam[0], options_.cam[1], options_.cam[2]), options_.cam[5],
                            glm::radians(options_.cam[3]), glm::radians(options_.cam[4]), 55.0f);
        camera_.reset();
    } else {
        frameOriginalView();
        lighting_.placePointLights(scene_.center(), scene_.radius());
    }
}

float App::waterSurfaceAt(float x, float z) const {
    float h = -1e30f;
    for (const WaterBody& w : world_.waters()) {
        const glm::vec3 a = glm::vec3(w.model * glm::vec4(w.boundsMin, 1.0f));
        const glm::vec3 b = glm::vec3(w.model * glm::vec4(w.boundsMax, 1.0f));
        if (x >= std::min(a.x, b.x) && x <= std::max(a.x, b.x) && z >= std::min(a.z, b.z) && z <= std::max(a.z, b.z))
            h = std::max(h, w.level);
    }
    return h;
}

bool App::pickSurface(float mx, float my, glm::vec3& hit) const {
    // Ray through the cursor, marched against "what you could stand on": terrain, walkable
    // collider tops (decks, terraces, steps, roofs) and water surfaces; bisection refines the hit.
    const ImGuiIO& io = ImGui::GetIO();
    const float w = io.DisplaySize.x, h = io.DisplaySize.y;
    if (w <= 0.0f || h <= 0.0f) return false;
    const glm::mat4 inv = glm::inverse(camera_.projection(w / h) * camera_.view());
    const glm::vec2 ndc(2.0f * mx / w - 1.0f, 1.0f - 2.0f * my / h);
    const glm::vec4 a = inv * glm::vec4(ndc, -1.0f, 1.0f), b = inv * glm::vec4(ndc, 1.0f, 1.0f);
    const glm::vec3 o = glm::vec3(a) / a.w;
    const glm::vec3 d = glm::normalize(glm::vec3(b) / b.w - o);
    auto surface = [&](const glm::vec3& p) {
        const float t = world_.terrain().heightAt(p.x, p.z);
        float g = world_.collision().groundHeight(p.x, p.z, p.y, 0.0f, t);
        const float wl = waterSurfaceAt(p.x, p.z);
        if (wl <= p.y) g = std::max(g, wl);
        return g;
    };
    float prev = 0.0f, t = 0.05f;
    const float maxT = std::min(camera_.farPlane, 2500.0f);
    while (t < maxT) {
        const glm::vec3 p = o + d * t;
        // Ray went into something solid (a wall, a statue): stand on top of it, never inside.
        if (world_.collision().blocked({p.x, p.z}, 0.01f, p.y - 0.02f, p.y + 0.02f, 0.0f)) {
            const float tg = world_.terrain().heightAt(p.x, p.z);
            hit = {p.x, world_.collision().groundHeight(p.x, p.z, p.y + 200.0f, 0.0f, tg), p.z};
            return true;
        }
        if (p.y <= surface(p)) {
            float lo = prev, hi = t;
            for (int i = 0; i < 24; ++i) {
                const float m = 0.5f * (lo + hi);
                const glm::vec3 q = o + d * m;
                (q.y <= surface(q) ? hi : lo) = m;
            }
            const glm::vec3 q = o + d * hi;
            hit = {q.x, surface(q), q.z};
            return true;
        }
        prev = t;
        t += std::max(0.1f, t * 0.01f);
    }
    return false;
}

bool App::fitSubjectAt(glm::vec3& pos) const {
    if (!scene_.hasReconstruction()) return true;
    const float h = std::max(scene_.boundsMax().y - scene_.boundsMin().y, 0.15f);
    const glm::vec3 ext = (scene_.boundsMax() - scene_.boundsMin()) * (photoHeightM_ / h);
    const float r = std::max(0.5f * std::max(ext.x, ext.z) * 0.8f, 0.1f);  // footprint circle
    const CollisionWorld& cw = world_.collision();
    constexpr float kStep = 0.3f;  // kerbs, plinth edges and deck lips may be overhung
    glm::vec2 q(pos.x, pos.z);
    float feet = pos.y;
    for (int i = 0; i < 4; ++i) {
        q = cw.pushOut(q, r, feet, feet + photoHeightM_, kStep);
        const float t = world_.terrain().heightAt(q.x, q.y);
        feet = cw.groundHeight(q.x, q.y, pos.y + kStep, 0.0f, t);  // same level as dropped: never climbs
    }
    if (!cw.blocked(q, r, feet, feet + photoHeightM_, kStep)) {
        pos = {q.x, feet, q.y};
        return true;
    }
    // Wedged between obstacles (pushed out of a cabin into the trees beside it): spiral out
    // from the requested spot and take the nearest place with room for the whole footprint.
    const glm::vec2 c(pos.x, pos.z);
    const float maxR = 2.0f * r + 4.0f;
    for (int i = 1; i < 400; ++i) {
        const float rad = std::sqrt(static_cast<float>(i)) * std::max(0.25f, 0.35f * r);
        if (rad > maxR) break;
        const float a = i * 2.39996f;
        const glm::vec2 p = c + rad * glm::vec2(std::cos(a), std::sin(a));
        const float t = world_.terrain().heightAt(p.x, p.y);
        const float g = cw.groundHeight(p.x, p.y, pos.y + kStep, 0.0f, t);
        if (!cw.blocked(p, r, g, g + photoHeightM_, kStep) && !world_.waterTooDeep(p.x, p.y, g, 0.3f)) {
            pos = {p.x, g, p.y};
            return true;
        }
    }
    return false;
}

void App::togglePlaceMode() {
    if (placeMode_) {
        placeMode_ = false;
        // Orbit the subject where it now stands: ready for a drone photo (F).
        const glm::vec3 focus = scene_.photo().model * glm::vec4(scene_.center(), 1.0f);
        camera_.target = focus;
        camera_.distance = std::max(photoHeightM_ * 3.2f, 2.0f);
        setStatus(StatusLevel::Info, "Subject placed. Press F for the drone camera to take its photo.");
        return;
    }
    if (!immersiveMode_ || !scene_.hasReconstruction()) {
        setStatus(StatusLevel::Error, "Load a photo into a world first, then press M to move it.");
        return;
    }
    if (walkMode_.active()) toggleWalkMode();
    if (photoMode_.active()) togglePhotoMode();
    placeMode_ = true;
    placePos_ = placedPos_;
    placeYawDeg_ = placedYawDeg_;
    placeSnapY_ = false;
    setStatus(StatusLevel::Info, "Placing: drag to move, wheel to turn, Shift+wheel to resize, Enter/Esc when done.");
}

void App::drawPlaceHud() {
    if (!placeMode_) return;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    const float fs = std::max(14.0f, vp->Size.y * 0.02f);
    ImFont* f = ImGui::GetFont();
    char top[96];
    std::snprintf(top, sizeof(top), "PLACE SUBJECT   %.0f deg   %.2f m tall", std::fmod(std::fmod(placeYawDeg_, 360.0f) + 360.0f, 360.0f),
                  photoHeightM_);
    const char* hint = "Left-drag: move  |  Wheel: turn  |  Shift+wheel: resize  |  Right-drag: orbit  |  Enter / Esc / M: done";
    const ImVec2 ts = f->CalcTextSizeA(fs * 0.85f, 1e9f, 0.0f, hint);
    const float cx = vp->Pos.x + vp->Size.x * 0.5f, y = vp->Pos.y + vp->Size.y - fs * 2.2f;
    dl->AddRectFilled(ImVec2(cx - ts.x * 0.5f - 12, y - fs * 1.4f), ImVec2(cx + ts.x * 0.5f + 12, y + fs * 1.1f),
                      IM_COL32(0, 0, 0, 120), 8.0f);
    const ImVec2 t1 = f->CalcTextSizeA(fs, 1e9f, 0.0f, top);
    dl->AddText(f, fs, ImVec2(cx - t1.x * 0.5f, y - fs * 1.25f), IM_COL32(255, 220, 120, 240), top);
    dl->AddText(f, fs * 0.85f, ImVec2(cx - ts.x * 0.5f, y), IM_COL32(255, 255, 255, 220), hint);
}

void App::keepCameraAboveGround() {
    // Height the eye must stay above at (x, z): terrain (sampled around the eye so the near
    // plane never clips a slope) or the surface of any pool/lake/river it is over; in the
    // classic viewer, the ground plane under the reconstruction.
    float margin = 0.6f;  // clears low box hedges and kerbs too
    auto floorAt = [&](float x, float z) -> float {
        if (!immersiveMode_) return scene_.ground().model[3].y;
        float h = -1e30f;
        constexpr float r = 0.6f;
        const glm::vec2 offs[5] = {{0, 0}, {r, 0}, {-r, 0}, {0, r}, {0, -r}};
        for (const glm::vec2& o : offs) h = std::max(h, world_.terrain().heightAt(x + o.x, z + o.y));
        return std::max(h, waterSurfaceAt(x, z) + 0.15f);
    };
    if (!immersiveMode_) {
        if (!scene_.showGround || !scene_.hasReconstruction()) return;
        margin = 0.01f + 0.01f * scene_.radius();
    }
    // The orbit target itself must not be buried (panning down into a hill).
    const float tFloor = floorAt(camera_.target.x, camera_.target.z) + 0.05f;
    if (camera_.target.y < tFloor) camera_.target.y = tFloor;
    for (int it = 0; it < 3; ++it) {  // the eye moves horizontally as pitch changes: refine
        const glm::vec3 eye = camera_.position();
        const float need = floorAt(eye.x, eye.z) + margin;
        if (eye.y >= need) return;
        const float s = (need - camera_.target.y) / std::max(camera_.distance, 1e-4f);
        if (s < 0.999f) camera_.pitch = std::min(std::max(camera_.pitch, std::asin(s) + 1e-3f), 1.55f);
        else camera_.target.y += need - eye.y;  // orbiting from right above the ground: lift
    }
}

void App::applySubjectChoice() {
    // Rank 1 uses Python's soft matte; other choices are cut from the instance label map
    // (hard labels, feathered by a 3x3 box so the rim still gets soft alpha).
    if (subjectChoice_ == 1 || photoPeople_.empty()) {
        photoMask_ = photoMaskMain_;
        return;
    }
    const int w = photoPeople_.width, h = photoPeople_.height;
    std::vector<float> hard(photoPeople_.values.size());
    for (size_t i = 0; i < hard.size(); ++i) {
        const int lab = static_cast<int>(std::lround(photoPeople_.values[i] * 255.0f));
        hard[i] = (subjectChoice_ == 0 ? lab > 0 : lab == subjectChoice_) ? 1.0f : 0.0f;
    }
    photoMask_ = photoPeople_;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    sum += hard[static_cast<size_t>(std::clamp(y + dy, 0, h - 1)) * w + std::clamp(x + dx, 0, w - 1)];
            // erode by ~1 px: rim vertices must not sample the background's depth
            photoMask_.values[static_cast<size_t>(y) * w + x] = std::clamp((sum / 9.0f - 0.35f) / 0.65f, 0.0f, 1.0f);
        }
}

void App::rebuildMesh() {
    if (depth_.empty()) return;
    ReconstructionResult r = reconstructMesh(depth_, recon_, photoMask_.empty() ? nullptr : &photoMask_);
    if (!r.ok) {
        setStatus(StatusLevel::Error, "Reconstruction failed: " + r.error);
        return;
    }
    reconStats_ = r.stats;
    if (full3dActive()) {
        // Fit the predicted mesh into the depth reconstruction's box: same height, centred on it,
        // so placement, framing and the original-view camera all keep working.
        MeshData m = full3dMesh_;
        const glm::vec3 tc = 0.5f * (r.mesh.boundsMin + r.mesh.boundsMax);
        const glm::vec3 sc = 0.5f * (m.boundsMin + m.boundsMax);
        const float k = (r.mesh.boundsMax.y - r.mesh.boundsMin.y) / std::max(m.boundsMax.y - m.boundsMin.y, 1e-6f);
        for (Vertex& v : m.vertices) v.position = tc + (v.position - sc) * k;
        m.computeBounds();
        reconStats_.vertexCount = m.vertices.size();
        reconStats_.triangleCount = m.triangleCount();
        reconStats_.solid = true;
        scene_.setReconstruction(m, full3dTex_.id());
        renderer_.modern.photoNormalTex = 0;  // the depth normal map is in photo UVs, not atlas UVs
        if (immersiveMode_) placePhotoInWorld();
        return;
    }
    scene_.setReconstruction(r.mesh, activePhotoTexture());
    photoNormalTex_.create(computeDepthNormalMap(depth_, recon_), false);
    renderer_.modern.photoNormalTex = photoNormalTex_.id();
    if (immersiveMode_) placePhotoInWorld();
}

bool App::full3dActive() const {
    // The prediction is of the main subject only, cut out: other subject choices, the
    // un-isolated photo and the flat-plane baseline use the depth relief.
    return useFull3d_ && full3dReady_ && full3dTex_.valid() && recon_.isolateSubject && !recon_.flatPlane &&
           subjectChoice_ == 1 && !photoMask_.empty();
}

GLuint App::activePhotoTexture() const {
    if (useDelit_ && photoAlbedoTex_.valid() && immersiveMode_) return photoAlbedoTex_.id();
    return photoTexture_.id();
}

void App::frameOriginalView() {
    // Eye at the origin (where the photo was taken), looking at the mesh center.
    const float zc = std::max(-scene_.center().z, 0.1f);
    camera_.setHome(glm::vec3(0.0f, 0.0f, -zc), zc, 0.0f, 0.0f, recon_.fovYDeg);
    camera_.reset();
}

void App::resetAll() {
    recon_ = ReconstructionSettings{};
    lighting_.resetDefaults();
    for (auto& p : lighting_.settings.points) p.enabled = false;
    renderer_.settings = RenderSettings{};
    scene_.setEnvironment(0);
    scene_.showSky = true;
    if (immersiveMode_) {
        scene_.showGround = false;
        loadWorld(currentWorldId_);
    } else {
        scene_.showGround = true;
        if (!depth_.empty()) {
            rebuildMesh();
            lighting_.placePointLights(scene_.center(), scene_.radius());
        }
        frameOriginalView();
    }
    setStatus(StatusLevel::Info, "All settings reset to defaults.");
}

std::string App::normalizeDroppedPath(const char* raw) {
    if (!raw) return {};
    std::string path = raw;
    // Some platforms hand us file:// URLs instead of plain paths.
    if (path.rfind("file://", 0) == 0) {
        path = path.substr(7);
        // file:///Users/... → /Users/...
        if (path.size() >= 2 && path[0] == '/' && path[1] == '/') path = path.substr(1);
    }
#if defined(_WIN32)
    // file:///C:/... → C:/...
    if (path.size() >= 3 && path[0] == '/' && std::isalpha(static_cast<unsigned char>(path[1])) &&
        path[2] == ':') {
        path.erase(path.begin());
    }
#endif
    // Percent-decode common escapes (spaces, etc.).
    std::string out;
    out.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] == '%' && i + 2 < path.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hex(path[i + 1]), lo = hex(path[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(path[i]);
    }
    return out;
}

void App::onFileDrop(int count, const char** paths) {
    if (count <= 0) return;
    const std::string path = normalizeDroppedPath(paths[0]);
    if (path.empty()) {
        setStatus(StatusLevel::Error, "Drop failed: empty path.");
        return;
    }
    std::string lower = fs::u8path(path).filename().u8string();
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // A file with "depth" in its name is treated as a depth map; anything else is a photo.
    if (lower.find("depth") != std::string::npos) loadDepthFile(path);
    else loadImage(path);
}

// ===========================================================================
// Input
// ===========================================================================
void App::toggleWalkMode() {
    if (walkMode_.active()) {
        walkMode_.exit(camera_, window_);
        setStatus(StatusLevel::Info, "Left walk mode.");
    } else {
        if (photoMode_.active()) photoMode_.exit(camera_, renderer_.modern.settings);
        if (!immersiveMode_) return;
        walkMode_.enter(camera_, world_, options_.screenshotPath.empty() ? window_ : nullptr);
        setStatus(StatusLevel::Info, walkMode_.takeStatus());
    }
}

void App::togglePhotoMode() {
    if (walkMode_.active()) walkMode_.exit(camera_, window_);
    if (photoMode_.active()) {
        photoMode_.exit(camera_, renderer_.modern.settings);
        setStatus(StatusLevel::Info, "Left drone photo mode.");
    } else {
        if (!renderer_.settings.modern) renderer_.settings.modern = true;  // needs the modern pipeline (DOF)
        photoMode_.enter(camera_, renderer_.modern.settings);
    }
}

void App::handleInput(float dt) {
    ImGuiIO& io = ImGui::GetIO();
    bool escapeConsumed = false;
    if (!io.WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_F, false)) {
            if (placeMode_) togglePlaceMode();
            togglePhotoMode();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_G, false)) {
            if (placeMode_) togglePlaceMode();
            toggleWalkMode();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_M, false) && !photoMode_.active() && !walkMode_.active()) togglePlaceMode();
        if (placeMode_ && (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_Enter, false))) {
            togglePlaceMode();
            escapeConsumed = true;
        }
        if (photoMode_.active() && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            togglePhotoMode();
            escapeConsumed = true;
        } else if (walkMode_.active() && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            toggleWalkMode();
            escapeConsumed = true;
        }
    }
    if (photoMode_.active() || walkMode_.active()) return;  // the drone / walker owns input
    int winW = 0, winH = 0;
    glfwGetWindowSize(window_, &winW, &winH);

    if (placeMode_ && !io.WantCaptureMouse) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            glm::vec3 hit;
            if (pickSurface(io.MousePos.x, io.MousePos.y, hit) && fitSubjectAt(hit)) {
                placePos_ = hit;
                customPlace_ = true;
                placeSnapY_ = false;
                placePhotoInWorld();
            }
        }
        if (io.MouseWheel != 0.0f) {
            const float oldH = photoHeightM_;
            if (io.KeyShift) photoHeightM_ = std::clamp(photoHeightM_ * std::pow(1.1f, io.MouseWheel), 0.1f, 40.0f);
            else placeYawDeg_ += io.MouseWheel * 15.0f;
            glm::vec3 p = customPlace_ ? placePos_ : placedPos_;
            if (fitSubjectAt(p)) {
                placePos_ = p;
                customPlace_ = true;
                placeSnapY_ = false;
                placePhotoInWorld();
            } else {
                photoHeightM_ = oldH;  // would grow into a wall or rock: keep the old size
                setStatus(StatusLevel::Info, "No room to make it bigger here.");
            }
        }
        if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) camera_.orbit(io.MouseDelta.x, io.MouseDelta.y);
        else if (ImGui::IsMouseDown(ImGuiMouseButton_Middle)) camera_.pan(io.MouseDelta.x, io.MouseDelta.y, static_cast<float>(winH));
    } else if (!io.WantCaptureMouse) {
        const bool left = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        const bool panDrag = ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
                             ImGui::IsMouseDown(ImGuiMouseButton_Middle) || (left && io.KeyShift);
        if (panDrag) camera_.pan(io.MouseDelta.x, io.MouseDelta.y, static_cast<float>(winH));
        else if (left) camera_.orbit(io.MouseDelta.x, io.MouseDelta.y);
        if (io.MouseWheel != 0.0f) camera_.zoom(io.MouseWheel);
    }

    if (!io.WantCaptureKeyboard) {
        const float speed = 1.5f * dt;
        if (ImGui::IsKeyDown(ImGuiKey_LeftArrow) || ImGui::IsKeyDown(ImGuiKey_A)) camera_.orbitRadians(speed, 0);
        if (ImGui::IsKeyDown(ImGuiKey_RightArrow) || ImGui::IsKeyDown(ImGuiKey_D)) camera_.orbitRadians(-speed, 0);
        if (ImGui::IsKeyDown(ImGuiKey_UpArrow) || ImGui::IsKeyDown(ImGuiKey_W)) camera_.orbitRadians(0, speed);
        if (ImGui::IsKeyDown(ImGuiKey_DownArrow) || ImGui::IsKeyDown(ImGuiKey_S)) camera_.orbitRadians(0, -speed);
        if (ImGui::IsKeyDown(ImGuiKey_E) || ImGui::IsKeyDown(ImGuiKey_Equal)) camera_.zoom(4.0f * dt);
        if (ImGui::IsKeyDown(ImGuiKey_Q) || ImGui::IsKeyDown(ImGuiKey_Minus)) camera_.zoom(-4.0f * dt);
        if (ImGui::IsKeyPressed(ImGuiKey_R, false)) camera_.reset();
        if (ImGui::IsKeyPressed(ImGuiKey_H, false)) showUI_ = !showUI_;
        if (ImGui::IsKeyPressed(ImGuiKey_L, false))
            lighting_.settings.lightingEnabled = !lighting_.settings.lightingEnabled;
        if (ImGui::IsKeyPressed(ImGuiKey_P, false)) screenshotRequested_ = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !photoMode_.active() && !escapeConsumed)
            glfwSetWindowShouldClose(window_, GLFW_TRUE);
    }
}

// ===========================================================================
// Experiment tools
// ===========================================================================
std::string App::timestamp() const {
    const std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&t));
    return buf;
}

static ImageRGBA readPixelsFlipped(int w, int h) {
    ImageRGBA img;
    img.width = w;
    img.height = h;
    img.pixels.resize(static_cast<size_t>(w) * h * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, img.pixels.data());
    // OpenGL's origin is bottom-left; image files are top-left.
    const size_t row = static_cast<size_t>(w) * 4;
    std::vector<unsigned char> tmp(row);
    for (int y = 0; y < h / 2; ++y) {
        unsigned char* a = img.pixels.data() + y * row;
        unsigned char* b = img.pixels.data() + (h - 1 - y) * row;
        std::copy(a, a + row, tmp.data());
        std::copy(b, b + row, a);
        std::copy(tmp.data(), tmp.data() + row, b);
    }
    for (size_t i = 3; i < img.pixels.size(); i += 4) img.pixels[i] = 255;
    return img;
}

void App::saveScreenshot(int fbWidth, int fbHeight, const std::string& path) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    const ImageRGBA img = readPixelsFlipped(fbWidth, fbHeight);
    if (ImageLoader::savePNG(path, img)) setStatus(StatusLevel::Success, "Saved " + path);
    else setStatus(StatusLevel::Error, "Could not write " + path);
}

void App::exportOriginalViewRenders() {
    if (!scene_.hasReconstruction() || photo_.empty()) {
        setStatus(StatusLevel::Error, "Nothing to export yet.");
        return;
    }
    const int w = photo_.width, h = photo_.height;

    // Off-screen framebuffer at the photo's exact resolution.
    GLuint fbo = 0, color = 0, depthRb = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &color);
    glBindTexture(GL_TEXTURE_2D, color);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
    glGenRenderbuffers(1, &depthRb);
    glBindRenderbuffer(GL_RENDERBUFFER, depthRb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRb);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        // Same pose and frustum as the camera that took the photo.
        Camera cam;
        const float zc = std::max(-scene_.center().z, 0.1f);
        cam.target = glm::vec3(0.0f, 0.0f, -zc);
        cam.distance = zc;
        cam.fovYDeg = recon_.fovYDeg;

        const RenderSettings saved = renderer_.settings;
        RenderTarget target{fbo, w, h, false, false};
        const fs::path base = paths_.outputDir / photoName_;

        renderer_.settings.wireframe = false;
        renderer_.settings.viewMode = ViewMode::Unlit;
        renderer_.render(scene_, cam, lighting_, target);
        ImageLoader::savePNG(base.u8string() + "_render_unlit.png", readPixelsFlipped(w, h));

        renderer_.settings.viewMode = ViewMode::Lit;
        renderer_.render(scene_, cam, lighting_, target);
        ImageLoader::savePNG(base.u8string() + "_render_lit.png", readPixelsFlipped(w, h));

        ImageLoader::savePNG(base.u8string() + "_reference.png", photo_);
        renderer_.settings = saved;
        setStatus(StatusLevel::Success,
                  "Exported " + photoName_ + "_reference/_render_unlit/_render_lit.png to outputs/. "
                  "Compare with ai/evaluate.py.");
    } else {
        setStatus(StatusLevel::Error, "Off-screen framebuffer is incomplete.");
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteRenderbuffers(1, &depthRb);
    glDeleteTextures(1, &color);
    glDeleteFramebuffers(1, &fbo);
}

void App::updateBenchmark(double frameMs) {
    if (!bench_.running) return;
    bench_.cpuMs.push_back(frameMs);
    bench_.gpuMs.push_back(renderer_.gpuFrameMs());
    if (static_cast<int>(bench_.cpuMs.size()) < bench_.targetFrames) return;

    bench_.running = false;
    std::vector<double> sorted = bench_.cpuMs;
    std::sort(sorted.begin(), sorted.end());
    const double avg = std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
    const double p95 = sorted[static_cast<size_t>(sorted.size() * 0.95) - 1];
    const double gpuAvg =
        std::accumulate(bench_.gpuMs.begin(), bench_.gpuMs.end(), 0.0) / bench_.gpuMs.size();

    const fs::path csv = paths_.outputDir / ("benchmark_" + timestamp() + ".csv");
    std::ofstream out(csv);
    out << "# image," << photoName_ << "\n# grid," << reconStats_.gridCols << "x"
        << reconStats_.gridRows << "\n# triangles," << reconStats_.triangleCount
        << "\n# shadows," << (lighting_.settings.shadowsEnabled ? 1 : 0)
        << "\n# vsync," << (vsync_ ? 1 : 0) << "\nframe,cpu_frame_ms,gpu_render_ms\n";
    for (size_t i = 0; i < bench_.cpuMs.size(); ++i)
        out << i << "," << bench_.cpuMs[i] << "," << bench_.gpuMs[i] << "\n";

    char buf[256];
    std::snprintf(buf, sizeof(buf), "avg %.2f ms (%.0f FPS), p95 %.2f ms, GPU %.2f ms",
                  avg, 1000.0 / avg, p95, gpuAvg);
    bench_.summary = buf;
    setStatus(StatusLevel::Success, std::string("Benchmark: ") + buf + " -> " + csv.filename().u8string());
}
