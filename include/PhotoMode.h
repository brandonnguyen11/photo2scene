#pragma once
// PhotoMode.h — drone camera + instant-film (polaroid) photography.
//
// Flow:  Flying ──(stop moving)──► stabilize + autofocus ──(click / Enter)──► Shutter
//        ──► Developing (print ejects, develops; shake it to speed up) ──► Review
//        ──► Save / Keep / Retake ──► Flying.     F or Esc leaves the mode.
//
// The drone has inertia, banks into turns, hovers with a slight jitter, and is kept above
// the terrain. While idle the gimbal levels the horizon and the lens autofocuses on the
// scene depth at the frame center (renderer depth probe + thin-lens depth of field).
// The viewfinder shows exactly the square that gets captured.

#include "Camera.h"
#include "ModernRenderer.h"
#include "Shader.h"
#include "Terrain.h"

#include <glad/gl.h>
#include <glm/glm.hpp>

#include <filesystem>
#include <string>
#include <vector>

class PhotoMode {
public:
    enum class State { Off, Flying, Shutter, Developing, Review };

    bool init(const std::string& shaderDir, const std::filesystem::path& outputDir, std::string* error);
    bool reloadShaders(std::string* error);
    void shutdown();

    bool active() const { return state_ != State::Off; }
    State state() const { return state_; }

    void enter(const Camera& cam, GraphicsSettings& gs);
    void exit(Camera& cam, GraphicsSettings& gs);

    // Input + flight + autofocus. Call once per frame before rendering.
    void update(float dt, float time, Camera& cam, const Terrain& terrain, GraphicsSettings& gs,
                float probedFocus);
    // Call after the scene is in the default framebuffer, before ImGui draws.
    void afterSceneRender(int fbW, int fbH, float time);
    // ImGui overlays (HUD, shutter, print, buttons).
    void drawOverlay(float time);

    // For automated screenshots: shoot now and fast-forward development to `develop`.
    void debugShoot(float develop) { autoShoot_ = true; autoDevelop_ = develop; }
    std::string takeStatus();

private:
    void shoot();
    void renderCard(float develop, float seed);
    bool saveCard(std::string* path);
    void keepInGallery();
    void drawHud(float time);
    void drawPrint(float time);

    State state_ = State::Off;
    std::filesystem::path outDir_;
    Shader polaroid_;

    // drone state
    glm::vec3 pos_{0.0f}, vel_{0.0f};
    float yaw_ = 0.0f, pitch_ = 0.0f, roll_ = 0.0f;
    float yawTarget_ = 0.0f, pitchTarget_ = 0.0f;
    float fov_ = 50.0f, fovTarget_ = 50.0f;
    float idle_ = 0.0f;
    float altitudeAGL_ = 0.0f;
    float battery_ = 1.0f;
    // lens
    float focus_ = 20.0f, focusVel_ = 0.0f, focusTarget_ = 20.0f;
    float fStop_ = 2.8f;
    bool focusLocked_ = false;
    float lockFlash_ = 0.0f;
    // saved camera / settings
    float savedFov_ = 50.0f;
    bool savedDof_ = false;
    // click detection
    bool leftDown_ = false;
    float leftDownTime_ = 0.0f;
    float leftDragDist_ = 0.0f;

    // shutter + print
    float stateTime_ = 0.0f;
    bool captureRequested_ = false;
    float develop_ = 0.0f;
    float shake_ = 0.0f;
    float seed_ = 0.0f;
    float printTilt_ = 0.0f;
    char caption_[96] = "";
    bool autoShoot_ = false;
    float autoDevelop_ = -1.0f;
    bool autoSaved_ = false;

    GLuint captureTex_ = 0, captureFbo_ = 0;
    GLuint cardTex_ = 0, cardFbo_ = 0;
    GLuint emptyVao_ = 0;
    static constexpr int kCapture = 1024;
    static constexpr int kCardW = 880, kCardH = 1070;
    std::vector<GLuint> gallery_;
    std::string status_;
};
