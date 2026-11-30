#include "PhotoMode.h"

#include "ImageLoader.h"

#include <imgui.h>

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <ctime>

namespace {

float easeOutBack(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    const float c1 = 1.4f, c3 = c1 + 1.0f;
    return 1.0f + c3 * std::pow(t - 1.0f, 3.0f) + c1 * std::pow(t - 1.0f, 2.0f);
}
ImU32 rgba(float r, float g, float b, float a) {
    return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
}
ImVec2 rot(ImVec2 p, ImVec2 c, float a) {
    const float s = std::sin(a), co = std::cos(a);
    const float x = p.x - c.x, y = p.y - c.y;
    return ImVec2(c.x + x * co - y * s, c.y + x * s + y * co);
}
ImTextureID tid(GLuint t) { return static_cast<ImTextureID>(static_cast<intptr_t>(t)); }

void text(ImDrawList* dl, float size, ImVec2 p, ImU32 col, const char* s, bool shadow = true) {
    ImFont* f = ImGui::GetFont();
    if (shadow) dl->AddText(f, size, ImVec2(p.x + 1, p.y + 1), rgba(0, 0, 0, 0.6f), s);
    dl->AddText(f, size, p, col, s);
}
ImVec2 textSize(float size, const char* s) {
    return ImGui::GetFont()->CalcTextSizeA(size, 1e9f, 0.0f, s);
}

GLuint makeColorTex(int w, int h) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}
GLuint makeFboFor(GLuint tex) {
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    const GLenum b = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &b);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return f;
}

std::string timestamp() {
    const std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&t));
    return buf;
}

}  // namespace

// ===========================================================================
// Lifecycle
// ===========================================================================
bool PhotoMode::init(const std::string& shaderDir, const std::filesystem::path& outputDir, std::string* error) {
    outDir_ = outputDir;
    if (!polaroid_.loadFromFiles(shaderDir + "/modern/fullscreen_vertex.glsl",
                                 shaderDir + "/modern/polaroid_fragment.glsl", error))
        return false;
    captureTex_ = makeColorTex(kCapture, kCapture);
    captureFbo_ = makeFboFor(captureTex_);
    cardTex_ = makeColorTex(kCardW, kCardH);
    cardFbo_ = makeFboFor(cardTex_);
    glGenVertexArrays(1, &emptyVao_);
    return true;
}

bool PhotoMode::reloadShaders(std::string* error) { return polaroid_.reload(error); }

void PhotoMode::shutdown() {
    for (GLuint t : gallery_) glDeleteTextures(1, &t);
    gallery_.clear();
    if (captureFbo_) glDeleteFramebuffers(1, &captureFbo_);
    if (cardFbo_) glDeleteFramebuffers(1, &cardFbo_);
    if (captureTex_) glDeleteTextures(1, &captureTex_);
    if (cardTex_) glDeleteTextures(1, &cardTex_);
    if (emptyVao_) glDeleteVertexArrays(1, &emptyVao_);
    captureFbo_ = cardFbo_ = captureTex_ = cardTex_ = emptyVao_ = 0;
}

std::string PhotoMode::takeStatus() {
    std::string s;
    s.swap(status_);
    return s;
}

void PhotoMode::enter(const Camera& cam, GraphicsSettings& gs) {
    state_ = State::Flying;
    pos_ = cam.position();
    vel_ = glm::vec3(0.0f);
    yaw_ = yawTarget_ = cam.yaw;
    pitch_ = pitchTarget_ = cam.pitch;
    roll_ = 0.0f;
    savedFov_ = cam.fovYDeg;
    fov_ = fovTarget_ = std::clamp(cam.fovYDeg, 20.0f, 75.0f);
    savedDof_ = gs.dof;
    gs.dof = true;
    gs.focusProbe = true;
    focus_ = focusTarget_ = std::max(gs.focusDistance, 2.0f);
    focusVel_ = 0.0f;
    idle_ = 0.0f;
    battery_ = 1.0f;
    status_ = "Drone camera: WASD fly, E/Q up/down, drag to look, scroll to zoom, click to shoot.";
}

void PhotoMode::exit(Camera& cam, GraphicsSettings& gs) {
    state_ = State::Off;
    gs.dof = savedDof_;
    gs.focusProbe = false;
    // Hand back an orbit camera looking where the drone was looking.
    const float cp = std::cos(pitch_);
    const glm::vec3 back(cp * std::sin(yaw_), std::sin(pitch_), cp * std::cos(yaw_));
    const float d = 8.0f;
    cam.distance = d;
    cam.yaw = yaw_;
    cam.pitch = std::clamp(pitch_, -1.5f, 1.5f);
    cam.target = pos_ - back * d;
    cam.roll = 0.0f;
    cam.fovYDeg = savedFov_;
}

// ===========================================================================
// Flight, look, autofocus
// ===========================================================================
void PhotoMode::update(float dt, float time, Camera& cam, const Terrain& terrain, GraphicsSettings& gs,
                       float probedFocus) {
    if (state_ == State::Off) return;
    dt = std::clamp(dt, 0.0f, 0.1f);
    stateTime_ += dt;
    ImGuiIO& io = ImGui::GetIO();
    const bool flying = state_ == State::Flying;
    const bool typing = io.WantTextInput;

    // ---- input
    glm::vec3 wish(0.0f);
    float lookX = 0.0f, lookY = 0.0f;
    if (flying && !typing) {
        if (ImGui::IsKeyDown(ImGuiKey_W)) wish.z += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_S)) wish.z -= 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_D)) wish.x += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_A)) wish.x -= 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_E) || ImGui::IsKeyDown(ImGuiKey_Space)) wish.y += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_Q) || ImGui::IsKeyDown(ImGuiKey_C)) wish.y -= 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_LeftArrow)) lookX -= 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_RightArrow)) lookX += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_UpArrow)) lookY -= 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_DownArrow)) lookY += 1.0f;
        if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket)) fStop_ = std::max(1.4f, fStop_ / 1.4142f);
        if (ImGui::IsKeyPressed(ImGuiKey_RightBracket)) fStop_ = std::min(16.0f, fStop_ * 1.4142f);
        if (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter)) shoot();

        const bool overUi = io.WantCaptureMouse;
        if (!overUi) {
            if (io.MouseWheel != 0.0f) fovTarget_ = std::clamp(fovTarget_ * std::pow(0.92f, io.MouseWheel), 12.0f, 80.0f);
            const bool look = ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Left);
            if (look) {
                const float k = 0.0028f * fov_ / 55.0f;
                yawTarget_ -= io.MouseDelta.x * k;
                pitchTarget_ += io.MouseDelta.y * k;
            }
            // Left click without dragging = shutter.
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                leftDown_ = true;
                leftDownTime_ = 0.0f;
                leftDragDist_ = 0.0f;
            }
            if (leftDown_) {
                leftDownTime_ += dt;
                leftDragDist_ += std::abs(io.MouseDelta.x) + std::abs(io.MouseDelta.y);
                if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                    leftDown_ = false;
                    if (leftDragDist_ < 5.0f && leftDownTime_ < 0.35f) shoot();
                }
            }
        }
    }
    if (autoShoot_ && flying && stateTime_ > 0.2f) {
        autoShoot_ = false;
        shoot();
    }
    yawTarget_ -= lookX * dt * 1.4f * fov_ / 55.0f;
    pitchTarget_ = std::clamp(pitchTarget_ + lookY * dt * 1.0f * fov_ / 55.0f, -1.45f, 1.2f);

    // ---- flight dynamics: critically damped velocity tracking (inertia), boost/slow
    const float boost = io.KeyShift ? 3.2f : (io.KeyAlt ? 0.3f : 1.0f);
    const float maxSpeed = 9.0f * boost;
    const glm::vec3 fwdH(-std::sin(yaw_), 0.0f, -std::cos(yaw_));
    const glm::vec3 rightH(std::cos(yaw_), 0.0f, -std::sin(yaw_));
    glm::vec3 wishVel = (fwdH * wish.z + rightH * wish.x) * maxSpeed + glm::vec3(0.0f, wish.y * maxSpeed * 0.6f, 0.0f);
    const float accel = glm::length(wish) > 0.0f ? 2.6f : 1.8f;
    vel_ += (wishVel - vel_) * (1.0f - std::exp(-dt * accel));
    pos_ += vel_ * dt;
    const float ground = terrain.heightAt(pos_.x, pos_.z);
    if (pos_.y < ground + 0.9f) {
        pos_.y = ground + 0.9f;
        vel_.y = std::max(vel_.y, 0.0f);
    }
    pos_.y = std::min(pos_.y, ground + 400.0f);
    pos_.x = std::clamp(pos_.x, -1250.0f, 1250.0f);
    pos_.z = std::clamp(pos_.z, -1400.0f, 1250.0f);
    altitudeAGL_ = pos_.y - ground;
    battery_ = std::max(0.08f, battery_ - dt * (0.0008f + 0.0004f * glm::length(vel_)));

    // gimbal smoothing (look), zoom smoothing
    const float yawRate = (yawTarget_ - yaw_);
    yaw_ += yawRate * (1.0f - std::exp(-dt * 10.0f));
    pitch_ += (pitchTarget_ - pitch_) * (1.0f - std::exp(-dt * 10.0f));
    fov_ += (fovTarget_ - fov_) * (1.0f - std::exp(-dt * 8.0f));

    // bank into lateral motion and turns; the gimbal levels it out once idle
    const float speed = glm::length(vel_);
    const bool lookInput = std::abs(lookX) + std::abs(lookY) > 0.0f || std::abs(io.MouseDelta.x) + std::abs(io.MouseDelta.y) > 0.5f;
    if (speed < 0.25f && glm::length(wish) == 0.0f && !(lookInput && ImGui::IsMouseDown(ImGuiMouseButton_Right)))
        idle_ += dt;
    else
        idle_ = 0.0f;
    const float rollTarget = idle_ > 0.3f ? 0.0f
                                          : std::clamp(-glm::dot(vel_, rightH) / 9.0f * 0.22f - yawRate * 0.6f, -0.35f, 0.35f);
    roll_ += (rollTarget - roll_) * (1.0f - std::exp(-dt * 4.0f));

    // ---- autofocus: spring toward the probed depth (with a hint of AF hunting)
    if (probedFocus > 0.0f) focusTarget_ = probedFocus;
    else focusTarget_ = 1000.0f;
    const float settled = idle_ > 0.35f ? 1.0f : 0.25f;
    const float k = 60.0f * settled, c = 2.0f * std::sqrt(k) * 0.65f;
    const float err = std::log(focusTarget_) - std::log(std::max(focus_, 0.3f));
    focusVel_ += (err * k - focusVel_ * c) * dt;
    focus_ = std::exp(std::log(std::max(focus_, 0.3f)) + focusVel_ * dt);
    const bool locked = std::abs(err) < 0.04f && idle_ > 0.35f;
    if (locked && !focusLocked_) lockFlash_ = 1.0f;
    focusLocked_ = locked;
    lockFlash_ = std::max(0.0f, lockFlash_ - dt * 2.5f);
    gs.focusDistance = focus_;
    gs.fStop = fStop_;

    // ---- shutter / print timeline
    if (state_ == State::Shutter && stateTime_ > 0.45f) {
        state_ = State::Developing;
        stateTime_ = 0.0f;
        develop_ = 0.0f;
        shake_ = 0.0f;
    }
    if (state_ == State::Developing) {
        // shaking the print (dragging the mouse) speeds up development
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && !io.WantCaptureMouse)
            shake_ = std::min(shake_ + (std::abs(io.MouseDelta.x) + std::abs(io.MouseDelta.y)) * 0.004f, 3.0f);
        shake_ *= std::exp(-dt * 1.5f);
        if (stateTime_ > 1.1f) develop_ += dt / 6.5f * (1.0f + shake_ * 1.5f);
        if (autoDevelop_ >= 0.0f) develop_ = std::max(develop_, std::min(autoDevelop_, 1.0f));
        if (develop_ >= 1.0f) {
            develop_ = 1.0f;
            state_ = State::Review;
            stateTime_ = 0.0f;
        }
    }

    // automated runs (--photo 1): exercise the save path once
    if (autoDevelop_ >= 1.0f && state_ == State::Review && !autoSaved_ && stateTime_ > 0.2f) {
        autoSaved_ = true;
        std::string path;
        status_ = saveCard(&path) ? "Saved " + path : "Could not save the print.";
        std::printf("[photo] %s\n", status_.c_str());
    }

    // ---- apply to the render camera (hover jitter while flying)
    const float hover = 0.012f + 0.004f * speed;
    const glm::vec3 jitter(std::sin(time * 2.1f) * hover, std::sin(time * 2.9f + 1.0f) * hover,
                           std::sin(time * 1.7f + 2.0f) * hover);
    const glm::vec3 eye = pos_ + (state_ == State::Flying ? jitter : glm::vec3(0.0f));
    const float cp = std::cos(pitch_);
    const glm::vec3 back(cp * std::sin(yaw_), std::sin(pitch_), cp * std::cos(yaw_));
    cam.distance = 1.0f;
    cam.yaw = yaw_;
    cam.pitch = pitch_;
    cam.target = eye - back;
    cam.roll = roll_;
    cam.fovYDeg = fov_;
}

void PhotoMode::shoot() {
    if (state_ != State::Flying) return;
    state_ = State::Shutter;
    stateTime_ = 0.0f;
    captureRequested_ = true;
    seed_ = static_cast<float>(std::rand() % 1000) * 0.137f;
    printTilt_ = ((std::rand() % 2) ? 1.0f : -1.0f) * (0.03f + 0.02f * (std::rand() % 100) / 100.0f);
    caption_[0] = '\0';
}

// ===========================================================================
// Capture + print rendering
// ===========================================================================
void PhotoMode::afterSceneRender(int fbW, int fbH, float time) {
    (void)time;
    if (state_ == State::Off) return;
    if (captureRequested_) {
        captureRequested_ = false;
        const int side = std::min(fbW, fbH);
        const int x0 = (fbW - side) / 2, y0 = (fbH - side) / 2;
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, captureFbo_);
        glBlitFramebuffer(x0, y0, x0 + side, y0 + side, 0, 0, kCapture, kCapture, GL_COLOR_BUFFER_BIT, GL_LINEAR);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    if (state_ == State::Developing || state_ == State::Review) renderCard(develop_, seed_);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, fbW, fbH);
}

void PhotoMode::renderCard(float develop, float seed) {
    glBindFramebuffer(GL_FRAMEBUFFER, cardFbo_);
    glViewport(0, 0, kCardW, kCardH);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    polaroid_.use();
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, captureTex_);
    polaroid_.setInt("uPhoto", 0);
    polaroid_.setFloat("uDevelop", develop);
    polaroid_.setFloat("uSeed", seed);
    polaroid_.setVec2("uCardPx", glm::vec2(kCardW, kCardH));
    glBindVertexArray(emptyVao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);
}

bool PhotoMode::saveCard(std::string* outPath) {
    renderCard(1.0f, seed_);
    ImageRGBA img;
    img.width = kCardW;
    img.height = kCardH;
    img.pixels.resize(static_cast<size_t>(kCardW) * kCardH * 4);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, cardFbo_);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, kCardW, kCardH, GL_RGBA, GL_UNSIGNED_BYTE, img.pixels.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    const size_t row = static_cast<size_t>(kCardW) * 4;
    std::vector<unsigned char> tmp(row);
    for (int y = 0; y < kCardH / 2; ++y) {
        unsigned char* a = img.pixels.data() + y * row;
        unsigned char* b = img.pixels.data() + (kCardH - 1 - y) * row;
        std::copy(a, a + row, tmp.data());
        std::copy(b, b + row, a);
        std::copy(tmp.data(), tmp.data() + row, b);
    }
    std::error_code ec;
    std::filesystem::create_directories(outDir_, ec);
    std::string name = "polaroid_" + timestamp();
    if (caption_[0]) {
        std::string c;
        for (const char* p = caption_; *p && c.size() < 40; ++p)
            c += (std::isalnum(static_cast<unsigned char>(*p)) ? *p : '_');
        name += "_" + c;
    }
    const std::filesystem::path path = outDir_ / (name + ".png");
    if (!ImageLoader::savePNG(path.u8string(), img)) return false;
    if (outPath) *outPath = path.u8string();
    return true;
}

void PhotoMode::keepInGallery() {
    GLuint t = makeColorTex(kCardW, kCardH);
    renderCard(1.0f, seed_);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, cardFbo_);
    glBindTexture(GL_TEXTURE_2D, t);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, kCardW, kCardH);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    gallery_.push_back(t);
    if (gallery_.size() > 8) {
        glDeleteTextures(1, &gallery_.front());
        gallery_.erase(gallery_.begin());
    }
}

// ===========================================================================
// Overlays
// ===========================================================================
void PhotoMode::drawOverlay(float time) {
    if (state_ == State::Off) return;
    if (state_ == State::Flying || state_ == State::Shutter) drawHud(time);
    if (state_ == State::Developing || state_ == State::Review) drawPrint(time);

    // gallery strip (pinned prints)
    if (!gallery_.empty() && state_ != State::Developing) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImDrawList* dl = ImGui::GetBackgroundDrawList();
        const float w = 74.0f, h = w * kCardH / kCardW;
        for (size_t i = 0; i < gallery_.size(); ++i) {
            const ImVec2 c(vp->Pos.x + 30.0f + w * 0.5f + i * (w * 0.72f), vp->Pos.y + vp->Size.y - h * 0.5f - 46.0f);
            const float a = (i % 2 ? 1.0f : -1.0f) * 0.07f;
            ImVec2 p[4] = {rot(ImVec2(c.x - w / 2, c.y - h / 2), c, a), rot(ImVec2(c.x + w / 2, c.y - h / 2), c, a),
                           rot(ImVec2(c.x + w / 2, c.y + h / 2), c, a), rot(ImVec2(c.x - w / 2, c.y + h / 2), c, a)};
            ImVec2 s[4];
            for (int k = 0; k < 4; ++k) s[k] = ImVec2(p[k].x + 3, p[k].y + 4);
            dl->AddQuadFilled(s[0], s[1], s[2], s[3], rgba(0, 0, 0, 0.35f));
            dl->AddImageQuad(tid(gallery_[i]), p[0], p[1], p[2], p[3], ImVec2(0, 1), ImVec2(1, 1), ImVec2(1, 0), ImVec2(0, 0));
        }
    }

    // shutter: blades close, then a flash
    if (state_ == State::Shutter) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImDrawList* fg = ImGui::GetForegroundDrawList();
        const float t = stateTime_;
        const float close = t < 0.07f ? t / 0.07f : std::max(0.0f, 1.0f - (t - 0.07f) / 0.08f);
        const float half = vp->Size.y * 0.5f * close;
        fg->AddRectFilled(vp->Pos, ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + half), rgba(0, 0, 0, 1));
        fg->AddRectFilled(ImVec2(vp->Pos.x, vp->Pos.y + vp->Size.y - half), ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + vp->Size.y),
                          rgba(0, 0, 0, 1));
        const float flash = t > 0.12f ? std::max(0.0f, 1.0f - (t - 0.12f) / 0.33f) : 0.0f;
        if (flash > 0.0f)
            fg->AddRectFilled(vp->Pos, ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + vp->Size.y), rgba(1, 1, 1, flash * 0.95f));
    }
}

void PhotoMode::drawHud(float time) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImVec2 o = vp->Pos, sz = vp->Size;
    const float side = std::min(sz.x, sz.y);
    const ImVec2 c(o.x + sz.x * 0.5f, o.y + sz.y * 0.5f);
    const ImVec2 a(c.x - side * 0.5f, c.y - side * 0.5f), b(c.x + side * 0.5f, c.y + side * 0.5f);
    const float fs = std::max(13.0f, side * 0.022f);
    const ImU32 white = rgba(1, 1, 1, 0.92f), dim = rgba(1, 1, 1, 0.55f);

    // the captured square: dim the rest of the screen
    dl->AddRectFilled(o, ImVec2(a.x, o.y + sz.y), rgba(0, 0, 0, 0.5f));
    dl->AddRectFilled(ImVec2(b.x, o.y), ImVec2(o.x + sz.x, o.y + sz.y), rgba(0, 0, 0, 0.5f));
    dl->AddRectFilled(ImVec2(a.x, o.y), ImVec2(b.x, a.y), rgba(0, 0, 0, 0.5f));
    dl->AddRectFilled(ImVec2(a.x, b.y), ImVec2(b.x, o.y + sz.y), rgba(0, 0, 0, 0.5f));
    // corner brackets + thirds
    const float L = side * 0.06f, th = 2.0f;
    const ImVec2 corners[4] = {a, ImVec2(b.x, a.y), b, ImVec2(a.x, b.y)};
    const ImVec2 dirs[4] = {ImVec2(1, 1), ImVec2(-1, 1), ImVec2(-1, -1), ImVec2(1, -1)};
    for (int i = 0; i < 4; ++i) {
        const ImVec2 p(corners[i].x + dirs[i].x * 10, corners[i].y + dirs[i].y * 10);
        dl->AddLine(p, ImVec2(p.x + dirs[i].x * L, p.y), white, th);
        dl->AddLine(p, ImVec2(p.x, p.y + dirs[i].y * L), white, th);
    }
    for (int i = 1; i < 3; ++i) {
        const float x = a.x + side * i / 3.0f, y = a.y + side * i / 3.0f;
        dl->AddLine(ImVec2(x, a.y), ImVec2(x, b.y), rgba(1, 1, 1, 0.13f), 1.0f);
        dl->AddLine(ImVec2(a.x, y), ImVec2(b.x, y), rgba(1, 1, 1, 0.13f), 1.0f);
    }

    // artificial horizon (rolls with the drone)
    {
        const float r = side * 0.13f;
        const ImVec2 h0 = rot(ImVec2(c.x - r, c.y), c, -roll_), h1 = rot(ImVec2(c.x + r, c.y), c, -roll_);
        const ImVec2 g0 = rot(ImVec2(c.x - r * 0.35f, c.y), c, -roll_), g1 = rot(ImVec2(c.x + r * 0.35f, c.y), c, -roll_);
        dl->AddLine(h0, g0, dim, 1.5f);
        dl->AddLine(g1, h1, dim, 1.5f);
    }

    // autofocus bracket
    {
        const bool settled = idle_ > 0.35f;
        const float pulse = settled ? 0.0f : 0.5f + 0.5f * std::sin(time * 9.0f);
        const float w = side * (0.07f + 0.012f * pulse) + lockFlash_ * 10.0f, h = w * 0.7f;
        const ImU32 col = focusLocked_ ? rgba(0.35f, 1.0f, 0.45f, 0.95f) : rgba(1, 1, 1, 0.8f);
        const float l = w * 0.28f;
        const ImVec2 p0(c.x - w / 2, c.y - h / 2), p1(c.x + w / 2, c.y + h / 2);
        dl->AddLine(p0, ImVec2(p0.x + l, p0.y), col, 2.0f);
        dl->AddLine(p0, ImVec2(p0.x, p0.y + l), col, 2.0f);
        dl->AddLine(ImVec2(p1.x, p0.y), ImVec2(p1.x - l, p0.y), col, 2.0f);
        dl->AddLine(ImVec2(p1.x, p0.y), ImVec2(p1.x, p0.y + l), col, 2.0f);
        dl->AddLine(p1, ImVec2(p1.x - l, p1.y), col, 2.0f);
        dl->AddLine(p1, ImVec2(p1.x, p1.y - l), col, 2.0f);
        dl->AddLine(ImVec2(p0.x, p1.y), ImVec2(p0.x + l, p1.y), col, 2.0f);
        dl->AddLine(ImVec2(p0.x, p1.y), ImVec2(p0.x, p1.y - l), col, 2.0f);
        dl->AddCircleFilled(c, 2.0f, col);
    }

    // compass tape
    {
        float heading = std::fmod(glm::degrees(-yaw_) + 180.0f, 360.0f);
        if (heading < 0) heading += 360.0f;
        const float tapeW = side * 0.5f, y = a.y + 26.0f;
        for (int d = -60; d <= 60; d += 5) {
            float hd = std::round(heading / 5.0f) * 5.0f + d;
            const float x = c.x + (hd - heading) / 60.0f * tapeW * 0.5f;
            if (x < c.x - tapeW * 0.5f || x > c.x + tapeW * 0.5f) continue;
            int hv = static_cast<int>(std::fmod(hd + 720.0f, 360.0f));
            const bool major = hv % 45 == 0;
            dl->AddLine(ImVec2(x, y), ImVec2(x, y + (major ? 10.0f : 5.0f)), major ? white : dim, 1.5f);
            if (major) {
                static const char* names[8] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
                const char* n = names[(hv / 45) % 8];
                const ImVec2 ts = textSize(fs, n);
                text(dl, fs, ImVec2(x - ts.x * 0.5f, y + 12.0f), white, n);
            }
        }
        dl->AddTriangleFilled(ImVec2(c.x - 5, y - 6), ImVec2(c.x + 5, y - 6), ImVec2(c.x, y), white);
        char hb[16];
        std::snprintf(hb, sizeof(hb), "%03.0f", heading);
        const ImVec2 ts = textSize(fs * 0.9f, hb);
        text(dl, fs * 0.9f, ImVec2(c.x - ts.x * 0.5f, y - 8.0f - ts.y), white, hb);
    }

    // telemetry
    char buf[96];
    const float lx = a.x + 22.0f, rx = b.x - 22.0f;
    float ly = c.y - fs * 2.5f;
    std::snprintf(buf, sizeof(buf), "ALT %5.1f m", altitudeAGL_);
    text(dl, fs, ImVec2(lx, ly), white, buf);
    std::snprintf(buf, sizeof(buf), "SPD %4.1f m/s", glm::length(vel_));
    text(dl, fs, ImVec2(lx, ly + fs * 1.4f), white, buf);
    std::snprintf(buf, sizeof(buf), "FOC %s", focusTarget_ >= 999.0f ? "  inf" : "");
    if (focusTarget_ < 999.0f) std::snprintf(buf, sizeof(buf), "FOC %5.1f m", focus_);
    text(dl, fs, ImVec2(lx, ly + fs * 2.8f), white, buf);
    const float focalMm = 12.0f / std::tan(glm::radians(fov_) * 0.5f);
    const char* lines[3];
    char l0[32], l1[32], l2[32];
    std::snprintf(l0, sizeof(l0), "%3.0f mm", focalMm);
    std::snprintf(l1, sizeof(l1), "f/%.1f", fStop_);
    std::snprintf(l2, sizeof(l2), "ISO AUTO");
    lines[0] = l0;
    lines[1] = l1;
    lines[2] = l2;
    for (int i = 0; i < 3; ++i) {
        const ImVec2 ts = textSize(fs, lines[i]);
        text(dl, fs, ImVec2(rx - ts.x, ly + fs * 1.4f * i), white, lines[i]);
    }
    // REC + battery
    if (std::fmod(time, 1.2f) < 0.8f) dl->AddCircleFilled(ImVec2(a.x + 30.0f, a.y + 30.0f), 6.0f, rgba(1.0f, 0.2f, 0.2f, 0.95f));
    text(dl, fs, ImVec2(a.x + 42.0f, a.y + 30.0f - fs * 0.5f), white, "DRONE");
    {
        const ImVec2 bp(b.x - 70.0f, a.y + 22.0f);
        dl->AddRect(bp, ImVec2(bp.x + 40, bp.y + 16), white, 2.0f, 0, 1.5f);
        dl->AddRectFilled(ImVec2(bp.x + 40, bp.y + 5), ImVec2(bp.x + 43, bp.y + 11), white);
        const ImU32 bc = battery_ > 0.25f ? rgba(0.4f, 1.0f, 0.5f, 0.9f) : rgba(1.0f, 0.4f, 0.3f, 0.9f);
        dl->AddRectFilled(ImVec2(bp.x + 2, bp.y + 2), ImVec2(bp.x + 2 + 36 * battery_, bp.y + 14), bc, 1.0f);
    }

    // status pill
    {
        const bool ready = focusLocked_;
        const char* msg = ready ? "READY  -  click or press Enter to take a photo"
                                : (idle_ > 0.0f ? "STABILIZING  -  focusing..." : "FLYING");
        const ImVec2 ts = textSize(fs, msg);
        const ImVec2 p(c.x - ts.x * 0.5f, b.y - fs * 3.2f);
        dl->AddRectFilled(ImVec2(p.x - 14, p.y - 6), ImVec2(p.x + ts.x + 14, p.y + ts.y + 6),
                          ready ? rgba(0.1f, 0.45f, 0.2f, 0.75f) : rgba(0, 0, 0, 0.55f), 12.0f);
        text(dl, fs, p, white, msg, false);
        const char* hint = "WASD fly  |  E/Q up-down  |  Shift boost  |  drag to look  |  scroll zoom  |  [ ] aperture  |  F exit";
        const ImVec2 hs = textSize(fs * 0.8f, hint);
        text(dl, fs * 0.8f, ImVec2(c.x - hs.x * 0.5f, b.y - fs * 1.5f), dim, hint);
    }
}

void PhotoMode::drawPrint(float time) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImVec2 o = vp->Pos, sz = vp->Size;
    const float fs = std::max(13.0f, std::min(sz.x, sz.y) * 0.022f);
    // darken the viewfinder: the print is the focus now
    const float fade = std::min(1.0f, (state_ == State::Review ? 1.0f : stateTime_ / 0.6f));
    dl->AddRectFilled(o, ImVec2(o.x + sz.x, o.y + sz.y), rgba(0.02f, 0.02f, 0.03f, 0.72f * fade));

    // the print ejects from a slot at the bottom of the screen, overshoots, settles
    const float h = sz.y * 0.74f, w = h * kCardW / kCardH;
    const float eject = state_ == State::Review ? 1.0f : easeOutBack(stateTime_ / 1.2f);
    const float restY = o.y + sz.y * 0.47f;
    const float startY = o.y + sz.y + h * 0.5f;
    float cy = startY + (restY - startY) * eject;
    float tilt = printTilt_ * eject + std::sin(time * 1.3f) * 0.006f;
    if (state_ == State::Developing && shake_ > 0.05f) {
        tilt += std::sin(time * 40.0f) * 0.04f * std::min(shake_, 1.0f);
        cy += std::sin(time * 33.0f) * 6.0f * std::min(shake_, 1.0f);
    }
    const ImVec2 c(o.x + sz.x * 0.5f, cy);
    // camera slot
    if (state_ == State::Developing && stateTime_ < 1.3f) {
        const float sw = w * 1.15f;
        dl->AddRectFilled(ImVec2(c.x - sw / 2, o.y + sz.y - 14), ImVec2(c.x + sw / 2, o.y + sz.y), rgba(0.05f, 0.05f, 0.06f, 1.0f), 4.0f);
    }
    ImVec2 p[4] = {rot(ImVec2(c.x - w / 2, c.y - h / 2), c, tilt), rot(ImVec2(c.x + w / 2, c.y - h / 2), c, tilt),
                   rot(ImVec2(c.x + w / 2, c.y + h / 2), c, tilt), rot(ImVec2(c.x - w / 2, c.y + h / 2), c, tilt)};
    for (int k = 3; k >= 1; --k) {  // soft shadow
        ImVec2 s[4];
        for (int i = 0; i < 4; ++i) s[i] = ImVec2(p[i].x + 4.0f * k, p[i].y + 6.0f * k);
        dl->AddQuadFilled(s[0], s[1], s[2], s[3], rgba(0, 0, 0, 0.12f));
    }
    dl->AddImageQuad(tid(cardTex_), p[0], p[1], p[2], p[3], ImVec2(0, 1), ImVec2(1, 1), ImVec2(1, 0), ImVec2(0, 0));

    // caption written on the white chin
    if (caption_[0]) {
        const float cs = fs * 1.5f;
        const ImVec2 ts = textSize(cs, caption_);
        const ImVec2 cc = rot(ImVec2(c.x, c.y + h * 0.5f - h * 0.115f), c, tilt);
        dl->AddText(ImGui::GetFont(), cs, ImVec2(cc.x - ts.x * 0.5f, cc.y - ts.y * 0.5f), rgba(0.12f, 0.16f, 0.42f, 0.9f), caption_);
    }

    if (state_ == State::Developing) {
        const char* msg = stateTime_ < 1.1f ? "Ejecting..." : "Developing...  shake it! (drag the mouse)";
        const ImVec2 ts = textSize(fs, msg);
        text(dl, fs, ImVec2(c.x - ts.x * 0.5f, o.y + 22.0f), rgba(1, 1, 1, 0.9f), msg);
        const float bw = w * 0.6f;
        const ImVec2 bp(c.x - bw / 2, o.y + 30.0f + ts.y);
        dl->AddRectFilled(bp, ImVec2(bp.x + bw, bp.y + 5), rgba(1, 1, 1, 0.2f), 3.0f);
        dl->AddRectFilled(bp, ImVec2(bp.x + bw * develop_, bp.y + 5), rgba(1, 1, 1, 0.85f), 3.0f);
        return;
    }

    // review controls
    const float pw = std::max(420.0f, w * 1.05f);
    ImGui::SetNextWindowPos(ImVec2(c.x, o.y + sz.y - 12.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
    ImGui::SetNextWindowSize(ImVec2(pw, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::Begin("##polaroid", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##caption", "Write a caption on the print...", caption_, sizeof(caption_));
    const float bw = (ImGui::GetContentRegionAvail().x - 2 * ImGui::GetStyle().ItemSpacing.x) / 3.0f;
    if (ImGui::Button("Save print", ImVec2(bw, 0))) {
        std::string path;
        if (saveCard(&path)) {
            keepInGallery();
            status_ = "Saved " + path;
            state_ = State::Flying;
            stateTime_ = 0.0f;
        } else {
            status_ = "Could not save the print.";
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Keep & fly", ImVec2(bw, 0))) {
        keepInGallery();
        state_ = State::Flying;
        stateTime_ = 0.0f;
    }
    ImGui::SameLine();
    if (ImGui::Button("Retake", ImVec2(bw, 0))) {
        state_ = State::Flying;
        stateTime_ = 0.0f;
    }
    ImGui::End();
}
