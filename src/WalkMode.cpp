#include "WalkMode.h"

#include "World.h"

#include <GLFW/glfw3.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
constexpr float kRadius = 0.3f;
constexpr float kHeight = 1.75f;
constexpr float kEye = 1.62f;
constexpr float kStep = 0.45f;
constexpr float kGravity = 19.0f;

ImU32 rgba(float r, float g, float b, float a) { return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a)); }
}  // namespace

std::string WalkMode::takeStatus() {
    std::string s;
    s.swap(status_);
    return s;
}

float WalkMode::groundAt(const World& world, float x, float z, float feetY) const {
    const float t = world.terrain().heightAt(x, z);
    // feetY = +inf means "spawning": stand on the ground or a deck/terrace near it, never a roof
    if (feetY > 1e3f) return world.collision().groundHeight(x, z, t + 2.5f, 0.5f, t);
    return world.collision().groundHeight(x, z, feetY, kStep, t);
}

void WalkMode::enter(const Camera& cam, const World& world, GLFWwindow* window) {
    active_ = true;
    // Spawn where the orbit camera was looking, on the ground; spiral out if that spot is solid.
    auto findFree = [&](glm::vec2 p, int tries, glm::vec2& out) {
        for (int i = 0; i < tries; ++i) {
            const float a = i * 2.39996f, r = std::sqrt(static_cast<float>(i)) * 1.5f;
            const glm::vec2 q = p + glm::vec2(std::cos(a), std::sin(a)) * r;
            const float g = groundAt(world, q.x, q.y, 1e4f);
            if (!world.collision().blocked(q, kRadius, g, g + kHeight, kStep) && !world.waterTooDeep(q.x, q.y, g, -0.05f)) {
                out = q;
                return i;
            }
        }
        return -1;
    };
    glm::vec2 p(cam.target.x, cam.target.z);
    glm::vec2 found = p;
    const int tries = findFree(p, 400, found);
    bool fromSpot = false;
    if ((tries < 0 || tries > 4) && !world.photoSpots().empty()) {
        // the view target is inside something: start at the world's first viewpoint instead
        const PhotoSpot& sp = world.photoSpots().front();
        if (findFree({sp.position.x, sp.position.z}, 400, found) >= 0) fromSpot = true;
    }
    p = found;
    const float g = groundAt(world, p.x, p.y, 1e4f);
    pos_ = {p.x, g, p.y};
    vel_ = glm::vec3(0.0f);
    yaw_ = cam.yaw;
    if (fromSpot) yaw_ = glm::radians(world.photoSpots().front().facingYawDeg + 180.0f);
    pitch_ = 0.0f;
    savedFov_ = cam.fovYDeg;
    savedNear_ = cam.nearPlane;
    fov_ = 68.0f;
    grounded_ = true;
    if (window) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
        captured_ = true;
    }
    status_ = "Walk mode: WASD walk, Shift sprint, Space jump, mouse to look. Tab frees the mouse, G/Esc exits.";
}

void WalkMode::exit(Camera& cam, GLFWwindow* window) {
    active_ = false;
    if (window) glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
    captured_ = false;
    const float cp = std::cos(pitch_);
    const glm::vec3 back(cp * std::sin(yaw_), std::sin(pitch_), cp * std::cos(yaw_));
    const glm::vec3 eye = pos_ + glm::vec3(0.0f, kEye, 0.0f);
    cam.distance = 6.0f;
    cam.yaw = yaw_;
    cam.pitch = std::clamp(pitch_, -1.4f, 1.4f);
    cam.target = eye - back * cam.distance;
    cam.roll = 0.0f;
    cam.fovYDeg = savedFov_;
    cam.nearPlane = savedNear_;
}

bool WalkMode::tryMove(const World& world, glm::vec2 delta) {
    const glm::vec2 from(pos_.x, pos_.z);
    glm::vec2 to = from + delta;
    to = world.collision().pushOut(to, kRadius, pos_.y, pos_.y + kHeight, kStep);
    const float g = groundAt(world, to.x, to.y, pos_.y);
    // terrain or geometry rising more than a step is a wall; deep water is off limits
    if (g > pos_.y + kStep && grounded_) return false;
    if (world.waterTooDeep(to.x, to.y, g)) return false;
    pos_.x = to.x;
    pos_.z = to.y;
    return true;
}

void WalkMode::update(float dt, float time, Camera& cam, const World& world, GLFWwindow* window) {
    if (!active_) return;
    dt = std::clamp(dt, 0.0f, 0.05f);
    ImGuiIO& io = ImGui::GetIO();

    if (ImGui::IsKeyPressed(ImGuiKey_Tab, false) && window) {
        captured_ = !captured_;
        glfwSetInputMode(window, GLFW_CURSOR, captured_ ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    }
    if (!captured_ && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !io.WantCaptureMouse && window) {
        captured_ = true;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    }

    // look
    if (captured_) {
        yaw_ -= io.MouseDelta.x * 0.0022f;
        pitch_ = std::clamp(pitch_ - io.MouseDelta.y * 0.0022f, -1.45f, 1.45f);
    }
    if (ImGui::IsKeyDown(ImGuiKey_LeftArrow)) yaw_ += dt * 1.8f;
    if (ImGui::IsKeyDown(ImGuiKey_RightArrow)) yaw_ -= dt * 1.8f;
    if (ImGui::IsKeyDown(ImGuiKey_UpArrow)) pitch_ = std::min(pitch_ + dt * 1.2f, 1.45f);
    if (ImGui::IsKeyDown(ImGuiKey_DownArrow)) pitch_ = std::max(pitch_ - dt * 1.2f, -1.45f);

    // move intent
    glm::vec2 wish(0.0f);
    if (autoForward) wish.y = 1.0f;
    if (!io.WantTextInput) {
        if (ImGui::IsKeyDown(ImGuiKey_W)) wish.y += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_S)) wish.y -= 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_D)) wish.x += 1.0f;
        if (ImGui::IsKeyDown(ImGuiKey_A)) wish.x -= 1.0f;
    }
    if (glm::length(wish) > 1.0f) wish = glm::normalize(wish);
    const bool sprint = (io.KeyShift || autoForward) && wish.y > 0.0f;
    const float maxSpeed = sprint ? 6.5f : 2.4f;
    const glm::vec2 fwd(-std::sin(yaw_), -std::cos(yaw_));
    const glm::vec2 right(std::cos(yaw_), -std::sin(yaw_));
    const glm::vec2 target = (fwd * wish.y + right * wish.x) * maxSpeed;
    glm::vec2 hv(vel_.x, vel_.z);
    const float accel = grounded_ ? 10.0f : 2.0f;
    hv += (target - hv) * (1.0f - std::exp(-dt * accel));
    vel_.x = hv.x;
    vel_.z = hv.y;

    // horizontal move in sub-steps, sliding along obstacles axis by axis
    glm::vec2 delta = hv * dt;
    const int steps = std::max(1, static_cast<int>(std::ceil(glm::length(delta) / 0.2f)));
    const glm::vec2 sub = delta / static_cast<float>(steps);
    for (int i = 0; i < steps; ++i) {
        if (tryMove(world, sub)) continue;
        if (!tryMove(world, {sub.x, 0.0f})) vel_.x = 0.0f;
        if (!tryMove(world, {0.0f, sub.y})) vel_.z = 0.0f;
    }

    // vertical: jump, gravity, ground snapping (walk down stairs and slopes smoothly)
    if (grounded_ && ImGui::IsKeyPressed(ImGuiKey_Space, false) && !io.WantTextInput) {
        vel_.y = 5.2f;
        grounded_ = false;
    }
    vel_.y -= kGravity * dt;
    pos_.y += vel_.y * dt;
    const float g = groundAt(world, pos_.x, pos_.z, pos_.y + 0.05f);
    if (pos_.y <= g) {
        pos_.y = g;
        vel_.y = 0.0f;
        grounded_ = true;
    } else if (grounded_ && vel_.y <= 0.0f && pos_.y - g < kStep) {
        pos_.y = g;
        vel_.y = 0.0f;
    } else {
        grounded_ = false;
    }

    // head bob + FOV kick
    speed_ = glm::length(glm::vec2(vel_.x, vel_.z));
    const float moving = grounded_ ? std::min(speed_ / 2.4f, 1.6f) : 0.0f;
    bobAmp_ += (moving - bobAmp_) * (1.0f - std::exp(-dt * 8.0f));
    bobPhase_ += dt * (sprint ? 10.5f : 7.6f) * (speed_ > 0.1f ? 1.0f : 0.0f);
    fov_ += ((sprint && speed_ > 3.0f ? 76.0f : 68.0f) - fov_) * (1.0f - std::exp(-dt * 6.0f));

    const glm::vec3 bob(right.x * std::cos(bobPhase_) * 0.025f * bobAmp_,
                        std::abs(std::sin(bobPhase_)) * 0.05f * bobAmp_ - 0.02f * bobAmp_,
                        right.y * std::cos(bobPhase_) * 0.025f * bobAmp_);
    const glm::vec3 eye = pos_ + glm::vec3(0.0f, kEye, 0.0f) + bob;
    const float cp = std::cos(pitch_);
    const glm::vec3 back(cp * std::sin(yaw_), std::sin(pitch_), cp * std::cos(yaw_));
    cam.distance = 0.5f;
    cam.yaw = yaw_;
    cam.pitch = pitch_;
    cam.target = eye - back * cam.distance;
    cam.roll = std::cos(bobPhase_) * 0.004f * bobAmp_;
    cam.fovYDeg = fov_;
    cam.nearPlane = 0.05f;
    (void)time;
}

void WalkMode::drawHud(float time) {
    if (!active_) return;
    (void)time;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const ImVec2 c(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f);
    dl->AddCircleFilled(c, 2.5f, rgba(1, 1, 1, 0.85f));
    dl->AddCircle(c, 9.0f, rgba(1, 1, 1, 0.35f), 24, 1.2f);
    const float fs = std::max(13.0f, vp->Size.y * 0.018f);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "WALK  %.1f m/s%s", speed_, captured_ ? "" : "   (click to capture the mouse)");
    ImFont* f = ImGui::GetFont();
    dl->AddText(f, fs, ImVec2(vp->Pos.x + 21, vp->Pos.y + 21), rgba(0, 0, 0, 0.6f), buf);
    dl->AddText(f, fs, ImVec2(vp->Pos.x + 20, vp->Pos.y + 20), rgba(1, 1, 1, 0.9f), buf);
    const char* hint = "WASD walk  |  Shift sprint  |  Space jump  |  mouse look  |  Tab free mouse  |  F drone camera  |  G / Esc exit";
    const ImVec2 ts = f->CalcTextSizeA(fs * 0.85f, 1e9f, 0.0f, hint);
    dl->AddText(f, fs * 0.85f, ImVec2(c.x - ts.x * 0.5f + 1, vp->Pos.y + vp->Size.y - fs * 2.0f + 1), rgba(0, 0, 0, 0.6f), hint);
    dl->AddText(f, fs * 0.85f, ImVec2(c.x - ts.x * 0.5f, vp->Pos.y + vp->Size.y - fs * 2.0f), rgba(1, 1, 1, 0.75f), hint);
}
