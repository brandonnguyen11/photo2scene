#pragma once
// WalkMode.h — first-person exploration at eye level.
//
// WASD walk, Shift sprint, Space jump, mouse look (cursor captured; Tab frees it), Esc/G
// to leave. A capsule (radius 0.3 m, 1.75 m tall) collides with the world's colliders,
// steps up stairs/kerbs up to 0.45 m, follows the terrain, and cannot wade into water
// deeper than about 1 m. Head bob and a sprint FOV kick give a sense of motion.

#include "Camera.h"

#include <glm/glm.hpp>

#include <string>

struct GLFWwindow;
class World;

class WalkMode {
public:
    bool active() const { return active_; }
    void enter(const Camera& cam, const World& world, GLFWwindow* window);
    void exit(Camera& cam, GLFWwindow* window);
    void update(float dt, float time, Camera& cam, const World& world, GLFWwindow* window);
    void drawHud(float time);
    std::string takeStatus();
    glm::vec3 feet() const { return pos_; }
    bool autoForward = false;  // scripted test: sprint forward

private:
    bool tryMove(const World& world, glm::vec2 delta);
    float groundAt(const World& world, float x, float z, float feetY) const;

    bool active_ = false;
    bool captured_ = false;
    glm::vec3 pos_{0.0f};  // feet
    glm::vec3 vel_{0.0f};
    float yaw_ = 0.0f, pitch_ = 0.0f;
    float fov_ = 68.0f;
    float bobPhase_ = 0.0f, bobAmp_ = 0.0f;
    bool grounded_ = true;
    float savedFov_ = 50.0f;
    float savedNear_ = 0.1f;
    float speed_ = 0.0f;
    std::string status_;
};
