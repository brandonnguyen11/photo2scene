#pragma once
// Sky.h — analytic Preetham sky + sun from time of day and latitude (S-1..S-3, S-5, S-6)

#include <glm/glm.hpp>

struct SkySettings {
    float timeOfDayHours = 10.0f;  // 0–24
    float latitudeDeg = 48.8f;     // Versailles-ish default
    float turbidity = 2.7f;        // 1.8 clear … ~8 hazy
    float cloudCover = 0.25f;      // 0–1
    float fogDensity = 0.018f;
    float windStrength = 0.45f;
    bool autoAdvance = false;
    float autoAdvanceSpeed = 0.15f;  // hours per real second
    float northYawDeg = 0.0f;        // rotates the compass (sun path) around +Y
    float dayOfYear = 172.0f;        // 172 = summer solstice
};

struct SkyState {
    glm::vec3 sunDirection{0.0f, 1.0f, 0.0f};  // toward the sun
    glm::vec3 sunColorLinear{1.0f};
    float sunIntensity = 1.0f;
    glm::vec3 ambientLinear{0.15f};
    glm::vec3 horizonColor{0.7f, 0.8f, 0.95f};
    glm::vec3 zenithColor{0.2f, 0.45f, 0.9f};
    bool isNight = false;

    // Physically based quantities (same atmosphere model as shaders/include/atmosphere.glsl)
    glm::vec3 sunE{10.0f};                 // illuminance at the top of the atmosphere
    glm::vec3 sunTransmittance{1.0f};      // through the atmosphere to the observer
    glm::vec3 moonDirection{0.0f, 1.0f, 0.0f};
    glm::vec3 moonE{0.0f};
    glm::vec3 lightDirection{0.0f, 1.0f, 0.0f};  // dominant light: sun, or moon at night
    glm::vec3 lightRadiance{1.0f};               // its illuminance at the ground
    float nightFactor = 0.0f;                    // 0 day ... 1 full night
    float sunElevationDeg = 45.0f;
};

class Sky {
public:
    SkySettings settings;

    // Updates sun position / colors from time + latitude + turbidity.
    SkyState evaluate() const;

    // Advances auto time-of-day if enabled.
    void tick(float dtSeconds);

    static float sunElevationDeg(const SkySettings& s);
    static glm::vec3 sunDirectionToward(const SkySettings& s);
    // Transmittance of the atmosphere from the observer toward `dir` (Rayleigh+Mie+ozone).
    static glm::vec3 transmittance(const glm::vec3& dir, float turbidityScale);
    static float turbidityScale(float turbidity) { return 0.5f + (turbidity - 1.8f) * 0.55f; }
};
