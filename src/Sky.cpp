#include "Sky.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr float kPi = 3.14159265358979323846f;

float wrapHours(float h) {
    h = std::fmod(h, 24.0f);
    if (h < 0.0f) h += 24.0f;
    return h;
}

// Solar elevation / azimuth from local solar time and latitude (simplified).
void sunAngles(const SkySettings& s, float& elevationRad, float& azimuthRad) {
    const float lat = glm::radians(s.latitudeDeg);
    const float declination =
        glm::radians(-23.44f) * std::cos(2.0f * kPi / 365.0f * (s.dayOfYear + 10.0f));
    const float hourAngle = (wrapHours(s.timeOfDayHours) - 12.0f) * 15.0f * (kPi / 180.0f);

    const float sinEl = std::sin(lat) * std::sin(declination) +
                        std::cos(lat) * std::cos(declination) * std::cos(hourAngle);
    elevationRad = std::asin(std::clamp(sinEl, -1.0f, 1.0f));

    const float cosAz = (std::sin(declination) - std::sin(lat) * sinEl) /
                        std::max(1e-5f, std::cos(lat) * std::cos(elevationRad));
    azimuthRad = std::acos(std::clamp(cosAz, -1.0f, 1.0f));
    if (hourAngle > 0.0f) azimuthRad = 2.0f * kPi - azimuthRad;
}

glm::vec3 sunColorFromElevation(float elevDeg) {
    // Warm at low angles, white/slightly cool at noon.
    const float t = std::clamp(elevDeg / 60.0f, 0.0f, 1.0f);
    const glm::vec3 dawn(1.0f, 0.45f, 0.18f);
    const glm::vec3 noon(1.0f, 0.97f, 0.90f);
    return glm::mix(dawn, noon, t * t);
}

}  // namespace

static glm::vec3 rotateYaw(const glm::vec3& v, float deg) {
    const float a = glm::radians(deg);
    const float c = std::cos(a), s = std::sin(a);
    return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}

glm::vec3 Sky::sunDirectionToward(const SkySettings& s) {
    float el = 0.0f, az = 0.0f;
    sunAngles(s, el, az);
    return rotateYaw(glm::normalize(glm::vec3(std::cos(el) * std::sin(az), std::sin(el),
                                              std::cos(el) * std::cos(az))),
                     s.northYawDeg);
}

glm::vec3 Sky::transmittance(const glm::vec3& dirIn, float turbScale) {
    // Mirrors sunTransmittance() in atmosphere.glsl (higher step count, double precision).
    const double Rp = 6360e3, Ra = 6460e3, alt = 200.0;
    const double bR[3] = {5.802e-6, 13.558e-6, 33.1e-6};
    const double bO[3] = {0.650e-6, 1.881e-6, 0.085e-6};
    const double bM = 4.440e-6;
    const glm::dvec3 dir = glm::normalize(glm::dvec3(dirIn));
    const glm::dvec3 ro(0.0, Rp + alt, 0.0);
    auto sphere = [&](double r, double& t0, double& t1) {
        const double b = glm::dot(ro, dir), c = glm::dot(ro, ro) - r * r, d = b * b - c;
        if (d < 0) return false;
        t0 = -b - std::sqrt(d);
        t1 = -b + std::sqrt(d);
        return true;
    };
    double g0 = 0, g1 = 0;
    if (sphere(Rp, g0, g1) && g0 > 0) return glm::vec3(0.0f);
    double a0 = 0, a1 = 0;
    sphere(Ra, a0, a1);
    const int N = 64;
    const double dt = a1 / N;
    double odR = 0, odM = 0, odO = 0;
    for (int i = 0; i < N; ++i) {
        const glm::dvec3 p = ro + dir * ((i + 0.5) * dt);
        const double h = glm::length(p) - Rp;
        odR += std::exp(-h / 8000.0) * dt;
        odM += std::exp(-h / 1200.0) * turbScale * dt;
        odO += std::max(0.0, 1.0 - std::abs(h - 25000.0) / 15000.0) * dt;
    }
    glm::vec3 t;
    for (int c = 0; c < 3; ++c) t[c] = static_cast<float>(std::exp(-(bR[c] * odR + bM * odM + bO[c] * odO)));
    return t;
}

float Sky::sunElevationDeg(const SkySettings& s) {
    float el = 0.0f, az = 0.0f;
    sunAngles(s, el, az);
    (void)az;
    return glm::degrees(el);
}

SkyState Sky::evaluate() const {
    SkyState out;
    float el = 0.0f, az = 0.0f;
    sunAngles(settings, el, az);
    const float elevDeg = glm::degrees(el);
    out.sunDirection = rotateYaw(glm::normalize(glm::vec3(std::cos(el) * std::sin(az), std::sin(el),
                                                          std::cos(el) * std::cos(az))),
                                 settings.northYawDeg);
    out.sunElevationDeg = elevDeg;

    out.isNight = elevDeg < -2.0f;
    const float dayFactor = std::clamp((elevDeg + 4.0f) / 12.0f, 0.0f, 1.0f);

    // Turbidity softens / yellows the sky a bit.
    const float turb = std::clamp(settings.turbidity, 1.5f, 8.0f);
    const float haze = (turb - 1.5f) / 6.5f;

    // Punchy clear-day blues; turbidity only gently desaturates.
    out.zenithColor = glm::mix(glm::vec3(0.15f, 0.42f, 0.92f), glm::vec3(0.40f, 0.55f, 0.72f), haze);
    out.horizonColor = glm::mix(glm::vec3(0.78f, 0.88f, 0.98f), glm::vec3(0.85f, 0.78f, 0.65f), haze);

    // Sunset / sunrise wash.
    if (elevDeg > -4.0f && elevDeg < 18.0f) {
        const float warm = 1.0f - std::abs(elevDeg - 4.0f) / 14.0f;
        const float w = std::clamp(warm, 0.0f, 1.0f);
        out.horizonColor = glm::mix(out.horizonColor, glm::vec3(1.0f, 0.48f, 0.22f), w * 0.9f);
        out.zenithColor = glm::mix(out.zenithColor, glm::vec3(0.25f, 0.18f, 0.45f), w * 0.45f);
    }

    if (out.isNight) {
        out.zenithColor = glm::vec3(0.02f, 0.03f, 0.08f);
        out.horizonColor = glm::vec3(0.05f, 0.06f, 0.12f);
        out.sunColorLinear = glm::vec3(0.35f, 0.40f, 0.55f);
        out.sunIntensity = 0.08f;
        out.ambientLinear = glm::vec3(0.04f, 0.05f, 0.08f);
    } else {
        out.sunColorLinear = sunColorFromElevation(elevDeg);
        out.sunIntensity = 0.7f + 1.1f * dayFactor;
        out.ambientLinear = out.horizonColor * (0.18f + 0.20f * dayFactor) * (1.0f - 0.2f * haze);
        out.sunIntensity *= 1.0f - 0.35f * settings.cloudCover;
        out.ambientLinear *= 1.0f - 0.15f * settings.cloudCover;
    }

    // ---- Physically based light (used by the modern renderer) ----
    out.sunE = glm::vec3(1.0f, 0.985f, 0.96f) * 10.0f;
    const float ts = turbidityScale(turb);
    out.sunTransmittance = transmittance(out.sunDirection, ts);
    out.nightFactor = std::clamp((2.0f - elevDeg) / 10.0f, 0.0f, 1.0f);
    out.nightFactor = out.nightFactor * out.nightFactor * (3.0f - 2.0f * out.nightFactor);
    // Moon roughly opposite the sun, kept above the horizon at night.
    glm::vec3 moon = -out.sunDirection;
    moon.y = std::max(moon.y, 0.35f);
    out.moonDirection = glm::normalize(moon + glm::vec3(0.25f, 0.0f, 0.1f));
    out.moonE = glm::vec3(0.62f, 0.70f, 0.95f) * 0.08f * out.nightFactor;
    const glm::vec3 sunGround = out.sunE * out.sunTransmittance * (1.0f - 0.55f * settings.cloudCover);
    if (out.nightFactor < 0.98f && elevDeg > -1.0f) {
        out.lightDirection = out.sunDirection;
        out.lightRadiance = sunGround;
    } else {
        out.lightDirection = out.moonDirection;
        out.lightRadiance = out.moonE * transmittance(out.moonDirection, ts);
    }

    // Keep sky readable at dawn/dusk — don't crush to near-black.
    out.zenithColor *= 0.55f + 0.45f * dayFactor;
    out.horizonColor *= 0.65f + 0.35f * dayFactor;
    return out;
}

void Sky::tick(float dtSeconds) {
    if (!settings.autoAdvance) return;
    settings.timeOfDayHours =
        wrapHours(settings.timeOfDayHours + settings.autoAdvanceSpeed * dtSeconds);
}
