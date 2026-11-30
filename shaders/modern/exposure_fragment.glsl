#version 410 core
// exposure_fragment.glsl — temporal eye adaptation in EV space.
in vec2 vUV;
out float FragColor;
uniform sampler2D uLum;        // mipmapped (w·logL, w)
uniform sampler2D uPrevExposure;
uniform float uLumMip;
uniform float uDt;
uniform float uSpeedUp;
uniform float uSpeedDown;
uniform float uMinEV;
uniform float uMaxEV;
uniform float uCompensation;
uniform bool uAuto;
uniform bool uReset;

void main() {
    vec2 s = textureLod(uLum, vec2(0.5), uLumMip).rg;
    float avgLog = s.x / max(s.y, 1e-5);
    // Exposure EV such that the average maps to middle grey (0.18).
    float targetEV = clamp(avgLog - log2(0.18), uMinEV, uMaxEV) - uCompensation;
    if (!uAuto) targetEV = -uCompensation;
    float prev = texelFetch(uPrevExposure, ivec2(0), 0).r;
    float speed = targetEV > prev ? uSpeedUp : uSpeedDown;
    float ev = uReset ? targetEV : prev + (targetEV - prev) * (1.0 - exp(-uDt * speed));
    FragColor = ev;  // final exposure multiplier = exp2(-ev)
}
