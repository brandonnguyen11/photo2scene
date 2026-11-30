#ifndef P2S_DOF_GLSL
#define P2S_DOF_GLSL
// dof.glsl — thin-lens circle of confusion:
//   CoC = A * f * (z - z_f) / (z * (z_f - f))     (meters on the sensor)
// converted to pixels via the sensor height. Signed: negative = foreground (nearer than focus).
uniform float uFocusDist;   // m
uniform float uAperture;    // aperture diameter A = f / N (m)
uniform float uFocal;       // focal length f (m)
uniform float uSensorH;     // sensor height (m), 24 mm full frame
uniform float uImageH;      // image height in pixels (full render res)
uniform float uMaxCoc;      // clamp in pixels
uniform float uDofNear;
uniform float uDofFar;

float dofLinZ(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * uDofNear * uDofFar / (uDofFar + uDofNear - z * (uDofFar - uDofNear));
}

float cocPixels(float depth) {
    float z = depth >= 1.0 ? 1e5 : dofLinZ(depth);
    float coc = uAperture * uFocal * (z - uFocusDist) / (z * max(uFocusDist - uFocal, 1e-4));
    return clamp(coc / uSensorH * uImageH, -uMaxCoc, uMaxCoc);
}
#endif
