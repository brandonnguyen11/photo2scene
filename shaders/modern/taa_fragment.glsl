#version 410 core
// taa_fragment.glsl — temporal anti-aliasing (Karis 2014, Salvi 2016).
//  * sub-pixel Halton(2,3) jitter is applied to the projection on the CPU
//  * reprojection from depth (closest depth in 3x3 to keep silhouettes)
//  * history fetched with a 5-tap Catmull-Rom filter (stays sharp under motion)
//  * neighborhood variance clipping in YCoCg (rejects stale history)
//  * luminance-weighted blend (suppresses fireflies)
#include "common.glsl"

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uCurrent;
uniform sampler2D uHistory;
uniform sampler2D uDepth;
uniform mat4 uInvViewProj;       // current, jittered
uniform mat4 uViewProjNoJitter;  // current
uniform mat4 uPrevViewProj;      // previous, no jitter
uniform vec2 uResolution;
uniform float uFeedback;
uniform bool uReset;

vec3 toYCoCg(vec3 c) {
    return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
vec3 fromYCoCg(vec3 c) {
    return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

vec3 sampleHistoryCatmullRom(vec2 uv) {
    vec2 pos = uv * uResolution;
    vec2 tc1 = floor(pos - 0.5) + 0.5;
    vec2 f = pos - tc1;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 tc0 = (tc1 - 1.0) / uResolution;
    vec2 tc3 = (tc1 + 2.0) / uResolution;
    vec2 tc12 = (tc1 + w2 / w12) / uResolution;
    vec3 c = textureLod(uHistory, vec2(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y) +
             textureLod(uHistory, vec2(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y) +
             textureLod(uHistory, vec2(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y) +
             textureLod(uHistory, vec2(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y) +
             textureLod(uHistory, vec2(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    float wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(c / wsum, 0.0);
}

void main() {
    vec2 texel = 1.0 / uResolution;
    vec3 cur = textureLod(uCurrent, vUV, 0.0).rgb;
    if (uReset) { FragColor = vec4(cur, 1.0); return; }

    // Neighborhood statistics + closest depth.
    vec3 m1 = vec3(0.0), m2 = vec3(0.0);
    float closest = 1.0;
    vec2 closestUV = vUV;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            vec2 uv = vUV + vec2(x, y) * texel;
            vec3 c = toYCoCg(textureLod(uCurrent, uv, 0.0).rgb);
            m1 += c;
            m2 += c * c;
            float d = textureLod(uDepth, uv, 0.0).r;
            if (d < closest) { closest = d; closestUV = uv; }
        }
    m1 /= 9.0;
    m2 /= 9.0;
    vec3 sigma = sqrt(max(m2 - m1 * m1, 0.0));
    vec3 lo = m1 - 1.25 * sigma, hi = m1 + 1.25 * sigma;

    // Reproject.
    vec3 world = worldFromDepth(closestUV, closest, uInvViewProj);
    vec4 prevClip = uPrevViewProj * vec4(world, 1.0);
    vec4 curClip = uViewProjNoJitter * vec4(world, 1.0);
    vec2 velocity = (curClip.xy / curClip.w - prevClip.xy / prevClip.w) * 0.5;
    vec2 prevUV = vUV - velocity;
    if (any(lessThan(prevUV, vec2(0.0))) || any(greaterThan(prevUV, vec2(1.0)))) {
        FragColor = vec4(cur, 1.0);
        return;
    }
    vec3 hist = toYCoCg(sampleHistoryCatmullRom(prevUV));
    // Clip history toward the neighborhood mean (AABB clip).
    vec3 center = 0.5 * (hi + lo), ext = 0.5 * (hi - lo) + 1e-4;
    vec3 v = hist - center;
    vec3 a = abs(v / ext);
    float ma = max(a.x, max(a.y, a.z));
    if (ma > 1.0) hist = center + v / ma;
    hist = fromYCoCg(hist);

    float motion = length(velocity * uResolution);
    float feedback = mix(uFeedback, 0.75, saturate(motion / 12.0));
    float wc = (1.0 - feedback) / (1.0 + luminance(cur));
    float wh = feedback / (1.0 + luminance(hist));
    vec3 outc = (cur * wc + hist * wh) / (wc + wh);
    FragColor = vec4(max(outc, 0.0), 1.0);
}
