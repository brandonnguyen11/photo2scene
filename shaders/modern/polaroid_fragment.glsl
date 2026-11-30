#version 410 core
// polaroid_fragment.glsl — renders an instant-film print: paper card + developing photo.
//
// Development (uDevelop 0 -> 1): the emulsion starts as a dark blue-grey-green sheet; the
// dye layers emerge at different rates (blue first, red last), so the image passes through
// a cool, low-contrast phase before warming up. The finished look: lifted blacks, soft
// S-curve, warm highlights / cool shadows, mild desaturation, vignette, softness and grain.
#include "common.glsl"

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uPhoto;     // captured frame (display-referred sRGB)
uniform float uDevelop;
uniform float uSeed;
uniform vec2 uCardPx;

const vec2 PA0 = vec2(0.057, 0.224);
const vec2 PA1 = vec2(0.943, 0.953);

vec3 filmLook(vec2 puv) {
    vec2 px = 1.0 / vec2(textureSize(uPhoto, 0));
    // slight softness: instant film is never razor sharp
    vec3 c = textureLod(uPhoto, puv, 0.0).rgb * 0.5;
    c += (textureLod(uPhoto, puv + vec2(px.x, 0.0) * 1.5, 0.0).rgb + textureLod(uPhoto, puv - vec2(px.x, 0.0) * 1.5, 0.0).rgb +
          textureLod(uPhoto, puv + vec2(0.0, px.y) * 1.5, 0.0).rgb + textureLod(uPhoto, puv - vec2(0.0, px.y) * 1.5, 0.0).rgb) * 0.125;
    c = srgbToLinear(c);
    float l = luminance(c);
    c = mix(vec3(l), c, 0.92);                                  // slightly faded saturation
    vec3 s = saturate(c);
    c = mix(c, s * s * (3.0 - 2.0 * s), 0.45);                  // gentle S-curve (punchier mids)
    c = mix(c * vec3(0.93, 0.98, 1.06), c * vec3(1.05, 1.0, 0.88), smoothstep(0.08, 0.7, l));  // split tone
    c = 0.022 + c * 0.95;                                       // lifted blacks
    vec2 d = puv - 0.5;
    c *= 1.0 - dot(d, d) * 0.55;                                // vignette
    return c;
}

void main() {
    vec2 uv = vUV;
    vec2 px = uv * uCardPx;
    // --- paper card
    float fiber = fbm2(px * vec2(0.08, 0.5) + uSeed, 3) * 0.5 + vnoise2(px * 0.9) * 0.5;
    vec3 paper = vec3(0.955, 0.948, 0.925) * (0.975 + 0.035 * fiber);
    paper *= 1.0 - 0.025 * (1.0 - uv.y);                        // gentle sheen gradient
    vec2 e = min(uv, 1.0 - uv) * uCardPx;
    paper *= mix(0.86, 1.0, smoothstep(0.0, 3.0, min(e.x, e.y)));  // card edge
    vec3 col = paper;

    bool inPhoto = all(greaterThanEqual(uv, PA0)) && all(lessThanEqual(uv, PA1));
    // embossed frame: paper is slightly shaded right around the photo window
    vec2 pe = max(PA0 - uv, uv - PA1) * uCardPx;
    float frameDist = max(pe.x, pe.y);
    if (!inPhoto) col *= mix(0.93, 1.0, smoothstep(0.0, 6.0, frameDist));

    if (inPhoto) {
        vec2 puv = (uv - PA0) / (PA1 - PA0);
        vec3 img = filmLook(puv);
        float t = clamp(uDevelop, 0.0, 1.0);
        // chemistry mottling during development
        float mott = fbm2(puv * 6.0 + uSeed * 3.0, 4);
        float tt = clamp(t + (mott - 0.5) * 0.18 * (1.0 - t), 0.0, 1.0);
        vec3 emerge = vec3(smoothstep(0.22, 0.98, tt), smoothstep(0.14, 0.92, tt), smoothstep(0.06, 0.85, tt));
        vec3 base = vec3(0.10, 0.12, 0.12) + vec3(0.02, 0.03, 0.05) * luminance(img) * 4.0 * t;
        vec3 dev = mix(base, img, emerge);
        dev = mix(vec3(luminance(dev)), dev, smoothstep(0.2, 1.0, t));   // color arrives late
        // grain
        float g = hash12(puv * 900.0 + uSeed * 17.0) - 0.5;
        dev += g * 0.035 * (0.4 + 0.6 * (1.0 - luminance(dev)));
        // inner edge of the emulsion
        vec2 ie = min(puv, 1.0 - puv) * (PA1 - PA0) * uCardPx;
        dev *= mix(0.7, 1.0, smoothstep(0.0, 2.5, min(ie.x, ie.y)));
        col = dev;
    }
    FragColor = vec4(linearToSrgb(saturate(col)), 1.0);
}
