#version 410 core
// ao_blur_fragment.glsl — depth-aware (bilateral) 5x5 blur of the half-res AO.
in vec2 vUV;
out float FragColor;
uniform sampler2D uAO;
uniform sampler2D uDepth;
uniform vec2 uTexel;     // 1 / AO resolution
uniform float uNear;
uniform float uFar;

float linZ(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear));
}

void main() {
    float zc = linZ(textureLod(uDepth, vUV, 0.0).r);
    float sum = 0.0, wsum = 0.0;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            vec2 uv = vUV + vec2(x, y) * uTexel;
            float z = linZ(textureLod(uDepth, uv, 0.0).r);
            float w = exp(-abs(z - zc) / (0.02 * zc + 0.05)) * exp(-float(x * x + y * y) * 0.18);
            sum += textureLod(uAO, uv, 0.0).r * w;
            wsum += w;
        }
    FragColor = sum / max(wsum, 1e-5);
}
