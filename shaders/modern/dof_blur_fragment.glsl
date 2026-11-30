#version 410 core
// dof_blur_fragment.glsl — bokeh gather (scatter-as-gather) over a golden-angle disk.
// A sample contributes if its own CoC reaches this pixel; background samples cannot bleed
// over a sharper foreground (their reach is limited by the center's CoC).
in vec2 vUV;
out vec4 FragColor;
uniform sampler2D uSrc;    // rgb, a = signed CoC (half-res px)
uniform vec2 uTexel;
uniform float uMaxRadius;  // half-res px

void main() {
    vec4 c = textureLod(uSrc, vUV, 0.0);
    float centerCoc = abs(c.a);
    vec3 acc = c.rgb;
    float wsum = 1.0;
    const int N = 48;
    float radius = uMaxRadius;
    for (int i = 0; i < N; ++i) {
        float r = sqrt((float(i) + 0.5) / float(N)) * radius;
        float th = float(i) * 2.39996323;
        vec2 uv = vUV + vec2(cos(th), sin(th)) * r * uTexel;
        vec4 s = textureLod(uSrc, uv, 0.0);
        float sc = abs(s.a);
        float reach = s.a < c.a ? sc : min(sc, centerCoc * 2.0 + 0.5);  // fg bleeds, bg doesn't
        float w = smoothstep(r - 1.0, r + 0.5, reach);
        // bokeh highlights: brighter samples weigh slightly more (cheap bokeh bloom)
        w *= 1.0 + 0.6 * smoothstep(1.0, 4.0, dot(s.rgb, vec3(0.3, 0.6, 0.1)));
        acc += s.rgb * w;
        wsum += w;
    }
    FragColor = vec4(acc / wsum, c.a);
}
