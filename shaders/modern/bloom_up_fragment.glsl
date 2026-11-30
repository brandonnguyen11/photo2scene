#version 410 core
// bloom_up_fragment.glsl — 3x3 tent upsample, additively blended into the next mip up.
in vec2 vUV;
out vec3 FragColor;
uniform sampler2D uSrc;
uniform vec2 uSrcTexel;
uniform float uRadius;
void main() {
    vec2 o = uSrcTexel * uRadius;
    vec3 s = textureLod(uSrc, vUV, 0.0).rgb * 4.0;
    s += (textureLod(uSrc, vUV + vec2(-o.x, 0), 0.0).rgb + textureLod(uSrc, vUV + vec2(o.x, 0), 0.0).rgb +
          textureLod(uSrc, vUV + vec2(0, -o.y), 0.0).rgb + textureLod(uSrc, vUV + vec2(0, o.y), 0.0).rgb) * 2.0;
    s += textureLod(uSrc, vUV + vec2(-o.x, -o.y), 0.0).rgb + textureLod(uSrc, vUV + vec2(o.x, -o.y), 0.0).rgb +
         textureLod(uSrc, vUV + vec2(-o.x, o.y), 0.0).rgb + textureLod(uSrc, vUV + vec2(o.x, o.y), 0.0).rgb;
    FragColor = s / 16.0;
}
