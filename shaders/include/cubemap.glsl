#ifndef P2S_CUBEMAP_GLSL
#define P2S_CUBEMAP_GLSL
// Direction for a texel of cube face `face` (GL conventions), ndc in [-1, 1].
vec3 cubeDir(int face, vec2 ndc) {
    float s = ndc.x, t = ndc.y;
    vec3 d;
    if (face == 0) d = vec3(1.0, -t, -s);
    else if (face == 1) d = vec3(-1.0, -t, s);
    else if (face == 2) d = vec3(s, 1.0, t);
    else if (face == 3) d = vec3(s, -1.0, -t);
    else if (face == 4) d = vec3(s, -t, 1.0);
    else d = vec3(-s, -t, -1.0);
    return normalize(d);
}
#endif
