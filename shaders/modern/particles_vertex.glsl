#version 410 core
// particles_vertex.glsl — stateless GPU fountain jets. Every particle's state is a pure
// function of (particle id, time): no buffers are updated on the CPU.
//   age = fract(t / life + hash(id)) * life
//   p(age) = origin + v0 * age + 0.5 * g * age^2
uniform mat4 uViewProj;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uTime;
uniform vec3 uOrigin;
uniform vec3 uVelocity;     // mean launch velocity
uniform float uSpread;      // radians of cone spread
uniform float uSize;
uniform float uRing;        // >0: particles launched from a ring of this radius
uniform int uCount;
uniform float uGravity;

out vec2 vCorner;
out float vAlpha;
out float vAge01;

float hash(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

void main() {
    int id = gl_InstanceID;
    int corner = gl_VertexID;  // 0..5 (two triangles)
    vec2 q[6] = vec2[6](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));
    vec2 c = q[corner];

    float fid = float(id);
    float speed = length(uVelocity);
    vec3 dir = uVelocity / max(speed, 1e-4);
    float g = uGravity;
    float life = g > 0.5 ? max(2.0 * speed * max(dir.y, 0.2) / g, 0.3) * 1.05 : 9.0;
    float age01 = fract(uTime / life + hash(fid * 1.37));
    float age = age01 * life;

    // Random direction within a cone around dir.
    float a = hash(fid * 3.17) * 6.2831853;
    float r = sqrt(hash(fid * 7.91)) * uSpread;
    vec3 t1 = normalize(abs(dir.y) < 0.99 ? cross(dir, vec3(0, 1, 0)) : vec3(1, 0, 0));
    vec3 t2 = cross(dir, t1);
    vec3 d = normalize(dir + (t1 * cos(a) + t2 * sin(a)) * tan(r));
    float sp = speed * (0.92 + 0.16 * hash(fid * 5.3));
    vec3 origin = uOrigin;
    if (uRing > 0.0) {
        float ra = hash(fid * 9.7) * 6.2831853;
        origin += vec3(cos(ra), 0.0, sin(ra)) * uRing;
    }
    vec3 p = origin + d * sp * age + vec3(0.0, -0.5 * g * age * age, 0.0);
    float size = uSize * (0.5 + (g > 0.5 ? 1.6 : 6.0) * age01) * (0.7 + 0.6 * hash(fid * 2.1));
    vec3 world = p + (uCamRight * c.x + uCamUp * c.y) * size;

    vCorner = c;
    vAge01 = age01;
    vAlpha = smoothstep(0.0, 0.08, age01) * (1.0 - smoothstep(0.75, 1.0, age01));
    gl_Position = uViewProj * vec4(world, 1.0);
}
