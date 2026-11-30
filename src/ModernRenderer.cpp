#include "ModernRenderer.h"

#include "ArchKit.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {

GLuint makeTex2D(int w, int h, GLenum ifmt, GLenum fmt, GLenum type, GLenum filter,
                 GLenum wrap = GL_CLAMP_TO_EDGE) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(ifmt), w, h, 0, fmt, type, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filter));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                    static_cast<GLint>(filter == GL_NEAREST ? GL_NEAREST : GL_LINEAR));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap));
    return t;
}

GLuint makeFbo(std::initializer_list<GLuint> colors, GLuint depth = 0) {
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    std::vector<GLenum> bufs;
    int i = 0;
    for (GLuint c : colors) {
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, c, 0);
        bufs.push_back(GL_COLOR_ATTACHMENT0 + i);
        ++i;
    }
    if (depth) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
    if (bufs.empty()) {
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
    } else {
        glDrawBuffers(static_cast<GLsizei>(bufs.size()), bufs.data());
    }
    return f;
}

GLuint makeCube(int size, GLenum ifmt, int mips) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_CUBE_MAP, t);
    for (int m = 0; m < mips; ++m) {
        const int s = std::max(1, size >> m);
        for (int f = 0; f < 6; ++f)
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, m, static_cast<GLint>(ifmt), s, s, 0, GL_RGBA,
                         GL_HALF_FLOAT, nullptr);
    }
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, mips > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAX_LEVEL, mips - 1);
    return t;
}

void delTex(GLuint& t) {
    if (t) glDeleteTextures(1, &t);
    t = 0;
}
void delFbo(GLuint& f) {
    if (f) glDeleteFramebuffers(1, &f);
    f = 0;
}

void bindTex(int unit, GLenum target, GLuint tex) {
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(target, tex);
}

float halton(int i, int b) {
    float f = 1.0f, r = 0.0f;
    while (i > 0) {
        f /= static_cast<float>(b);
        r += f * static_cast<float>(i % b);
        i /= b;
    }
    return r;
}

}  // namespace

// ===========================================================================
// Setup
// ===========================================================================
bool ModernRenderer::init(const std::string& shaderDir, std::string* error) {
    shaderDir_ = shaderDir;
    if (!loadShaders(error)) return false;
    glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
    createStatic();
    applyPreset(settings.preset);
    return true;
}

bool ModernRenderer::loadShaders(std::string* error) {
    const std::string m = shaderDir_ + "/modern/";
    const std::string fs = m + "fullscreen_vertex.glsl";
    return forestG_.loadFromFiles(m + "instanced_vertex.glsl", m + "gbuffer_fragment.glsl", error) &&
           forestShadow_.loadFromFiles(m + "instanced_vertex.glsl", m + "empty_fragment.glsl", error) &&
           gbuffer_.loadFromFiles(m + "gbuffer_vertex.glsl", m + "gbuffer_fragment.glsl", error) &&
           gbufferGrass_.loadFromFiles(m + "grass_vertex.glsl", m + "gbuffer_fragment.glsl", error,
                                       "#define GRASS 1\n") &&
           shadow_.loadFromFiles(m + "shadow_vertex.glsl", m + "empty_fragment.glsl", error) &&
           shadowGrass_.loadFromFiles(m + "grass_vertex.glsl", m + "empty_fragment.glsl", error) &&
           skyProbe_.loadFromFiles(fs, m + "sky_probe_fragment.glsl", error) &&
           irradiance_.loadFromFiles(fs, m + "irradiance_fragment.glsl", error) &&
           prefilter_.loadFromFiles(fs, m + "prefilter_fragment.glsl", error) &&
           brdfLut_.loadFromFiles(fs, m + "brdf_lut_fragment.glsl", error) &&
           gtao_.loadFromFiles(fs, m + "gtao_fragment.glsl", error) &&
           aoBlur_.loadFromFiles(fs, m + "ao_blur_fragment.glsl", error) &&
           lighting_.loadFromFiles(fs, m + "lighting_fragment.glsl", error) &&
           pointLight_.loadFromFiles(m + "pointlight_vertex.glsl", m + "pointlight_fragment.glsl", error) &&
           water_.loadFromFiles(shaderDir_ + "/water_vertex.glsl", m + "water_fragment.glsl", error) &&
           particles_.loadFromFiles(m + "particles_vertex.glsl", m + "particles_fragment.glsl", error) &&
           volumetric_.loadFromFiles(fs, m + "volumetric_fragment.glsl", error) &&
           composite_.loadFromFiles(fs, m + "composite_fragment.glsl", error) &&
           taa_.loadFromFiles(fs, m + "taa_fragment.glsl", error) &&
           luminance_.loadFromFiles(fs, m + "luminance_fragment.glsl", error) &&
           exposure_.loadFromFiles(fs, m + "exposure_fragment.glsl", error) &&
           bloomDown_.loadFromFiles(fs, m + "bloom_down_fragment.glsl", error) &&
           bloomUp_.loadFromFiles(fs, m + "bloom_up_fragment.glsl", error) &&
           final_.loadFromFiles(fs, m + "final_fragment.glsl", error) &&
           dofCoc_.loadFromFiles(fs, m + "dof_coc_fragment.glsl", error) &&
           dofBlur_.loadFromFiles(fs, m + "dof_blur_fragment.glsl", error) &&
           dofComposite_.loadFromFiles(fs, m + "dof_composite_fragment.glsl", error);
}

bool ModernRenderer::reloadShaders(std::string* error) {
    Shader* all[] = {&forestG_, &forestShadow_, &gbuffer_, &gbufferGrass_, &shadow_, &shadowGrass_, &skyProbe_, &irradiance_,
                     &prefilter_, &brdfLut_, &gtao_, &aoBlur_, &lighting_, &pointLight_, &water_,
                     &particles_, &volumetric_, &composite_, &taa_, &luminance_, &exposure_,
                     &bloomDown_, &bloomUp_, &final_, &dofCoc_, &dofBlur_, &dofComposite_};
    for (Shader* s : all)
        if (!s->reload(error)) return false;
    probeDirty_ = true;
    // Rebuild the BRDF LUT in case its shader changed.
    delTex(brdfLutTex_);
    createStatic();
    return true;
}

void ModernRenderer::createStatic() {
    if (!emptyVao_) glGenVertexArrays(1, &emptyVao_);
    if (!whiteTex_) {
        glGenTextures(1, &whiteTex_);
        glBindTexture(GL_TEXTURE_2D, whiteTex_);
        const unsigned char white[4] = {255, 255, 255, 255};
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    if (!cubeFbo_) glGenFramebuffers(1, &cubeFbo_);
    if (!skyCube_) skyCube_ = makeCube(kSkySize, GL_RGBA16F, 1);
    if (!envCube_) envCube_ = makeCube(kSkySize, GL_RGBA16F, 8);
    if (!irrCube_) irrCube_ = makeCube(kIrrSize, GL_RGBA16F, 1);
    if (!prefCube_) prefCube_ = makeCube(kSkySize, GL_RGBA16F, kPrefilterMips);

    if (!brdfLutTex_) {
        brdfLutTex_ = makeTex2D(128, 128, GL_RG16F, GL_RG, GL_HALF_FLOAT, GL_LINEAR);
        GLuint fbo = makeFbo({brdfLutTex_});
        glViewport(0, 0, 128, 128);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        brdfLut_.use();
        drawFullscreen();
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
    }

    if (!lumTex_) {
        lumTex_ = makeTex2D(256, 256, GL_RG16F, GL_RG, GL_HALF_FLOAT, GL_LINEAR_MIPMAP_LINEAR);
        glGenerateMipmap(GL_TEXTURE_2D);
        lumFbo_ = makeFbo({lumTex_});
        for (int i = 0; i < 2; ++i) {
            expTex_[i] = makeTex2D(1, 1, GL_R32F, GL_RED, GL_FLOAT, GL_NEAREST);
            expFbo_[i] = makeFbo({expTex_[i]});
        }
    }

    if (!samplerCmp_) {
        glGenSamplers(1, &samplerCmp_);
        glSamplerParameteri(samplerCmp_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glSamplerParameteri(samplerCmp_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glSamplerParameteri(samplerCmp_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(samplerCmp_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(samplerCmp_, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
        glSamplerParameteri(samplerCmp_, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
        glGenSamplers(1, &samplerRaw_);
        glSamplerParameteri(samplerRaw_, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glSamplerParameteri(samplerRaw_, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glSamplerParameteri(samplerRaw_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(samplerRaw_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(samplerRaw_, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    }

    if (!lightVao_) {
        MeshData sphere = arch::icosphere(1);
        glGenVertexArrays(1, &lightVao_);
        glGenBuffers(1, &lightVbo_);
        glGenBuffers(1, &lightIbo_);
        glGenBuffers(1, &lightInstVbo_);
        glBindVertexArray(lightVao_);
        glBindBuffer(GL_ARRAY_BUFFER, lightVbo_);
        std::vector<float> pos;
        for (const Vertex& v : sphere.vertices) {
            pos.push_back(v.position.x);
            pos.push_back(v.position.y);
            pos.push_back(v.position.z);
        }
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(pos.size() * sizeof(float)), pos.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, lightIbo_);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(sphere.indices.size() * sizeof(uint32_t)),
                     sphere.indices.data(), GL_STATIC_DRAW);
        lightIndexCount_ = static_cast<GLsizei>(sphere.indices.size());
        glBindBuffer(GL_ARRAY_BUFFER, lightInstVbo_);
        glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, 8 * sizeof(float), nullptr);
        glVertexAttribDivisor(3, 1);
        glEnableVertexAttribArray(4);
        glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 8 * sizeof(float), reinterpret_cast<void*>(4 * sizeof(float)));
        glVertexAttribDivisor(4, 1);
        glBindVertexArray(0);
    }
}

void ModernRenderer::shutdown() {
    destroyTargets();
    delTex(skyCube_);
    delTex(envCube_);
    delTex(irrCube_);
    delTex(prefCube_);
    delTex(brdfLutTex_);
    delFbo(cubeFbo_);
    delTex(shadowTex_);
    delFbo(shadowFbo_);
    delTex(lumTex_);
    delFbo(lumFbo_);
    for (int i = 0; i < 2; ++i) {
        delTex(expTex_[i]);
        delFbo(expFbo_[i]);
    }
    delTex(whiteTex_);
    if (samplerCmp_) glDeleteSamplers(1, &samplerCmp_);
    if (samplerRaw_) glDeleteSamplers(1, &samplerRaw_);
    samplerCmp_ = samplerRaw_ = 0;
    if (emptyVao_) glDeleteVertexArrays(1, &emptyVao_);
    emptyVao_ = 0;
    if (lightVao_) {
        glDeleteVertexArrays(1, &lightVao_);
        GLuint bufs[3] = {lightVbo_, lightIbo_, lightInstVbo_};
        glDeleteBuffers(3, bufs);
    }
    lightVao_ = lightVbo_ = lightIbo_ = lightInstVbo_ = 0;
    shadowSize_ = 0;
}

void ModernRenderer::destroyTargets() {
    Targets& t = t_;
    for (GLuint* x : {&t.gAlbedo, &t.gNormal, &t.gEmissive, &t.gDepth, &t.hdrA, &t.hdrB, &t.sceneCopy,
                      &t.depthCopy, &t.history[0], &t.history[1], &t.aoRaw, &t.aoBlur, &t.vol, &t.dofA, &t.dofB})
        delTex(*x);
    for (GLuint* x : {&t.fboG, &t.fboHdrA, &t.fboHdrB, &t.fboCopy, &t.fboHistory[0], &t.fboHistory[1],
                      &t.fboAoRaw, &t.fboAoBlur, &t.fboVol, &t.fboDofA, &t.fboDofB})
        delFbo(*x);
    for (int i = 0; i < Targets::kBloomLevels; ++i) {
        delTex(t.bloom[i]);
        delFbo(t.fboBloom[i]);
    }
    t.w = t.h = 0;
}

void ModernRenderer::ensureTargets(int w, int h) {
    if (t_.w == w && t_.h == h) return;
    destroyTargets();
    Targets& t = t_;
    t.w = w;
    t.h = h;
    t.gAlbedo = makeTex2D(w, h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_NEAREST);
    t.gNormal = makeTex2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_NEAREST);
    t.gEmissive = makeTex2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_NEAREST);
    t.gDepth = makeTex2D(w, h, GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST);
    t.fboG = makeFbo({t.gAlbedo, t.gNormal, t.gEmissive}, t.gDepth);
    t.hdrA = makeTex2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    t.fboHdrA = makeFbo({t.hdrA}, t.gDepth);
    t.hdrB = makeTex2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    t.fboHdrB = makeFbo({t.hdrB});
    t.sceneCopy = makeTex2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    t.depthCopy = makeTex2D(w, h, GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST);
    t.fboCopy = makeFbo({t.sceneCopy}, t.depthCopy);
    for (int i = 0; i < 2; ++i) {
        t.history[i] = makeTex2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
        t.fboHistory[i] = makeFbo({t.history[i]});
    }
    const int hw = std::max(1, w / 2), hh = std::max(1, h / 2);
    t.aoRaw = makeTex2D(hw, hh, GL_R8, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR);
    t.fboAoRaw = makeFbo({t.aoRaw});
    t.aoBlur = makeTex2D(hw, hh, GL_R8, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR);
    t.fboAoBlur = makeFbo({t.aoBlur});
    t.vol = makeTex2D(hw, hh, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    t.fboVol = makeFbo({t.vol});
    t.dofA = makeTex2D(hw, hh, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    t.fboDofA = makeFbo({t.dofA});
    t.dofB = makeTex2D(hw, hh, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    t.fboDofB = makeFbo({t.dofB});
    int bw = hw, bh = hh;
    for (int i = 0; i < Targets::kBloomLevels; ++i) {
        t.bloomW[i] = bw;
        t.bloomH[i] = bh;
        t.bloom[i] = makeTex2D(bw, bh, GL_R11F_G11F_B10F, GL_RGB, GL_HALF_FLOAT, GL_LINEAR);
        t.fboBloom[i] = makeFbo({t.bloom[i]});
        bw = std::max(1, bw / 2);
        bh = std::max(1, bh / 2);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    historyValid_ = false;
}

void ModernRenderer::ensureShadowMap() {
    const int size = settings.shadowRes;
    if (shadowTex_ && shadowSize_ == size) return;
    delTex(shadowTex_);
    delFbo(shadowFbo_);
    shadowSize_ = size;
    glGenTextures(1, &shadowTex_);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadowTex_);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_DEPTH_COMPONENT32F, size, size, 4, 0, GL_DEPTH_COMPONENT,
                 GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenFramebuffers(1, &shadowFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo_);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, shadowTex_, 0, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void ModernRenderer::applyPreset(int p) {
    GraphicsSettings& s = settings;
    s.preset = p;
    switch (p) {
        case 0:  // Low — laptop on battery
            s.renderScale = 0.55f; s.shadowRes = 1024; s.cascades = 3; s.pcss = false;
            s.ao = false; s.volumetrics = false; s.ssr = false; s.contactShadows = false;
            s.grassDistanceScale = 0.5f; s.shadowThrottle = true; s.grassShadows = false;
            s.aoSlices = 1; s.aoSteps = 4; s.volSteps = 12;
            break;
        case 1:  // Medium
            s.renderScale = 0.66f; s.shadowRes = 2048; s.cascades = 4; s.pcss = true;
            s.ao = true; s.aoSlices = 1; s.aoSteps = 5; s.volumetrics = true; s.volSteps = 16;
            s.ssr = true; s.contactShadows = false; s.grassDistanceScale = 0.75f;
            s.shadowThrottle = true; s.grassShadows = false;
            break;
        case 3:  // Ultra
            s.renderScale = 1.0f; s.shadowRes = 4096; s.cascades = 4; s.pcss = true;
            s.ao = true; s.aoSlices = 3; s.aoSteps = 8; s.volumetrics = true; s.volSteps = 32;
            s.ssr = true; s.contactShadows = true; s.grassDistanceScale = 1.3f;
            s.shadowThrottle = false; s.grassShadows = true;
            break;
        default:  // High
            s.preset = 2;
            s.renderScale = 0.75f; s.shadowRes = 2048; s.cascades = 4; s.pcss = true;
            s.ao = true; s.aoSlices = 2; s.aoSteps = 6; s.volumetrics = true; s.volSteps = 24;
            s.ssr = true; s.contactShadows = true; s.grassDistanceScale = 1.0f;
            s.shadowThrottle = false; s.grassShadows = false;
            break;
    }
}

size_t ModernRenderer::gpuBytes() const {
    const size_t px = static_cast<size_t>(t_.w) * t_.h;
    size_t b = px * (4 + 8 + 8 + 4 + 8 + 8 + 8 + 4 + 16);  // G-buffer, HDR, copies, history
    b += px / 4 * (1 + 1 + 8);
    b += static_cast<size_t>(shadowSize_) * shadowSize_ * 4 * 4;
    b += 6 * kSkySize * kSkySize * 8 * 3;
    return b;
}

void ModernRenderer::drawFullscreen() const {
    glBindVertexArray(emptyVao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);
}

void ModernRenderer::setSkyUniforms(const Shader& sh, const SkySettings& ss, float time) const {
    sh.setFloat("uTurbidityScale", Sky::turbidityScale(std::clamp(ss.turbidity, 1.5f, 8.0f)));
    sh.setFloat("uCloudCover", ss.cloudCover);
    sh.setFloat("uTime", time);
    sh.setVec2("uWind", glm::vec2(9.0f, 4.0f) * (0.4f + ss.windStrength));
}

void ModernRenderer::setShadowUniforms(const Shader& sh, int unitCmp, int unitRaw) const {
    bindTex(unitCmp, GL_TEXTURE_2D_ARRAY, shadowTex_);
    glBindSampler(static_cast<GLuint>(unitCmp), samplerCmp_);
    bindTex(unitRaw, GL_TEXTURE_2D_ARRAY, shadowTex_);
    glBindSampler(static_cast<GLuint>(unitRaw), samplerRaw_);
    sh.setInt("uShadowCmp", unitCmp);
    sh.setInt("uShadowRaw", unitRaw);
    sh.setMat4Array("uCascadeMat", cascadeMat_, 4);
    sh.setVec4("uCascadeSplits", glm::vec4(cascadeSplit_[0], cascadeSplit_[1], cascadeSplit_[2], cascadeSplit_[3]));
    sh.setVec4("uCascadeTexel", glm::vec4(cascadeTexel_[0], cascadeTexel_[1], cascadeTexel_[2], cascadeTexel_[3]));
    sh.setVec4("uCascadeDepth", glm::vec4(cascadeDepth_[0], cascadeDepth_[1], cascadeDepth_[2], cascadeDepth_[3]));
    sh.setInt("uCascadeCount", std::clamp(settings.cascades, 1, 4));
    sh.setBool("uShadowsOn", settings.shadows);
    sh.setBool("uPCSS", settings.pcss);
    sh.setFloat("uSunSoftness", settings.sunSoftness);
    sh.setFloat("uShadowMapSize", static_cast<float>(shadowSize_));
}

// ===========================================================================
// Sky probes
// ===========================================================================
void ModernRenderer::updateProbes(const SkyState& sky, const SkySettings& ss, float time) {
    const bool sunMoved = glm::dot(sky.sunDirection, probeSunDir_) < 0.99999f;
    const bool cloudsChanged = std::abs(probeCloud_ - ss.cloudCover) > 1e-3f ||
                               std::abs(probeTurb_ - ss.turbidity) > 1e-3f;
    const bool cloudsAnimate = ss.cloudCover > 0.01f && time - probeTime_ > 1.5f;
    if (!probeDirty_ && !sunMoved && !cloudsChanged && !cloudsAnimate) return;
    probeDirty_ = false;
    probeSunDir_ = sky.sunDirection;
    probeCloud_ = ss.cloudCover;
    probeTurb_ = ss.turbidity;
    probeTime_ = time;
    ++stats.probeUpdates;

    glBindFramebuffer(GL_FRAMEBUFFER, cubeFbo_);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDepthMask(GL_FALSE);
    const GLenum buf = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &buf);

    skyProbe_.use();
    setSkyUniforms(skyProbe_, ss, time);
    skyProbe_.setVec3("uSunDir", sky.sunDirection);
    skyProbe_.setVec3("uSunE", sky.sunE);
    skyProbe_.setVec3("uMoonDir", sky.moonDirection);
    skyProbe_.setVec3("uMoonE", sky.moonE);
    skyProbe_.setVec3("uCameraPos", glm::vec3(0.0f, 2.0f, 0.0f));
    glViewport(0, 0, kSkySize, kSkySize);
    for (int pass = 0; pass < 2; ++pass) {
        const GLuint cube = pass == 0 ? skyCube_ : envCube_;
        skyProbe_.setBool("uWithClouds", pass == 1);
        for (int f = 0; f < 6; ++f) {
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, cube, 0);
            skyProbe_.setInt("uFace", f);
            drawFullscreen();
        }
    }
    glBindTexture(GL_TEXTURE_CUBE_MAP, envCube_);
    glGenerateMipmap(GL_TEXTURE_CUBE_MAP);

    irradiance_.use();
    irradiance_.setInt("uEnv", 0);
    bindTex(0, GL_TEXTURE_CUBE_MAP, envCube_);
    glViewport(0, 0, kIrrSize, kIrrSize);
    for (int f = 0; f < 6; ++f) {
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, irrCube_, 0);
        irradiance_.setInt("uFace", f);
        drawFullscreen();
    }

    prefilter_.use();
    prefilter_.setInt("uEnv", 0);
    prefilter_.setFloat("uEnvSize", static_cast<float>(kSkySize));
    for (int m = 0; m < kPrefilterMips; ++m) {
        const int s = std::max(1, kSkySize >> m);
        glViewport(0, 0, s, s);
        prefilter_.setFloat("uRoughness", static_cast<float>(m) / (kPrefilterMips - 1));
        for (int f = 0; f < 6; ++f) {
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, prefCube_, m);
            prefilter_.setInt("uFace", f);
            drawFullscreen();
        }
    }
    glDepthMask(GL_TRUE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// ===========================================================================
// Cascaded shadow maps
// ===========================================================================
void ModernRenderer::computeCascades(const Camera& cam, float aspect, const glm::vec3& lightDir) {
    const int C = std::clamp(settings.cascades, 1, 4);
    const float n = std::max(cam.nearPlane, 0.05f);
    const float f = std::min(settings.shadowDistance, cam.farPlane);
    float splits[5];
    splits[0] = n;
    for (int i = 1; i <= C; ++i) {
        const float p = static_cast<float>(i) / C;
        const float lg = n * std::pow(f / n, p);
        const float un = n + (f - n) * p;
        splits[i] = settings.cascadeLambda * lg + (1.0f - settings.cascadeLambda) * un;
    }
    const glm::vec3 eye = cam.position();
    const glm::vec3 fwd = cam.forward();
    const glm::vec3 right = glm::normalize(glm::cross(fwd, glm::vec3(0, 1, 0)));
    const glm::vec3 up = glm::cross(right, fwd);
    const float tanY = std::tan(glm::radians(cam.fovYDeg) * 0.5f);
    const float tanX = tanY * aspect;
    const glm::vec3 L = glm::normalize(lightDir);
    const glm::vec3 lup = std::abs(L.y) > 0.99f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    const float size = static_cast<float>(std::max(shadowSize_, 1));

    for (int c = 0; c < 4; ++c) {
        if (c >= C) {
            cascadeMat_[c] = glm::mat4(1.0f);
            cascadeSplit_[c] = 1e9f;
            continue;
        }
        const float zn = splits[c], zf = splits[c + 1];
        glm::vec3 corners[8];
        int k = 0;
        for (float z : {zn, zf})
            for (float sx : {-1.0f, 1.0f})
                for (float sy : {-1.0f, 1.0f})
                    corners[k++] = eye + fwd * z + right * (sx * tanX * z) + up * (sy * tanY * z);
        glm::vec3 center(0.0f);
        for (const glm::vec3& p : corners) center += p;
        center /= 8.0f;
        float radius = 0.0f;
        for (const glm::vec3& p : corners) radius = std::max(radius, glm::length(p - center));
        radius = std::ceil(radius * 16.0f) / 16.0f;
        const float back = 250.0f;  // capture tall casters between the sun and the cascade
        const glm::mat4 lview = glm::lookAt(center + L * (radius + back), center, lup);
        glm::mat4 lproj = glm::ortho(-radius, radius, -radius, radius, 0.0f, 2.0f * radius + back);
        // Stabilize: snap the shadow-space origin to whole texels (no shimmering).
        glm::vec4 origin = lproj * lview * glm::vec4(0, 0, 0, 1);
        origin *= size * 0.5f;
        const glm::vec4 rounded = glm::round(origin);
        glm::vec4 offset = (rounded - origin) * (2.0f / size);
        lproj[3][0] += offset.x;
        lproj[3][1] += offset.y;
        cascadeMat_[c] = lproj * lview;
        cascadeSplit_[c] = zf;
        cascadeTexel_[c] = 2.0f * radius / size;
        cascadeDepth_[c] = 2.0f * radius + back;
    }
}

// ===========================================================================
// Frame
// ===========================================================================
void ModernRenderer::render(const World& world, const Scene* photoScene, bool showPhoto,
                            const Camera& camera, const LightingSystem& lighting, float time, float dt,
                            GLuint outFbo, int outW, int outH) {
    GraphicsSettings& gs = settings;
    stats = FrameStats{};
    const int rw = std::max(16, static_cast<int>(outW * gs.renderScale));
    const int rh = std::max(16, static_cast<int>(outH * gs.renderScale));
    ensureTargets(rw, rh);
    ensureShadowMap();
    stats.renderW = rw;
    stats.renderH = rh;
    ++frame_;

    const SkySettings& ss = world.sky().settings;
    const SkyState sky = world.sky().evaluate();
    const LightingSettings& ls = lighting.settings;
    const bool sunOn = ls.lightingEnabled && ls.sun.enabled && sky.lightRadiance.x + sky.lightRadiance.y > 1e-5f;
    const glm::vec3 lightDir = glm::normalize(sky.lightDirection);
    const glm::vec3 lightRad = sky.lightRadiance * gs.sunScale;
    const float night = sky.nightFactor;

    // --- camera matrices (+ TAA jitter)
    const float aspect = static_cast<float>(rw) / rh;
    const glm::mat4 view = camera.view();
    const glm::mat4 proj = camera.projection(aspect);
    glm::mat4 projJ = proj;
    if (gs.taa) {
        const int idx = static_cast<int>(frame_ % 8) + 1;
        const float jx = (halton(idx, 2) - 0.5f) * 2.0f / rw;
        const float jy = (halton(idx, 3) - 0.5f) * 2.0f / rh;
        projJ[2][0] += jx;
        projJ[2][1] += jy;
    }
    const glm::mat4 viewProj = proj * view;
    const glm::mat4 viewProjJ = projJ * view;
    const glm::mat4 invViewProjJ = glm::inverse(viewProjJ);
    const glm::vec3 eye = camera.position();
    if (!historyValid_) prevViewProj_ = viewProj;

    glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDisable(GL_MULTISAMPLE);

    // --- 1. sky probes
    updateProbes(sky, ss, time);

    // --- 2. cascaded shadow maps
    if (gs.shadows && sunOn) {
        glm::mat4 oldMat[4];
        float oldSplit[4], oldTexel[4], oldDepth[4];
        for (int c = 0; c < 4; ++c) {
            oldMat[c] = cascadeMat_[c];
            oldSplit[c] = cascadeSplit_[c];
            oldTexel[c] = cascadeTexel_[c];
            oldDepth[c] = cascadeDepth_[c];
        }
        computeCascades(camera, aspect, lightDir);
        glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo_);
        glViewport(0, 0, shadowSize_, shadowSize_);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(1.6f, 3.0f);
        const int C = std::clamp(gs.cascades, 1, 4);
        for (int c = 0; c < C; ++c) {
            if (gs.shadowThrottle && c >= 2 && ((frame_ + c) & 1) && historyValid_) {
                cascadeMat_[c] = oldMat[c];  // keep last frame's map + matrix
                cascadeSplit_[c] = oldSplit[c];
                cascadeTexel_[c] = oldTexel[c];
                cascadeDepth_[c] = oldDepth[c];
                continue;
            }
            glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, shadowTex_, 0, c);
            glClear(GL_DEPTH_BUFFER_BIT);
            const Frustum fr = Frustum::fromMatrix(cascadeMat_[c]);
            shadow_.use();
            shadow_.setMat4("uLightViewProj", cascadeMat_[c]);
            shadow_.setMat4("uModel", glm::mat4(1.0f));
            if (world.terrainMesh().valid()) world.terrainMesh().draw();
            stats.trianglesShadow += world.staticBatch().draw(fr, true);
            if (world.forest().valid() && c < 3) {
                forestShadow_.use();
                forestShadow_.setMat4("uViewProj", cascadeMat_[c]);
                forestShadow_.setFloat("uTime", time);
                forestShadow_.setFloat("uWind", world.windStrength());
                stats.trianglesShadow += world.forest().draw(fr, eye, c == 0 ? 40.0f : 0.0f, c <= 1 ? 1e9f : 0.0f, true);
                shadow_.use();
            }
            for (const AnimatedProp& ap : world.animated()) {
                const glm::vec3 c(ap.model * glm::vec4(ap.localCenter, 1.0f));
                if (!fr.intersects(c - glm::vec3(ap.radius), c + glm::vec3(ap.radius))) continue;
                shadow_.setMat4("uModel", ap.model);
                stats.trianglesShadow += ap.batch.drawAll();
            }
            shadow_.setMat4("uModel", glm::mat4(1.0f));
            if (showPhoto && photoScene && photoScene->hasReconstruction()) {
                shadow_.setMat4("uModel", photoScene->photo().model);
                photoScene->photo().mesh.draw();
            }
            if (gs.grassShadows && c <= 1 && world.hasGrass()) {
                shadowGrass_.use();
                shadowGrass_.setMat4("uViewProj", cascadeMat_[c]);
                shadowGrass_.setVec3("uCameraPos", eye);
                shadowGrass_.setFloat("uTime", time);
                shadowGrass_.setFloat("uWind", world.windStrength());
                shadowGrass_.setFloat("uGrassFar", world.grassFar() * gs.grassDistanceScale * 0.5f);
                world.grassMesh().drawInstanced();
            }
        }
        glDisable(GL_POLYGON_OFFSET_FILL);
    }

    // --- 3. G-buffer
    const Frustum camFrustum = Frustum::fromMatrix(viewProj);
    glBindFramebuffer(GL_FRAMEBUFFER, t_.fboG);
    glViewport(0, 0, rw, rh);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    gbuffer_.use();
    gbuffer_.setMat4("uViewProj", viewProjJ);
    gbuffer_.setMat4("uModel", glm::mat4(1.0f));
    gbuffer_.setMat3("uNormalMatrix", glm::mat3(1.0f));
    gbuffer_.setFloat("uNight", night);
    gbuffer_.setInt("uAlbedoTex", 0);
    gbuffer_.setInt("uPhotoNormal", 1);
    gbuffer_.setBool("uUseTexture", false);
    gbuffer_.setBool("uUsePhotoNormal", false);
    bindTex(0, GL_TEXTURE_2D, whiteTex_);
    bindTex(1, GL_TEXTURE_2D, whiteTex_);
    {
        const glm::vec3 tc = world.terrainColor();
        glVertexAttrib4f(3, tc.r, tc.g, tc.b, static_cast<float>(matId(world.terrainMaterial())) / 255.0f);
        gbuffer_.setBool("uTerrainSplat", world.terrainSplat());
        gbuffer_.setFloat("uSandTop", world.sandTop());
        if (world.terrainMesh().valid()) world.terrainMesh().draw();
        gbuffer_.setBool("uTerrainSplat", false);
        const glm::vec3 bc = world.backdropColor();
        glVertexAttrib4f(3, bc.r, bc.g, bc.b, static_cast<float>(matId(world.terrainMaterial())) / 255.0f);
        if (world.backdropMesh().valid()) world.backdropMesh().draw();
    }
    stats.trianglesMain += world.staticBatch().draw(camFrustum, false);
    if (world.forest().valid()) {
        forestG_.use();
        forestG_.setMat4("uViewProj", viewProjJ);
        forestG_.setFloat("uTime", time);
        forestG_.setFloat("uWind", world.windStrength());
        forestG_.setFloat("uNight", night);
        forestG_.setBool("uUseTexture", false);
        forestG_.setBool("uUsePhotoNormal", false);
        forestG_.setBool("uTerrainSplat", false);
        stats.trianglesMain += world.forest().draw(camFrustum, eye, gs.treeLodDistance * gs.grassDistanceScale,
                                                   gs.treeLodDistance * gs.grassDistanceScale * 3.0f);
        gbuffer_.use();
    }
    for (const AnimatedProp& ap : world.animated()) {
        const glm::vec3 c(ap.model * glm::vec4(ap.localCenter, 1.0f));
        if (!camFrustum.intersects(c - glm::vec3(ap.radius), c + glm::vec3(ap.radius))) continue;
        gbuffer_.setMat4("uModel", ap.model);
        gbuffer_.setMat3("uNormalMatrix", glm::transpose(glm::inverse(glm::mat3(ap.model))));
        stats.trianglesMain += ap.batch.drawAll();
    }
    gbuffer_.setMat4("uModel", glm::mat4(1.0f));
    gbuffer_.setMat3("uNormalMatrix", glm::mat3(1.0f));
    if (showPhoto && photoScene && photoScene->hasReconstruction()) {
        const SceneObject& photo = photoScene->photo();
        gbuffer_.setMat4("uModel", photo.model);
        gbuffer_.setMat3("uNormalMatrix", glm::transpose(glm::inverse(glm::mat3(photo.model))));
        gbuffer_.setBool("uUseTexture", photo.texture != 0);
        gbuffer_.setBool("uUsePhotoNormal", photoNormalTex != 0);
        gbuffer_.setFloat("uPhotoRoughness", photoRoughness);
        bindTex(0, GL_TEXTURE_2D, photo.texture ? photo.texture : whiteTex_);
        bindTex(1, GL_TEXTURE_2D, photoNormalTex ? photoNormalTex : whiteTex_);
        glVertexAttrib4f(3, 1.0f, 1.0f, 1.0f, static_cast<float>(matId(WorldMaterial::Photo)) / 255.0f);
        photo.mesh.draw();
        stats.trianglesMain += photo.mesh.indexCount() / 3;
    }
    if (world.hasGrass()) {
        gbufferGrass_.use();
        gbufferGrass_.setMat4("uViewProj", viewProjJ);
        gbufferGrass_.setVec3("uCameraPos", eye);
        gbufferGrass_.setFloat("uTime", time);
        gbufferGrass_.setFloat("uWind", world.windStrength());
        gbufferGrass_.setFloat("uGrassFar", world.grassFar() * gs.grassDistanceScale);
        gbufferGrass_.setVec3("uGrassColor", world.grassColor());
        world.grassMesh().drawInstanced();
    }
    glVertexAttrib4f(3, 1.0f, 1.0f, 1.0f, 0.0f);

    // Autofocus probe: a 9x9 depth block at the screen center, nearest robust sample.
    if (gs.focusProbe) {
        float block[81];
        glBindFramebuffer(GL_READ_FRAMEBUFFER, t_.fboG);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(rw / 2 - 4, rh / 2 - 4, 9, 9, GL_DEPTH_COMPONENT, GL_FLOAT, block);
        std::vector<float> zs;
        for (float d : block) {
            if (d >= 1.0f) continue;
            const float z = d * 2.0f - 1.0f;
            zs.push_back(2.0f * camera.nearPlane * camera.farPlane /
                         (camera.farPlane + camera.nearPlane - z * (camera.farPlane - camera.nearPlane)));
        }
        if (zs.size() < 20) focusProbeDistance = -1.0f;
        else {
            std::sort(zs.begin(), zs.end());
            focusProbeDistance = zs[zs.size() / 3];
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboG);
    }

    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);

    // --- 4. GTAO (half res)
    const int hw = std::max(1, rw / 2), hh = std::max(1, rh / 2);
    if (gs.ao) {
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboAoRaw);
        glViewport(0, 0, hw, hh);
        gtao_.use();
        bindTex(0, GL_TEXTURE_2D, t_.gDepth);
        bindTex(1, GL_TEXTURE_2D, t_.gNormal);
        gtao_.setInt("uDepth", 0);
        gtao_.setInt("uNormal", 1);
        gtao_.setMat4("uProj", projJ);
        gtao_.setMat4("uInvProj", glm::inverse(projJ));
        gtao_.setMat4("uView", view);
        gtao_.setVec2("uResolution", glm::vec2(hw, hh));
        gtao_.setFloat("uRadius", gs.aoRadius);
        gtao_.setFloat("uFrame", static_cast<float>(frame_ % 64));
        gtao_.setInt("uSlices", gs.aoSlices);
        gtao_.setInt("uSteps", gs.aoSteps);
        drawFullscreen();
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboAoBlur);
        aoBlur_.use();
        bindTex(0, GL_TEXTURE_2D, t_.aoRaw);
        bindTex(1, GL_TEXTURE_2D, t_.gDepth);
        aoBlur_.setInt("uAO", 0);
        aoBlur_.setInt("uDepth", 1);
        aoBlur_.setVec2("uTexel", glm::vec2(1.0f / hw, 1.0f / hh));
        aoBlur_.setFloat("uNear", camera.nearPlane);
        aoBlur_.setFloat("uFar", camera.farPlane);
        drawFullscreen();
    }

    // --- 5. deferred lighting -> hdrA
    glBindFramebuffer(GL_FRAMEBUFFER, t_.fboHdrA);
    glViewport(0, 0, rw, rh);
    lighting_.use();
    bindTex(0, GL_TEXTURE_2D, t_.gAlbedo);
    bindTex(1, GL_TEXTURE_2D, t_.gNormal);
    bindTex(2, GL_TEXTURE_2D, t_.gEmissive);
    bindTex(3, GL_TEXTURE_2D, t_.gDepth);
    bindTex(4, GL_TEXTURE_2D, gs.ao ? t_.aoBlur : whiteTex_);
    bindTex(5, GL_TEXTURE_2D, brdfLutTex_);
    bindTex(6, GL_TEXTURE_CUBE_MAP, irrCube_);
    bindTex(7, GL_TEXTURE_CUBE_MAP, prefCube_);
    bindTex(8, GL_TEXTURE_CUBE_MAP, skyCube_);
    lighting_.setInt("gAlbedo", 0);
    lighting_.setInt("gNormal", 1);
    lighting_.setInt("gEmissive", 2);
    lighting_.setInt("gDepth", 3);
    lighting_.setInt("uAO", 4);
    lighting_.setInt("uBrdfLut", 5);
    lighting_.setInt("uIrradiance", 6);
    lighting_.setInt("uPrefiltered", 7);
    lighting_.setInt("uSkyCube", 8);
    setShadowUniforms(lighting_, 9, 10);
    setSkyUniforms(lighting_, ss, time);
    lighting_.setFloat("uPrefilterMips", static_cast<float>(kPrefilterMips - 1));
    lighting_.setMat4("uInvViewProj", invViewProjJ);
    lighting_.setMat4("uView", view);
    lighting_.setMat4("uViewProj", viewProjJ);
    lighting_.setVec3("uCameraPos", eye);
    lighting_.setVec2("uResolution", glm::vec2(rw, rh));
    lighting_.setFloat("uFrame", static_cast<float>(frame_ % 64));
    lighting_.setVec3("uSunDir", lightDir);
    lighting_.setVec3("uSunRadiance", lightRad);
    lighting_.setBool("uSunOn", sunOn);
    lighting_.setVec3("uSunDiskDir", sky.sunDirection);
    lighting_.setVec3("uSunDiskRadiance", sky.sunE * sky.sunTransmittance);
    lighting_.setVec3("uMoonDir", sky.moonDirection);
    lighting_.setFloat("uNight", night);
    lighting_.setFloat("uIBLIntensity", gs.ibl ? gs.iblIntensity : 0.0f);
    lighting_.setBool("uAOOn", gs.ao);
    lighting_.setBool("uContactShadows", gs.contactShadows);
    lighting_.setBool("uCloudShadows", gs.cloudShadows);
    lighting_.setFloat("uCausticLevel", world.causticLevel());
    lighting_.setInt("uDebugView", gs.debugView >= 1 && gs.debugView <= 7 ? gs.debugView : 0);
    drawFullscreen();
    glBindSampler(9, 0);
    glBindSampler(10, 0);

    // --- 6. point-light volumes (additive)
    if (gs.pointLights && ls.lightingEnabled && gs.debugView == 0) {
        std::vector<float> inst;
        for (const WorldLight& L : world.lights()) {
            const float k = L.nightOnly ? night : 1.0f;
            if (k <= 0.01f) continue;
            if (!camFrustum.intersects(L.position - glm::vec3(L.radius), L.position + glm::vec3(L.radius))) continue;
            const glm::vec3 c = L.color * L.intensity * k;
            inst.insert(inst.end(), {L.position.x, L.position.y, L.position.z, L.radius, c.r, c.g, c.b, 0.0f});
        }
        for (const PointLight& p : ls.points) {
            if (!p.enabled) continue;
            const glm::vec3 c = srgbToLinear(p.color) * p.intensity * 6.0f;
            const float radius = std::clamp(std::sqrt(p.intensity * 6.0f / 0.01f), 3.0f, 40.0f);
            inst.insert(inst.end(), {p.position.x, p.position.y, p.position.z, radius, c.r, c.g, c.b, 0.0f});
        }
        const GLsizei count = static_cast<GLsizei>(inst.size() / 8);
        stats.pointLights = count;
        if (count > 0) {
            glBindBuffer(GL_ARRAY_BUFFER, lightInstVbo_);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(inst.size() * sizeof(float)), inst.data(),
                         GL_STREAM_DRAW);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            glEnable(GL_CULL_FACE);
            glCullFace(GL_FRONT);  // back faces: works with the camera inside a volume
            pointLight_.use();
            bindTex(0, GL_TEXTURE_2D, t_.gAlbedo);
            bindTex(1, GL_TEXTURE_2D, t_.gNormal);
            bindTex(2, GL_TEXTURE_2D, t_.gEmissive);
            bindTex(3, GL_TEXTURE_2D, t_.gDepth);
            pointLight_.setInt("gAlbedo", 0);
            pointLight_.setInt("gNormal", 1);
            pointLight_.setInt("gEmissive", 2);
            pointLight_.setInt("gDepth", 3);
            pointLight_.setMat4("uViewProj", viewProjJ);
            pointLight_.setMat4("uInvViewProj", invViewProjJ);
            pointLight_.setVec3("uCameraPos", eye);
            pointLight_.setVec2("uResolution", glm::vec2(rw, rh));
            glBindVertexArray(lightVao_);
            glDrawElementsInstanced(GL_TRIANGLES, lightIndexCount_, GL_UNSIGNED_INT, nullptr, count);
            glBindVertexArray(0);
            glDisable(GL_CULL_FACE);
            glCullFace(GL_BACK);
            glDisable(GL_BLEND);
        }
    }

    // --- 7. copy opaque scene (refraction / SSR source)
    glBindFramebuffer(GL_READ_FRAMEBUFFER, t_.fboHdrA);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t_.fboCopy);
    glBlitFramebuffer(0, 0, rw, rh, 0, 0, rw, rh, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT, GL_NEAREST);

    // --- 8. water + particles (forward, depth-tested against the G-buffer depth)
    glBindFramebuffer(GL_FRAMEBUFFER, t_.fboHdrA);
    glViewport(0, 0, rw, rh);
    if (world.hasWater() && gs.debugView == 0) {
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        water_.use();
        bindTex(0, GL_TEXTURE_2D, t_.sceneCopy);
        bindTex(1, GL_TEXTURE_2D, t_.depthCopy);
        bindTex(2, GL_TEXTURE_CUBE_MAP, prefCube_);
        bindTex(3, GL_TEXTURE_CUBE_MAP, irrCube_);
        water_.setInt("uSceneColor", 0);
        water_.setInt("uSceneDepth", 1);
        water_.setInt("uPrefiltered", 2);
        water_.setInt("uIrradiance", 3);
        setShadowUniforms(water_, 4, 5);
        water_.setFloat("uPrefilterMips", static_cast<float>(kPrefilterMips - 1));
        water_.setMat4("uView", view);
        water_.setMat4("uProj", projJ);
        water_.setMat4("uInvProj", glm::inverse(projJ));
        water_.setVec3("uCameraPos", eye);
        water_.setVec2("uResolution", glm::vec2(rw, rh));
        water_.setFloat("uNear", camera.nearPlane);
        water_.setFloat("uFar", camera.farPlane);
        water_.setFloat("uFrame", static_cast<float>(frame_ % 64));
        water_.setFloat("uTime", time);
        water_.setVec3("uSunDir", lightDir);
        water_.setVec3("uSunRadiance", lightRad);
        water_.setBool("uSunOn", sunOn);
        water_.setBool("uSSR", gs.ssr);
        for (const WaterBody& w : world.waters()) {
            water_.setMat4("uModel", w.model);
            water_.setFloat("uWaveScale", w.waveScale);
            water_.setFloat("uClipRadius", w.clipRadius);
            water_.setFloat("uShoreZ", w.shoreZ);
            water_.setVec3("uDeepColor", w.deepColor);
            water_.setVec3("uShallowColor", w.shallowColor);
            water_.setFloat("uClarity", w.clarity);
            w.mesh.draw();
        }
        glBindSampler(4, 0);
        glBindSampler(5, 0);
    }
    if (gs.particles && !world.jets().empty() && gs.debugView == 0) {
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        particles_.use();
        const glm::mat3 invView = glm::transpose(glm::mat3(view));
        particles_.setMat4("uViewProj", viewProjJ);
        particles_.setVec3("uCamRight", invView[0]);
        particles_.setVec3("uCamUp", invView[1]);
        particles_.setFloat("uTime", time);
        particles_.setVec3("uSunDir", lightDir);
        particles_.setVec3("uSunRadiance", lightRad);
        particles_.setVec3("uAmbient", sky.zenithColor * 0.0f + glm::vec3(0.0f));
        particles_.setFloat("uOpacity", 0.9f);
        // Ambient for spray: sample-free approximation from the light + sky.
        const glm::vec3 amb = glm::max(sky.sunE * sky.sunTransmittance * 0.035f + sky.moonE * 0.5f, glm::vec3(0.002f));
        particles_.setVec3("uAmbient", amb);
        glBindVertexArray(emptyVao_);
        for (const FountainJet& j : world.jets()) {
            if (!camFrustum.intersects(j.origin - glm::vec3(20.0f), j.origin + glm::vec3(20.0f, 60.0f, 20.0f))) continue;
            particles_.setVec3("uOrigin", j.origin);
            particles_.setVec3("uVelocity", j.velocity);
            particles_.setFloat("uSpread", j.spread);
            particles_.setFloat("uSize", j.size);
            particles_.setFloat("uRing", j.ring);
            particles_.setVec3("uViewDir", glm::normalize(j.origin - eye));
            particles_.setFloat("uGravity", j.gravity);
            particles_.setVec3("uTint", j.tint);
            particles_.setFloat("uOpacity", j.opacity);
            glDrawArraysInstanced(GL_TRIANGLES, 0, 6, j.count);
        }
        glBindVertexArray(0);
        glDisable(GL_BLEND);
    }
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);

    // --- 9. volumetric fog (half res)
    const float fogDensity = gs.fogDensity * (0.35f + ss.fogDensity * 60.0f);
    const float fogFalloff = 1.0f / std::max(gs.fogHeight, 1.0f);
    const bool volOn = gs.volumetrics && gs.debugView == 0;
    if (volOn) {
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboVol);
        glViewport(0, 0, hw, hh);
        volumetric_.use();
        bindTex(0, GL_TEXTURE_2D, t_.gDepth);
        bindTex(1, GL_TEXTURE_CUBE_MAP, irrCube_);
        volumetric_.setInt("uDepth", 0);
        volumetric_.setInt("uIrradiance", 1);
        setShadowUniforms(volumetric_, 2, 3);
        setSkyUniforms(volumetric_, ss, time);
        volumetric_.setMat4("uInvViewProj", invViewProjJ);
        volumetric_.setMat4("uView", view);
        volumetric_.setVec3("uCameraPos", eye);
        volumetric_.setVec2("uResolution", glm::vec2(hw, hh));
        volumetric_.setFloat("uFrame", static_cast<float>(frame_ % 64));
        volumetric_.setVec3("uSunDir", lightDir);
        volumetric_.setVec3("uSunRadiance", lightRad);
        volumetric_.setBool("uSunOn", sunOn);
        volumetric_.setFloat("uFogDensity", fogDensity);
        volumetric_.setFloat("uFogFalloff", fogFalloff);
        volumetric_.setFloat("uFogBase", 0.0f);
        volumetric_.setFloat("uAnisotropy", gs.anisotropy);
        volumetric_.setFloat("uMaxDistance", gs.volDistance);
        volumetric_.setInt("uSteps", gs.volSteps);
        volumetric_.setFloat("uVolIntensity", gs.volIntensity);
        volumetric_.setBool("uCloudShadows", gs.cloudShadows);
        drawFullscreen();
        glBindSampler(2, 0);
        glBindSampler(3, 0);
    }

    // --- 10. composite (volumetrics + far aerial perspective) -> hdrB
    glBindFramebuffer(GL_FRAMEBUFFER, t_.fboHdrB);
    glViewport(0, 0, rw, rh);
    composite_.use();
    bindTex(0, GL_TEXTURE_2D, t_.hdrA);
    bindTex(1, GL_TEXTURE_2D, t_.vol);
    bindTex(2, GL_TEXTURE_2D, t_.gDepth);
    bindTex(3, GL_TEXTURE_CUBE_MAP, irrCube_);
    composite_.setInt("uScene", 0);
    composite_.setInt("uVolume", 1);
    composite_.setInt("uDepth", 2);
    composite_.setInt("uIrradiance", 3);
    composite_.setBool("uVolumeOn", volOn);
    composite_.setVec2("uVolumeRes", glm::vec2(hw, hh));
    composite_.setMat4("uInvViewProj", invViewProjJ);
    composite_.setVec3("uCameraPos", eye);
    composite_.setFloat("uNear", camera.nearPlane);
    composite_.setFloat("uFar", camera.farPlane);
    composite_.setFloat("uFogDensity", gs.debugView == 0 ? fogDensity : 0.0f);
    composite_.setFloat("uFogFalloff", fogFalloff);
    composite_.setFloat("uFogBase", 0.0f);
    composite_.setFloat("uMaxDistance", gs.volDistance);
    composite_.setVec3("uSunDir", lightDir);
    composite_.setVec3("uSunRadiance", sunOn ? lightRad : glm::vec3(0.0f));
    composite_.setFloat("uAnisotropy", gs.anisotropy);
    drawFullscreen();

    // --- 11. TAA
    GLuint resolved = t_.hdrB;
    if (gs.taa) {
        const int cur = historyIndex_ ^ 1;
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboHistory[cur]);
        taa_.use();
        bindTex(0, GL_TEXTURE_2D, t_.hdrB);
        bindTex(1, GL_TEXTURE_2D, t_.history[historyIndex_]);
        bindTex(2, GL_TEXTURE_2D, t_.gDepth);
        taa_.setInt("uCurrent", 0);
        taa_.setInt("uHistory", 1);
        taa_.setInt("uDepth", 2);
        taa_.setMat4("uInvViewProj", invViewProjJ);
        taa_.setMat4("uViewProjNoJitter", viewProj);
        taa_.setMat4("uPrevViewProj", prevViewProj_);
        taa_.setVec2("uResolution", glm::vec2(rw, rh));
        taa_.setFloat("uFeedback", gs.taaFeedback);
        taa_.setBool("uReset", !historyValid_);
        drawFullscreen();
        historyIndex_ = cur;
        resolved = t_.history[cur];
        historyValid_ = true;
    } else {
        historyValid_ = false;
    }
    prevViewProj_ = viewProj;

    // --- 11b. depth of field (thin lens, bokeh gather)
    if (gs.dof && gs.debugView == 0) {
        const float f = 0.012f / std::tan(glm::radians(camera.fovYDeg) * 0.5f);  // 24 mm sensor height
        auto dofUniforms = [&](const Shader& sh) {
            sh.setFloat("uFocusDist", std::max(gs.focusDistance, f * 2.0f));
            sh.setFloat("uAperture", f / std::max(gs.fStop, 0.7f));
            sh.setFloat("uFocal", f);
            sh.setFloat("uSensorH", 0.024f);
            sh.setFloat("uImageH", static_cast<float>(rh));
            sh.setFloat("uMaxCoc", gs.dofMaxCoc * rh / 1080.0f);
            sh.setFloat("uDofNear", camera.nearPlane);
            sh.setFloat("uDofFar", camera.farPlane);
        };
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboDofA);
        glViewport(0, 0, hw, hh);
        dofCoc_.use();
        dofUniforms(dofCoc_);
        bindTex(0, GL_TEXTURE_2D, resolved);
        bindTex(1, GL_TEXTURE_2D, t_.gDepth);
        dofCoc_.setInt("uColor", 0);
        dofCoc_.setInt("uDepth", 1);
        dofCoc_.setVec2("uFullTexel", glm::vec2(1.0f / rw, 1.0f / rh));
        drawFullscreen();
        glBindFramebuffer(GL_FRAMEBUFFER, t_.fboDofB);
        dofBlur_.use();
        bindTex(0, GL_TEXTURE_2D, t_.dofA);
        dofBlur_.setInt("uSrc", 0);
        dofBlur_.setVec2("uTexel", glm::vec2(1.0f / hw, 1.0f / hh));
        dofBlur_.setFloat("uMaxRadius", gs.dofMaxCoc * 0.5f * rh / 1080.0f);
        drawFullscreen();
        const bool intoA = resolved == t_.hdrB;
        glBindFramebuffer(GL_FRAMEBUFFER, intoA ? t_.fboHdrA : t_.fboHdrB);
        glViewport(0, 0, rw, rh);
        glDisable(GL_DEPTH_TEST);
        dofComposite_.use();
        dofUniforms(dofComposite_);
        bindTex(0, GL_TEXTURE_2D, resolved);
        bindTex(1, GL_TEXTURE_2D, t_.dofB);
        bindTex(2, GL_TEXTURE_2D, t_.gDepth);
        dofComposite_.setInt("uSharp", 0);
        dofComposite_.setInt("uBlur", 1);
        dofComposite_.setInt("uDepth", 2);
        drawFullscreen();
        resolved = intoA ? t_.hdrA : t_.hdrB;
    }

    // --- 12. auto exposure
    {
        glBindFramebuffer(GL_FRAMEBUFFER, lumFbo_);
        glViewport(0, 0, 256, 256);
        luminance_.use();
        bindTex(0, GL_TEXTURE_2D, resolved);
        glBindTexture(GL_TEXTURE_2D, resolved);
        luminance_.setInt("uScene", 0);
        drawFullscreen();
        glBindTexture(GL_TEXTURE_2D, lumTex_);
        glGenerateMipmap(GL_TEXTURE_2D);
        const int next = expIndex_ ^ 1;
        glBindFramebuffer(GL_FRAMEBUFFER, expFbo_[next]);
        glViewport(0, 0, 1, 1);
        exposure_.use();
        bindTex(0, GL_TEXTURE_2D, lumTex_);
        bindTex(1, GL_TEXTURE_2D, expTex_[expIndex_]);
        exposure_.setInt("uLum", 0);
        exposure_.setInt("uPrevExposure", 1);
        exposure_.setFloat("uLumMip", 8.0f);
        exposure_.setFloat("uDt", std::clamp(dt, 0.0f, 0.25f));
        exposure_.setFloat("uSpeedUp", 1.6f);
        exposure_.setFloat("uSpeedDown", 2.4f);
        exposure_.setFloat("uMinEV", gs.minEV);
        exposure_.setFloat("uMaxEV", gs.maxEV);
        exposure_.setFloat("uCompensation", gs.autoExposure ? gs.exposureComp : gs.exposureComp - 2.0f);
        exposure_.setBool("uAuto", gs.autoExposure);
        exposure_.setBool("uReset", !exposureValid_);
        drawFullscreen();
        expIndex_ = next;
        exposureValid_ = true;
    }

    // --- 13. bloom
    if (gs.bloom) {
        bloomDown_.use();
        bloomDown_.setInt("uSrc", 0);
        bloomDown_.setFloat("uExposure", 1.0f);
        for (int i = 0; i < Targets::kBloomLevels; ++i) {
            glBindFramebuffer(GL_FRAMEBUFFER, t_.fboBloom[i]);
            glViewport(0, 0, t_.bloomW[i], t_.bloomH[i]);
            const GLuint src = i == 0 ? resolved : t_.bloom[i - 1];
            const glm::vec2 srcTexel = i == 0 ? glm::vec2(1.0f / rw, 1.0f / rh)
                                              : glm::vec2(1.0f / t_.bloomW[i - 1], 1.0f / t_.bloomH[i - 1]);
            bindTex(0, GL_TEXTURE_2D, src);
            bloomDown_.setVec2("uSrcTexel", srcTexel);
            bloomDown_.setBool("uKaris", i == 0);
            drawFullscreen();
        }
        bloomUp_.use();
        bloomUp_.setInt("uSrc", 0);
        bloomUp_.setFloat("uRadius", 1.0f);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = Targets::kBloomLevels - 1; i > 0; --i) {
            glBindFramebuffer(GL_FRAMEBUFFER, t_.fboBloom[i - 1]);
            glViewport(0, 0, t_.bloomW[i - 1], t_.bloomH[i - 1]);
            bindTex(0, GL_TEXTURE_2D, t_.bloom[i]);
            bloomUp_.setVec2("uSrcTexel", glm::vec2(1.0f / t_.bloomW[i], 1.0f / t_.bloomH[i]));
            drawFullscreen();
        }
        glDisable(GL_BLEND);
    }

    // --- 14. display transform -> output
    glBindFramebuffer(GL_FRAMEBUFFER, outFbo);
    glViewport(0, 0, outW, outH);
    final_.use();
    bindTex(0, GL_TEXTURE_2D, resolved);
    bindTex(1, GL_TEXTURE_2D, t_.bloom[0]);
    bindTex(2, GL_TEXTURE_2D, expTex_[expIndex_]);
    GLuint dbgTex = whiteTex_;
    int dbgMode = 0;
    if (gs.debugView >= 1 && gs.debugView <= 7) { dbgTex = t_.hdrA; dbgMode = 1; }
    else if (gs.debugView == 8) { dbgTex = t_.vol; dbgMode = 1; }
    else if (gs.debugView == 9) { dbgTex = t_.bloom[0]; dbgMode = 1; }
    else if (gs.debugView == 10) { dbgTex = t_.aoRaw; dbgMode = 2; }
    bindTex(3, GL_TEXTURE_2D, dbgTex);
    final_.setInt("uColor", 0);
    final_.setInt("uBloom", 1);
    final_.setInt("uExposure", 2);
    final_.setInt("uDebugTex", 3);
    final_.setInt("uDebugMode", dbgMode);
    final_.setVec2("uSrcTexel", glm::vec2(1.0f / rw, 1.0f / rh));
    final_.setVec2("uOutRes", glm::vec2(outW, outH));
    final_.setFloat("uTime", time);
    final_.setBool("uBloomOn", gs.bloom);
    final_.setFloat("uBloomIntensity", gs.bloomIntensity);
    final_.setInt("uTonemapper", gs.tonemapper);
    final_.setFloat("uContrast", gs.contrast);
    final_.setFloat("uSaturation", gs.saturation);
    final_.setFloat("uTemperature", gs.temperature);
    final_.setFloat("uTint", gs.tint);
    final_.setFloat("uVignette", gs.vignette);
    final_.setFloat("uGrain", gs.grain);
    final_.setFloat("uSharpen", gs.sharpen);
    final_.setFloat("uChromatic", gs.chromatic);
    drawFullscreen();

    // Restore state expected by the rest of the app.
    for (int u = 0; u < 11; ++u) bindTex(u, GL_TEXTURE_2D, 0);
    glActiveTexture(GL_TEXTURE0);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
}
