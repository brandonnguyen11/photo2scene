# Renderer v3: techniques and where they live

Photo2Scene has two pipelines, switchable live under **Graphics ▸ Pipeline**:

| | Classic (v1/v2) | Modern (v3, default) |
|---|---|---|
| Shading | Forward, Lambert + Blinn-Phong, LDR | Deferred, Cook-Torrance GGX PBR, HDR (RGBA16F) |
| Ambient | Constant color | Image-based lighting from a physically based sky, GTAO |
| Shadows | One 2048² map, 3×3 PCF | 4 stable cascades, PCSS, contact shadows, cloud shadows |
| Sky | Gradient | Rayleigh/Mie/ozone single scattering + clouds + stars/moon |
| Media | Exponential fog | Ray-marched volumetric light (god rays) + aerial perspective |
| Water | Fresnel tint | SSR, refraction, Beer-Lambert absorption, foam |
| Output | sRGB clamp | TAA, auto-exposure, bloom, AgX/ACES/Neutral, grading |

Both run on **OpenGL 4.1 core** (the macOS maximum, so no compute shaders). Every pass is a raster pass.

## Frame graph

```
sky probes (only when the sun/clouds change)
  └► cascaded shadow maps (4 layers of a depth array)
       └► G-buffer: static batches + terrain + instanced grass + photo mesh
            └► GTAO (½ res) ─► bilateral blur
                 └► deferred lighting (sun, IBL, sky background)      → HDR
                      └► point-light volumes (instanced, additive)      → HDR
                           └► copy HDR + depth (refraction / SSR source)
                                └► water (forward) ─► fountain particles  → HDR
                                     └► volumetric fog (½ res) ─► composite + far aerial perspective
                                          └► TAA ─► auto exposure ─► bloom chain
                                               └► display transform (window resolution)
```

Source: `src/ModernRenderer.cpp`, shaders in `shaders/modern/` and the shared `shaders/include/`.

## Techniques (course concept → implementation)

**3D transformations and camera systems**
- Orbit camera; jittered projection matrices for TAA (Halton 2,3 sequence); reprojection with
  previous-frame matrices (`taa_fragment.glsl`).
- Cascade fitting: bounding spheres of camera sub-frusta, orthographic light matrices, and
  texel snapping so shadows don't shimmer as the camera moves (`computeCascades`).
- Gribb–Hartmann frustum planes for culling static-batch chunks (`StaticBatch.cpp`).

**Lighting models and shading**
- Microfacet BRDF: GGX distribution, height-correlated Smith visibility, Schlick Fresnel, Burley
  diffuse (`include/brdf.glsl`).
- Split-sum image-based lighting: irradiance convolution, GGX-prefiltered specular mips with
  filtered importance sampling, and a DFG lookup table (`irradiance_`, `prefilter_`,
  `brdf_lut_fragment.glsl`).
- Multi-scattering energy compensation, multi-bounce AO fit, specular occlusion, and horizon
  occlusion (`lighting_fragment.glsl`).
- Foliage transmission (wrap lighting plus forward scattering).
- Point lights use physically based inverse-square falloff with a smooth window, drawn as
  instanced light volumes in a single draw call.

**Shadows**
- Cascaded shadow maps with a practical split scheme (λ blend of log/uniform), PCSS blocker
  search → penumbra width from the sun's angular size, Vogel-disk PCF on hardware comparison
  taps, dithered cascade blending, normal-offset + slope bias (`include/shadows.glsl`).
- Screen-space contact shadows; projected cloud shadows.

**Global illumination approximations**
- GTAO (Jimenez 2016): analytic integration of the visible horizon arc per slice
  (`gtao_fragment.glsl`).

**Atmosphere and participating media**
- Nishita single scattering through a spherical atmosphere: Rayleigh, Mie (Cornette-Shanks),
  ozone absorption, energy-conserving step integration (`include/atmosphere.glsl`). The C++
  side integrates the same transmittance to color the sun (`Sky::transmittance`), so sky and
  light agree from noon to dusk.
- Volumetric light: height fog ray-marched against the shadow cascades, Henyey-Greenstein
  phase, interleaved-gradient-noise jitter that TAA resolves (`volumetric_fragment.glsl`).
- 2.5D clouds: domain-warped fBm, Beer-Powder lighting, dual-lobe phase (`include/clouds.glsl`).

**Texture mapping and materials**
- Every world material is procedural (`include/materials.glsl`): ashlar and rusticated stone,
  veined marble, gilded metal, patinated bronze, slate, gravel (Worley), foliage, glass lit
  from inside at night.
- Bump mapping without tangents from screen-space derivatives of a height field
  (Mikkelsen 2010).
- Octahedral normal encoding in the G-buffer.

**GPU programming**
- Instanced grass with a travelling wind field and distance culling in the vertex shader.
- Stateless GPU particles: each fountain droplet is a pure function of (id, time).
- Static batching: ~5M triangles in one VBO/IBO with per-chunk culling; consecutive visible
  chunks are merged into single draws.
- Water: Gerstner waves (vertex), screen-space reflections with binary refinement, refraction
  validated against depth, per-channel absorption (`water_fragment.glsl`).

**Instancing and level of detail**
- `InstancedForest`: four tree species × two LODs, instances bucketed into 96 m chunks. Each
  chunk is frustum-culled and drawn with LOD0 near the camera and LOD1 far away (always LOD1 in
  shadow cascades). GL 4.1 has no base-instance draws, so per-chunk instance attribute pointers
  are re-specified before each instanced draw.
- Terrain splat data travels in the terrain's UVs (forest floor amount, zone id). The ground
  shader turns it into Voronoi crop fields with row patterns and hedgerows, leaf litter under
  woods, wildflower meadows, and mower stripes on the formal lawns.

**Camera model: depth of field + drone (photo mode)**
- Thin-lens circle of confusion `CoC = A·f·(z−z_f) / (z·(z_f−f))`, converted to pixels via a
  24 mm sensor. Half-res golden-angle bokeh gather with scatter-as-gather weighting, so
  foreground blur bleeds outward while background blur can't spill over sharp foreground.
  Composite by full-res CoC (`dof_*_fragment.glsl`).
- Autofocus: a 9×9 depth read-back at the frame center drives a critically damped spring on
  log focus distance (`PhotoMode.cpp`).
- Drone: velocity tracking with exponential smoothing (inertia), banking roll from lateral
  velocity and yaw rate, gimbal smoothing, terrain clearance, hover jitter. Camera roll is
  applied as a view-space rotation.
- Instant film: the print is rendered by `polaroid_fragment.glsl`. Dye layers emerge at
  different rates (blue → green → red) with chemical mottling, then a film look: S-curve,
  split toning, lifted blacks, vignette, softness, and grain.

**Procedural nature (`Nature.cpp`)**
- Branching trees: recursive limbs as tapered tubes with parallel-transport frames, leaf cards
  clustered on twigs with normals bent outward from the crown (soft volumetric canopy shading),
  three LODs (detailed / blob crown / ~30-triangle silhouette), per-species LOD scale.
- Palms: bezier-curved ringed trunks, arching fronds with V-shaped drooping leaflets.
- Rocks: displaced icospheres (fBm + ridged noise, strata, flattened base), with a material
  that is wet and darker at the waterline, or mossy on upward-facing surfaces.

**Walk mode / collision (`Collision.cpp`, `WalkMode.cpp`)**
- Boxes and elliptic cylinders in a spatial hash. One rule gives walls, floors and stairs: tops
  within the step height are walkable, anything taller pushes the player's circle out. Movement
  is sub-stepped and slides axis by axis. Deep water and terrain cliffs block. Gravity, jump,
  head bob, sprint FOV.

**Image processing / post**
- TAA with Catmull-Rom history, YCoCg variance clipping, and luminance weighting.
- Center-weighted log-average auto-exposure via mip reduction, with temporal adaptation.
- Bloom: 13-tap downsample with Karis average, then tent upsample (Jimenez 2014).
- AgX, ACES (fitted), and Khronos PBR Neutral tonemappers. Grading, contrast-adaptive
  sharpening, vignette, grain, triangular dither.

## Depth-based reconstruction (photo → object)

1. `ai/depth_estimation.py`: Depth Anything V2 produces relative inverse depth. Two extra
   outputs:
   - **Subject matte**: GrabCut seeded by *depth saliency* (depth minus each row's background
     level, so floors and walls cancel out), plus a connected-component cleanup.
   - **Intrinsic albedo**: Retinex-style decomposition `I = A·S`. Shading is a multi-scale
     bilateral low-pass of log-luminance, which is divided out so the virtual lights, not
     the photo's lighting, shade the object.
2. `Reconstruction.cpp`: pinhole back-projection, bilateral smoothing, discontinuity cutting,
   **matte cut**, then **solidification**. The back surface is inflated along camera rays with
   thickness `T·sqrt(d/dmax)` from a chamfer distance transform of the silhouette, and boundary
   edges are stitched into side walls. The result is a watertight mesh (unit-tested).
3. A full-resolution **normal map** computed from depth drives per-pixel relighting on the
   G-buffer.

## Performance

Measured on an Apple M5 Pro, High preset, 1920×1080 internal resolution:
- About 10 ms GPU per frame.
- The world is about 5.2M triangles; 1–4M are drawn after culling, plus about 6M in shadow cascades.

Presets (Graphics ▸ Quality) scale render resolution, shadow resolution, AO/volumetric samples,
grass distance, and far-cascade update rate. VSync is on by default. Use **Low** on battery.

## Debug views

Graphics ▸ Debug view: albedo, normals, roughness/metallic, AO, sun shadow, cascade coloring,
emissive, volumetric scattering, bloom, raw GTAO. From the command line: `--debug N`.
