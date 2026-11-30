#pragma once
// Materials.h — material ids shared by C++ geometry builders and the G-buffer shader
// (shaders/include/materials.glsl). Keep the numbers in sync.

enum class WorldMaterial : int {
    Plain = 0,
    Grass = 1,
    Gravel = 2,
    Hedge = 3,        // clipped boxwood / yew (translucent foliage)
    Sand = 4,
    Stone = 5,        // ashlar limestone
    Water = 6,
    Wood = 7,
    Stucco = 8,
    Bark = 9,
    Marble = 10,      // polished, veined
    Gold = 11,        // gilded metal
    Glass = 12,       // window glass (reflective; lit from inside at night)
    Slate = 13,       // roof tiles
    Bronze = 14,      // patinated bronze statuary
    LampGlass = 15,   // emissive lantern glass
    Flowers = 16,     // flower beds
    Foliage = 17,     // tree canopy
    Photo = 18,       // reconstructed photo surface
    Rustic = 19,      // rusticated (banded) stone
    PaintedWood = 20, // Versailles planter boxes, window frames
    Iron = 21,        // wrought iron
    Brick = 22,
    Terracotta = 23,
    Rock = 24,        // natural stone (layered, wet near the waterline)
    MossyRock = 25,   // forest boulders
};

inline int matId(WorldMaterial m) { return static_cast<int>(m); }
