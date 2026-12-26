package dev.thatredox.chunkynative.opencl.renderer;

import dev.thatredox.chunkynative.common.export.AbstractSceneLoader;
import dev.thatredox.chunkynative.common.export.ResourcePalette;
import dev.thatredox.chunkynative.common.export.models.PackedAabbModel;
import dev.thatredox.chunkynative.common.export.models.PackedQuadModel;
import dev.thatredox.chunkynative.common.export.models.PackedTriangleModel;
import dev.thatredox.chunkynative.common.export.primitives.PackedBlock;
import dev.thatredox.chunkynative.common.export.primitives.PackedMaterial;
import dev.thatredox.chunkynative.common.export.primitives.PackedSun;
import dev.thatredox.chunkynative.common.export.texture.AbstractTextureLoader;
import dev.thatredox.chunkynative.common.state.SkyState;
import dev.thatredox.chunkynative.opencl.context.ClContext;
import dev.thatredox.chunkynative.opencl.renderer.export.ClPackedResourcePalette;
import dev.thatredox.chunkynative.opencl.renderer.export.ClTextureLoader;
import dev.thatredox.chunkynative.opencl.renderer.scene.ClSky;
import dev.thatredox.chunkynative.opencl.util.ClFloatBuffer;
import dev.thatredox.chunkynative.opencl.util.ClIntBuffer;
import dev.thatredox.chunkynative.util.FunctionCache;
import dev.thatredox.chunkynative.util.Reflection;
import se.llbit.chunky.renderer.ResetReason;
import se.llbit.log.Log;
import se.llbit.chunky.renderer.scene.Fog;
import se.llbit.chunky.renderer.scene.FogLayer;
import se.llbit.chunky.renderer.scene.FogMode;
import se.llbit.chunky.renderer.scene.Scene;
import se.llbit.chunky.renderer.scene.SimplexWaterShader;
import se.llbit.chunky.renderer.WaterShadingStrategy;
import se.llbit.chunky.resources.Texture;
import se.llbit.chunky.world.ChunkPosition;
import se.llbit.chunky.world.Clouds;
import se.llbit.math.Vector3;
import se.llbit.math.Vector3i;

import java.util.Arrays;
import java.util.ArrayList;
import java.util.concurrent.atomic.AtomicInteger;

public class ClSceneLoader extends AbstractSceneLoader {
    protected final FunctionCache<int[], ClIntBuffer> clWorldBvh;
    protected final FunctionCache<int[], ClIntBuffer> clActorBvh;
    protected final FunctionCache<PackedSun, ClIntBuffer> clPackedSun;
    protected ClSky clSky = null;
    protected SkyState skyState = null;

    protected ClIntBuffer octreeData = null;
    protected ClIntBuffer octreeDepth = null;
    protected ClIntBuffer waterOctreeData = null;
    protected ClIntBuffer waterOctreeDepth = null;
    /** Water-octree leaf bounds (see {@link #leafBounds}); null when there is no water. */
    protected int[] waterBounds = null;
    protected ClIntBuffer emitterPositions = null;
    protected ClIntBuffer positionIndexes = null;
    protected ClIntBuffer constructedGrid = null;
    protected ClIntBuffer gridConfig = null; // cellSize, offsetX, sizeX, offsetY, sizeY, offsetZ, sizeZ

    // New buffers for expanded features
    protected ClFloatBuffer fogDataBuffer = null;
    protected ClFloatBuffer waterConfigBuffer = null;
    protected ClFloatBuffer renderConfigBuffer = null;
    protected ClIntBuffer cloudDataBuffer = null;
    protected ClFloatBuffer waterNormalMapBuffer = null;
    protected int waterNormalMapW = 0;
    protected ClIntBuffer biomeDataBuffer = null;
    protected int biomeDataSize = 0; // octreeSize for biome XZ grid
    protected int biomeYLevels = 1; // number of Y levels in biome data (1 = 2D)
    protected ClIntBuffer chunkBitmapBuffer = null;
    protected int chunkBitmapSize = 0; // chunks per side (octreeSize / 16)

    // Cached data for change detection to avoid unnecessary GPU buffer recreation
    private float[] prevFogData = null;
    private float[] prevWaterData = null;
    private float[] prevRenderData = null;
    private int[] prevConstructedGrid = null;
    private int[] prevPosIndexes = null;
    private int[] prevEmitPos = null;
    private int[] prevCloudInts = null;
    private int[] prevChunkBitmap = null;
    private int prevChunkBitmapChunksPerSide = 0;

    // Generation counter incremented on each load() to detect stale kernel args
    private final AtomicInteger resetGeneration = new AtomicInteger(0);

    private final ClContext context;

    public ClSceneLoader(ClContext context) {
        this.context = context;
        this.clWorldBvh = new FunctionCache<>(i -> new ClIntBuffer(i, context), ClIntBuffer::close, null);
        this.clActorBvh = new FunctionCache<>(i -> new ClIntBuffer(i, context), ClIntBuffer::close, null);
        this.clPackedSun = new FunctionCache<>(i -> new ClIntBuffer(i, context), ClIntBuffer::close, null);
    }

    @Override
    public boolean ensureLoad(Scene scene) {
        return this.ensureLoad(scene, clSky == null);
    }

    @Override
    public boolean load(int modCount, ResetReason resetReason, Scene scene) {
        // Remember previous modCount to detect whether super.load() did real work.
        // super.load() now sets this.modCount = modCount on success, so if prevMod
        // differs from this.modCount after the call, actual work was done.
        int prevMod = this.modCount;
        boolean loadSuccess = super.load(modCount, resetReason, scene);

        // If modCount didn't change, super.load() early-returned (already up to date).
        // Skip all exports and do NOT increment resetGeneration — this prevents
        // unnecessarily breaking the render loop (e.g., when both the preview and
        // path tracing renderers call load() with the same resetCount).
        if (prevMod == this.modCount) {
            return loadSuccess;
        }

        // Actual work was done — increment generation so the render loop restarts
        // with the new data.  Only do this for non-trivial reasons (NONE/MODE_CHANGE
        // are already handled by super.load and don't need a render restart).
        if (resetReason != ResetReason.NONE && resetReason != ResetReason.MODE_CHANGE) {
            resetGeneration.incrementAndGet();
        }

        // Reset scene-specific buffers on new scene load so they get re-exported
        if (resetReason == ResetReason.SCENE_LOADED) {
            if (biomeDataBuffer != null) { biomeDataBuffer.close(); biomeDataBuffer = null; }
            if (chunkBitmapBuffer != null) { chunkBitmapBuffer.close(); chunkBitmapBuffer = null; }
            prevChunkBitmap = null;
            prevChunkBitmapChunksPerSide = 0;
        }

        // Check if sky changed
        SkyState newSky = new SkyState(scene.sky(), scene.sun());
        if (!newSky.equals(skyState)) {
            if (clSky != null) clSky.close();
            clSky = new ClSky(scene, context);
            skyState = newSky;
            packedSun = new PackedSun(scene.sun(), getTexturePalette());
        }

        // Emitters: export grid directly from Grid's internal fields via reflection.
        // This avoids the expensive serialize→deserialize round-trip through DataOutputStream.
        // Only check on SCENE_LOADED since settings changes don't affect the emitter grid.
        try {
            if (resetReason == ResetReason.SCENE_LOADED && scene.getEmitterGrid() != null) {
                se.llbit.math.Grid grid = scene.getEmitterGrid();
                int cellSize = Reflection.getFieldValue(grid, "cellSize", Integer.class);
                int offsetX = Reflection.getFieldValue(grid, "offsetX", Integer.class);
                int sizeX = Reflection.getFieldValue(grid, "sizeX", Integer.class);
                int offsetY = Reflection.getFieldValue(grid, "offsetY", Integer.class);
                int sizeY = Reflection.getFieldValue(grid, "sizeY", Integer.class);
                int offsetZ = Reflection.getFieldValue(grid, "offsetZ", Integer.class);
                int sizeZ = Reflection.getFieldValue(grid, "sizeZ", Integer.class);
                int[] gridConstructed = Reflection.getFieldValue(grid, "constructedGrid", int[].class);
                int[] gridPosIndexes = Reflection.getFieldValue(grid, "positionIndexes", int[].class);
                @SuppressWarnings("unchecked")
                java.util.List<se.llbit.math.Grid.EmitterPosition> emitters =
                        Reflection.getFieldValue(grid, "emitterPositions", java.util.List.class);

                // Build emitter position array: 4 ints per emitter (x, y, z, avgFaceArea as float bits)
                int emitterNo = emitters.size();
                int[] emitPos = new int[emitterNo * 4];
                for (int i = 0; i < emitterNo; ++i) {
                    se.llbit.math.Grid.EmitterPosition ep = emitters.get(i);
                    emitPos[i*4 + 0] = ep.x;
                    emitPos[i*4 + 1] = ep.y;
                    emitPos[i*4 + 2] = ep.z;
                    // Compute average face surface area for emitter brightness correction.
                    // CPU uses per-face surface area; GPU approximates with the average.
                    // Full cubes: 6 faces × 1.0 area = avgArea 1.0 (no change).
                    // Non-cube emitters (torches, candles, etc.): avgArea < 1.0 (dimmer).
                    int fCount = ep.block.faceCount();
                    double totalArea = 0;
                    for (int f = 0; f < fCount; f++) {
                        totalArea += ep.block.surfaceArea(f);
                    }
                    float avgFaceArea = (float)(totalArea / fCount);
                    emitPos[i*4 + 3] = Float.floatToIntBits(avgFaceArea);
                }

                // Change detection: compare the already-flat arrays directly
                boolean changed = !Arrays.equals(gridConstructed, prevConstructedGrid)
                        || !Arrays.equals(gridPosIndexes, prevPosIndexes)
                        || !Arrays.equals(emitPos, prevEmitPos);

                if (changed) {
                    prevConstructedGrid = gridConstructed;
                    prevPosIndexes = gridPosIndexes;
                    prevEmitPos = emitPos;

                    if (emitterPositions != null) emitterPositions.close();
                    if (positionIndexes != null) positionIndexes.close();
                    if (constructedGrid != null) constructedGrid.close();
                    if (gridConfig != null) gridConfig.close();

                    emitterPositions = new ClIntBuffer(emitPos, context);
                    positionIndexes = new ClIntBuffer(gridPosIndexes, context);
                    constructedGrid = new ClIntBuffer(gridConstructed, context);
                    gridConfig = new ClIntBuffer(new int[] {cellSize, offsetX, sizeX, offsetY, sizeY, offsetZ, sizeZ}, context);
                }
            } else {
                if (prevConstructedGrid != null) {
                    prevConstructedGrid = null;
                    prevPosIndexes = null;
                    prevEmitPos = null;
                    if (emitterPositions != null) { emitterPositions.close(); emitterPositions = null; }
                    if (positionIndexes != null) { positionIndexes.close(); positionIndexes = null; }
                    if (constructedGrid != null) { constructedGrid.close(); constructedGrid = null; }
                    if (gridConfig != null) { gridConfig.close(); gridConfig = null; }
                }
            }
        } catch (Exception e) {
            // If emitter grid export fails (e.g. chunky renamed a private field
            // on Grid), clear buffers and surface a warning. Without the warning
            // emitter sampling silently disables itself, which previously made
            // "no light from glowstone" look like a renderer bug.
            Log.warn("ChunkyCL: failed to export emitter grid via reflection; "
                    + "emitter sampling will be disabled until this is resolved. "
                    + "Chunky's Grid class may have changed.", e);
            prevConstructedGrid = null;
            prevPosIndexes = null;
            prevEmitPos = null;
            if (emitterPositions != null) { emitterPositions.close(); emitterPositions = null; }
            if (positionIndexes != null) { positionIndexes.close(); positionIndexes = null; }
            if (constructedGrid != null) { constructedGrid.close(); constructedGrid = null; }
            if (gridConfig != null) { gridConfig.close(); gridConfig = null; }
        }

        // Export fog, water, render config, cloud data, and water normal map buffers
        // Biome data first: it sets biomeYLevels, which exportRenderConfig passes to the
        // kernel. The other way round, a new scene's biome buffer was paired with the
        // previous scene's level count, and applyBiomeTint read far past the buffer.
        exportBiomeData(scene);
        exportFogConfig(scene);
        exportWaterConfig(scene);
        exportRenderConfig(scene);
        exportCloudData();
        exportWaterNormalMap();
        exportChunkBitmap(scene);

        return loadSuccess;
    }

    private void exportFogConfig(Scene scene) {
        // fogData layout: [mode, uniformDensity, skyFogDensity, fogR, fogG, fogB, numLayers,
        //                   fastFog (at index 7 + MAX_FOG_LAYERS * 3),
        //                   layer0_y, layer0_breadth, layer0_density, ...]
        // Layer Y is converted to octree-local space (y - origin.y).
        Fog fog = scene.fog;
        int mode;
        switch (fog.getFogMode()) {
            case UNIFORM: mode = 1; break;
            case LAYERED: mode = 2; break;
            default: mode = 0; break;
        }

        Vector3 fogColor = fog.getFogColor();
        ArrayList<FogLayer> layers = fog.getFogLayers();
        int numLayers = Math.min(layers.size(), 8);

        // Fixed layout: 7 header + MAX_LAYERS*3 layer data + 1 fastFog = 32
        float[] fogData = new float[7 + 8 * 3 + 1];
        fogData[0] = mode;
        fogData[1] = (float) fog.getUniformDensity();
        fogData[2] = (float) fog.getSkyFogDensity();
        fogData[3] = (float) fogColor.x;
        fogData[4] = (float) fogColor.y;
        fogData[5] = (float) fogColor.z;
        fogData[6] = numLayers;
        // fastFog flag at fixed position after layer data
        fogData[7 + 8 * 3] = fog.fastFog() ? 1.0f : 0.0f;
        for (int i = 0; i < numLayers; i++) {
            FogLayer layer = layers.get(i);
            // Convert layer Y from world-space to octree-local space
            fogData[8 + i * 3] = (float) (layer.y - scene.getOrigin().y);
            fogData[8 + i * 3 + 1] = (float) layer.breadth;
            fogData[8 + i * 3 + 2] = (float) layer.density;
        }

        if (!Arrays.equals(fogData, prevFogData)) {
            prevFogData = fogData;
            if (fogDataBuffer != null) fogDataBuffer.close();
            fogDataBuffer = new ClFloatBuffer(fogData, context);
        }
    }

    private void exportWaterConfig(Scene scene) {
        // waterConfig layout: [enabled, height, chunkClip, octreeSize, shadingStrategy,
        //                       animationTime, visibility, r, g, b, useCustomColor, ior,
        //                       shaderIterations, shaderFrequency, shaderAmplitude, shaderSpeed,
        //                       waterOpacity, hasWaterBlocks, waterMinX, waterMinY, waterMinZ,
        //                       waterMaxX, waterMaxY, waterMaxZ, waterTextureR,
        //                       waterTextureG, waterTextureB]
        int octreeSize = 1 << scene.getWorldOctree().getDepth();
        WaterShadingStrategy waterStrategy = scene.getWaterShadingStrategy();

        // Extract shader parameters from SimplexWaterShader if available
        int shaderIterations = 4;
        float shaderFrequency = 0.4f;
        float shaderAmplitude = 0.025f;
        float shaderSpeed = 1.0f;
        if (scene.getCurrentWaterShader() instanceof SimplexWaterShader) {
            SimplexWaterShader shader = (SimplexWaterShader) scene.getCurrentWaterShader();
            shaderIterations = shader.iterations;
            shaderFrequency = (float) shader.baseFrequency;
            shaderAmplitude = (float) shader.baseAmplitude;
            shaderSpeed = (float) shader.animationSpeed;
        }

        // Map WaterShadingStrategy to GPU constants: 0=STILL, 1=SIMPLEX, 2=TILED_NORMALMAP
        float gpuShadingStrategy;
        switch (waterStrategy) {
            case SIMPLEX:         gpuShadingStrategy = 1.0f; break;
            case TILED_NORMALMAP: gpuShadingStrategy = 2.0f; break;
            default:              gpuShadingStrategy = 0.0f; break; // STILL
        }

        Vector3 waterColor = scene.getWaterColor();
        float[] waterData = new float[27];
        waterData[0] = scene.isWaterPlaneEnabled() ? 1.0f : 0.0f;
        // Convert water plane height from world-space to octree-local-space.
        // The GPU kernel operates in octree-local coordinates where scene origin
        // has been subtracted from all positions (see ClCamera).
        waterData[1] = (float) (scene.getEffectiveWaterPlaneHeight() - scene.getOrigin().y);
        waterData[2] = scene.getWaterPlaneChunkClip() ? 1.0f : 0.0f;
        waterData[3] = (float) octreeSize;
        waterData[4] = gpuShadingStrategy;
        waterData[5] = (float) scene.getAnimationTime();
        waterData[6] = (float) scene.getWaterVisibility();
        waterData[7] = (float) waterColor.x;
        waterData[8] = (float) waterColor.y;
        waterData[9] = (float) waterColor.z;
        waterData[10] = scene.getUseCustomWaterColor() ? 1.0f : 0.0f;
        waterData[11] = 1.333f; // Water IOR
        waterData[12] = (float) shaderIterations;
        waterData[13] = shaderFrequency;
        waterData[14] = shaderAmplitude;
        waterData[15] = shaderSpeed;
        waterData[16] = (float) scene.getWaterOpacity();
        // Bounds of the water octree's blocks. The kernel skips its water-octree
        // march for rays that cannot reach this box, which is most of them: every
        // ray above the water line, and every shadow ray climbing toward the sun.
        if (waterBounds != null) {
            waterData[17] = 1.0f;
            for (int i = 0; i < 6; i++) waterData[18 + i] = waterBounds[i];
        }
        // The water texture's average colour, which Chunky multiplies by the biome's
        // water colour to colour water (WaterModel). Alpha-weighted and linear, as
        // getAvgColorLinear returns it: 0.32 grey for the vanilla texture.
        float[] waterTexture = Texture.water.getAvgColorLinear();
        for (int i = 0; i < 3; i++) waterData[24 + i] = waterTexture[i];

        if (!Arrays.equals(waterData, prevWaterData)) {
            prevWaterData = waterData;
            if (waterConfigBuffer != null) waterConfigBuffer.close();
            waterConfigBuffer = new ClFloatBuffer(waterData, context);
        }
    }

    private void exportRenderConfig(Scene scene) {
        // renderConfig layout: [sunSamplingStrategy, transparentSky, branchCount,
        //                        cloudsEnabled, cloudHeight, cloudSize,
        //                        preventNormalEmitterWithSampling, strictDirectLight,
        //                        fancierTranslucency, transmissivityCap,
        //                        biomeColorsEnabled, cloudOffsetX, cloudOffsetZ,
        //                        yMin, yMax, biomeYLevels]
        int sunStrategy = scene.getSunSamplingStrategy().ordinal();
        float[] renderData = new float[16];
        renderData[0] = (float) sunStrategy;
        renderData[1] = scene.transparentSky() ? 1.0f : 0.0f;
        renderData[2] = 0.0f; // branchCount is now passed via dynamicConfig[4] per-frame
        renderData[3] = scene.sky().cloudsEnabled() ? 1.0f : 0.0f;
        renderData[4] = (float) (scene.sky().cloudYOffset() - scene.getOrigin().y);
        double cloudSize = scene.sky().cloudSize();
        renderData[5] = (float) cloudSize;
        renderData[6] = scene.isPreventNormalEmitterWithSampling() ? 1.0f : 0.0f;
        renderData[7] = scene.getSunSamplingStrategy().isStrictDirectLight() ? 1.0f : 0.0f;
        renderData[8] = scene.getFancierTranslucency() ? 1.0f : 0.0f;
        renderData[9] = (float) scene.getTransmissivityCap();
        renderData[10] = scene.biomeColorsEnabled() ? 1.0f : 0.0f;
        renderData[11] = (float) (scene.getOrigin().x / cloudSize + scene.sky().cloudXOffset());
        renderData[12] = (float) (scene.getOrigin().z / cloudSize + scene.sky().cloudZOffset());
        // Y-clipping bounds (octree-local): used by fog sky ray endpoints.
        // In octree-local space, Y range is always [0, octreeSize].
        int octreeSize = 1 << scene.getWorldOctree().getDepth();
        renderData[13] = 0.0f;
        renderData[14] = (float) octreeSize;
        renderData[15] = (float) biomeYLevels;

        if (!Arrays.equals(renderData, prevRenderData)) {
            prevRenderData = renderData;
            if (renderConfigBuffer != null) renderConfigBuffer.close();
            renderConfigBuffer = new ClFloatBuffer(renderData, context);
        }
    }

    private void exportCloudData() {
        // Export the Minecraft cloud bitmap as a flat int array.
        // The CPU stores clouds as 32x32 longs (each 64 bits = 8x8 sub-grid).
        // We export as 2048 ints (2 ints per long: low 32 bits, high 32 bits).
        int[] cloudInts = new int[32 * 32 * 2];
        for (int tx = 0; tx < 32; tx++) {
            for (int tz = 0; tz < 32; tz++) {
                // Reconstruct the long from individual getCloud calls
                long val = 0;
                for (int sy = 0; sy < 8; sy++) {
                    for (int sx = 0; sx < 8; sx++) {
                        int bit = Clouds.getCloud(tx * 8 + sx, tz * 8 + sy);
                        val |= ((long)(bit & 1)) << (sy * 8 + sx);
                    }
                }
                int idx = (tx * 32 + tz) * 2;
                cloudInts[idx] = (int)(val & 0xFFFFFFFFL);
                cloudInts[idx + 1] = (int)(val >>> 32);
            }
        }
        if (!Arrays.equals(cloudInts, prevCloudInts)) {
            prevCloudInts = cloudInts;
            if (cloudDataBuffer != null) cloudDataBuffer.close();
            cloudDataBuffer = new ClIntBuffer(cloudInts, context);
        }
    }

    private void exportWaterNormalMap() {
        // Only export once - the water-height texture is static and never changes
        if (waterNormalMapBuffer != null) return;

        // Load the built-in water-height heightmap and precompute gradient normal map,
        // matching WaterModel.java's static initializer
        Texture waterHeight = new Texture("water-height");
        int w = waterHeight.getWidth();
        waterNormalMapW = w;
        float[] normalMap = new float[w * w * 2];
        for (int u = 0; u < w; u++) {
            for (int v = 0; v < w; v++) {
                float hx0 = (waterHeight.getColorWrapped(u, v) & 0xFF) / 255.0f;
                float hx1 = (waterHeight.getColorWrapped(u + 1, v) & 0xFF) / 255.0f;
                float hz0 = (waterHeight.getColorWrapped(u, v) & 0xFF) / 255.0f;
                float hz1 = (waterHeight.getColorWrapped(u, v + 1) & 0xFF) / 255.0f;
                normalMap[(u * w + v) * 2] = hx1 - hx0;       // dH/dx
                normalMap[(u * w + v) * 2 + 1] = hz1 - hz0;   // dH/dz
            }
        }
        waterNormalMapBuffer = new ClFloatBuffer(normalMap, context);
    }

    private void exportBiomeData(Scene scene) {
        // Only export once per scene load - biome data is static
        if (biomeDataBuffer != null) return;

        if (!scene.biomeColorsEnabled()) {
            biomeDataSize = 0;
            biomeYLevels = 1;
            biomeDataBuffer = new ClIntBuffer(new int[] {0}, context);
            return;
        }

        // Scene's biome textures are null until loadChunks() has run.
        try {
            scene.getGrassColor(0, 0, 0);
        } catch (NullPointerException e) {
            // Biome textures aren't ready yet. Do NOT leave biomeDataBuffer null —
            // the kernel arg setup dereferences it (getBiomeData().get()) and would
            // NPE-crash the render thread, stickily (this method early-returns while
            // biomeDataBuffer != null, so it never retries until the next scene
            // load). Upload a disabled-biome placeholder like the other branches.
            biomeDataSize = 0;
            biomeYLevels = 1;
            biomeDataBuffer = new ClIntBuffer(new int[] {0}, context);
            return;
        }

        int octreeSize = 1 << scene.getWorldOctree().getDepth();
        if (octreeSize > 2048) {
            biomeDataSize = 0;
            biomeYLevels = 1;
            biomeDataBuffer = new ClIntBuffer(new int[] {0}, context);
            return;
        }

        // Compute Y levels at stride-16 (one per chunk section).
        // Memory cap: 64MB = 16M ints.  If 3D would exceed that, fall back to 2D.
        // In octree-local space, height = octreeSize (power of 2 cube)
        int octreeHeight = octreeSize;
        int yLevels = Math.max(1, (octreeHeight + 15) / 16);
        long totalInts = (long) octreeSize * yLevels * octreeSize * 4;
        if (totalInts > 16_000_000L) {
            // Too large for 3D, fall back to 2D (yLevels = 1)
            yLevels = 1;
        }

        biomeDataSize = octreeSize;
        biomeYLevels = yLevels;

        // Layout: 4 ints per (yLevel, x, z) in material tint-tag order, because the
        // kernel reads slot (tintType - 1): [foliage (1), grass (2), water (3),
        // dryFoliage (4)] — see PackedMaterial.getTint. (Grass and foliage used to be
        // stored the other way round, so leaves got the grass colour and vice versa.)
        // Index: (yLevel * octreeSize * octreeSize + z * octreeSize + x) * 4
        int arraySize = octreeSize * yLevels * octreeSize * 4;
        int defaultBiome = packLinearRgb(scene.getGrassColor(0, 0, 0));
        int defaultFoliage = packLinearRgb(scene.getFoliageColor(0, 0, 0));
        int defaultWater = packLinearRgb(scene.getWaterColor(0, 0, 0));
        int defaultDryFoliage = packLinearRgb(scene.getDryFoliageColor(0, 0, 0));
        int[] biomeData = new int[arraySize];
        for (int i = 0; i < biomeData.length; i += 4) {
            biomeData[i]     = defaultFoliage;
            biomeData[i + 1] = defaultBiome;
            biomeData[i + 2] = defaultWater;
            biomeData[i + 3] = defaultDryFoliage;
        }

        Vector3i origin = scene.getOrigin();
        for (ChunkPosition cp : scene.getChunks()) {
            int localBlockX = cp.x * 16 - origin.x;
            int localBlockZ = cp.z * 16 - origin.z;
            for (int dz = 0; dz < 16; dz++) {
                int z = localBlockZ + dz;
                if (z < 0 || z >= octreeSize) continue;
                for (int dx = 0; dx < 16; dx++) {
                    int x = localBlockX + dx;
                    if (x < 0 || x >= octreeSize) continue;
                    for (int yl = 0; yl < yLevels; yl++) {
                        // Sample at center of each chunk section
                        int y = yl * 16 + 8;
                        int base = (yl * octreeSize * octreeSize + z * octreeSize + x) * 4;
                        float[] grass = scene.getGrassColor(x, y, z);
                        float[] foliage = scene.getFoliageColor(x, y, z);
                        float[] water = scene.getWaterColor(x, y, z);
                        float[] dryFoliage = scene.getDryFoliageColor(x, y, z);
                        biomeData[base]     = packLinearRgb(foliage);
                        biomeData[base + 1] = packLinearRgb(grass);
                        biomeData[base + 2] = packLinearRgb(water);
                        biomeData[base + 3] = packLinearRgb(dryFoliage);
                    }
                }
            }
        }
        biomeDataBuffer = new ClIntBuffer(biomeData, context);
    }

    private static int packLinearRgb(float[] rgb) {
        int r = Math.max(0, Math.min(255, (int)(rgb[0] * 255.0f + 0.5f)));
        int g = Math.max(0, Math.min(255, (int)(rgb[1] * 255.0f + 0.5f)));
        int b = Math.max(0, Math.min(255, (int)(rgb[2] * 255.0f + 0.5f)));
        return 0xFF000000 | (r << 16) | (g << 8) | b;
    }

    private void exportChunkBitmap(Scene scene) {
        int octreeSize = 1 << scene.getWorldOctree().getDepth();
        int chunksPerSide = octreeSize >> 4; // / 16
        if (chunksPerSide <= 0) {
            chunkBitmapSize = 0;
            if (chunkBitmapBuffer != null) chunkBitmapBuffer.close();
            chunkBitmapBuffer = new ClIntBuffer(new int[] {0}, context);
            return;
        }

        int totalChunks = chunksPerSide * chunksPerSide;
        int intsNeeded = (totalChunks + 31) >> 5; // / 32, round up
        int[] bitmap = new int[intsNeeded];

        // Scene origin in world-space (octree-local = world - origin)
        // ChunkPosition x,z are in world chunk coords (multiply by 16 for block coords)
        Vector3i origin = scene.getOrigin();
        int originBlockX = origin.x;
        int originBlockZ = origin.z;

        for (ChunkPosition cp : scene.getChunks()) {
            // Convert world chunk block coords to octree-local block coords
            int localBlockX = cp.x * 16 - originBlockX;
            int localBlockZ = cp.z * 16 - originBlockZ;
            // Convert to chunk index in octree-local space
            int cx = localBlockX >> 4; // / 16
            int cz = localBlockZ >> 4;
            if (cx >= 0 && cx < chunksPerSide && cz >= 0 && cz < chunksPerSide) {
                int bitIndex = cz * chunksPerSide + cx;
                bitmap[bitIndex >> 5] |= (1 << (bitIndex & 31));
            }
        }

        if (!Arrays.equals(bitmap, prevChunkBitmap) || chunksPerSide != prevChunkBitmapChunksPerSide) {
            prevChunkBitmap = bitmap;
            prevChunkBitmapChunksPerSide = chunksPerSide;
            chunkBitmapSize = chunksPerSide;
            if (chunkBitmapBuffer != null) chunkBitmapBuffer.close();
            chunkBitmapBuffer = new ClIntBuffer(bitmap, context);
        }
    }

    @Override
    protected boolean loadOctree(int[] octree, int depth, int[] blockMapping, int anyTypeBlock, ResourcePalette<PackedBlock> blockPalette) {
        if (octreeData != null) octreeData.close();
        if (octreeDepth != null) octreeDepth.close();

        int[] mappedOctree = mapOctree(octree, blockMapping, anyTypeBlock);
        octreeData = new ClIntBuffer(mappedOctree, context);
        octreeDepth = new ClIntBuffer(depth, context);

        return true;
    }

    @Override
    protected boolean loadWaterOctree(int[] waterOctree, int depth, int[] blockMapping, int anyTypeBlock, ResourcePalette<PackedBlock> blockPalette) {
        if (waterOctreeData != null) waterOctreeData.close();
        if (waterOctreeDepth != null) waterOctreeDepth.close();
        waterBounds = leafBounds(waterOctree, depth);

        int[] mappedOctree = mapOctree(waterOctree, blockMapping, anyTypeBlock);
        waterOctreeData = new ClIntBuffer(mappedOctree, context);
        waterOctreeDepth = new ClIntBuffer(depth, context);

        return true;
    }

    /**
     * Bounding box, in octree-local block coordinates, of every non-empty leaf of a
     * packed octree: {minX, minY, minZ, maxX, maxY, maxZ}, or null if it is empty.
     * Child c of a branch covers bit (c >> 2) of x, (c >> 1) of y and c of z, the
     * same layout the kernel's descent uses.
     */
    static int[] leafBounds(int[] tree, int depth) {
        int[] b = {Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE,
                Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE};
        // Explicit stack of (node word, x, y, z, level); at most 7 * depth + 1 deep.
        int[] stack = new int[5 * (8 * (depth + 1))];
        int sp = 0;
        stack[sp++] = tree[0]; stack[sp++] = 0; stack[sp++] = 0; stack[sp++] = 0; stack[sp++] = depth;
        while (sp > 0) {
            int level = stack[--sp], z = stack[--sp], y = stack[--sp], x = stack[--sp], node = stack[--sp];
            if (node > 0 && level > 0) {
                int half = 1 << (level - 1);
                for (int c = 0; c < 8; c++) {
                    stack[sp++] = tree[node + c];
                    stack[sp++] = x + (((c >> 2) & 1) * half);
                    stack[sp++] = y + (((c >> 1) & 1) * half);
                    stack[sp++] = z + ((c & 1) * half);
                    stack[sp++] = level - 1;
                }
            } else if (node != 0) {
                int size = 1 << level;
                b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.min(b[2], z);
                b[3] = Math.max(b[3], x + size); b[4] = Math.max(b[4], y + size); b[5] = Math.max(b[5], z + size);
            }
        }
        return b[0] == Integer.MAX_VALUE ? null : b;
    }

    @Override
    protected AbstractTextureLoader createTextureLoader() {
        return new ClTextureLoader(context);
    }

    @Override
    protected ResourcePalette<PackedBlock> createBlockPalette() {
        return new ClPackedResourcePalette<>(context);
    }

    @Override
    protected ResourcePalette<PackedMaterial> createMaterialPalette() {
        return new ClPackedResourcePalette<>(context);
    }

    @Override
    protected ResourcePalette<PackedAabbModel> createAabbModelPalette() {
        return new ClPackedResourcePalette<>(context);
    }

    @Override
    protected ResourcePalette<PackedQuadModel> createQuadModelPalette() {
        return new ClPackedResourcePalette<>(context);
    }

    @Override
    protected ResourcePalette<PackedTriangleModel> createTriangleModelPalette() {
        return new ClPackedResourcePalette<>(context);
    }

    public ClIntBuffer getOctreeData() {
        assert octreeData != null;
        return octreeData;
    }

    public ClIntBuffer getWaterOctreeData() {
        assert waterOctreeData != null;
        return waterOctreeData;
    }

    public ClIntBuffer getEmitterPositions() {
        return emitterPositions;
    }

    public ClIntBuffer getPositionIndexes() {
        return positionIndexes;
    }

    public ClIntBuffer getConstructedGrid() {
        return constructedGrid;
    }

    public ClIntBuffer getGridConfig() {
        return gridConfig;
    }

    public ClIntBuffer getOctreeDepth() {
        assert octreeDepth != null;
        return octreeDepth;
    }

    public ClIntBuffer getWaterOctreeDepth() {
        assert waterOctreeDepth != null;
        return waterOctreeDepth;
    }

    public ClTextureLoader getTexturePalette() {
        assert texturePalette instanceof ClTextureLoader;
        return (ClTextureLoader) texturePalette;
    }

    public ClPackedResourcePalette<PackedBlock> getBlockPalette() {
        assert blockPalette instanceof ClPackedResourcePalette;
        return (ClPackedResourcePalette<PackedBlock>) blockPalette;
    }

    public ClPackedResourcePalette<PackedMaterial> getMaterialPalette() {
        assert materialPalette.palette instanceof ClPackedResourcePalette;
        return (ClPackedResourcePalette<PackedMaterial>) materialPalette.palette;
    }

    public ClPackedResourcePalette<PackedAabbModel> getAabbPalette() {
        assert aabbPalette instanceof ClPackedResourcePalette;
        return (ClPackedResourcePalette<PackedAabbModel>) aabbPalette;
    }

    public ClPackedResourcePalette<PackedQuadModel> getQuadPalette() {
        assert quadPalette instanceof ClPackedResourcePalette;
        return (ClPackedResourcePalette<PackedQuadModel>) quadPalette;
    }

    public ClPackedResourcePalette<PackedTriangleModel> getTrigPalette() {
        assert trigPalette instanceof ClPackedResourcePalette;
        return (ClPackedResourcePalette<PackedTriangleModel>) trigPalette;
    }

    public ClIntBuffer getWorldBvh() {
        return clWorldBvh.apply(this.worldBvh);
    }

    public ClIntBuffer getActorBvh() {
        return clActorBvh.apply(this.actorBvh);
    }

    public ClSky getSky() {
        assert clSky != null;
        return clSky;
    }

    public ClIntBuffer getSun() {
        return clPackedSun.apply(packedSun);
    }

    public ClFloatBuffer getFogData() {
        return fogDataBuffer;
    }

    public ClFloatBuffer getWaterConfig() {
        return waterConfigBuffer;
    }

    public ClFloatBuffer getRenderConfig() {
        return renderConfigBuffer;
    }

    public ClIntBuffer getCloudData() {
        return cloudDataBuffer;
    }

    public ClFloatBuffer getWaterNormalMap() {
        return waterNormalMapBuffer;
    }

    public int getWaterNormalMapWidth() {
        return waterNormalMapW;
    }

    public ClIntBuffer getBiomeData() {
        return biomeDataBuffer;
    }

    public int getBiomeDataSize() {
        return biomeDataSize;
    }

    public int getBiomeYLevels() {
        return biomeYLevels;
    }

    public int getResetGeneration() {
        return resetGeneration.get();
    }

    public ClIntBuffer getChunkBitmap() {
        return chunkBitmapBuffer;
    }

    public int getChunkBitmapSize() {
        return chunkBitmapSize;
    }
}
