#ifndef NCR_CONFIG_H
#define NCR_CONFIG_H

// Shared defaults for C++, CUDA and Slang. ncr.sh can override runtime/startup
// options without rebuilding C++/CUDA; see docs/usage/ncr-configuration.md.
// NUM_CLUSTERS, OUTPUT_DIM and USE_FP16 remain build-time layout contracts.

// Sampling. Train/render ray counts are selected at runtime by the pass.
#define NCR_NUM_SPEC_RAYS_TRAIN 8
#define NCR_NUM_SPEC_RAYS_RENDER 32
#define NCR_NUM_KMEANS_ITERS_TRAIN 10
#define NCR_NUM_KMEANS_ITERS_RENDER 3
#define NCR_NUM_CLUSTERS 4
#define NCR_NUM_RHS_INIT 8
#define NCR_BATCH_SIZE_INIT (1u << 15)
// Training samples a frame where they come from the screen and the pool (trainSampling; every one a
// glossy sample, where the walks' 32,768 gave 2,155 to 15,939).
#define NCR_TRAIN_POOL_BATCH_SIZE (1u << 13)
#define NCR_RS_RR_PROB 0.4f
#define NCR_SPECULAR_ROUGHNESS_THRESHOLD 0.5f

// Render-path spatiotemporal cluster reuse (default of the "enableTemporalSpecReuse"
// property and the UI "Enable" box). 0 = per-frame K-Means cone trace.
#define NCR_ENABLE_CLUSTER_REUSE 1

// Mirror Albedo on that path: one mirror ray per 2x2 pixel block ("mirrorAlbedoHalfRes"),
// 0 = one per specular pixel. Training samples always trace their own.
#define NCR_MIRROR_ALBEDO_HALF_RES 1

// Serialized VCD action IDs, shared by the UI and both screen trace paths.
#define NCR_VCD_CLEAR 1u
#define NCR_VCD_SHORTEN 2u
#define NCR_VCD_UNLOCK 3u
#define NCR_VCD_ADJUST_THRESHOLDS 4u

// Primary hash grid. Startup options; changing these creates a new model.
#define NCR_N_LEVELS 6
#define NCR_N_FEATURES_PER_LEVEL 2
#define NCR_LOG2_HASHMAP_SIZE 18
#define NCR_BASE_RESOLUTION 32
#define NCR_PER_LEVEL_SCALE 2.0f

// Cluster hash grid. Startup options; changing these creates a new model.
#define NCR_N_LEVELS_SPEC 6
#define NCR_N_FEATURES_PER_LEVEL_SPEC 4
#define NCR_LOG2_HASHMAP_SIZE_SPEC 18
#define NCR_BASE_RESOLUTION_SPEC 16
#define NCR_PER_LEVEL_SCALE_SPEC 2.0f
#define NCR_INTERP_RATIO 1.0f
// 1: divide the cluster query radius by the longest scene-bbox axis, so it is in
// the same normalized units as clsPos and the grid's 1/resolution level scales.
// 0: legacy world-space radius (level choice then depends on the scene's size).
#define NCR_NORMALIZE_CLS_SCALE 1

// Fused MLP. Stored output is RGBA; the fused network pads internally to 16.
#define NCR_DIFF_N_NEURONS 64
#define NCR_DIFF_N_HIDDEN_LAYERS 3
#define NCR_SPEC_N_NEURONS 64
#define NCR_SPEC_N_HIDDEN_LAYERS 3
#define NCR_OUTPUT_DIM 4
#define NCR_USE_FP16 1

// Model initialization (startup overrides; diagnostics run once, before training).
#define NCR_INIT_SEED 1337u
#define NCR_INIT_GRID_SCALE 1e-3f
#define NCR_INIT_DIAGNOSTICS 1

// Optimizer. With the training schedule on (NeuralRadiosity::updateTrainSchedule),
// LR and EMA decay move between the hot values (start, scene change, camera motion)
// and the cold values (steady state); with it off the hot values are used throughout.
#define NCR_ADAM_LR 5e-3f          // hot (also the initial value)
#define NCR_EMA_DECAY 0.95f        // hot (also the initial value)
#define NCR_ADAM_LR_COLD 2.5e-3f   // steady state
#define NCR_EMA_DECAY_COLD 0.99f   // steady state

// Online training schedule defaults. All are exposed by ncr.sh.
#define NCR_TRAIN_CAMERA_HEAT 0.3f
#define NCR_TRAIN_LIGHT_MOTION_HEAT 0.5f
#define NCR_TRAIN_OBJECT_MOTION_HEAT 0.1f
#define NCR_TRAIN_SCENE_HEAT 1.0f
#define NCR_TRAIN_INITIAL_HOT_FRAMES 600
#define NCR_TRAIN_HOLD_FRAMES 30
#define NCR_TRAIN_COOL_FRAMES 300.f

#endif
