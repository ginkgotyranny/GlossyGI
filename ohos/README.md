# NCR on OpenHarmony / HarmonyOS

Work in progress on the branch `ohos-port`: running the NeuralRadiosity (NCR) pipeline on a HarmonyOS
phone, with the two MLPs inferred and trained on the NPU in real time. The reference for the platform
side is the finished OpenHarmony port of Device MRRC (a separate repository, not part of this one).

Falcor and CUDA / tiny-cuda-nn do not exist on the phone, so the port is a new native runtime that
reuses NCR's algorithm, its shader logic and its checkpoints.

## Where each part of the network runs

| Part | Parameters | Runs on | Why |
|---|---|---|---|
| DiffNet, SpecNet (inference; forward + backward for training) | 11,264 + 13,312 | NPU, through NNRt on the HiAI Foundation device | bias-free MLPs of 1x1 convolutions, all channel counts multiples of 16 |
| Primary and cluster hash grids (lookup, gradient scatter, Adam + EMA) | 7,051,018 | GPU compute | gather / scatter by hashed index, not a matrix operation |
| Adam + EMA of the MLP weights | | CPU, float32 | tiny, and keeps tiny-cuda-nn's float32 master weights |

The MLP sizes are those of `NCRConfig.h`, the desktop's one source: since 2026-11-18 both networks
have three hidden layers of 64 (before, SpecNet had four: 17,408 weights; the numbers of 2026-11-13
below were measured with that). Nothing in the port fixes them: the Python side reads them from the
header (`ohos/npu/ncr_config.py`), the runtime from the checkpoint a bake carries. After a change
there, export the models again and bake again (see "After a change of `NCRConfig.h`"). On the NPU the
smaller SpecNet costs what the larger one did (probe, 2026-11-18: inference 256x256 2.1 ms; training
graph 2,048 / 8,192 / 16,384 samples 4.6 / 11.3 / 20.6 ms; all one NPU partition), and the reference
model with it passes the same 27 checks against the CUDA implementation (`verify_tcnn.py`).

The grid lookup writes the encoding channels of the network input, as the CUDA kernels in
`Source/RenderPasses/NeuralRadiosity/Model/HashGrid*.cu` do, and the training graph returns the gradient
of those channels for the scatter. Network tensors are channel-planar (NCHW): the NPU accepts no other
layout.

## Layout

```
ohos/npu/ncr_config.py         the MLP sizes, read from Source/RenderPasses/NeuralRadiosity/NCRConfig.h
ohos/npu/ncr_npu_graphs.py     the two MLPs as NPU graphs (PyTorch): inference, and training with hand-written gradients
ohos/npu/ncr_reference.py      the rest of the model in numpy: checkpoint format, input layout, grid lookup and scatter, Adam + EMA
ohos/npu/verify_tcnn.py        the reference model against data dumped from the CUDA implementation, piece by piece
ohos/npu/train_loop_check.py   convergence of the NPU-style training loop against exact training
ohos/npu/export_models.py      gradient check vs autograd, ONNX, test vectors, .om / .omc conversion (WSL)
ohos/probes/npu_mlp/           on-device probe: load a model through NNRt, check the outputs, time RunSync
ohos/probes/gpu/               on-device probe: hash grids in compute, ray query throughput, shader features, baked pipelines
ohos/replay/ncr_runtime.*      the runtime: runs the frames of a bake on any Vulkan device (PC and phone), rendering and
                               training, the MLPs on the NPU (phone) or on the CPU; shared by the replayer and the app
ohos/replay/ncr_replay.cpp     the replayer, the runtime's command-line front end (Windows: build_pc.bat; phone: run_device.sh)
ohos/replay/shaders/           the runtime's own compute shaders; compile_shaders.py is their one list
ohos/tools/spirv_info.py       capabilities and bindings of a SPIR-V module (and .layout files for the probe)
ohos/tools/bake_check.py       resolves every SPIR-V binding of a bake to the resource the bake recorded for it
ohos/tools/bake_pack.py        joins bake and SPIR-V into the index the replayer reads; repairs the SPIR-V (spirv_fix.py)
ohos/tools/replay_compare.py   a replay's images and buffers against Falcor's from the baked frame
ohos/tools/cluster_compare.py  the cluster-reuse state of a replay against Falcor's, per pixel, with a second replay as noise floor
ohos/tools/train_check.py      one training step of the replayer against the reference model, stage by stage, and against Falcor
ohos/tools/train_compare.py    N frames of training in the replayer against N frames of training in Falcor
ohos/tools/display_check.py    the image the runtime shows (tone mapped, 8-bit) against Falcor's ToneMapper output
ohos/tools/image_matrix.py     the same frame from several runs (Falcor on D3D12 or Vulkan, the runtime on the PC or the phone), pairwise
ohos/tools/bake_files.py       the files of a bake the runtime reads (what goes to the phone)
ohos/tools/bake_scene.py       one command from a scene to a packed bake: runs Falcor, then bake_pack.py; static and
                               anim variants, an animated scene with its track, --diffuse-gi baked for the bake
                               with the diffuse GI table; --all bakes every scene
ohos/tools/track_check.py      an animated bake's track against the scene of a later frame of another Falcor run
ohos/app/                      the HarmonyOS app (HAP): the runtime behind an XComponent, with the panel, scene
                               choice and touch camera; its own README.md
ohos/tools/raw_to_png.py       a dumped RGBA32F image as PNG
ohos/tools/png_stats.py        mean / saturation / difference of PNG frames, standard library only
ohos/_build/                   generated files (git-ignored)
```

## Running the probes

Needs DevEco Studio (OpenHarmony NDK and `hdc`), a phone connected over `hdc`, Git Bash, and for the NPU
models a Python with torch and onnx plus the two converters in WSL (`omg` of the HiAI DDK tools, `atc` of
the CANN toolkit; `HIAI_OMG` overrides the `omg` path).

```bash
python ohos/npu/export_models.py --om --omc     # ONNX + test vectors + .om + Kirin9050 .omc into ohos/_build/npu_models
bash ohos/probes/npu_mlp/run.sh                 # every model on the phone: load, numerical check, timing
bash ohos/probes/gpu/run.sh                     # hash grids, ray query, shader features
```

Both probes are plain executables run from a shell on the phone (`/data/local/tmp`), so neither needs a
HAP. Results land in `ohos/_build/{npu,gpu}_probe/results.txt`.

## Probe results

HUAWEI Mate 90 Pro Max (Kirin 9050 Pro, Maleoon 955, HarmonyOS 7.1 / API 26, HiAI Foundation
111.636.120.010), 2026-11-13. Times are medians of 30 runs (NPU) or the best of three submissions (GPU).

### NPU (portable `.om`, compiled on the phone)

| Graph | Samples | Time | Notes |
|---|---|---|---|
| DiffNet inference, 256x256 | 65,536 | 1.6 ms | whole graph on the NPU; output L2 error 6e-4 vs float32 |
| SpecNet inference, 256x256 | 65,536 | 1.9 ms | same |
| DiffNet inference, 512x512 | 262,144 | 7.7 ms | |
| SpecNet inference, 512x512 | 262,144 | 9.4 ms | about 480 G multiply-adds per second |
| SpecNet inference, 65536x1 | 65,536 | 33 ms | the NPU refuses these convolutions: batches must be 2-D tiles |
| DiffNet training graph | 4,096 | 6.1 ms | whole graph on the NPU; gradient L2 error 1e-2 vs float32 |
| SpecNet training graph | 2,048 / 4,096 / 8,192 / 16,384 | 5.1 / 7.7 / 11.6 / 20.6 ms | same |

- Every inference and training graph is one NPU partition, except where noted. The training graph
  returns the weight gradients and the gradient of the network input.
- ReLU derivative: `a / (a + 1e-4)` and the clip form stay on the NPU (same time); `Sign` is refused
  and falls back to the CPU (20 ms). Neither NPU form is an exact step: activations close to zero get
  a partial mask, about 2% L2 error in the gradients against autograd.
- 16 output channels cost the same as 4.
- The precompiled `.omc` loads in 25-85 ms instead of 300-650 ms but runs up to 40% slower than the `.om`
  here.

### GPU (Slang compute shaders compiled to SPIR-V by Falcor's `slangc`)

| Test | Size | Time | Check |
|---|---|---|---|
| Primary grid lookup | 65,536 / 262,144 samples | 4.3 / 16.7 ms | equals the CPU reference (fp16 rounding) |
| Cluster grid lookup | 65,536 / 131,072 samples x 4 clusters | 6.5 / 12.6 ms | same |
| Primary grid gradient scatter (integer atomics) | 8,192 / 32,768 / 65,536 samples | 3.1 / 12.0 / 24.1 ms | exact, no lost update |
| Adam + EMA pass, primary / cluster grid | 2,693,314 / 4,357,704 parameters | 2.6-4.5 / 3.9-4.5 ms | equals the CPU formula |
| Ray query, incoherent rays | 640x360 x 1 / 8 / 32 rays | 5.4 / 42 / 166 ms (44 M rays/s) | every ray hits the closed box |
| Ray query, rays in a cone | 640x360 x 1 / 8 / 32 rays | 3.1 / 22 / 87 ms (85 M rays/s) | same |
| Subgroup sum, groupshared memory | 32 threads per group | | correct; one subgroup holds the whole group |

Driver facts: Vulkan 1.4, `shaderInt64 = 0` (a shader with any 64-bit integer cannot be compiled:
"Unsupported capability (11)"), `shaderInt16`, `shaderFloat16` and 16-bit storage present, subgroup size
32 with arithmetic in compute, ray query and acceleration structures present, `VK_OHOS_external_memory`
present.

### What follows from them

- The NPU is not the limit. At 640x360 with a bathroom-like split (93k diffuse, 130k specular samples) the
  render inference is about 7.5 ms, the 65,536 diffuse queries of a training step 1.7 ms, and the two
  training graphs at 4,096 samples each 14 ms.
- Variable-length batches are run as fixed 2-D tiles (for example 256x256), one `RunSync` per tile.
- The GPU is the limit. Grid lookups for the same frame cost about 27 ms, and 32 cone rays per specular
  sample about 50 ms; the per-frame K-Means cone trace is out of reach, the cluster-reuse path
  (`ConeTraceScreen`) is the one to run (it does since 2026-11-18, see "The cluster-reuse render path").
- Falcor shader modules that use 64-bit integers have to be replaced.

## The reference model and its parity with the CUDA implementation

`ncr_reference.py` and `ncr_npu_graphs.py` together are NRModel without tiny-cuda-nn; the phone runtime
is written against them. They are checked against the CUDA implementation itself:

```bat
set NCR_DUMP_DIR=<dir> & set NCR_DUMP_STEP=300
set NCR_SMOKE_SCENE=media/scenes/bathroom/scene-v4.pyscene & set NCR_SMOKE_FRAMES=305
build\windows-vs2022\bin\Release\Mogwai.exe --headless --script scripts/ncr_smoke.py
python ohos/npu/verify_tcnn.py <dir>
python ohos/npu/train_loop_check.py <dir>
python ohos/npu/export_models.py --real <dir> --only ncr_real --om && bash ohos/probes/npu_mlp/run.sh --kind om ncr_real
```

With `NCR_DUMP_DIR` set, `NRModel` writes what one training step read and produced (inputs, targets,
outputs, every gradient, the optimizers' moments, checkpoints before and after) and the next render
inference. Without the variable the code path is untouched.

Result on bathroom, training step 300 (18,356 diffuse and 14,411 specular samples), 2026-11-13: all 27
checks pass.

| Quantity recomputed from the inputs of its stage | L2 error against CUDA |
|---|---|
| Primary and cluster encodings (EMA and training grids) | 2e-4 (fp16 rounding) |
| DiffNet / SpecNet outputs, inference and training | 5e-4 |
| Loss gradient | 2e-4 |
| MLP weight gradients, gradient of the encodings | 4e-3 to 2e-2 (tiny-cuda-nn computes them in fp16) |
| Grid gradients after the scatter | 7e-4 to 1e-3 |
| Change of the float32 master weights, all four optimizers | 2e-5 |
| EMA weights, all four optimizers | 5e-5 to 7e-5 |

The same inputs and weights on the phone's NPU: inference L2 error 6e-4 against the float32 graph (outputs
up to 20), training gradients 3e-3 to 2e-2. Training SpecNet's MLP from scratch on that batch, the loss
falls alike with exact gradients, with the NPU graph's fp16 inputs and outputs, and with 2% noise on top
(0.089 / 0.087 / 0.087 after 400 steps, from 12.6).

What the comparison established about the model, beyond what its source suggests:

- **Grid indexing is dense modulo the level size on every level.** The prime hash in `HashGrid*.cu` is
  never selected: its test compares the level size, already clamped to the table size, with the table
  size. Checkpoints are trained with the modulo indexing, so the port reproduces it.
- **Positions leave the unit cube** (cluster positions range from about -2 to 3). CUDA's float-to-unsigned
  conversion saturates at 0 and the trilinear weights then extrapolate; the shaders clamp explicitly,
  because SPIR-V leaves that conversion undefined.
- **Adam treats grids and MLPs differently.** A grid entry with an exactly zero gradient is skipped and has
  its own step count for the bias correction; every MLP weight is updated each step, with an L2 term of
  1e-8. The EMA runs over all entries, on the fp16 training weights, with tiny-cuda-nn's debiasing.
- **Small grid gradients matter**, since Adam moves an entry by about the learning rate whatever the
  magnitude of its gradient. The GPU sums gradients as integers in units of 2^-24 (the smallest fp16
  value); a coarser unit would drop 7-15% of the entries a step touches.
- **A batch is padded to a multiple of 256 rows for the MLP.** Until the stage 4 snapshots the padding
  took part and the loss was normalised by the padded count; since then (`Model/TrainingBatch.h`) the
  padded rows are cleared, have no gradient, and the loss is normalised by the samples of the batch.
  The runtime does the same (2026-11-26).
- **SquarePlus needs care in fp16**: `(10 z)^2` overflows from z = 25.6 on. The graphs take the root as
  `64 * sqrt((q / 64)^2 + 4 / 64^2)`, good up to z = 1638.

## Rendering on the phone: Falcor bakes, the phone replays

NCR's shaders lean on Falcor's shader library (materials, emissive light sampling, inline ray tracing,
the scene's GPU data). Instead of rewriting that for the phone, Falcor is used as the offline compiler:

```bat
set NCR_BAKE_DIR=<dir> & set NCR_BAKE_FRAME=5
set NCR_SMOKE_SCENE=media/scenes/bathroom/scene-v4.pyscene & set NCR_SMOKE_FRAMES=8
build\windows-vs2022\bin\Release\Mogwai.exe --headless --device-type vulkan --script scripts/ncr_smoke.py
python ohos/tools/spirv_info.py --summary <dir>/spirv/*.spv
NCR_BAKE_SPIRV=<dir>/spirv bash ohos/probes/gpu/run.sh pipelines
```

With `NCR_BAKE_DIR` set, the NeuralRadiosity pass (`BakeExport.cpp`) writes, at frame `NCR_BAKE_FRAME`:

- `spirv/<Pass>.spv`: each of its compute passes exactly as Falcor compiled it for the loaded scene and
  the current settings. The modules carry their bindings by shader path (`gScene.geometryInstances`,
  `gScene.materials.materialTextures`, ...).
- `data/`: the contents of every buffer and texture those passes have bound (geometry, materials, lights,
  textures; and the pass's own buffers and images as they are at the end of the frame, which are the
  reference results), every sampler, and the uniform block of every parameter block.
- `bake.txt`: the index. The frame is recorded as it executes: every call of a compute pass in order,
  with its dispatch size, what was bound at each shader path and its uniform block as it was then (a
  pass such as ConeTrace or CompactBatch runs several times per frame, on different ray batches), and
  between the calls the steps Falcor does on the host: clearing the counts, the prefix sums, network
  inference, the training step, and for the cluster-reuse render path reading the specular count
  back and copying the G-buffer for the next frame. Besides: the byte offset of every uniform member, so the replayer can
  set per-frame values by name; the ray batches by role; and per geometry instance what is needed to
  rebuild the acceleration structures the way Falcor lays them out (`InstanceID() + GeometryIndex()` is
  the global instance index).

`python ohos/tools/bake_check.py <dir>` joins the two: every binding of every module must resolve to a
baked resource. It does for cornell-box and for bathroom (852 geometry instances, 9 material textures,
70 buffers; 232 MB with the reference data), 2026-11-13.

Result on the phone, bathroom scene, 2026-11-13: **all 15 passes create compute pipelines on the
Maleoon 955** (FirstSmoothPass, CompactPass, ConeTrace, SpecPrimary, ClusterReproject, ConeTraceScreen,
ClusterSpatialReuse, ResolvePass, PostFilterPass, PostFXAAPass, RandomSmooth, SampleRHS, CompactBatch,
ResolveBatch, ResolveRHS). Creation takes 6 ms to 3.0 s per pass (ConeTraceScreen 3.0 s, SampleRHS 2.3 s),
7.2 s in total: a pipeline cache is needed for start-up.

One change to Falcor's shader library made that possible. The modules need Int16, Float16, 16-bit storage,
ray query, the ray tracing capability, storage images without format and, in ConeTrace, subgroup
arithmetic: all present on the phone. They also needed Int64, which is not: Falcor's default sample
generator seeds itself with SplitMix64. `Utils/Sampling/Pseudorandom/SplitMix64.slang` now has a variant
that computes the same sequence with 32-bit arithmetic (`FALCOR_SPLITMIX64_32BIT=1`, checked against
64-bit arithmetic on 400,000 draws); the NeuralRadiosity pass defines it, so the desktop and the phone
run the same code. The default is unchanged for every other pass.

### The runtime and the replayer

The runtime (`ohos/replay/ncr_runtime.h`, class `Runtime`) loads a packed bake and executes the recorded
frame again and again, without Falcor; the replayer (`ncr_replay.cpp`) is its command-line front end, the
app (`ohos/app`) its other user. It creates the
buffers, textures and samplers of the bake, rebuilds the acceleration structures, creates a compute
pipeline per baked module and descriptor sets per recorded call, then runs the calls in order and does
the host steps between them itself. For a frame in render mode that is FirstSmoothPass, the prefix sums,
CompactPass, the specular cone clusters (ClusterReproject, ConeTraceScreen, ClusterSpatialReuse with
cluster reuse, which is the desktop's default now; ConeTrace and SpecPrimary without), the networks,
ResolvePass, PostFilterPass, PostFXAAPass. The same
source builds for Windows and for OpenHarmony. `--per-pass` submits every call on its own and prints
its time.

The networks run the way they will in the app (`--networks`):

- `tiles` (default): a GPU pass of the replayer looks up the hash grids and lays the samples out as the
  NPU reads them, channel-planar tiles of 65,536 samples (`shaders/EncodeInputs`); the MLPs run on the
  tiles; a second pass writes the outputs back as the rows ResolvePass reads (`shaders/DecodeOutputs`).
  Here the MLPs run on the CPU, standing in for the NPU.
- `npu` (OpenHarmony): the same with the MLPs on the NPU through NNRt (`replay_nnrt.h`). The tiles are
  memory the GPU and the NPU share: an `OH_NativeBuffer` imported into Vulkan as a storage buffer
  (`VK_OHOS_external_memory`, `Device::makeSharedBuffer`) and given to NNRt by its file descriptor, one
  tensor per tile at its offset in the buffer (`OH_NNTensor_CreateWithFd`). `--copy-tiles` keeps the
  tiles in ordinary memory and copies them to and from tensors NNRt owns: the results are the same to
  the bit, the frame is 216 ms longer.
- `rows`: the float32 reference on the CPU, lookups included (`replay_nn.h`).

The prefix sums between the passes (mask to compacted index, and the count) are a compute pass of the
replayer as well (`shaders/PrefixSum`), so a frame only waits for the host where the networks run.
`--cpu-prefix-sum` does them on the CPU instead. Training is described below.

The model a replay starts from (second argument) is `bake`, the model as it was at the start of the
baked frame (the bake's `before.ckpt` and `before_working.bin`), or a checkpoint path, loaded the way
Falcor's `loadModelPath` loads one. The replayer also writes `display.bin`, the final image as it is
shown: the runtime's `Display` pass (`shaders/Display`) does what the project's graphs do after the
pass, Falcor's ToneMapper with their settings (ACES, no auto exposure, clamp) and sRGB encoding into
8 bits. `ohos/tools/display_check.py` compares it with the PNG Falcor captured of the same frame:
59.9-61.5 dB, 0.003% (PC) and 0.03% (phone) of the pixels differ by more than one step.

```bat
python ohos/tools/bake_pack.py <bake dir>
ohos\replay\build_pc.bat
ohos\_build\replay\ncr_replay.exe <bake dir> bake <out dir>
python ohos/tools/replay_compare.py <bake dir> <out dir>
python ohos/tools/display_check.py <out dir>/display.bin <bake dir>/frames/smoke.ToneMapper.dst.1.png
python ohos/npu/export_models.py --only inf_256x256 --only _train_ --om   # the NPU models, for --networks npu
bash ohos/replay/run_device.sh <bake dir> bake --networks npu             # the same on the phone
python ohos/tools/replay_compare.py <bake dir> ohos/_build/replay/device_out
```

The bake keeps, as reference, every image and ray-batch buffer as Falcor left it at the end of the baked
frame; the replayer writes the same resources after replaying that frame.

Results, bathroom at 640x360 in render mode with a 300-step checkpoint (92,764 diffuse and 130,423
specular samples), 2026-11-13:

| | PC (the GPU Falcor ran on) | Phone (Maleoon 955) |
|---|---|---|
| Diffuse / specular masks, compacted indices, counts | identical | identical |
| Hit records (same triangle) | 100% of the pixels | 99.998% |
| Position, direction, normal, albedo, roughness (mean difference / mean value) | identical | 1e-6 to 1e-4 |
| Network inputs after cone trace and encodings (same measure) | 1e-4 | 2e-4 |
| Network outputs, CPU float32 against tiny-cuda-nn fp16 (same measure) | 5e-4 | 5e-4 |
| Final image against Falcor, networks on the CPU (rows / tiles) | 74.7 / 74.6 dB PSNR | 61.6 / 61.6 dB PSNR |
| Final image against Falcor, MLPs on the NPU | | 61.3 dB PSNR |

GPU time of that frame on the phone: FirstSmoothPass 2.2-2.9 ms; CompactPass + ConeTrace (32 rays for each
of 130,423 samples, K-Means) + SpecPrimary 68-78 ms; ResolvePass + PostFilterPass + PostFXAAPass 6.5-6.9 ms.
Acceleration structures (591,288 triangles) build in 22-31 ms, the 15 pipelines in 3.5-3.9 s.

The networks of that frame on the phone with `--networks npu`: grid lookups into tiles on the GPU 15-21 ms;
the MLPs 17-19 ms inside `RunSync` for two SpecNet and two DiffNet tiles (the first runs after loading;
the probe measured 1.6-1.9 ms per tile in steady state) plus 10-28 ms copying tiles in and out, which
zero-copy buffers remove; outputs back to rows about 3 ms. The whole frame, first run, about 120 ms.
The prefix sums ran on the CPU in that measurement (1.5 ms on a local copy of the buffer; 82 ms when walking the shared
buffer directly).

### The cluster-reuse render path

With `enableTemporalSpecReuse` (the default of the current `NCRConfig.h`) the render path does not
trace 32 rays per specular pixel and cluster them every frame. It keeps a mixture of four depth
modes per pixel from frame to frame and updates it with one to four rays (`NeuralRadiosity::clusterReuse`).
The three passes are Falcor's baked SPIR-V like the others; what is new for the runtime is state
that outlives a frame, and it keeps that state the way the pass does:

| What | In Falcor | In the runtime |
|---|---|---|
| The specular count the passes are dispatched for | `submit(true)` and a readback before the three passes | host step `readcounts render`: submit, wait, read `counts` |
| History and lock state, two buffers each, swapping roles every frame | `mClusterHistoryWriteIdx ^= 1` and rebinding | the bake names the pairs (`named cluster.history0/1`, `cluster.lockState0/1`); each call that binds them has a second group of descriptor sets with the pair swapped, used in every other frame the passes run |
| Previous frame's position, direction, normal, roughness and specular mask | `savePrevGBuffer` at the end of `render()` | host step `saveprev`: four image copies and a buffer copy (two since the stage4-ver5 snapshot, where ResolvePass writes the position and roughness itself) |
| `historyValid` | false until the passes have run once after a clear | the same, from the second frame on (the baked frame keeps Falcor's value) |
| The previous frame's camera (`prevViewProjMatNoJitter`), which ClusterReproject reprojects with and compares to tell a moving camera | Falcor's `Camera` | at the start of a frame the last frame's matrices become the `prev*` members of the scene's block, whether the camera came from the bake, a track sample or the caller |
| "Clear History" | `clearRenderTemporalHistory` | `Runtime::clearHistory()` (the app's button) |

A replay starts with the history empty, as Falcor's frame 0 does; the bake's copies of those buffers
are Falcor's state after the baked frame, the reference. A training batch still goes through
ConeTrace's K-Means, as on the desktop.

Results, bathroom at 640x360, online training from a fresh model (frame 0 baked), 2026-11-18. The
history depends on the geometry and the ray seeds only, not on the networks, so the same GPU must
reproduce it exactly:

| | PC (the GPU Falcor ran on) | Phone (Maleoon 955), MLPs on the NPU |
|---|---|---|
| Frame 0: history written by the frame, specular mask copy | identical to the byte | 0.16% of the history's bytes differ (other hit distances in their last places) |
| Frame 0: network inputs of the 130,423 specular pixels / final image | identical / 82.7 dB | / 64.7 dB |
| 31 frames against Falcor's frame 30 (a second bake): both history buffers, both lock states | identical to the byte | 2.8% of the history's bytes differ |
| the same, final image / weight updates (cosine) / schedule state | 54.4 dB / 0.997-0.9999 / equal | 50.5 dB / 0.995-0.9999 / equal |
| Animated scene (bathroom anim: camera path, moving objects), 61 frames stepping one track sample per frame, against Falcor's frame 60 | G-buffer equal, both history buffers and lock states identical to the byte; image 46.0 dB, weight updates 0.980-0.9996 | |

Time of the three passes on the phone, the same scene (130,423 specular pixels): 50 ms while the
pixels still accumulate (the first 30 frames or so: up to four rays each), then 21.6 ms once they
are locked (frame 90: ClusterReproject 1.1, ConeTraceScreen 6.0, ClusterSpatialReuse 14.5), against
about 60 ms for ConeTrace and SpecPrimary with 32 rays. The render part of that frame is 63 ms
(G-buffer 2.3, prefix sums and compaction 5.6, clusters 21.6, grid lookups 14.9, four NPU tiles 10.6,
resolve and filters 7.2, the copies 1.0) where it was 106 ms; the whole frame with the desktop's
training sizes 268 ms (289 ms on average over 90 frames) where it was 316 ms.

In the app, the same day: all fourteen bakes made again with the new preset and pushed (2,112 MB);
bathroom static, frame 60: `display.bin`, `trained.ckpt` and `schedule.txt` identical to the byte to
`ncr_replay --networks npu --frames 60` on the phone; bathroom anim with the camera on its path runs
at about 270 ms a frame. The panel says which render path the bake holds and has *Clear History*. A
bake of the earlier preset still on the phone is refused with the reason (the models in the HAP have
another number of layers than its checkpoint), as is a saved model of another size.

Not exercised: a baked frame without any specular pixel (the two passes are then recorded with zero
items and skipped until a frame has some); none of the nine scenes has such a first frame.

#### Since the stage 4 snapshots (ver2, ver3, ver4): what the path gained, and what follows it here

The desktop synced three snapshots between 2026-11-20 and 2026-11-26 (`CLAUDE.md` lists what each
changed). The shaders reach the phone through the bake as before. What the pass does on the host for
them is new, and the runtime does the same since 2026-11-26:

| What | In Falcor | In the runtime |
|---|---|---|
| The visibility check's recovery countdown, per pixel | a third ping-pong pair, `mpVCDRecovery` | named by the bake (`cluster.vcdRecovery0/1`), swapped with the other pairs, cleared with the history |
| The frequency check's counters, per pixel | `mpClusterFrequencyCounts`, kept across frames, not cleared by *Clear History* | `cluster.frequencyCounts`: starts empty, never cleared |
| The ray budget's counters | `mpFarValidationStats`, cleared before every ConeTraceScreen | host step `clearstats` |
| The visibility window clock, the frequency countdown (200 frames after geometry moved under a still camera, the first 12 a survey), the far-weight limit's fade | counted in `execute()`, given to ConeTraceScreen and ClusterSpatialReuse as uniforms | `ClusterClock` (`ncr_runtime.h`), a line-by-line port; the bake records the values after its frame, the runtime counts on. Geometry motion comes from the track's events, camera motion from comparing the camera's matrix with the previous frame's, as in Falcor |
| The frame after an animation stops | Falcor's animation controller still reports moved geometry once (it updates the previous-frame matrices) | the same one extra frame, for the clock and for the training schedule |
| Loss normalisation | by the samples of the batch (`Model/TrainingBatch.h`) | the same |
| Training schedule | only a target above the heat raises it and sets the hold; `trainWarmupFrames` is `trainInitialHotFrames` | the same (setting `trainInitialHotFrames`, panel *Initial hot frames*; `train.initialHotFrames` in the bake) |

**The history is no longer reproducible to the byte, on any GPU.** ConeTraceScreen hands its rays out
from a per-frame budget (at most N + N/2 for N specular pixels) with atomic counters, so which pixel
gets a ray when the budget is short depends on the order the GPU's threads arrive in. Two replays of
one frame on the same GPU differ in about 1% of the history's bytes, and two runs of 31 frames in
20-30% of the pixels' entries; Falcor against Falcor would do the same. The comparison is therefore
statistical (`cluster_compare.py`): a replay should differ from Falcor about as much as from a second
replay, and what does not depend on the budget's order must still be equal.

Checked on the PC (the GPU Falcor ran on, MLPs on the CPU), bathroom at 640x360, online training from a
fresh model, `randomTrainDir` off, 2026-11-26; each replay run twice:

| | Static, 31 frames against Falcor's frame 30 | Animated on the camera path, 61 frames against frame 60 | Animated, camera fixed, the animation stopped at frame 20 (`--set-at 20 animate=0`; Falcor: `NCR_SMOKE_FREEZE_AT=20`), 41 frames against frame 40 |
|---|---|---|---|
| Training schedule and the clock (visibility frame, frequency countdown, far-weight frames, moved-last-frame) | equal | equal (60, 0, 5, 1) | equal (40, 180, 0, 0) |
| Weight updates against Falcor's (cosine) | 0.992-0.9999 | 0.997-0.9999 | 0.9995-0.9998 |
| Final image against Falcor's | 45.7 dB | 47.3 dB | 44.3 dB |
| History entries differing from Falcor / between the two replays | 23.4% / 31.4% | 25.4% / 25.3% | 21.2% / 21.1% |
| Lock state, the same | 0.3-0.5% / 0.5-0.7% | 0.03% / 0.03-0.04% | 1.6% / 1.6% |
| Frequency counters, the same | all zero | all zero | 7.7% / 7.7% |
| Previous specular mask | equal | equal | equal |

Frame 0 alone: G-buffer, masks, counts and lock state equal to Falcor's, 1.3% of the history's bytes
differ (0.9% between two replays). `verify_tcnn.py` on a CUDA dump of the current desktop build
(bathroom, step 50): all checks pass with the loss normalised by the samples.

The recovery countdown needs a visibility change under locked pixels, which those runs do not have. A
longer one does: the same fixed-camera scene with the animation stopped at frame 100, 111 frames
against Falcor's frame 110. Schedule and clock equal (visibility frame 110, frequency countdown 190);
407-412 pixels are counting down in Falcor's two recovery buffers and 407-411 in the replay's, with
the same largest value (56 and 55 of 64); 0.001% of the pixels differ, against Falcor and between two
replays alike; history entries 17.0% / 16.6%, frequency counters 15.0% / 14.7%; image 45.9 dB.

On the phone (Maleoon 955, MLPs on the NPU), the same day:

| | |
|---|---|
| Pipelines | all 15 passes of the new bake are created (15.1 s the first time; ConeTraceScreen has grown), including the ray budget's subgroup operations and atomics |
| Static, 31 frames against Falcor's frame 30 | schedule and clock equal; weight updates 0.992-0.9995; image 42.4 dB; lock state 1.1-1.6% of the pixels differ, the recovery pair, frequency counters and previous mask equal |
| History entries differing from Falcor / between two runs on the phone | 52.9% / 3.2%. The phone repeats itself far better than the PC (its threads arrive in a steadier order); against Falcor the PC's own spread and the two GPUs' last-place differences in hit distances add up, as they did before the ray budget |
| Frame, bathroom static, desktop sample counts | 297-320 ms in the replayer over 31 frames; in the app 288 ms, of it the three cluster passes with the counter clear 17 ms once the pixels are locked (8 ms in the animated scene) |
| The app (new HAP, the fourteen scenes baked again and pushed, 2,124 MB), bathroom static, frame 60, against `ncr_replay --networks npu --frames 60` on the phone | `schedule.txt` identical (clock included); weights alike (cosine 1.0000 for all four); `display.bin` 56.7 dB, 95.8% of its bytes identical. Identity to the byte, the check until now, is gone with the history's |
| The app, bathroom animated on its camera path, 90 frames | no error in the log, 270-290 ms a frame, the picture as Falcor's |

The bright speckles on bathroom's floor in the first hundred-odd frames are in Falcor's own captures of
those frames as well.

#### Since the stage4-ver5 snapshot and the ray budget change: windows, the depth bank, the deferred training step

The desktop synced the snapshot of 2026-11-29 (`daf0200c`) and changed the ray budget on 2026-11-30
(`da508d63`: 8 training cone rays per sample, Mirror Albedo at half resolution); `CLAUDE.md` lists
both. The runtime follows since 2026-12-02. A bake made with that code has 16 passes (the new one is
`MirrorAlbedoHalf`), and the recorded frame has another shape:

```
RandomSmooth, SampleRHS, CompactBatch (rhs)
FirstSmoothPass, prefix sums (render)            <- the render's start, recorded inside the training part
infer rhs, ResolveBatch, CompactBatch (lhs), ConeTrace, SpecPrimary, ResolveRHS
CompactPass (first window), readcounts render
ClusterReproject, clearstats, ConeTraceScreen, MirrorAlbedoHalf
windows <capacity>
    ClusterSpatialReuse, train lhs, infer render 0 115200 0 0, ResolvePass              first window
    CompactPass, ClusterSpatialReuse, infer render 115200 15212 0 92775, ResolvePass    second window
endwindows
PostFilterPass, PostFXAAPass, saveprev
```

| What | In Falcor | In the runtime |
|---|---|---|
| The render batch goes through the networks in windows (two by default with the Rolling modes: half the pixels each) | `render()` loops CompactPass, ClusterSpatialReuse, inference and ResolvePass over `RenderIOWindow`s computed from the frame's counts | the bake marks the loop (`host windows <capacity>` ... `endwindows`, hooks in `render()`); the runtime runs its own loop for each frame's counts (`runWindows`) with the recorded calls as templates and sets their rows (`specBegin`, `specSize`, `diffBegin`, `diffSize`, `diffOffset`, `diffColorOffset`, `firstWindow`). The baked frame may have had one window and a later frame two: CompactPass's first call serves every window |
| One input and one output buffer for the render batch's rows and the RHS batch's | `RayBatchBuffer::IOLayout` (`RenderWindow`, `DiffuseRHS`), `shareWorkspaceWithRHS` | `Batch::ioLayout` / `ioChunks` from the bake's values; a window's diffuse rows start behind its padded specular rows (`diffInputOffset`, `diffOutputOffset`), the RHS rows at 0 |
| The online training step | on the Vulkan backend (the one that bakes) deferred into the render's first network sync: `train lhs` is recorded inside the first window, FirstSmoothPass and the render prefix sums before the RHS inference | the same order. Which part of the frame a step belongs to (for the Render and Train modes of the panel) no longer follows from its position: a step that works on the lhs or rhs batch is training, the rest is rendering (`isTrainStep`) |
| The fixed-direction depth bank of the Rolling modes, 48 bytes per pixel | `mpClusterMotionDepths`, kept across frames, updated in place, not cleared with the history | `cluster.motionDepths`: starts empty, never cleared. ClusterRolling's second bank is `cluster.previousFixedDepths` |
| Which buffers trade places every frame | Reuse modes: history, lock state, recovery countdown; ClusterRolling: the two depth banks and the lock state; nothing without reprojection | the same, from the bake's values `cluster.standalone` and `cluster.reprojection` (`Bake::load`) |
| The frame in which the camera stops | `mViewJustStopped` in `execute()`, given to ClusterReproject as `startFixedOnStop` when the mode's switches allow the takeover | `ClusterClock::viewJustStopped`; the bake records the switches' verdict (`cluster.startFixedOnStop`) and whether the camera moved in its frame |
| Mirror Albedo at half resolution | the pass `MirrorAlbedoHalf` after the cluster passes, only with Mirror Albedo on | its recorded call, skipped when the panel's *Mirror Albedo* is off |
| The previous frame's position and roughness | written by ResolvePass into one texture (`prevPosRoughness`) | nothing to do: `saveprev` copies direction, normal and mask only |

A bake made before 2026-12-02 still runs (no window marker: the frame is replayed as recorded), and
all fifteen bakes were made again anyway.

Checked on the PC (the GPU Falcor ran on, MLPs on the CPU), bathroom at 640x360, online training from a
fresh model, `randomTrainDir` off, the default mode `ClusterReuse+Rolling`, 2026-12-02; each replay run
twice (`ohos/_build/s5`):

| | Static, 31 frames against Falcor's frame 30 | Animated on the camera path, 61 frames against frame 60 | Animated, the clock stopped at frame 20 (camera and objects stop: `--set-at 20 animate=0`; Falcor: `NCR_SMOKE_FREEZE_AT=20`), 41 frames against frame 40 |
|---|---|---|---|
| Training schedule and the clock | equal | equal (60, 0, 5, 1) | equal (40, 180, 0, 0) |
| Weight updates against Falcor's (cosine) | 0.9997-1.0000 | 0.996-0.9999 | 0.999-0.9999 |
| Final image against Falcor's | 47.4 dB | 49.1 dB | 54.7 dB |
| History entries differing from Falcor / between the two replays | 15-24% / 12-19% | 18.1% / 19.4% | the current buffer: none / none (the other one, the display fit's scratch: 13.9% / 13.7%) |
| Lock state, the same | 0.9-1.4% / 0.6-0.9% | 0.02% / 0.03% | none / none |
| Depth bank and fill counters, the same | 14.8% / 11.6% | none / none | none / none |

Frame 0 alone: G-buffer, masks, counts and the network inputs of the last window equal to Falcor's,
image 60.0 dB, 0.9% of the history's bytes differ. (In the shared input buffer Falcor's CUDA side
writes the grid encodings into the rows' encoding slots, which the runtime leaves as they were;
`replay_compare.py` compares the last window's rows without those slots.) Once the camera has stopped
and the fixed-direction takeover has run, the state is reproducible again: every pixel draws one ray
of a fixed direction per frame, so the ray budget's order no longer matters.

The two other modes (`'clusterMode': 'ClusterReuse'` / `'ClusterRolling'` in the bake's properties),
static, 31 frames: schedule and clock equal; ClusterReuse 46.0 dB, history 26.9% from Falcor and
26.5% between two replays; ClusterRolling 59.0 dB, both depth banks, both lock states and the history
identical to the byte to Falcor's. The panel's modes on the new frame (Render only, Train only, Idle;
Mirror Albedo off) run on the PC.

On the phone (Maleoon 955, MLPs on the NPU), the same day:

| | |
|---|---|
| Pipelines | all 16 passes created (7.7 s the first time) |
| Static, 31 frames against Falcor's frame 30 | schedule and clock equal; weight updates 0.998-0.9997; image 45.1 dB (42.4 dB with the code before) |
| History entries differing from Falcor / between two runs on the phone | 31-46% / 2.2-3.7%; lock state 1.2-2.0% / 0.1-0.2%; depth bank 23.8% / 2.2% |
| Frame, bathroom static, desktop sample counts | 265 ms in the replayer over 31 frames (297-320 ms before: the training cone trace has 8 rays instead of 32); in the app 260-280 ms |
| Render mode with a 600-step checkpoint (no training) | 77 ms a frame |
| The app (new HAP, the fifteen bakes made again and pushed, 2,212 MB), bathroom static, frame 60, against `ncr_replay --networks npu --frames 60` on the phone | `schedule.txt` identical; weights alike (cosine 1.0000); `display.bin` 69.9 dB |

#### D3D12, Vulkan and the phone compared (2026-12-02)

The question was whether the three give the same picture with the current code. Two kinds of test,
all at 640x360 (`ohos/tools/image_matrix.py` on the 8-bit pictures; scripts and results in
`ohos/_build/s5`: `falcor_cmp.sh`, `phone_cmp.sh`, `cmp_table.py`).

**Frozen weights** (bathroom static, a 600-step checkpoint, Render mode, the picture after 31 frames,
so the cluster state is built by each side itself):

| | D3D12 | Vulkan | PC runtime |
|---|---|---|---|
| Vulkan | 51.9 dB | | |
| PC runtime (the baked Vulkan shaders, MLPs on the CPU) | 51.5 dB | 51.6 dB | |
| Phone (MLPs on the NPU) | 48.8 dB | 49.4 dB | 49.2 dB |

Mean brightness within 0.03% in every pair. Two runs of one backend are no closer than about 52-54 dB
(the ray budget). So with the same weights the three show the same picture.

**Online training with the project's defaults**, every scene from a fresh model, the picture after 300
frames (the phone: the app with its bake; animated scenes stepped 1/30 s per frame on all sides):

| Scene | Vulkan, two runs | D3D12, two runs | D3D12 against Vulkan | Phone against Vulkan | Phone against D3D12 | Brightness, phone / Vulkan | Phone, ms per frame |
|---|---|---|---|---|---|---|---|
| bathroom | 47.0 | 46.9 | 41.7 | 34.4 | 34.2 | 0.989 | 251 |
| bathroom2 (anim) | 48.9 | 47.9 | 41.4 | 40.7 | 40.7 | 1.000 | 252 |
| cornell-box | 48.2 | 47.2 | 44.8 | 41.9 | 42.3 | 0.999 | 216 |
| dining-room (anim) | 41.8 | 45.6 | 39.4 | 29.3 | 30.1 | 1.055 | 227 |
| kitchen | 45.2 | 45.1 | 41.2 | 31.1 | 31.2 | 0.985 | 228 |
| living-room | 46.2 | 45.8 | 43.2 | 43.1 | 42.5 | 1.002 | 251 |
| living-room-2 (anim) | 44.6 | 41.0 | 39.1 | 31.2 | 31.2 | 0.990 | 271 |
| sibenik (anim) | 45.2 | 43.9 | 42.2 | 38.1 | 38.1 | 0.995 | 241 |
| sponza (anim) | 41.4 | 42.1 | 34.0 | 33.9 | 35.7 | 0.997 | 249 |
| veach-ajar | 41.9 | 41.5 | 40.0 | 34.0 | 34.2 | 0.990 | 226 |

For scale: Vulkan against Vulkan with another `initSeed` is 30-33 dB (sponza 30.3, bathroom 32.5,
bathroom2 33.3, kitchen 32.9), with the brightness within 1%.

What the numbers mean:

- **Two runs of one backend** differ by chaos only: they draw the same training samples, and the
  ray budget's atomic counters and CUDA's atomic gradient sums change the rest.
- **D3D12 against Vulkan** is 2-8 dB below that, and well above two seeds. The reason is not the
  Vulkan-only deferred training step (Vulkan with `'mergeTrainRenderSync': False` equals Vulkan and
  differs from D3D12 as before) and not `randomTrainDir` (off on both: sponza 37.8 dB between the
  backends against 46 within one). The two backends draw **different training samples from the first
  step on**: a dump of step 1 (`NCR_DUMP_DIR`, same weights, same seeds) has 95% of the diffuse rows
  at other positions, with the same mean target (0.0901 against 0.0900). Why the samples differ
  was not traced: the same Slang source is compiled to DXIL for one backend and to SPIR-V for the
  other, and another order of the sampler's draws, or a rounding that flips one branch of
  RandomSmooth's walk, would do it. Checkpoints trained 300 steps on each backend and rendered on
  one show the same: 36 dB across the backends, 42-43 dB within one. It is another realisation of
  the same training, not a difference of brightness or of the picture's structure.
- **The phone** runs Vulkan's SPIR-V, so it starts from the same samples; what separates it is the
  GPU. Three scenes agree with Falcor about as D3D12 does (living-room, cornell-box, bathroom2:
  41-43 dB). The others are at the level of another seed. The cause that was tested: `randomTrainDir`
  (the default: a training sample gets a random direction, which is behind its surface for about 29%
  of the samples, and there the direct light depends on how a GPU treats an intersection 1e-4 from
  the ray's origin; "What the comparison showed about the desktop pipeline" above). dining-room, whose
  blinds throw their shadows on the table, shows it most: 61 animated frames from the same bake give
  the PC runtime 47.4 dB against Falcor and the phone 37.6 dB with diffuse weight updates at a cosine
  of 0.62-0.77; with `randomTrainDir` off the phone has 43.0 dB and 0.975-0.992. On the phone's
  picture the table is brighter and the stripes fainter. That setting is the desktop's and was left
  as it is on 2026-11-13.
- Before the ResolvePass change below (driver behaviour 4) cornell-box was at 32.2 dB and kitchen at
  24.4 dB on the phone: emitters next to diffuse surfaces came out black.

One bake of that day crashed Falcor in its first frame (veach-ajar static, exit 0xC0000005) while
four other Mogwai processes were using the GPU; alone it baked at once.

### Diffuse GI from the baked table (2026-12-05)

On the desktop the pass property `diffuseGI` = `baked` (`run.bat --diffuse-gi baked`, `CLAUDE.md`,
"Baked diffuse GI") replaces the diffuse network by a world-space table baked offline
(`bake_gi.bat <scene> [anim]`, the file `<scene file>.dgi`): rough pixels and the ends of the training
paths read it, and DiffNet is neither queried nor trained. The phone has the same choice since
2026-12-05, as a second bake of the scene file:

```bash
python ohos/tools/bake_scene.py bathroom static --diffuse-gi baked    # -> ohos/_build/scenes/bathroom/static-dgi
python ohos/tools/bake_scene.py --all                                 # every scene file, and again with its table where it has one
python ohos/app/tools/push_scenes.py
bash ohos/app/tools/deploy.sh --no-build --args "--scene=bathroom --diffuse-gi=baked"
```

A table is two buffers of 32-bit words (hash keys, six RGB9E5 values per slot) that Falcor binds to
the pass that reads it for the pixels (DiffuseLookup since 2026-12-07, see "The table's lookup
beside the networks" below; FirstSmoothPass without the rasterized G-buffer) and to SampleRHS, as a
member of their parameter blocks. The bake writes them like any
other bound buffer and their uniforms (origin, cell size, slot count) with the blocks, so the
runtime needs no code for the lookup: it runs in the baked SPIR-V. What the runtime does for it:

| What | In Falcor | In the runtime |
|---|---|---|
| No batch has diffuse rows | RandomSmooth, SampleRHS and FirstSmoothPass set no diffuse mask; `NRModel` skips a network without rows, in inference and in training, and takes no optimizer step for it | the bake says so (`value diffuseGI.baked 1`, with the table's size and cell); the batches then need no diffuse tiles, encode passes or training buffers, and a count of diffuse rows other than zero is an error (`readCounts`) |
| The table in memory | uploaded once | read from the bake's file straight into the buffer's memory (`Bake::createResources`; 113 to 368 MB) |
| Glossy bounces on training paths | `rhsGlossyBounces` defaults to 2 with the table (0 with the network) | the baked value; the panel's *RHS Glossy Bounces* changes it as before |
| Which variant runs | `--diffuse-gi nn\|baked` | a variant of its own, `<scene>/static-dgi` or `anim-dgi`, next to the bake with the network; the app's *Diffuse GI* row (network / baked) and `--diffuse-gi=baked` pick it; a model saved from it is `<scene>-<variant>-dgi.ckpt` |

Ten scene files have a table, so the phone has twenty-five bakes: the fifteen with the network and
`static-dgi` of bathroom, cornell-box, kitchen, living-room and veach-ajar, `anim-dgi` of bathroom2,
dining-room, living-room-2, sibenik and sponza (260 to 470 MB each on the phone, 3.7 GB together;
all twenty-five: 5.9 GB). In those five animated scenes only the camera moves: dining-room's sun and
sponza's Buddha were made to stand still on 2026-12-05 (`MovingSun` / `MovingBuddha = False` in their
scene files), because their tables hold the scene as it is at time 0; their bakes with the network
were made again as well, and their tracks now hold the camera alone.

One change to the desktop shaders came out of it. A path that leaves its loop still active without
having met a rough surface (mirror after mirror to the last bounce: 7 of 262,144 RHS paths in a frame
of bathroom) used to ask the diffuse network for a row at the origin, with the colour zero. With
the table that row was the only one the unused network got; FirstSmoothPass and SampleRHS now set no
diffuse mask at all inside `#if DIFFUSE_CACHE`. Nothing changes in a picture.

Checked on the PC (the GPU Falcor ran on, MLPs on the CPU), bathroom `static-dgi` at 640x360, online
training from a fresh model, the project's defaults (`ohos/_build/s6`):

| | |
|---|---|
| Frame 0 against Falcor | G-buffer, masks and counts identical (0 diffuse, 130,412 specular render rows; 14,333 training rows); image 59.5 dB |
| 31 frames against Falcor's frame 30 | schedule and clock equal; weight updates 0.9995 (primary grid), 0.9998-0.9999 (cluster grid, SpecNet); DiffNet unchanged in both; image 48.6 dB |

On the phone (Maleoon 955, MLPs on the NPU), the same day:

| | |
|---|---|
| Pipelines | all 16 passes of a bake with the table are created (10 s the first time); the 178 MB table loads with the scene |
| bathroom, frame 0 against Falcor | same triangle in 99.999% of the pixels; render counts equal, 14,331 of Falcor's 14,333 training rows; image 54.1 dB |
| bathroom, 31 frames against Falcor's frame 30 | schedule and clock equal; weight updates 0.994-0.995 (primary grid), 0.998 (cluster grid), 0.998-0.999 (SpecNet); DiffNet unchanged; image 45.6 dB; 205 ms a frame |
| sponza `anim-dgi` on its camera path, frames 120 / 360 / 600 (4, 12, 20 s) against Falcor's bakes of those frames | image 42.2 / 39.6 / 41.9 dB (the PC runtime at frame 360: 41.6 dB); rough pixels 55.9 / 56.1 / 56.4 dB with the mean within 0.05%; glossy pixels 40.1 / 38.7 / 41.0 dB (PC runtime 40.7 dB) |
| dining-room `anim-dgi`, the same three frames | image 44.9 / 48.9 / 43.9 dB; rough pixels 50.3 / 65.7 / 48.8 dB with the mean within 0.02%; glossy pixels 41.4 / 42.9 / 40.9 dB |
| The app, all ten scenes with the table, 40 s each | no error; the pictures as on the desktop (`ohos/_build/s6/tour`) |

The rough pixels, which the table decides, are the same picture on the phone as in Falcor. Before
the post filter the PC runtime's rough pixels are Falcor's to the bit (sponza, frame 360: none of
144,636 differs), so the lookup itself is exact; the phone's differ by 0.13% of their mean there
(its texture filtering and arithmetic), and the numbers above, taken after the post filter, also
hold what the filter carries over from glossy neighbours. In two of dining-room's views the two
GPUs hit another triangle in 0.2-0.4% of the pixels (a strip along the skirting board; probably
surfaces lying in one place, as on sibenik's capitals; not looked into). The glossy pixels differ as
two training runs do. `ohos/_build/s6/views/<scene>/montage.png` shows the three views side by side.

Frame times in the app, the same day and the same way (40 s from start, the last 30 frames; ms per frame):

| Scene | With the network | With the table |
|---|---|---|
| bathroom | 243 | 177 |
| bathroom2 (anim) | 229 | 158 |
| cornell-box | 182 | 101 |
| dining-room (anim) | 206 | 131 |
| kitchen | 215 | 139 |
| living-room | 228 | 166 |
| living-room-2 (anim) | 251 | 194 |
| sibenik (anim) | 205 | 120 |
| sponza (anim) | 230 | 150 |
| veach-ajar | 203 | 112 |

A frame is 57 to 93 ms shorter: no RHS inference (four DiffNet tiles and their grid lookups), no
DiffNet training tiles, no diffuse rows in the render windows. What the table costs on the phone, one
frame of bathroom with every pass submitted on its own (`--per-pass`, which itself lengthens the
frame to 257 ms): FirstSmoothPass 18 ms where it was 2.3 ms (230,400 lookups into a 178 MB table),
SampleRHS 52 ms, of it about 17 ms for the two glossy bounces (34 ms with `--set rhsGlossyBounces=0`,
frame 239 ms). Not looked into further.

Two things seen on the way that are not the phone's: (1) on a laptop the PC replayer had picked the
integrated GPU, which has ray queries too and had moved to the front of the device list; its
G-buffers differ from Falcor's in their last places (same triangle in 99.997% of the pixels), so every
"identical" above failed until `Device::create` preferred discrete GPUs (`NCR_REPLAY_GPU=<part of a
name>` picks one). (2) sibenik's camera path passes through geometry for two samples at 31.3 s
(samples 938 and 939 of 960): those frames are black in Falcor as well, and on the phone they take
22 ms because nothing is shaded or trained.

### The G-buffer by rasterization (2026-12-06)

Falcor finds what a pixel shows by tracing; a phone renderer draws it. Since 2026-12-06 the desktop
pass does the latter (`CLAUDE.md`, "The G-buffer by rasterization"; pass property `primaryRaster`,
default on, `False` is the pass as it was): FirstSmoothPass, which traced a path per pixel, is
replaced by a draw of the scene and a small compute pass, and no ray is traced for the G-buffer.

| Pass | What it does |
|---|---|
| `GBufferRaster` (draw; `GBufferRaster.3d.slang`) | for the surface each pixel shows, into eight targets: colour before the networks, hit record, position, normal, albedo, roughness, primary position, active flag; it looks nothing up (with `diffuseGI` = `baked` the colour of a rough pixel is its reflectance, with 1 in alpha for a surface seen from behind) |
| `GBufferFinish` (compute) | the sky's colour, the view direction, the diffuse and specular masks; copies the drawn colour into `gColor` |
| `DiffuseLookup` (compute; only with `diffuseGI` = `baked`, since 2026-12-07) | for the rough pixels: reflectance x the table's value at the pixel's position and normal, into `gColor`; reads the G-buffer and the table only |

The material must be evaluated once per pixel, not for every fragment the triangles cover, and the
two kinds of GPU get there differently (pass property `gbufferPrePass`):

| | Desktop (default, `gbufferPrePass` on) | Phone (`bake_scene.py` bakes with it off) |
|---|---|---|
| How hidden fragments are kept from being shaded | a depth pre-pass, `GBufferDepth` (`vsMain` + `psDepth`: depth only, with the alpha test), then the G-buffer with the depth test Equal | the GPU's own hidden surface removal: a tile-based GPU sorts the fragments of a tile out before shading, whatever the draw order, as long as the fragment stage cannot discard |
| Draws of the scene | two | one |
| Fragment stages | `psMain` | `psMain` for geometry without an alpha test, drawn first; `psMainAlphaTest` for alpha-tested geometry, drawn after it (a stage that can discard switches hidden surface removal off for its draw and the draws after it) |
| In the bake | `rasterpass GBufferDepth`, `rasterpass GBufferRaster` | `rasterpass GBufferRaster` with `rasteropaque GBufferRaster` (`spirv/GBufferRaster.opaque.ps.spv` is `psMain`) |

Falcor cannot split its own draw by material, so with `gbufferPrePass` off the desktop draws
everything with `psMainAlphaTest` (the same picture; every covered fragment shaded) and the bake
records `psMain` beside it; the runtime, which issues the draws itself and knows each geometry's
`opaque` flag, makes the split.

One thing FirstSmoothPass did is gone on purpose (the user's decision): it followed a mirror or a
pane of glass and shaded what was seen in it. Now a mirror is a glossy surface the specular network
answers for, what lies behind glass is not seen, and the training samples follow (`DELTA_AS_GLOSSY`
in RandomSmooth). Per 1280x720 frame that was 0-177,000 pixels (bathroom2's mirrors 10.6% on average
over eight views, living-room 2.6%, veach-ajar's glass teapot 1.1%, the other seven scenes under
0.3%). bathroom2's mirrors now show a blurred reflection.

The first version of that day (commit `6bad2bd8`) drew only an instance / triangle id per pixel, by
a draw of the runtime's own, and kept FirstSmoothPass for everything else; it is gone (host step
`rasterprimary`, `replay_raster.h`): a bake of that commit does not run in this runtime.

**How a draw gets to the phone.** Like a compute pass: Falcor's compiled modules, replayed.

| What | In the bake (`BakeExport.cpp`, `Baker::draw`) | In the runtime (`replay_bake.h`) |
|---|---|---|
| The program | `rasterpass <Pass>`, `spirv/<Pass>.vs.spv` and `.ps.spv`, and with `rasteropaque <Pass>` also `.opaque.ps.spv`; `bake_pack.py` merges the modules' bindings and writes `input <Pass> <location> <attribute>` for the vertex stage | `createRasterPipeline`: a graphics pipeline (two with an opaque stage) with descriptor sets as for a compute pass |
| The draw | `draw <step> <Pass>` in the recorded frame, with everything it had bound | `Bake::draw`: one `vkCmdDrawIndexed` per geometry instance of the bake that can be in view (its vertices' bounds, where its transform has them, against the view frustum; Falcor draws them all, and `NCR_REPLAY_NO_CULL=1` does too), the first instance selecting its id |
| Vertices | Falcor's layout: position, packed normal / tangent, texture coordinate; per instance the geometry instance id | the scene's vertex buffer as binding 0 (stride 32), a buffer of 0, 1, 2, ... at instance rate as binding 1; 16-bit indices lie two to a word of the index buffer |
| Targets | `target <step> <index> <texture> <r> <g> <b> <a>`: the texture per `SV_TARGET` and what it is cleared to | colour attachments in the layout the compute passes use (GENERAL), cleared to those values |
| Depth | `depth <step> less|equal <write> <clear> <width> <height>` | one depth buffer for all raster passes; a draw clears it or goes on from the draw before |
| Transforms and camera | the scene's block and buffers, as bound | the same buffers the track animates; the viewport is flipped as Falcor's Vulkan backend does |
| Which triangle | `SV_PrimitiveID` | the same module (the Maleoon has the geometry-shader feature it needs) |

`bake_pack.py` repairs the raster modules for the phone: the ray tracing capability Slang declares
for any module that imports the scene is removed (driver behaviour 5 below), and the vertex stage's
position is decorated `Invariant`, so that the G-buffer draw computes the depth the pre-pass wrote
to the bit.

**Two things the phone taught** (`ohos/_build/s7`):

1. *No compute pass may write a texture a draw renders into* (driver behaviour 6 below). The first
   version drew the pixel's colour into `gColor`, which ResolvePass multiplies by the networks'
   answers; from the second frame on the phone kept the old product in every 8x8 block the draw
   left unchanged. Hence the colour target of its own and the per-target clear values.
2. *Something must reject the hidden fragments before they are shaded.* The first version had one
   draw with the alpha test's `discard` in its fragment stage, which rules that out on any GPU:
   every fragment the triangles cover evaluated its material and, with the table, looked it up
   (sponza with the table: 68.5 ms a frame for the draw). A depth pre-pass cures it everywhere;
   on the phone the GPU does it for nothing once the stage cannot discard, and the pre-pass's draw
   of the whole scene is saved (table below).
3. *A submit costs 1.2 to 1.5 ms, also when its command buffer is empty.* `--per-pass` submits
   every pass on its own, so its figures are that much too high for each pass (the G-buffer's
   three passes looked like 9-11 ms where they took 3-5). A pass's own time is measured with
   `NCR_BENCH_REPEAT=K`, which records the G-buffer's passes K times in their command buffer:
   (time with K - time with 1) / (K - 1); `ohos/_build/s7/bench.sh` does it. A frame has about
   nine submits (the host steps between them read counts or run the NPU).

**Checked**, 640x360, online training from a fresh model, 61 frames against Falcor's frame 60:

| | PC runtime (the GPU Falcor ran on) | Phone (Maleoon 955, MLPs on the NPU) |
|---|---|---|
| living-room anim (objects move, camera on its path; network): hit records | 12 of 921,600 values differ | same triangle in 99.996% of the pixels |
| the same: image | 50.9 dB | 48.0 dB |
| sponza anim with the table (alpha-tested leaves and chains): hit records | 48 values differ | same triangle in 99.983% |
| the same: image | 46.4 dB | 44.9 dB |

The few values the PC runtime differs in are surfaces lying in one place: with the depth test Equal
both are shaded and the one drawn later stays, and the runtime draws in another order than Falcor.

**Checked again in the one-draw form** (the phone's bakes since then): PC runtime living-room 9 of
921,600 values, 51.8 dB, sponza 39 values, 46.9 dB; phone living-room 99.996%, 48.3 dB, sponza
with the table 99.978%, 44.7 dB. On the desktop the one-draw form gives the hit records of the
pre-pass form (sponza, bathroom, living-room on Vulkan, sponza on D3D12).

**Time on the phone**, each pass's own time (`bench.sh`: 21 frames without training):

| Scene | Depth pre-pass form: GBufferDepth + GBufferRaster + GBufferFinish | One draw: GBufferRaster + GBufferFinish | FirstSmoothPass (rays) |
|---|---|---|---|
| bathroom static, network (591,288 triangles, 375,811 vertices, 852 instances) | 1.69 + 2.95 + 0.48 = 5.1 ms | 2.83 + 0.48 = 3.3 ms | 1.8 ms |
| living-room anim, network (143,163 triangles, 65 instances) | 0.66 + 1.72 + 0.50 = 2.9 ms | 1.69 + 0.50 = 2.2 ms | 1.7 ms |
| sponza anim, network (555,501 triangles, 677,851 vertices, 27 instances) | 2.20 + 3.42 + 0.48 = 6.1 ms | 4.23 + 0.50 = 4.7 ms | not measured |
| sponza anim, table | not measured this way | 16.82 + 0.53 = 17.4 ms | 14.4 ms |

Where the one draw's time goes (experiments on bathroom and sponza: a scissor of one pixel leaves
the geometry stage, one colour target instead of eight leaves out the others' stores): bathroom
2.95 ms = 1.2 ms vertex stage and binning + 1.2 ms fragments + 0.5 ms for the eight targets;
sponza 4.0 ms = 1.7 + 1.6 + 0.3 to 0.7. The geometry stage follows the vertex count (about 3 ns
a vertex), not the number of draws (852 in bathroom, 27 in sponza), and these scenes have 0.5 to
2.9 vertices per pixel of the 640x360 picture. Tried without effect: positions and texture
coordinates in tight vertex buffers of their own (2.90-2.98 against 2.95 ms; the vendor's material
recommends it for binning), not storing depth (within the noise). View-frustum culling is in, and
costs nothing, but in these views nearly everything is in view (851 of 852, 54 of 65, 26 of 27
instances). What is left to take: the eight targets hold 104 bytes per pixel (narrower formats
need the compute passes' declarations changed with them), and the scenes have no levels of detail.

With the table, 12.6 of GBufferRaster's 16.8 ms in sponza are the lookups of the rough pixels,
which the ray path pays as well (FirstSmoothPass 14.4 ms): eight cells per pixel, each found
through a hash, so each a read at a random place of a 173 MB table. Rewriting the lookup without
its data-dependent branches changed nothing (16.98 ms): it waits for memory, not for arithmetic.
That is the table's layout, not the rasterizer.

So the rasterized G-buffer traces no ray and costs 0.5 to 1.5 ms more than the rays did in the
scenes measured both ways with the network (3 ms more with the table).

All twenty-five scenes were baked again in the one-draw form and pushed, and the app ran fifteen of
them without an error: the ten with the table (112-214 ms a frame) and five with the network
(247-275 ms); the pictures are as before except for the mirrors (`ohos/_build/s7c/tour_sheet.jpeg`).

Both times all twenty-five scenes were baked in one go that day, one bake crashed in Falcor: bathroom
anim, the bake right after bathroom's with the table, with an access violation in the baked frame
and no dump. The same bake alone ran six times without a fault. Probably the GPU memory the process
before it had not given back yet; not proven. `bake_scene.py --all` now tries a failed bake once more.

#### The table's lookup beside the networks (2026-12-07)

The user's design for the frame: the draw makes the G-buffer and nothing else; the pixels are sorted
by roughness; the glossy ones go to the network, the rough ones to the baked table, *at the same
time*; a last pass puts both into the picture.

```
GBufferRaster   position, normal, albedo, roughness, ...            (draw)
GBufferFinish   masks by roughness: glossy pixels get a SpecNet row  (compute)
      |-------------------------------------|
 glossy pixels                          rough pixels
 clusters, grid lookups (GPU)           DiffuseLookup (GPU): reflectance x table value
 SpecNet (NPU)        <- the GPU is idle here: this is where DiffuseLookup runs
      |-------------------------------------|
ResolvePass     the network's answer into the glossy pixels; the rough ones hold the table's
PostFilter, FXAA, display
```

A pixel is one or the other: a glossy pixel gets nothing from the table (SpecNet answers for all it
reflects), a rough pixel nothing from a network.

Until then the lookup sat in GBufferRaster's fragment stage, so the NPU could only start after it.
Now it is a compute pass of its own, `DiffuseLookup.cs.slang`, which reads the G-buffer (position,
normal, roughness, active flag, and the reflectance the draw left in its colour target, with the
side the surface is seen from in alpha) and the table, and writes `gColor` for the rough pixels. It
reads nothing the network's side writes and the network's side nothing it writes, up to
ResolvePass. `DiffuseCacheTable.slang` holds the table and its lookup without the scene, so the pass
binds no geometry and no material.

| | Desktop (Falcor) | Phone (runtime) |
|---|---|---|
| Where the lookup runs | after GBufferFinish, in the frame's order: one GPU does everything, nothing to gain | held back (`State::deferredLookup`) and submitted in a command buffer of its own when the host starts to wait for the NPU: the training step's gradients or the render batch's inference, whichever comes first after the G-buffer (`lookupBeside`); the host waits for it when the NPU call returns (`lookupDone`) |
| If no network runs in the frame | - | dispatched before ResolvePass (`lookupNow`) |
| Switch | - | setting `parallelLookup` (default 1; `--set parallelLookup=0` runs it where the bake recorded it); with `--per-pass` it is not held back, so its own time can be measured |

A bake from before (lookup in the draw) runs in this runtime as it did, and a new bake in an older
runtime runs the lookup in the recorded place.

**Checked.** The resolved colour of all 142,059 rough pixels of sponza's baked view is identical to
the bit between a bake from before the split and one after it (PC runtime, the lookup beside the
MLPs); Falcor's own picture differs from the one before by what two bakes of the same code differ
(53.9 dB against 52.7 dB). Seven views of bathroom and sponza on the desktop: rough pixels against
the path-traced reference as before the split to 0.03 dB. D3D12 against Vulkan, rough pixels: 59.9
(sponza), 74.1 (bathroom), 66.4 dB (kitchen), as before. Phone, sponza with the table, 61 frames
against Falcor's frame 60: same triangle in 99.978% of the pixels, 45.1 dB (44.7 dB before).

**Time.** Each pass's own time in sponza with the table (`ohos/_build/s8/bench.sh`, the phone warm):
GBufferRaster 4.8 ms (16.8 ms with the lookup inside; 4.2 ms in the bake with the network),
GBufferFinish 0.6 ms, DiffuseLookup 11.8 ms. The work is the same; 11.8 ms of it can now be done
while the GPU waited anyway. Frame time of the replayer on the phone, runs alternating between
`parallelLookup=0` and 1 (the phone warms up over a session and the absolute times drift with it,
so only neighbouring runs compare):

| Scene (bake with the table), 61 frames | Lookup in the recorded place | Lookup beside the NPU | |
|---|---|---|---|
| sponza, online training | 174.1, 172.8, 174.4 ms | 162.9, 164.2, 163.2 ms | -10 ms; beside the training step (28 ms on the NPU), nothing left to wait for |
| bathroom, online training | 275.0, 269.9 ms | 257.4, 256.8 ms | -15 ms |
| cornell-box, online training (368 MB table) | 161.7, 160.8 ms | 144.8, 143.7 ms | -17 ms; the lookup takes 28 ms there, 10 ms of it are waited for after the NPU returns |
| sponza, Render mode (no training) | 63.1, 64.0, 73.9, 90.2, 88.7 ms | 53.8, 60.9, 65.1, 82.2, 81.6 ms | -3 to -9 ms; the inference takes 8 ms, the lookup 13-14 ms, so 5-9 ms are waited for |

What limits it: the GPU is free only while the NPU works, and only one of the frame's NPU calls is
used. Where the lookup is longer than that call (cornell-box; any scene in Render mode) the rest
is waited for. The lookups themselves are as slow as before (random reads into the table; since
2026-12-09 they are not: "The table in bricks" below).

The ten bakes with the table were made again and pushed, the HAP rebuilt; the app ran all ten
without an error at 97-193 ms a frame (`ohos/_build/s8/tour_sheet.jpeg`; the day before 112-214 ms,
at another temperature, so not a comparison). On the desktop (Vulkan, 1280x720, sponza with the
table): GBufferDepth 0.17 + GBufferRaster 0.43 + GBufferFinish 0.14 + DiffuseLookup 0.20 ms.

#### Training samples from the screen and a pool (2026-12-07)

With the table only SpecNet trains, and RandomSmooth's walks from the camera were mostly wasted on
it. A walk stops on any surface, so of a frame's 32,768 walks 51% (living-room) to 93% (dining-room)
ended on a rough surface, which the table answers for; of those that ended on a glossy one, about a
third were given a training direction from behind the surface (`randomTrainDir`, the issue left as
it is on 2026-12-02) and found no target. The user's design for the samples, used where the table
shades the rough surfaces and the G-buffer is drawn (pass property `trainSampling` = `auto`; `walk`
keeps RandomSmooth):

- a fixed number of glossy samples a frame, 8,192 (`NCR_TRAIN_POOL_BATCH_SIZE`, unless `batchSize`
  is given), each one a glossy surface point seen from the side it can be seen from;
- up to 80% of them (`trainScreenShare`) are glossy pixels of the frame's G-buffer, spread evenly over
  them (stratified, one random offset a frame); a frame with fewer glossy pixels gives the rest to the
  pool, so that the count stays;
- the rest from a pool of glossy surface points: a part baked offline, and a ring that the screen
  samples fill (256 a frame, `trainSeenPerFrame`; 16,384 slots, `trainSeenCapacity`), so that what the
  camera has seen goes on being trained after it has turned away;
- no ray is traced to find a sample (the user's choice for the scenes as they are, standing still;
  adapting the pool to moving scenes is a deferred item: `ncr-doc/待定方案-训练样本池适配动态场景.md`).

| | |
|---|---|
| The pool's bake | `bake_gi.bat <scene> [anim]` after the table, or alone with `--pool-only` (`scripts/bake_diffuse_gi.py` with `NCR_GI_POOL=1`; a static scene file gets the camera path of its animated variant through `NCR_STATIC_CAMERA_PATH=1`): walks from 32 points along the camera's path that pass rough surfaces and stop on glossy ones (`BakeSamplePool.cs.slang`), 65,536 hit records kept (`trainPoolSize`), 1.3 MB in `<scene file>.gsp`; 1.5-2.5 s; 37% (dining-room) to 94% of the walks end on a glossy surface. A run without the file bakes one from the camera alone and says so |
| A frame | the G-buffer and the render batch's counts come before the training samples (`prepareRenderCounts`, once a frame, now from `train()`); `TrainSample.cs.slang` replaces RandomSmooth: a screen sample takes the pixel's position, view direction, normal, albedo and roughness from the G-buffer; a pool sample evaluates its hit record and gets a cosine-distributed view direction on the side the surface was seen from; a ring slot nobody wrote takes a baked record |
| A record | five words: the packed hit and a flag word (valid, seen from behind); evaluated anew every frame, so a point follows its object |
| The phone | the baked part is an input of the bake (`value trainPool.*`); the ring is named `trainPool.seen` and starts empty; the runtime counts the frames it was written in and sets the pass's ring uniforms as `trainSamplePass` does (`poolSeenFrames`); in Train mode it also runs the G-buffer steps before the sampling call |

**Quality** (desktop, Vulkan, 1280x720, the seven views of `diffuse-gi-test` against the 16-bounce
reference, glossy pixels; converged: 1,500 frames at the first view and 600 at each next one; after
a jump: 600 and 30). The walks are the default with `randomTrainDir` on:

| Scene | Converged: walks -> screen + pool | Views better | After a jump: walks -> screen + pool | Views better |
|---|---|---|---|---|
| bathroom | 27.33 -> 28.60 dB | 7 of 7 | 26.09 -> 26.27 dB | 5 of 7 |
| bathroom2 | 23.56 -> 30.21 | 7 of 7 | 19.57 -> 24.97 | 7 of 7 |
| cornell-box (six views with glossy pixels) | 25.29 -> 27.50 | 6 of 6 | 22.67 -> 25.44 | 6 of 6 |
| dining-room | 23.32 -> 23.92 | 7 of 7 | 21.37 -> 22.73 | 7 of 7 |
| kitchen | 26.49 -> 29.01 | 7 of 7 | 24.94 -> 26.59 | 7 of 7 |
| living-room | 26.46 -> 28.14 | 7 of 7 | 24.61 -> 25.12 | 4 of 7 |
| living-room-2 | 29.23 -> 30.05 | 7 of 7 | 27.53 -> 27.80 | 4 of 7 |
| sibenik | 30.18 -> 31.89 | 7 of 7 | 27.88 -> 29.40 | 7 of 7 |
| sponza | 27.14 -> 29.14 | 7 of 7 | 25.09 -> 26.45 | 7 of 7 |
| veach-ajar | 24.31 -> 26.66 | 7 of 7 | 23.56 -> 24.99 | 6 of 7 |

Rough pixels change by 0.12 dB at most (mean over the views). D3D12 gives what Vulkan gives (sponza 29.08 against 29.15 dB).

**Where the gain comes from** (bathroom2, sponza, kitchen; walks with `randomTrainDir` off are a
measurement only, the default is unchanged and the phone is not baked with it):

| | walks | walks, `randomTrainDir` off | screen + pool | screen only (`trainScreenShare` 1) |
|---|---|---|---|---|
| Converged | 23.56 / 27.14 / 26.49 dB | 30.38 / 28.94 / 28.96 | 30.21 / 29.14 / 29.01 | - |
| After a jump | 19.57 / 25.09 / 24.94 | 25.02 / 26.53 / 26.81 | 24.97 / 26.45 / 26.59 | 23.16 / 24.85 / 25.12 |

So the quality over the walks comes from the samples no longer being trained from behind their
surface, not from the weight on the screen: the walks start at the camera and so were mostly on the
screen already. And the pool's share is needed: with screen samples alone a view is 1.5-1.8 dB worse
30 frames after the camera got there, which is the user's reason for the pool. What the new sampling
gives over walks with the direction fixed is the cost: no ray to find a sample, no rough sample
thrown away, and a fixed count, which is a fixed number of NPU training tiles.

**Time on the phone** (640x360, 61 frames of online training, runs alternating with a bake of the
walks; the phone warms over a session, so only neighbouring runs compare):

| Scene | Glossy samples of the walks (of 32,768) | Walks | Screen + pool (8,192) |
|---|---|---|---|
| bathroom static | 14,388 | 233.2, 233.6 ms | 179.9, 179.2 ms |
| sponza anim | 12,391 | 171.6, 172.2, 172.3 ms | 144.5, 146.6, 147.2 ms |
| dining-room anim | 2,155 | 132.6, 135.6 ms | 143.1, 141.5 ms |

dining-room's walks found so few glossy samples that the fixed 8,192 cost more than they did. Per
pass in sponza (`--per-pass`, so every figure has 1.2-1.5 ms of submit in it): RandomSmooth 9.4 ms ->
TrainSample with the render prefix sums 2.7 ms; MLP gradients on the NPU 3-4 tiles, 29 ms -> 2 tiles,
17 ms; SampleRHS 43 -> 46 ms (the walks' useful samples were about as many: of 12,391 glossy ones 38%
found no target); training inputs, grid gradients and optimizers 14 -> 11 ms.

**4,096 samples a frame instead of 8,192** (`batchSize` 4096; measured 2026-12-07 at the user's
request; the default is unchanged): desktop, the ten scenes, two network seeds per size, glossy
pixels -0.23 dB converged (scenes -0.05 to -0.46 dB, 124 of 138 views worse) and -0.50 dB 30 frames
after a camera jump (-0.15 to -0.75 dB, 130 of 138), where two seeds of one size differ by 0.1 dB;
rough pixels unchanged. Phone, alternating runs: one NPU training tile instead of two (8-10 against
17-20 ms) and a frame 19-21 ms shorter: Mate 90 Pro Max sponza 147 -> 126 ms; Mate 80 Pro (Kirin
9030 Pro, Maleoon 935, used while the Mate 90 was not connected) sponza 146 -> 128, bathroom
181 -> 162, dining-room 142 -> 122 ms. After 61 frames the phones and the PC runtime agree with
Falcor at 41.5-41.9 dB against 43.5-44.1 dB with 8,192: the training is noisier, the runtimes are
right (two PC runs of the 4,096 bake agree at 53.4 dB). The Mate 80 Pro runs the replayer as the
Mate 90 does: the same agreement with Falcor (43.5 / 41.5 dB) and frame times within 2 ms.

Rays: finding the samples took about 85,000 a frame (32,768 walks, 2.6 segments each), now none. The
targets (SampleRHS, eight paths a sample) are traced for 8,192 samples where the walks traced them for
their useful glossy ones: fewer in bathroom and the living rooms, about as many in sponza, four times
as many in dining-room.

**Checked**: the PC runtime against Falcor, sponza: the same 8,192 samples in the baked frame, 44.1 dB
after 61 frames; the phone against Falcor 43.5 dB after 61 frames (with the walks 44.2-44.3 dB), once
driver behaviour 7 (below) was worked around, which this sampling brought to light (25.3 dB before:
a sixth of the samples lie on sponza's Buddha). All twenty-five bakes were made again (the ten with
the table with this sampling and their pools) and pushed, the app installed again (it was no longer
on the phone); the app ran the ten with the table without an error at 104-166 ms a frame and the
Buddha golden again (`ohos/_build/s8b/tour_sheet.jpeg`).

#### The table in bricks: why the lookups were slow, and the layout that fixed it (2026-12-09)

The user's question: with the baked table, the lookup takes long on the phone; why, and what to do
about it. Measured in bathroom `static-dgi` (640x360) on the Mate 80 Pro (Kirin 9030 Pro, Maleoon 935;
the Mate 90 Pro Max was not connected that day), one dispatch of a pass = (ten dispatches in one
command buffer - one) / 9, GPU and DDR frequency pinned (below):

| | DiffuseLookup (92,423 rough pixels) | SampleRHS (65,536 paths, 62,859 of them end in a lookup) |
|---|---|---|
| as it was (hash table, 178 MB) | 22.9 ms | 27.3 ms, 19.6 ms of it the lookups (7.7 ms with `levelCount` 0 in its uniform block) |
| the lookup's arithmetic alone (every read at index 0) | 0.25 ms | - |
| the same shaders, a table of 11 MB (level 1 in level 0's place, so the same steps per lookup) | 1.0 ms | 11.5 ms |
| that table's content spread over a 178 MB hash table | 3.6 ms | 26.0 ms |
| **the brick layout, same values (23 MB)** | **0.73 ms** | **11.5 ms** |

So the lookups were 42 ms of GPU time a frame, and nearly all of it was memory: not the hash, the
modulo or the probe loop (a `%` per read costs nothing measurable), but where the reads land.
`ohos/_build/s9/lookup_sim.py` replays the baked frame's lookups in numpy (it reproduces the bake's
rough pixels to 2e-5): 17.8 reads a pixel, which the hash spreads over 435,642 different 64-byte
lines on all 45,382 pages of the table. A test shader that reads 18 random words per rough pixel
from a range of the table shows what that costs on this GPU:

| range read from | 64 KB | 1 MB | 8 MB | 32 MB | 64 MB | 128 MB |
|---|---|---|---|---|---|---|
| time | 1.4 ms | 3.0 ms | 5.1 ms | 6.5 ms | 28.5 ms | 87-93 ms |

A read costs 3-4 ns while the pass stays within about 32 MB and 17-50 ns beyond it. What counts is
the memory touched, not the buffer's size or the span of addresses: 256 windows of 64 KB scattered
over 128 MB (16 MB together) take 5.9 ms like 16 MB in one piece, 1,024 of them 42 ms, and the small
table at the start of buffers of the original size is as fast as in small buffers. Neither the
GPU's nor the DDR's frequency is the cause (pinned to their maxima, nothing changes).

The table had been built for a desktop GPU, where none of this shows (DiffuseLookup 0.2 ms): an
open-addressing hash table, half full, with six value slots per cell of which 1.0 to 1.4 hold a
value. 84% of its bytes were empty, and the hash put neighbouring cells at unrelated places.

**The layout now (`.dgi` version 4; `DiffuseCache.h` has it word by word, `DiffuseCacheTable.slang`
reads it).** Two buffers of 32-bit words. `index` starts with a dense grid of bricks per level (a
brick is 16^3 cells: 64^3 bricks at the finest level, 1 MB); a brick leads to a table of its 64
sub-bricks of 4^3 cells, a sub-brick to a record that says which of the six faces have data and,
per such face, where its values start and which of the 64 cells have one (a 64-bit mask in two
words: the phone has no 64-bit integers). A cell's value is at the start plus the number of mask
bits below its own. `values` holds the RGB9E5 words, those of one face of one sub-brick next to each
other. Nothing is hashed or searched; the eight cells of a lookup lie in one or two sub-bricks, and
the pixels next to it read the same words. The values, the weights and the order they are summed in
are unchanged, so a lookup returns the same bits.

| | hash table (version 3) | bricks (version 4) |
|---|---|---|
| the ten tables | 113-368 MB, 2.1 GB together | 13-42 MB (cornell-box 42, living-room 34, dining-room 33, living-room-2 33, the others 13-27), 0.28 GB together |
| a `-dgi` bake on the phone | up to 600 MB | 113-289 MB |

A variant with the walk to a sub-brick's record kept in local variables (two entries, to save the
repeated reads of top grid, brick table and record) was twice as slow on the phone as reading them
again for every corner (3.1-3.5 ms against 1.5-1.7 ms in the prototype): the reads it saves are
cached ones, and the bookkeeping costs more.

**Checked.** The packing against a second implementation (`ohos/_build/s9/pack_v4.py`, numpy): the
ten upgraded files are the same to the byte. Falcor on Vulkan, the baked frame of all ten scenes
against the bakes of 2026-12-07: every rough pixel (92,423 to 205,417 a scene) and every one of the
65,536 RHS colours identical to the bit. The phone, bathroom, old bake against new: the same, to
the bit. A bake of the table itself (cornell-box at resolution 128, whose gather passes read the
table of the pass before): all values identical to the old code's, on Vulkan and on D3D12. D3D12
against Vulkan on the rough pixels of bathroom, sponza and kitchen: 70.9, 60.4, 65.3 dB, as before.
The runtime needed no change: the two buffers are inputs of the bake like any other.

**A frame** (the phone's replayer, online training, 61 frames, old and new bake in turn):

| | hash table | bricks | |
|---|---|---|---|
| bathroom | 178.2, 180.0 ms | 171.7, 172.2 ms | -7 ms |
| sponza | 145.2, 146.8 ms | 142.2, 139.3 ms | -3 to -7 ms |
| cornell-box | 99.8, 102.6 ms | 78.3, 81.8 ms | -21 ms (its lookup took 38 ms, 21 ms of it waited for after the NPU returned) |
| bathroom, GPU and DDR frequency pinned | 159.6, 159.8 ms | 142.1, 139.7 ms | -19 ms |

With the frequencies pinned the frame gets shorter by what the two passes save (16 ms in SampleRHS,
and the 7-9 ms the frame waited for DiffuseLookup after the NPU's return). Left to the governor
(`gpu_scene_aware`) it gets shorter by 7 ms: with less to do, the GPU is run more slowly, and every
other step of the frame takes a little longer. The same shows the other way round: pinning alone
makes the old frame 19 ms shorter. Not looked into further; an app that asks the system for a
performance mode is the obvious next thing to try.

The ten bakes with the table were made again (`bake_scene.py --all --diffuse-gi baked`) and pushed;
the app, unchanged, ran all ten without an error at 73-146 ms a frame (`ohos/_build/s9/tour`:
bathroom 134, bathroom2 137, cornell-box 73, dining-room 106, kitchen 96, living-room 112,
living-room-2 146, sibenik 106, sponza 139, veach-ajar 111 ms, on the Mate 80 Pro; the tour of
2026-12-07, 97-193 ms, ran on the Mate 90 Pro Max at another temperature, so the table above, one
phone with old and new bakes in turn, is the comparison). One of the ten
bakes died in Falcor with an access violation and ran at the second try (living-room, after
kitchen's), as a bake after another has done before ("The G-buffer by rasterization"); six more
bakes of living-room, two of them right after kitchen's, ran.

**Two phones.** The Mate 90 Pro Max (Maleoon 955, connect key `7ZK0126710000465`) and the Mate 80 Pro
(Kirin 9030 Pro, Maleoon 935, `5SM0125821000053`) are both used, and they do not measure alike (the 955's
NPU charges per sample where the 935's charges per run: "The size of a training tile"). With both
connected, `hdc` picks one itself, so `deploy.sh`, `push_scenes.py`, `ui.py` and `run_device.sh` take
**`HDC_TARGET=<connect key>`** and refuse to run without it when more than one device is listed. Say
which phone a measurement was made on.

**Measuring on the phone, as done here.** The shell over `hdc` is root. `/sys/class/devfreq/gpufreq`
(235-933 MHz) and `ddrfreq` follow the load, so a pass measured in a light frame is slower than in a
heavy one; `echo 933000000 > /sys/class/devfreq/gpufreq/min_freq` and `echo 4253000000 >
.../ddrfreq/min_freq` pin them (235000000 and 418000000 are the defaults; put them back).
`NCR_BENCH_PASS=<pass>` with `NCR_BENCH_REPEAT=10` and `--per-pass` repeats one pass's dispatch in
its command buffer. After one `run_device.sh` a pass's SPIR-V or a buffer of the bake can be
replaced in `/data/local/tmp/ncr_replay/bake` and the replayer run again from the shell; a variant
of a pass compiles with `slangc -force-glsl-scalar-layout -profile spirv_1_4` to the uniform offsets
Falcor's module has. `hdc file send` with a folder in the local path fails with exit code 0 and
"[Fail]Not a directory": send from inside the folder and check the sizes on the phone (a first
round of table swaps was void because of it). Scratch of this work: `ohos/_build/s9`.

### After a change of `NCRConfig.h`

The desktop keeps alternative presets next to the header (`NCRConfig-stage3.h` is the one before
2026-11-18). After swapping one in (touch the file: a rename keeps the old modification time and the
build would skip it) and building Falcor:

```bash
E:/MyProjects/MRRCGI/.venv/Scripts/python ohos/npu/export_models.py --only inf_256x256 --only _train_ --om   # if a network size changed
python ohos/tools/bake_scene.py --all            # every scene again, with the new defaults (and with its diffuse GI table where it has one)
bash ohos/app/tools/deploy.sh                    # the models are in the HAP
python ohos/app/tools/push_scenes.py             # the scenes are not
```

The runtime needs no change for a different number of hidden layers (it reads it off the
checkpoint's block sizes, up to eight layers of 64), but models, bakes and saved checkpoints must
belong to the same preset: the NPU backend refuses a model whose inputs do not fit, and the
runtime a checkpoint of another size than the bake's.

### Training

A frame baked in a training mode contains the training step (`host <k> train lhs`), and the bake holds
the model before and after the frame (`before.ckpt`, `after.ckpt`), the fp16 copies the step computes
with (`before_working.bin`: a checkpoint does not hold them), and the training schedule: its
settings and its state after the frame. With
`--networks tiles` or `npu` the runtime executes the step:

| Step | Where | What |
|---|---|---|
| Inputs and targets | GPU: `EncodeInputs` with the training grids, `EncodeTargets` | tiles of the training graph's size (8,192 samples by default, see "The size of a training tile" below); the target tile carries a weight per slot, 0 beyond the batch (and a power of two above 1 for a batch smaller than half a tile, so that its gradients stay within fp16's range; the rescale to the batch divides it out) |
| Gradients of the MLP | NPU: `ncr_<net>_train_<N>_fp16.om`, one run per tile | dL/dw, summed over the tiles on the CPU, and dL/d(input) per sample |
| Gradients of the grids | GPU: `ScatterGradients` | the encoding channels of dL/d(input) added to the grid entries the lookup read, in 2^-24 fixed point (integer atomics) |
| Grid optimizers | GPU: `GridOptimizer`, once per grid | Adam on the float32 masters where the gradient is not zero, per-entry step counts; EMA over all entries; fp16 copies rounded to nearest even |
| MLP optimizers | CPU | Adam + EMA on the MLPs' weights (24,576 with the current preset), then the new weights go into the graphs' weight tensors |

`--frames N` replays the frame N times as consecutive frames: the frame counter that seeds the samplers
advances and the uniforms that depend on the sample counts are set as `NeuralRadiosity.cpp` sets them;
camera and scene stay as baked. The learning rate and EMA decay follow Falcor's online training schedule
(`NeuralRadiosity::updateTrainSchedule`, ported as `TrainSchedule`): continued from its state after the
baked frame, with no events, so it holds through the initial hot frames and then cools (`--lr`, `--ema` fix them
instead). The weights after the last frame are written as `trained.ckpt`, a checkpoint Falcor loads,
and the schedule's state as `schedule.txt`.

```bat
set NCR_BAKE_DIR=<bake0> & set NCR_BAKE_FRAME=0 & set NCR_SMOKE_FRAMES=1 & set NCR_SMOKE_MODE=onlineTrain
set NCR_SMOKE_OUT=<bake0>/frames & set NCR_SMOKE_PROPS={'randomTrainDir': False}
build\windows-vs2022\bin\Release\Mogwai.exe --headless --device-type vulkan --script scripts/ncr_smoke.py
python ohos/tools/bake_pack.py <bake0>
python ohos/npu/export_models.py --only inf_256x256 --only _train_ --om
bash ohos/replay/run_device.sh <bake0> bake --networks npu --dump-train
python ohos/tools/train_check.py <bake0> ohos/_build/replay/device_out --npu      # one step
bash ohos/replay/run_device.sh <bake0> bake --networks npu --frames 60 --loss 10
python ohos/tools/train_compare.py <bake0> ohos/_build/replay/device_out <bake59>  # <bake59>: the same run baked at frame 59
```

The bake has to be of frame 0, so that Falcor and the replay both start with empty Adam moments; with
`before_working.bin` it may be of a fresh model or of one loaded with `loadModelPath`.

Results, bathroom at 640x360, online training from a 300-step checkpoint, 32,768 training samples per
frame (18,429 diffuse and 14,339 specular rows, 229,738 RHS queries), learning rate 5e-3, EMA 0.95,
`randomTrainDir` off (see below), 2026-11-13:

| | PC, MLPs on the CPU | Phone, MLPs on the NPU |
|---|---|---|
| One step, each stage against the reference model from its own inputs: encodings | 2e-4 | 2e-4 |
| MLP weight gradients / input gradients | 1e-4 / 2e-4 | 8e-3 to 2e-2 / 9e-3 to 1e-2 |
| Grid gradients after the scatter | 1e-5 | 1e-5 |
| Masters after the optimizers | within 2e-7 | within 2e-7 |
| One step against Falcor: cosine between the two updates, primary / cluster grid | 0.9996 / 0.9996 | 0.995 / 0.993 |
| the same, DiffNet / SpecNet | 0.993 / 0.980 | 0.983 / 0.969 |
| Image rendered after that step, against Falcor's | 53.5 dB | 54.4 dB |
| 60 frames against Falcor: cosine between the two updates, grids | 0.991 / 0.992 | 0.985 / 0.987 |
| the same, DiffNet / SpecNet | 0.992 / 0.984 | 0.958 / 0.940 |
| Image after frame 60, against Falcor's after its 60 frames | 51.3 dB | 50.9 dB |

From a fresh model (no checkpoint; bakes of 2026-11-13, `randomTrainDir` off), 60 frames:

| | PC, MLPs on the CPU | Phone, MLPs on the NPU |
|---|---|---|
| First step against Falcor | empty in both (the training copies are zero): grids unchanged, MLP updates equal (cosine 1 - 7e-9) | the same |
| 60 frames: cosine between the two updates, grids / MLPs | 0.996-0.997 / 0.989-0.999 | 0.996-0.997 / 0.999 (EMA copies) |
| Image after frame 60 against Falcor's (Falcor's own first and last frame: 12.7 dB apart) | 48.8 dB | 46.8 dB |
| The same with the warmup shortened to 10 frames and a cooling time of 20, so that the schedule cools within the 60 frames: schedule state after frame 60 | equal to Falcor's (heat 0.2345705, learning rate 0.0029413912, EMA decay 0.9854133) | equal |
| image | 50.4 dB | 47.4 dB |

For scale: Falcor's own image moves by 17-19 dB between its first and its 60th frame of that run. The
checkpoint the phone wrote after its 60 frames, loaded into Falcor (D3D12, render mode), gives the image
Falcor's own 60-frame checkpoint gives (mean difference 0.0012 of the 8-bit range). The PC column was
measured with the default `randomTrainDir`, the phone column needs it off, for the reason given below.

A frame of online training on the phone at these sizes, steady state over 60 frames: 316 ms
(364 ms with `--cpu-prefix-sum`, 580 ms with `--copy-tiles` as well).

| Part of the frame | Time |
|---|---|
| RandomSmooth + SampleRHS (32,768 samples, 8 RHS paths each), RHS prefix sum and compaction | 62 ms |
| RHS: grid lookups for 229,738 queries | 18 ms |
| RHS: DiffNet on the NPU, 4 tiles | 13 ms |
| RHS outputs; LHS prefix sums, compaction, cone trace (32 rays per specular sample), targets | 10 ms |
| Training: inputs and targets into tiles | 5 ms |
| Training: gradients on the NPU, 4 + 5 tiles of 4,096 | 80 ms (7.3-8.3 ms per tile in `RunSync`) |
| Training: grid gradient scatter and the two grid optimizers | 15 ms |
| Training: MLP optimizers on the CPU | 1-10 ms |
| Render: G-buffer, prefix sums, compaction, cone trace | 69 ms |
| Render: grid lookups, outputs, resolve, filters | 23 ms |
| Render: 2 + 2 tiles on the NPU | 14 ms |

That is about 200 ms on the GPU, 107 ms on the NPU and up to 10 ms on the CPU, with the sample counts
of the desktop defaults.

#### The size of a training tile (2026-12-10)

`--train-tile N` (`Options::trainTile`, the app's `--train-tile=N`) is how many samples one run of the
training graph takes: the batch is cut into `ceil(samples / N)` tiles and the NPU runs the graph once per
tile. **The default is 8,192 since 2026-12-10** (it was 4,096), which puts a whole pool-sampled batch in
one tile. On the Mate 80 Pro a run of the graph costs nearly the same whatever its size, so halving the
number of runs almost halves the training time:

| bathroom, 640x360, in the app | tiles | NPU: MLP gradients | a frame |
|---|---|---|---|
| `static-dgi` (only SpecNet trains, 8,192 samples), tile 4,096 | 2 | 19.1 / 19.2 ms | 134.0 / 135.7 ms |
| the same, tile 8,192 | 1 | 10.0 ms | **126.0 / 126.3 / 127.8 ms** |
| the same, tile 16,384 | 1 (half empty) | 17.7 ms | 135.9 ms |
| `static` (both networks, 32,768 samples), tile 4,096 | 4 + 8 | 107.6 ms | 308.1 ms |
| the same, tile 8,192 | 2 + 4 | 51.9 - 53.3 ms | **254.3 / 255.5 / 256.5 ms** |
| the same, tile 16,384 | 1 + 2 | 47.4 / 48.1 ms | 242.2 / 243.7 ms |

The setting was the only difference, the orders were A B B A (`static-dgi`) and A B A (the network
variant), and the phone cooled in between (see "Measuring on the phone"). **A frame falls over the first
hundred frames of a run** (the cluster history fills and the ray budget's cap ends), so compare runs at
the same frame number, not at the end of the run: the figures above are the app's 30-frame average at
frame 210 (`static-dgi`) and at frame 90 (the network variant), from `--log-every=30`.

A run of the graph costs 9.55 ms for 4,096 samples, 10.0 ms for 8,192 and 17.7 ms for 16,384: nearly flat
to 8,192, and then a step. So the fewest runs is not always the fastest, and the best tile depends on the
batch: 8,192 for the pool-sampled batch of 8,192 samples (one full run), 16,384 for the network variant's
32,768 (one run for the 14,422 specular rows instead of two, two for the 29,000 diffuse rows instead of
four). The default is one value for both, 8,192, which is 8 ms a frame better than 4,096 in the baked mode
and 53 ms in the network mode; picking the tile from the batch size at run time would add the network
mode's remaining 12 ms (open, not implemented - it needs the HAP to carry both graphs, 42 KB). In the
network mode that 12 ms is more than the 4 ms the gradient block itself saves; where the rest comes from
is not established (fewer submits and fences around the NPU runs is the obvious candidate).
The probe table above measured the SpecNet graph alone on the Maleoon 955 at 5.1 / 7.7 / 11.6 / 20.6 ms
for 2,048 / 4,096 / 8,192 / 16,384 samples, i.e. a real cost per sample and no flat part: expect a
smaller gain there, and measure instead of assuming that a bigger tile is cheap on another phone.

**The result does not depend on the tile size**, by construction: every tile normalises its loss by its
own size, and `train()` brings the sum back to the batch with `trainTile / (samples * sampleWeight)` -
once for the MLP weight gradient on the CPU, and once in the scale it hands `ScatterGradients`, so the
grid gradients get the same product (the input gradients in a `--dump-train` dump are therefore halved
when the tile is doubled; that is the compensation, not a bug). Checked with `--dump-train` on the PC
(bathroom `static-dgi`, one step from the bake's model, tile 4,096 against 8,192): the samples and their
targets are identical to the bit after de-tiling, the gradients of both grids differ by at most 2.8e-45
(a denormal, i.e. not at all), the SpecNet weight gradient by 3.0e-4 relative (fp16 accumulation order),
and the checkpoint after the step in 3,674 of 10.6 M floats (0.035%, relative rms 1.4e-4). The image
after the frame is 62.2 dB from the 4,096 run, while two runs of one tile size are 63.3 dB apart (the ray
budget's atomics), so the difference is below that noise; two runs of one tile size give bit-identical
gradients and checkpoints.

The NPU needs `ncr_<net>_train_<N>_fp16.om` for the size chosen: `ohos/npu/export_models.py --only
_train_` exports 2,048 / 4,096 / 8,192 / 16,384, `ohos/app/tools/sync_assets.py --train-tile` puts the
one it is given into the HAP (several as `4096,8192`, so that one HAP can run the app's `--train-tile=N`
with any of them), and `run_device.sh` pushes all four to the phone.

#### Sample counts

The pass properties `batchSize` (training samples per frame; `trainBatchSize` until the stage 4 snapshots) and `numRHS` (RHS paths per sample)
set what `NCRConfig.h` fixes on the desktop (32,768 and 8). Baked and replayed on the phone, bathroom,
30 frames of online training each, the K-Means cone trace with 32 rays per specular pixel, 2026-11-13:

| Render size | Training samples x RHS paths | Frame | Training part | Render part |
|---|---|---|---|---|
| 640x360 | 32,768 x 8 | 316 ms | 210 ms | 106 ms |
| 640x360 | 8,192 x 8 | 179 ms | 75 ms | 106 ms |
| 640x360 | 4,096 x 8 | 156 ms | 52 ms | 106 ms |
| 640x360 | 4,096 x 4 | 151 ms | 49 ms | 106 ms |
| 640x360 | 2,048 x 4, training tiles of 2,048 | 145 ms | 40 ms | 106 ms |
| 480x270 | 4,096 x 4 | 117 ms | 47 ms | 69 ms |

The training part at 4,096 x 4: 19 ms on the GPU (sampling 8, grid lookups and compaction 5, tiles 1,
grid gradients and optimizers 5), 21 ms on the NPU (RHS queries 4, gradients 17: one 4,096 tile per
network, 8 ms each), 7-9 ms for the MLP optimizers on the CPU, which is more than their arithmetic
needs and not yet looked into. The render part at 640x360: G-buffer, compaction and cone trace 69 ms
(4.2 M rays), grid lookups 16 ms, four tiles on the NPU 14 ms, outputs, resolve and filters 7 ms.

So with a training batch of a few thousand samples the frame is decided by the render path, and there
by the cone trace. Everything runs one after the other here; in the app the training step can overlap
the GPU work of the next frame, as only the NPU is exclusive.

#### What the comparison showed about the desktop pipeline

Two properties of the pipeline as it ran on the desktop then, found because the replay did not agree at
first. The first is gone since the stage 4 snapshots: a fresh model's fp16 copies are written before
the first step (`[NCR Init]` in Falcor's log), the bake records them as before, and the first step
trains.

1. **The first training step after a random initialisation changes nothing.** The fp16 copies of the
   weights that training reads are first written by the optimizers; before that they are zero, the
   network output is constant and every gradient is zero. From a loaded checkpoint this does not
   happen: loading rebuilds the copies. (Baked frame 0 of a fresh run: Falcor's grids unchanged, MLP
   weights changed by rounding and weight decay only.) The bake records the copies
   (`before_working.bin`) and the runtime starts from them, so the phone does the same.
2. **29% of the training samples are shaded from behind their surface**, and their direct light is
   decided by how a GPU treats an intersection 1e-4 from a ray's origin. RandomSmooth gives each
   sample a random direction and flips it to the side the path came from, but the test multiplies
   components of a local-space vector with the world-space face normal (`dot(wiLocal, sd.faceN)`), so
   the outcome depends on the orientation of the surface in the world (9,364 of 32,768 samples here).
   SampleRHS then shades such a sample from the back, while its stored position is offset to the
   front: the shadow ray toward a light behind the surface starts 1.2e-4 in front of the triangle it
   has to pass. On thick walls the far side stops that ray anyway. On the thin panel beside the
   bathroom's window, with the window light 0.4 behind it, the RTX lets most of those rays through and
   the Maleoon stops most: 17,387 against 7,425 in summed direct light on 2,228 samples of one frame,
   the whole difference between the two GPUs (elsewhere 19,261 against 19,168). With the default
   setting the phone therefore drifts from Falcor (35.6 dB after 60 frames) although every stage agrees
   with the reference model.

The pass property `randomTrainDir` (default on, the behaviour as it was) turns the random direction
off: a sample then keeps the direction its path arrived with. The comparisons above use that to have a
frame both GPUs must agree on. Whether the test in RandomSmooth should be corrected is a question for
the training algorithm, not for the port; it changes what the desktop learns from.

### The app

`ohos/app` is the HarmonyOS application: an ArkTS page with one XComponent, and a native library
(`entry/src/main/cpp/app.cpp` plus the runtime) that extracts the assets, creates the Vulkan device and
the `Runtime`, and on its own thread runs frame after frame, shows each through the `Display` pass and
a swapchain, and writes its log to the app's files folder. `ohos/app/README.md` has the build, the
signing, the launch arguments and where things are on the phone.

```bash
python ohos/tools/bake_scene.py --all        # Falcor bakes frame 0 of every scene and variant: ohos/_build/scenes/<scene>/<variant>
bash ohos/app/tools/deploy.sh                # build, install, start; log, screenshot
python ohos/app/tools/push_scenes.py         # the bakes into the app's files folder on the phone
bash ohos/app/tools/deploy.sh --no-build --args "--scene=bathroom --save-at=60" --pull-out 75   # frame 60's results
```

Checked on the phone, 2026-11-13, bathroom baked with the project's defaults (fresh model, 32,768
training samples per frame, 640x360):

| | |
|---|---|
| First start | assets (67 files, 159 MB) extracted in 0.3 s; scene, acceleration structures and 12 pipelines in 3.1 s; four NPU graphs in 1.6 s |
| Frames | training and rendering every frame, 315 ms on average, 3.5 ms of it presenting; 640x360 scaled by the compositor to the 2347x1320 component |
| Frame 60 against the command-line replayer on the phone (same bake, 60 frames) | `trained.ckpt`, `display.bin` and `schedule.txt` identical to the byte (the replayer itself repeats to the byte) |
| Home, then back | no frames while in the background (same process, no GPU or NPU work), continues where it stopped |
| Second start, no launch arguments | assets found up to date, runs with the defaults |

The swapchain is released before the window when the XComponent's surface is destroyed; the system did
not destroy the surface in these runs (Home keeps it), so that path has run only by reading the code.

### Scenes, animation and the camera

The phone runs the desktop's scenes: every folder of `media/scenes` with a scene file, as static
(`scene-v4.pyscene`) and animated (`scene-animation.pyscene`) variant, the choice `run.bat` offers.
Nine scenes, fourteen bakes of 250 to 430 MB, of which 80 to 260 MB go to the phone (ten and fifteen with sibenik, below;
twenty-five with the bakes that take their diffuse GI from the baked table, above). The app has a
panel like the desktop's (scene, variant, camera path, animation playback; the NeuralRadiosity panel;
the training schedule; frame times, see `ohos/app/README.md`) and moves the camera by touch.

**The track.** A bake is one recorded frame; an animated scene changes the scene's data from frame to
frame. With `NCR_BAKE_TRACK_RATE` set (`bake_scene.py` sets 30 for an animated variant), Falcor plays
one loop of the scene's animation after the baked frame, the clock stepping 1/30 s, and `BakeExport.cpp`
records every frame as a sample: the bytes of the scene's uniform block, of every scene buffer the
passes bind (except vertices and indices) and of every geometry instance's transform that differ from
the baked frame in any sample, plus the scene bounds and the event classes the training schedule saw.
`track.txt` lists the changed byte ranges, `track.bin` holds one record per sample (0.8 to 51 KB; 960
samples for 32 s, 1,920 for dining-room's 64 s). A sample is what is bound at each shader path in that
frame, not what one buffer object holds: Falcor swaps its current and previous matrix buffers every
frame (`AnimationController::update`), so the object bound as `worldMatrices` in one frame is
`prevWorldMatrices` in the next; recording by object made every second sample one frame stale.
Rigid animation only: a scene with skinned meshes or vertex caches is refused (none of these has one).

**The runtime** (`Runtime::frame(seconds)`) maps the animation time to a sample, writes its ranges into
the scene's buffers, uniform block and instance transforms, rebuilds the top-level acceleration
structure and gives the passes the sample's scene bounds (`bboxMin`, `bboxMax`): 0.7 to 1.2 ms on the
phone. The events of the samples a frame passed over go to the training schedule, graded as in Falcor
(`TrainSchedule::advance`). The camera follows the track, or, with the path off or in a static scene,
is set by the caller (`Runtime::setCamera`; the app moves it with two thumbs as Falcor's first-person
controller moves it with a gamepad, `ohos/app/README.md`): position, target and up become Falcor's `CameraData`
(`matrixFromLookAt`, `perspective`, the jitter, `invViewProj`, `cameraU/V/W`; the lens as baked), the
previous frame's matrices move to the `prev` members, and the schedule sees a camera event. The
switches of the pass's panel are the uniforms Falcor sets for them (`Settings`; `Runtime::set` by name,
`ncr_replay --set`, `--list-settings`); the render mode selects the training part, the render part, both
or neither of the recorded frame; *Post Filter* off skips its two passes. Untouched, every setting is
the baked value and the replay is the one before (a static bake replays to the byte as with the
previous runtime).

| Check, 2026-11-16 | Result |
|---|---|
| Every track's sample 333 (an odd frame) against a bake of frame 333 from a second Falcor run, nine scenes (`track_check.py`) | scene uniform block, every scene buffer (matrices, lights, light collection, materials), all instance transforms and the bounds equal; only uninitialised padding differs between the runs |
| cornell-box anim, track sample 333 and 400, render mode with a 300-step checkpoint, PC replay against Falcor's frame (`replay_compare.py --reference`) | G-buffer identical (same triangle in 100% of the pixels, positions and normals equal to the bit); final image 77.3 / 77.5 dB |
| The same frame with the camera set from outside (`--camera`, the pose of Falcor's frame): every camera matrix recomputed | same triangle in 100% of the pixels, positions within 2e-6; 77.3 dB |
| Phone: the app (`--scene=cornell-box --variant=anim --dt=0.0333333 --save-at=30`) against `ncr_replay --networks npu --frames 30 --dt 0.0333333` | `display.bin`, `trained.ckpt`, `schedule.txt` identical to the byte |
| Phone: switching through six scenes in the app | 2.9 to 3.6 s per load (0.2 s when the driver has the pipelines), resident memory 263 to 327 MB, back to 285 MB afterwards |

`track_check.py` needs a bake of a later frame of the same scene with the clock at the track's rate
(`NCR_SMOKE_FPS=30`, `NCR_BAKE_FRAME=<n>`); `replay_compare.py --reference <bake>` matches resources by
the names they are bound with, since two bakes number them independently.

### sibenik: a scene whose training samples differ between the two GPUs

`media/scenes/sibenik` (2026-11-26; animated variant only: a camera path, nothing else moves) is the
tenth scene and the first with normal maps. It needed nothing new: `bake_scene.py sibenik anim`,
`push_scenes.py sibenik` (84 MB on the phone), and the app lists it. On the phone it runs at 240-270 ms
a frame, and 31 frames of the replayer on the NPU against Falcor's frame 30 give the same schedule and
clock and an image 42.6 dB from Falcor's (the PC replay: 49.9 dB).

What is different here is how alike the training is. The weight updates of 31 frames against Falcor's:

| | PC replay | Phone, MLPs on the NPU | Phone, MLPs on its CPU |
|---|---|---|---|
| Hash grids (cosine) | 0.997 | 0.90-0.92 | 0.91-0.92 |
| DiffNet / SpecNet | 0.9994 / 0.9994 | 0.979 / 0.991 | 0.973 / 0.994 |

(bathroom on the phone: 0.999 and 0.992-0.9995.) `train_compare.py`'s limit is 0.9, and the bake with
the project's defaults falls just under it for one of the grids (0.899). The cause is not the NPU
(the CPU column) and not `randomTrainDir` (off in the second and third column's bakes). It is the
normal maps:

| First frame, training samples (LHS / RHS) that land where Falcor's do (within 1e-3) | |
|---|---|
| PC replay | 99.95% / 99.83% |
| Phone | 84.7% / 72.1% |
| Phone, the scene without its normal maps (`scene-nobump.pyscene`) | 99.3% / 98.2% |

RandomSmooth walks from the camera over several bounces before it keeps a point. The two GPUs filter
textures a little differently (at the primary hits the albedo differs by more than 1e-3 in 44% of the
pixels, by more than 1e-2 in 0.08%), a normal map turns that into a slightly different bounce
direction, and the walk ends a little further along the same surface (median 0.055 in a scene 10
across). Where a sample does land in the same place, its normal is the same. So the phone trains on
samples drawn the same way from the same scene, not on the same samples; that the filtering's
rounding is the difference between the drivers is the likely reading, not something a probe has shown.

The G-buffer also differs in 0.28% of the pixels, all on the column capitals: there the model has
triangles twice in the same place (433 exact duplicates, 0.3% of the scene's area, in and between
`kamen_zid` and `stupovi`), and each GPU returns one of the two. The positions are equal.

### What the phone's driver does differently

Each of these made the first replays on the phone wrong while the PC was right. The first two are
reproduced by `ohos/probes/gpu`.

1. **A load from a storage image after a store to the same texel, in the same invocation, returns the
   value from before the store** (test `readback`: 0 of 4,096; the store itself lands, and storage
   buffers behave). ResolvePass read the throughput from `gColor`, stored the product and read `gColor`
   back for the next pass, which therefore got the bare throughput: a white image. It now keeps the
   result in a local. No other NCR shader reads an image back after writing it.
2. **At most 65,535 thread groups per dimension, and a larger dispatch runs only that many without an
   error.** ConeTrace is dispatched with one group per specular sample (146,725 here), so half of the
   samples were never traced. Its shader already strides a group over further samples when there are
   fewer groups than samples; the replayer caps the group count at the device limit and sets the stride.
3. **Descriptor arrays are indexed per group unless the access is decorated NonUniform**, as Vulkan
   specifies. Falcor's material system indexes its texture and sampler arrays by material without the
   decoration, and the Slang version it ships does not emit it on the pointer even when asked, so pixels
   took the texture of a neighbour's material (part of a picture showed its wooden frame). `spirv_fix.py`,
   run by `bake_pack.py`, adds the decoration to every access into an array of images or samplers with a
   non-constant index, and declares the capabilities.

4. **A pass that leaves through a `return` inside its branches can lose a local of the invocations that
   stay** (2026-12-02; seen in ResolvePass as the stage4-ver5 snapshot wrote it for the render windows,
   not reduced to a probe). The pass loads the pixel's colour, multiplies it by the network's output
   and stores it in one of two branches, each of which first returns when the pixel is not in the
   current window; a pixel without a network row (an emitter, the sky) skips both and writes the
   colour it loaded to a second image. On the Maleoon that colour came out as zero whenever the
   pixel's subgroup, 32 invocations, two rows of 16 pixels, also held a diffuse pixel of the
   window: the ceiling light of cornell-box had a black rim on three sides, the window of kitchen a
   band of black blocks under its blind (24 dB against Falcor after 300 frames). FirstSmoothPass had
   written the right colour (a diagnostic bake showed the right branch, emission and throughput for
   those pixels). ResolvePass now decides first whether the pixel is in the window, returns in one
   place and applies the factor afterwards; the same picture on the desktop, no black pixel on the
   phone.

5. **A raster stage whose module declares the `RayTracingKHR` capability loses the device at the first
   draw** (2026-12-06; `VK_ERROR_DEVICE_LOST`, the pipeline itself is created without an error). Slang
   declares the capability for any module that imports Falcor's scene, whose block has an acceleration
   structure among its members, whether the stage touches one or not. Found by taking things out of
   the draw one at a time: no draw at all runs, one geometry fails, a fragment stage that writes
   constants fails, a vertex stage without the scene runs, and the baked vertex stage with only the
   capability removed runs. `spirv_fix.strip_unused_ray_tracing`, run by `bake_pack.py` on raster
   modules, removes the ray tracing capabilities and extensions from a module that has neither an
   acceleration structure nor a ray query type. (The scene's buffers also need the vertex and index
   buffer usage flags for a draw; the PC's driver did not mind their absence.)
6. **A block of 8x8 pixels of a render target is not stored again when the draw leaves in it what
   the draw before left** (2026-12-06; what Arm calls transaction elimination). That is only right
   if nothing else writes the texture in between, and the first rasterized G-buffer drew the pixel's
   colour straight into `gColor`, which ResolvePass then multiplies by the networks' answers. The
   draw gives every glossy pixel the colour 1, frame after frame, so from the second frame on its
   blocks kept the previous frame's resolved colour and the answers multiplied up: a single frame
   was right, 61 frames were not (sponza: glossy pixels at 0.19 of their brightness; living-room:
   values up to 1e5), and the PC runtime was right on the same bake. Seen in the numbers: after two
   frames without training, 82% of the pixels that were glossy in both frames were wrong and 4% of
   those that had just become glossy; all pixels of an 8x8 block glossy in both frames: 99.99%
   wrong. Rule: **no compute pass writes a texture a draw renders into.** The pass now draws the
   colour into a texture of its own, which GBufferFinish copies into `gColor`, and clears each
   target to what a pixel without a surface must hold instead of completing it in a compute pass.

7. **In a shader that loads both 16-bit and 32-bit indices, part of the 32-bit loads return wrong
   indices** (2026-12-07; not reduced to a probe). Falcor's `Scene::getLocalIndices` loads a
   triangle's three indices as `uint16_t3` or as `uint3`, by the mesh, wherever a scene has meshes of
   both formats (a mesh of more than 65,535 vertices has 32-bit indices): bathroom2, living-room-2,
   sibenik, sponza and veach-ajar. In SampleRHS, which reloads a training sample's shading data from
   its hit record, a sample on sponza's Buddha (293,232 triangles, 32-bit indices) got the vertices of
   another triangle for 98% of its triangles from index 131,072 on and for none below 65,536 (a
   diagnostic bake wrote why each training path ended: the BSDF sample failed, because the reloaded
   normal faced away from the view direction). Its eight paths found no target, so the network
   learned black there; it was found when the sampling of the training samples from the screen
   (above) put a sixth of the samples on the Buddha and the statue turned dark on the phone within 60
   frames (25.3 dB against Falcor). The bakes made before show it in every scene with a large 32-bit
   mesh, phone against the PC runtime, samples seen from the front without a target: sponza's Buddha
   75% against 0.8% (triangles from 131,072 on), living-room-2 58% against 0%, veach-ajar's three
   meshes of 78,176 triangles 9-51% against 0-1%, bathroom2 21% against 0%; meshes with 16-bit
   indices 0.1-0.8% on both. So since the port began, the phone's training lost the samples on those
   meshes. The rasterized G-buffer's fragment stage, which reloads the same data, was right (its
   normals agree with Falcor's). `SplitIndexBuffer::Load16b` (`Source/Falcor/Scene/SceneTypes.slang`,
   a local change to Falcor) now takes the three 16-bit indices out of two 32-bit loads: the same
   values on every GPU (the desktop's G-buffer, training samples and paths are identical to the
   bit), and the phone agrees with the PC runtime on every mesh of the four scenes (0-0.8% against
   0-0.7%). All bakes were made again with it.

A 16-bit index load at a byte offset that is not a multiple of four, as Falcor does for every odd
triangle, was suspected first and is fine (test `load16`): it is the two formats in one shader.

### The driver's stall when ConeTraceScreen's pipeline is bound (2026-12-10)

The frame timeline recorded on 2026-12-08 showed the render thread stopping for 25-33 ms a frame on
average inside one call, `vkCmdBindPipeline` for ConeTraceScreen, while the GPU and the NPU had nothing
to do. It happened in 35-42 of 60 frames and reached 98 ms. What it is, and what took it away:

**It is memory.** `binddiag` (`NCR_BIND_DIAG=1`, `Bake::bindDiagnosed`) showed wall time equal to system
CPU time, no page faults and no voluntary context switches: the thread is inside a syscall, not waiting.
`hiperf record -e hw-cpu-cycles --kernel-callchain` on the phone named the path:
`Bake::dispatch` -> `vkCmdBindPipeline` -> `libmaleoon_v300.so` -> `ioctl` -> `devhost_fops_ioctl` ->
`hvgr_ioctl_mem` -> `hvgr_mem_allocate` -> `hvgr_mem_alloc_pages`, and under it the kernel's page
allocator (`__alloc_pages`, `get_page_from_freelist`), the zeroing (`vzalloc`), the cache maintenance
(`dcache_clean_poc`) and the GPU page tables (`smmu_*`, `hvgr_mmu_entry_invalid`).

**How much.** The driver counts pages in `/sys/kernel/debug/hvgr0/mem/pages` (root; `alloc`, `free`,
`sync`, `clear`, `shrink`, and the pools' size). Read before and after every bind: a slow bind of
ConeTraceScreen takes 15,000-31,000 pages (60-120 MB) from the kernel at about 1.8 µs a page, a fast one
takes none, and no other pass takes more than 50. The driver's context pool rises and falls by exactly
16,384 pages (64 MB) around it: that is what this shader needs. Its page pool holds about 70 MB while the
app runs (`dev pool` in the same file; `pool_cfg` reports 18,190 pages when the phone is idle and the
driver sets it itself - writing a larger value changes nothing while the app runs). So one allocation
nearly fills the pool: the pool can serve one bind and the next one has to go to the kernel, which is why
the stall appeared in about half the frames.

**Why this shader.** ConeTraceScreen is 1.23 MB of SPIR-V, four times the next-biggest pass, compiled by
Slang into a single `main` of 304,000 words with 3,265 local variables; the driver needs 8.8 s to create
the pipeline (SampleRHS 0.74 s). A shader that spills that much needs a large per-thread scratch, and
64 MB is what the driver reserves for it. `VK_KHR_pipeline_executable_properties` is not on this device,
so the driver's own figure cannot be read.

**The fix: a group of passes keeps its command buffer** (`Runtime::State::record`, setting
`keepCommandBuffers`, on by default; `--set keepCommandBuffers=0` or the app's `--set=keepCommandBuffers:0`
for the old behaviour). The runtime used to allocate a command buffer per group of passes and free it at
the submit, which gives the driver back the 64 MB; now each group (named after its first pass) keeps its
own and is recorded into it again next frame. The recorded commands are the same, and every submit waits
for its fence before the buffer is recorded again. Measured on the Mate 80 Pro, bathroom `static-dgi`,
640x360:

| | bind of ConeTraceScreen | record (CPU) | a frame |
|---|---|---|---|
| a fresh command buffer every frame | 25-26 of 60 binds slow, 14-16 ms a frame | 31.7 ms | 167.4 / 172.7 ms |
| the group keeps its command buffer | 1 of 60 (the first), 0.5 ms a frame | 6.6 ms | 153.8 / 155.8 ms |

The two frame times per row are the app, run twice in each order so that the phone's warming does not
decide the result; the GPU's own time is unchanged (89.8 / 90.3 against 91.4 / 92.9 ms). In the replayer,
with the setting turned on and off every 20 frames inside one run (`--set-at`), the steady state is
116.1 ms a frame against 124.3 ms. The results do not change: one frame of the bake written with and
without it differs exactly as two runs with it differ (the ray budget's atomics; 2,077 against 3,278 of
921,600 bytes of the picture, largest difference 12 against 15).

What did not help, each tried and measured: reusing command buffers from a shared spare list
(`NCR_CB_REUSE`, the buffer a group gets is not the one it had); a command buffer that keeps the pipeline
bound and is never submitted (`NCR_KEEPALIVE`: every command buffer needs its own 64 MB); binding the
pipeline at the top of the frame in a worker thread with a command pool of its own, or in the group's own
command buffer before the group runs (binding another pipeline in between releases the memory again);
raising `pool_cfg` while the phone is idle. The 64 MB would also go away if the shader were smaller or
split, which is a change to the Falcor pass and is not done.

### The render batch in one window (2026-12-10)

`NeuralRadiosity::render()` passes the render batch through the networks in windows of
`RayBatchBuffer::ioCapacity()` rows, one inference per window: `renderIOChunks()` is 2 for the cluster
modes with a depth bank (the default `ClusterReuse+Rolling`) and 1 otherwise, and the recorded frame
marks the loop with `host <k> windows <capacity>`, which the runtime replays. **The phone's bakes are
made with one window since 2026-12-10** (`renderIOChunks: 1` among `bake_scene.py`'s phone defaults,
next to `gbufferPrePass: False`); the desktop keeps two.

Two windows cost more than the extra call: each window's rows round up to a whole NPU tile of 65,536,
and the whole chain after the compaction runs twice. bathroom `static-dgi` at 640x360 has 130,775
specular rows and no diffuse rows, i.e. 297 rows less than two full tiles, so the split turns 2 tiles
into 2 + 1:

| bathroom `static-dgi`, in the app | inference calls / tiles | NPU inference | encode (grid lookups) | decode + Resolve + CompactPass + SpatialReuse | a frame |
|---|---|---|---|---|---|
| two windows | 2 / 2 + 1 | 12.5 / 13.2 ms | 21.5 / 21.8 ms | 16.0 / 15.1 ms | 127.2 ms |
| **one window** | **1 / 2** | **7.6 / 6.5 ms** | 21.3 / 21.0 ms | **11.1 / 10.3 ms** | **117.7 ms** |

Each variant was measured twice (A B B A) with the phone cooling in between, and the frames are the app's
30-frame average at frames 120 to 210 (a frame falls over the first hundred frames of a run). The encode
is per-row work and does not change. In the network variant one window is 2 + 2 tiles in one call instead
of 2 + 0 and 1 + 2 in two.

**The cost is memory**: the shared network I/O buffer is sized by the window, so it doubles. In
bathroom's bake `render.specInput` goes 14,811,264 -> 29,556,864 bytes (115,713 -> 230,913 rows of 128 B)
and `render.specColor` 1,851,392 -> 3,702,784, i.e. 16.6 MB more at 640x360. At the desktop's 1280x720 it
would be 66 MB, for nothing (CUDA has no tiles and one call is no cheaper), which is why only the phone's
bakes change.

**Checked** on the PC replayer against Falcor's reference for both modes: `static-dgi` (one call, 2 tiles,
130,775 specular rows as Falcor) and the network variant (one call, 2 + 2 tiles, 92,423 diffuse and
130,775 specular rows as Falcor), both "the final image and the G-buffer agree with Falcor"; the cluster
history differs by 0.84% of its bytes where the two-window bake's own replay differs by 1.02% (the ray
budget's atomics). Scratch: `ohos/_build/s10`.

### Four waits for the GPU a frame instead of nine (2026-12-10)

The runtime replays Falcor's recorded frame, and it used to submit and wait for the GPU at every host
step of it, i.e. wherever Falcor syncs with CUDA or reads a count back: nine times a frame in the baked
mode. A submit that is waited for costs the phone about 1.4 ms beyond the GPU's own work (launch and
wake-up), and the CPU and the GPU take turns where they could overlap. With the setting **`fewerSubmits`**
(on by default; `--set fewerSubmits=0`, the app's `--set=fewerSubmits:0`, is the flow as it was) the frame
waits only where the host or the NPU reads what the GPU wrote (`Runtime::State::flush` has the list):

| wait | what is submitted | why it stays or goes |
|---|---|---|
| 1 | G-buffer, TrainSample, SampleRHS, the RHS batch's compaction | gone with the baked table: `infer rhs` read a count that is zero by construction (`knownEmpty`; the counter is still checked at the next wait) |
| 2 | the RHS batch's encode pass, zero rows | gone with it |
| 3 | ResolveBatch, the LHS batch, ConeTrace, SpecPrimary, ResolveRHS, CompactPass | **stays**: `readcounts render`, the specular count sizes the cluster passes' dispatches |
| 4 | ClusterReproject, ConeTraceScreen, MirrorAlbedoHalf, ClusterSpatialReuse | gone: the training step needs the LHS counts, which wait 3 made readable (`countsPending` says when not); these passes go with wait 5 |
| 5 | training inputs and targets | **stays**: the NPU reads the tiles |
| 6 | grid gradients, the two grids' optimizers | not waited for (`flushAsync`): the CPU's MLP optimizer needs nothing from the GPU and runs meanwhile |
| 7 | the render batch's encode | **stays**: the NPU reads the tiles |
| 8 | outputs to rows, ResolvePass, post filters, previous-frame copies | not waited for where the caller asks (`Runtime::frame(seconds, leaveTail)`, the app): the display pass, submitted to the same queue, runs after it |
| 9 | the app's tone mapping and copy to the swapchain image | **stays**; `Runtime::finishFrame()` after it closes what was left |

The commands recorded and their order on the GPU are the same; a queue runs its submits in order, which
is what lets a later submit depend on one that was not waited for. In the network mode waits 1 and 2 stay
(the RHS batch has rows there).

**Checked.** PC replayer, old against new flow, with two runs of one flow as the noise floor (the cluster
history is not reproducible): bathroom `static-dgi` 31 frames, its network variant, a two-window bake of
it, sponza `anim-dgi` and cornell-box `anim` (16 frames each): `trained.ckpt` identical to the byte in
all five, `schedule.txt` equal, the final image 49.1-57.8 dB where two runs of one flow are 49.2-57.1 dB;
frame 0 "agrees with Falcor" either way. The app on the Mate 80 Pro at frame 60, bathroom `static-dgi`,
two runs each: `trained.ckpt` identical, image 67.4-68.8 dB against 68.2-68.5 dB.

**Measured** in the app on the Mate 80 Pro (Maleoon 935), bathroom `static-dgi` 640x360, the frame
timeline of frames 120-419, order off, on, on, off, then on with the GPU's and the memory's frequency
pinned:

| | frame (median) | GPU busy | CPU alone | all three waiting | waits | GPU frequency (mean of 100 samples) |
|---|---|---|---|---|---|---|
| `fewerSubmits` off | 131.7 / 131.1 ms | 87.6 / 87.3 ms | 18.3 / 17.7 ms | 9.5 / 9.4 ms | 9 | 463 / 473 MHz |
| **on** | **115.5 / 113.9 ms** | 81.5 / 80.7 ms | 13.5 / 13.3 ms | 3.2 / 3.2 ms | 4 | 528 / 518 MHz |
| on, frequencies pinned | 86.7 ms | 55.0 ms | 13.1 ms | 2.9 ms | 4 | 933 MHz |

A frame is 16-17 ms shorter, more than the five waits alone (about 7 ms at 1.4 ms each): the CPU's MLP
optimizer (2.5 ms) and the swapchain acquire now overlap GPU work, and the GPU's own time falls by about
7%, with the same passes, while the governor gives it about 11% more frequency (the GPU stops less often
in a frame). The app's log, frame plus present, 30-frame averages: 122-123 -> 105-106 ms (the frame's
last passes are no longer waited for inside the runtime, so their time shows under present: compare the
sum). One run each in other bakes, same measure: bathroom `static` (network) 245 -> 225 ms, sponza
`anim-dgi` 131 -> 111 ms, cornell-box `anim` 209 -> 191 ms.

**The driver's stall is rare, not gone**: in the 2,640 frames recorded that night four frames stalled
at ConeTraceScreen's bind (52-77 ms), two with each flow; the 60-frame recordings of the morning had
happened to hold none.

Left: wait 3 could go with an indirect dispatch (the count stays on the GPU), and the display pass could
hand over to the present with its semaphore instead of a fence the host waits for; neither is tried.
`ohos/tools/timeline_chart.py` counts the waits and the submits not waited for, and takes a waited
submit's cost as its time less the GPU's busy time in it. Scratch: `ohos/_build/s11` (`record4.sh` and
`runs4` are the table above, `pc/cmp.py` the comparison of two replays, `verify_app.sh`, `others.sh`).

### The GPU works while the NPU does (2026-12-10)

With the waits reduced, the NPU's two jobs were still time the GPU sat out: 9.4 ms of training with only
the table's lookup (1 ms) beside it, and 7.7 ms of inference with nothing. Two settings, both on by
default and both resting on `fewerSubmits`, put GPU work there:

- **`trainBesideCluster`**: the training step's inputs are encoded right after `readcounts render`, before
  the cluster passes instead of after them, in a group of their own (`trainPrepare`); the cluster passes
  (ClusterReproject, ConeTraceScreen, MirrorAlbedoHalf, ClusterSpatialReuse) and the table's lookup are
  submitted behind it, the host waits for the first group only (`waitFor`) and starts the NPU on the
  gradients while the GPU goes on (`trainStep`, `trainRun`). The order may change because the training
  step reads the LHS batch and the grids' training copies, and the cluster passes touch neither. It
  needs a recorded frame whose training part is complete when the render counts are read (every bake of
  the Vulkan backend's deferred training step; `earlyTrainStep`, found at load, otherwise the old order).
- **`encodePerTile`**: the render batch's grid lookups are one submit per NPU tile (`EncodeInputs` has a
  `first` sample in its push constants; `NetworkBackend::infer` takes a first tile), none waited for at
  the submit; the NPU takes a tile when its encode is done and the GPU encodes the next one meanwhile.
  The kept command buffers of these groups go by a key with the tile's number (`record(name, key)`).

**Checked.** PC replayer, five bakes (bathroom `static-dgi` 31 frames, its network variant, a two-window
bake, sponza `anim-dgi`, cornell-box `anim`), the flow before against each setting alone and both:
`trained.ckpt` identical to the byte in all fifteen comparisons, `schedule.txt` equal, the final image
53.0-63.7 dB where two runs of the new flow are 52.9-64.5 dB; frame 0 "agrees with Falcor". The app at
frame 60, two runs each: `trained.ckpt` identical, image 67.7 dB against 68.2-68.9 dB between two runs
of one flow.

**Measured** in the app on the Mate 80 Pro, bathroom `static-dgi` 640x360, frames 120-419, order before,
both, first alone, second alone, both, before, then both with the frequencies pinned:

| | frame (median) | GPU busy | GPU and NPU at once | NPU alone | waits | GPU frequency (mean of 100 samples) |
|---|---|---|---|---|---|---|
| before (`fewerSubmits` alone) | 116.0 / 113.7 ms | 81.4 / 80.5 ms | 1.0 ms | 16.1 ms | 4 | 524 / 520 MHz |
| `trainBesideCluster` alone | 84.6 ms | 64.5 ms | 9.8 ms | 7.3 ms | 4 | 735 MHz |
| `encodePerTile` alone | 109.2 ms | 80.0 ms | 5.7 ms | 12.2 ms | 5 | 542 MHz |
| **both** | **79.5 / 78.9 ms** | 63.2 / 62.9 ms | 14.5 / 14.3 ms | 3.5 ms | 5 | 783 / 756 MHz |
| both, frequencies pinned | 71.8 ms | 56.4 ms | 14.5 ms | 3.5 ms | 5 | 933 MHz |

A frame is 35 ms shorter, where the overlap itself is 13 ms. The rest is the GPU's own time: the same
passes take 17.6 ms less, because a GPU that no longer stops for the NPU's training gets about 47% more
frequency from the governor (SampleRHS 18.9 -> 14.2 ms, PostFilterPass 6.2 -> 4.0 ms). The gap to pinned
frequencies is 7 ms where it was 27 ms. The app's log, frame plus present: 102-108 -> 70-71 ms, pinned
63-64 ms. Other bakes, one run each, frames 90-150 of the app's log, frame plus present: bathroom `static`
(network; 2 + 2 inference tiles, four encode submits) 225 -> 186 ms, sponza `anim-dgi` 110 -> 90 ms,
cornell-box `anim` 192 -> 157 ms; living-room-2 `anim-dgi` at frame 150, where its frame is still
falling, 119 -> 95 ms. No errors in any.

The NPU's inference of a tile is a little slower beside the GPU's encode (4.4 ms against 3.8 ms). What is
left of the NPU's time alone is the last tile's inference: nothing in the frame is independent of it.
The driver's bind stall showed in 5 of these 2,100 frames (22-74 ms), in both flows.
`ohos/tools/timeline_chart.py` counts a wait where the host really sat on a fence (groups closed one
after the other are one wait). Scratch: `ohos/_build/s11` (`record5.sh` / `runs5` are the table,
`pc/verify2.sh`, `verify_app2.sh`, `others2.sh`).

### The frustum culling reads a copy of the camera matrix (2026-12-10)

`Bake::draw` tests every geometry's bounds against the view frustum before it records the G-buffer's
draws, and it read the camera matrix for that straight from the scene block's mapped memory: 16 floats
for each of 8 corners of each of bathroom's 852 geometries, from memory that is slow to read on the
phone. It copies the matrix to the stack first now. Same culling (851 of 852 geometries), the G-buffer's
eight targets identical to the bit on the PC.

Mate 80 Pro, bathroom `static-dgi`, the app's frame timeline of frames 120-419, two packages that differ
in this line only, order without, with, with, without: recording the draws 4.1 / 4.2 -> 2.3 / 2.4 ms of
CPU time, **a frame 78.6 / 79.2 -> 76.2 / 76.0 ms** (70.2 ms with the frequencies pinned). The 4.5 ms the
timeline page had named for the culling was the whole recording of the draws: reading the matrix was
1.9 ms of it, and the 2.3 ms left is the loop's draw commands, 851 of them, recorded anew every frame
(not looked at further). Scratch: `ohos/_build/s11` (`record6.sh`, `runs6`, `hap/`).

### Frames that overlap (2026-12-11)

Inside a frame the GPU, the NPU and the CPU already worked side by side, but one frame followed the
other: the app waited for its display pass before the present, and the next frame began when the GPU had
nothing left. At that boundary the GPU idled through the last NPU tile (3.6 ms) and through the host's
work at a frame's start (the present, the panel, recording the G-buffer's draws). Two settings, both on by
default, both on top of `fewerSubmits`:

- **`frameOverlap`** (the first tier): the app submits its display pass and presents without waiting for
  it (the present waits on the pass's semaphore), and the runtime does not wait at a frame's start for
  what the frame before left (`Runtime::tailCarried`, `Presenter::present(display, wait)` / `finish`). The
  frame's last passes (outputs to rows, ResolvePass, the post filters, the previous-frame copies) and the
  display pass run while the host prepares the next frame. Allowed where those passes bind nothing of the
  scene, which the next frame's start writes (`scenePasses`, `groupReadsScene`); a call whose uniform
  block the carried passes still use, or a kept command buffer that is still on the GPU, is waited for
  first (`beforeCall`, `record`).
- **`earlyNextFrame`** (the second tier): when the last window's encodes are submitted, the runtime asks
  the caller for the next frame's input (`Runtime::frame(seconds, leaveTail, nextFrame)`), updates the
  scene, records the next frame's passes up to the first step that needs the host (`waitsForHost`: in
  the baked mode everything before `readcounts render`, i.e. the G-buffer, the training samples, the RHS
  paths and the LHS batch) and submits them behind the encodes, ahead of this frame's own last passes
  (`startNext`, `runProgram(from, early)`). The GPU then runs them while the last tile is inferred. What
  both frames would use at once gets a second instance, made at the first use (`Bake::makeTwins`: in
  bathroom six G-buffer textures and five render batch buffers, 25.5 MB), with descriptor sets and a
  framebuffer of their own; a frame uses the instance of its parity (`Bake::twin`), and so do the
  runtime's own passes on them (prefix sums, the outputs' rows, the previous-frame copies) and the
  caller's display pass (`Runtime::outputImage`). The runtime refuses, with a line that says why, a bake
  in which the two frames share something that cannot have a second instance.

Order on the GPU's queue in the steady state: G-buffer and training batch of N+1, last passes of N,
display of N, training inputs of N+1, cluster passes, grid optimizers, the encodes, G-buffer of N+2, ...

**What it costs.** With the second tier a frame's picture is shown later by about the time of the next
frame's first passes (20 ms in bathroom), and the next frame's camera is read that much earlier; 22-26 MB
for the second instances; and it is not used while the scene's geometry moves (the acceleration
structure is rebuilt in the scene's update and waited for): such a frame has the first tier only. A
setting changed in the panel reaches the frame after the one already started.

**Checked.** PC replayer (`ncr_replay --overlap` runs frames as the app does), five bakes, frames one
after the other against the first tier and against both, two runs of the latter as the noise floor:
`trained.ckpt` identical to the byte in all, `schedule.txt` equal, the final image 52.5-63.5 dB where two
runs are 53.0-63.9 dB. The app at frame 60 (the saved frame starts no next one): `trained.ckpt`
identical, image 66.7-68.9 dB against 67.4-68.0 dB. Switching scenes in the running app (four switches, a
variant with moving geometry among them): no error.

**Measured** in the app on the Mate 80 Pro, bathroom `static-dgi` 640x360, the frame timeline of frames
120-419, order off, first tier, both, both, first tier, off, then both with the frequencies pinned:

| | frame (median) | GPU busy | CPU alone | all waiting | NPU alone | GPU frequency (sampled) |
|---|---|---|---|---|---|---|
| frames one after the other | 76.6 / 77.0 ms | 62.2 / 62.3 ms | 8.3 / 8.6 ms | 2.5 / 2.6 ms | 3.6 ms | 769 / 784 MHz |
| `frameOverlap` | 67.2 / 67.3 ms | 59.0 / 59.2 ms | 3.7 / 3.9 ms | 1.2 ms | 3.5 ms | 850 / 874 MHz |
| **`frameOverlap` + `earlyNextFrame`** | **57.5 / 57.5 ms** | 57.1 ms | 0.2-0.3 ms | 0.1 ms | 0.0 ms | 933 / 932 MHz |
| both, frequencies pinned | 57.4 ms | 57.1 ms | 0.4 ms | 0.1 ms | 0.0 ms | 933 MHz |

The GPU is at work for 57.1 of a frame's 57.5 ms, and the governor gives it the top frequency by itself:
pinning changes nothing any more. The app's own log, wall time loop to loop: about 77 -> 66-70 -> 57.5 ms.
Other bakes, one run each, the log's wall time at frames 61-150, off -> on: bathroom `static` (network;
the early part ends at the RHS batch's inference there) 193 -> 167 ms, sponza `anim-dgi` (the camera
moves) 95 -> 78 ms, living-room-2 `anim-dgi` 113 -> 100 ms, cornell-box `anim` (geometry moves: first tier
only) 164 -> 159 ms. The thermal zone reads about 60 C after a recording with both tiers (55 C without).

**The frame's time is the GPU's time now, on this phone** (not on the Mate 90 Pro Max, next section). What
the NPU and the CPU do is hidden beside it, so a shorter frame needs GPU passes that are faster or fewer (SampleRHS 11.4 ms, the render encode 13.5 ms,
ConeTraceScreen 5.7 ms, ...).

**The timeline recorder follows a command buffer across frames** (`replay_timeline.h`: two query pools
in turn, a command buffer is listed in the frame the host closed it in, with the runtime's frame its
passes belong to), and `timeline_analysis.py` puts the GPU's segments on the host clock before it cuts
them at the frames' boundaries. The app's log has the loop's wall time (`wall`), and its panel shows that:
with overlapping frames the waits inside a frame no longer add up to a frame. Scratch:
`ohos/_build/s11` (`record8.sh` / `runs8` are the table, `record7.sh` / `runs7` the same by the log's wall
time, `pc/verify3.sh`, `verify_app4.sh`, `others3.sh`).

### The same flow on the Mate 90 Pro Max (2026-12-11, measurements only, nothing changed)

Every timeline before this one is from the Mate 80 Pro (Kirin 9030 Pro, Maleoon 935). The same package and
the same bake on the Mate 90 Pro Max (Kirin 9050 Pro, Maleoon 955), bathroom `static-dgi` 640x360, 300
frames each, two runs where two numbers are given:

| | frame (median) | GPU busy | NPU busy | both at once | NPU alone | CPU alone | all waiting | GPU frequency (sampled) |
|---|---|---|---|---|---|---|---|---|
| **Mate 90 Pro Max, defaults** | **50.2 / 50.3 ms** | 43.9 / 44.0 | 20.4 / 20.7 | 16.0 / 16.2 | 4.4 / 4.6 | 1.9 / 1.8 | 0.0 | 856 MHz |
| ... GPU and DDR pinned | 46.8 ms | 39.8 | 20.3 | 15.0 | 5.2 | 1.8 | 0.0 | 1056 MHz |
| ... `frameOverlap:0` | 78.9 / 78.5 ms | 60.3 / 60.3 | 20.7 / 20.6 | 14.2 / 14.1 | 6.5 | 10.0 / 9.8 | 2.2 / 2.3 | 511 / 516 MHz |
| **Mate 80 Pro, defaults** | **57.5 / 57.5 ms** | 57.2 / 57.2 | 18.4 / 18.5 | 18.4 / 18.5 | 0.0 | 0.2 / 0.3 | 0.0 | 933 / 932 MHz |
| ... GPU and DDR pinned | 57.4 ms | 57.2 | 18.4 | 18.4 | 0.0 | 0.4 | 0.0 | 933 MHz |
| ... `frameOverlap:0` | 77.0 / 76.6 ms | 62.3 / 62.2 | 18.2 / 18.2 | 14.6 / 14.6 | 3.6 | 8.7 / 8.4 | 2.5 / 2.4 | 784 / 769 MHz |

| pass, ms a frame | Mate 80 Pro | Mate 90 Pro Max | ... pinned |
|---|---|---|---|
| grid lookups to tiles (render), both tiles | 13.5 | 7.8 | 7.3 |
| SampleRHS | 11.5 | 11.4 | 9.6 |
| ConeTraceScreen | 5.7 | 4.3 | 4.0 |
| ClusterSpatialReuse | 3.7 | 2.6 | 2.6 |
| PostFilterPass | 3.6 | 2.2 | 1.9 |
| grid gradients | 2.4 | 1.8 | 1.5 |
| GBufferRaster | 2.2 | 1.8 | 1.5 |
| ConeTrace | 1.8 | 1.8 | 1.4 |
| the two grid optimizers | 3.5 | 2.8 | 2.8 |
| training inputs and targets | 1.2 | 0.6 | 0.6 |
| all 38 passes of a frame | 57.3 | 43.9 | 39.8 |
| NPU: one training run, 8,192 samples | 9.9 | 12.6 | 12.9 |
| NPU: one inference tile | 4.2 | 3.9 | 3.7 |

**On this phone the frame waits for the NPU's training.** The cluster passes beside it shrank from 11.6 to
8.6 ms and the training run grew from 9.9 to 12.6 ms (the NPU sat at its top frequency, 1250 MHz, all the
time), so the GPU has nothing to do for 6.2 ms between the cluster passes and the grid gradients: 4.4 ms
while the NPU still computes, 1.8 ms of hand-over after it (0.7 ms until the CPU has fetched the weight
gradients, recorded and submitted, the rest until the idle GPU starts). That one gap is all but 0.1 ms of
the GPU's idle time in a frame. Work that does not need the gradients would fill it: the next frame's
first passes do not, and stand whole beside the last inference tile now; moving some 6 ms of them up
would have that frame's camera read earlier still. Not tried.

**SampleRHS and ConeTrace, the two ray passes of the training batch, are no faster than on the Mate 80
Pro** under the governor, which gives this GPU 856 of 1056 MHz; they follow the clock (pinned 9.6 and
1.4 ms), as PostFilterPass, GBufferRaster and the grid gradients do, while ClusterSpatialReuse, the encodes
and the optimizers hardly move with it. Without the frame overlap the phone is no faster than the Mate 80
Pro at all: its GPU then idles a quarter of the frame and is given half its top frequency.

**Checked.** The app at frame 60 on this phone, overlap off and on, two runs each: `trained.ckpt` identical
to the byte in all four, images 63.8-67.0 dB apart; against the Mate 80 Pro's frame 60 the image is 52 dB,
the mean brightness within 0.1%.

**Recording on this phone.** The app spends 55-58 s creating its pipelines at every launch (11 s on the
Mate 80 Pro), and for 12-15 s after the first frame the host's submits and the work around them cost
about 5 ms a frame instead of 2, so the runs above are frames 400-699 (`--timeline=400:300`, the app left
running for 120 s; with `frameOverlap:0` 140 s); frames 120-419, recorded first, give 50.5 and 51.3 ms and the same
pass times. `thermal_zone0` reads only round numbers here: use `thermal_zone1` (board: 31-35 C before a run,
41-51 C after). Scripts, recordings and logs: `ohos/_build/s13`.

**The analysis aligns the two clocks with one line now** (`timeline_analysis.py`, `clock_line`): an offset and
a drift for the whole recording that satisfy every command buffer's bounds at once (not started before its
submit, not ended after its fence was seen), a window of 0.26-0.36 ms in all ten runs above. Aligned frame
by frame, as before, the window is 1 to 1.5 ms when frames overlap, because the queue is never empty and
few submits start at once, and its middle put the GPU's work 0.55 ms too early on the Maleoon 955 and
0.2 ms on the 935. Pass times do not depend on it; "both at once", "NPU alone" and "CPU alone" of earlier
sections do, by a few tenths of a millisecond. `timeline_chart.py` takes a second phone's runs (`"phones"` and
the roles `phone...`), gives both phones' times in the flowchart and the tables, and marks where the GPU
has nothing to do.

### Two GPU passes looked into (2026-12-11, measurements only, nothing changed)

**ClusterSpatialReuse while the camera moves.** sponza `anim-dgi` in the app, the camera on its path
against the camera still (`--set=cameraAnimated:0`), 300-frame timelines: a frame 60.5 -> 81.7 ms, and it
is this one pass, 2.4 -> 28.5 ms (ConeTraceScreen 5.9 -> 6.7 ms, everything else the same or a little
less). The pass gathers clusters from five neighbours for every specular pixel whose mixture is not
locked (32 observations) and skips the gather for a locked one. Under a still camera every pixel locks
within some tens of frames; reprojection under a moving camera keeps them unlocked. The same shows at
the start of a run with a still camera: the cluster passes' group takes 70 ms at frame 1, 56 ms at
frame 30 and 18 ms from frame 60 on. The next section takes the pass apart. Scratch: `ohos/_build/s12`
(`cam.sh`).

**The render batch's encode ("grid lookups to tiles")**, bathroom `static-dgi`, 130,775 specular samples
in two tiles, the phone's replayer with `--per-pass`, frequencies pinned, the pass's shader swapped for
variants (`ohos/_build/s12/encode`: `bench.sh`, the variants' sources):

| variant | time |
|---|---|
| the pass as it is | 13.7 ms |
| no cluster grid lookups / no primary grid lookups | 11.0 / 11.6 ms |
| every sample looks up one position (same reads and arithmetic, cached cells) | 9.2 ms |
| no grid reads at all (the copy and all 64 tile writes stay) | 9.1 ms |
| read a sample's 64 values, write once | 3.4 ms |
| one write a sample, nothing read (the floor: the submit) | 1.1 ms |

So of 12.6 ms beyond the floor, **8.0 ms is not the grids at all**: it is moving each sample's 64 values
from its row into the NPU's channel-planar tile (8.4 million 16-bit stores; reading the rows is at most
2.3 ms of it). The grid lookups are 4.6 ms (cluster grid 2.7, primary 2.1), and that is cache misses in
the two tables (5.4 and 8.7 MB, 112 entries read per sample): the same lookups in cached cells cost
0.15 ms. Two other ways to write the same values were slower: row-wise next to each other 35.5 ms against
15.9 ms for the planar copy of all 64, and four samples a thread with one 8-byte store per channel
19.5 ms. Why a store costs what it does on this GPU is not found.

### A moving camera, and the frames after it stops (2026-12-12, measurements; the flow is unchanged)

On the Mate 90 Pro Max the app fell below 10 fps when the camera was moved by hand. Measured in bathroom
`static-dgi`, 640x360, two views: the scene's own, and one in front of the sink cabinet, where 81% of the
pixels are glossy (the views one walks into have more of them than the scene's own: the hand session's log
has three NPU tiles in nearly every frame). Frame medians over 300 frames, still and moving recorded twice
in alternation:

| view | camera | frame | ClusterSpatialReuse | ConeTraceScreen | the other GPU passes |
|---|---|---|---|---|---|
| sink cabinet, 81% glossy | still | 50.1 / 50.1 ms | 3.6 | 5.8 | 36.0 |
| | moving | **99.1 / 99.2 ms** | **55.0** | 8.4 | 35.4 |
| | the 32 frames after the stop | **112.6 ms** | 46.7 | **26.9** | 35.0 |
| the scene's own, 53-57% | still | 50.6 / 50.2 ms | 2.6 | 4.2 | 37.0 |
| | moving | 75.9 / 76.2 ms | 36.6 | 6.8 | 32.1 |
| | the 31 frames after the stop | 88.7 ms | 35.0 | 20.0 | 32.4 |

**Moving.** `ClusterReproject` caps every pixel's observations at `motionMemory` (4) in any frame whose view
matrix differs from the last one's, so no pixel is locked (32) and every glossy pixel gathers from five
neighbours: 293 to 307 ns a pixel (medians) at every share of glossy pixels from 5% to 84%, against 19 ns
for a locked one, so the glossy share of the view decides how slow a moving frame is. The first moving frame already costs it, and the speed does not matter (2.7 and 40 degrees a
second: 99.5 and 97.9 ms).

**After the stop** the mixtures need 28 more observations, one a frame, so the gather goes on for about 30
frames (3 to 4 s), and these frames are longer than the moving ones: the depth bank of the Rolling mode is
primed again, and for its smooth takeover (`smoothTakeover`) ConeTraceScreen fits a partial mixture for every
pixel in every one of them.

**The pass taken apart** (sink cabinet, moving, 120 frames each, one uniform changed at a time):

| | frame | ClusterSpatialReuse | per glossy pixel |
|---|---|---|---|
| as it is, five taps (twice) | 98.8 / 98.9 ms | 55.1 / 55.0 ms | 294 ns |
| three taps | 80.7 ms | 37.0 ms | 197 ns |
| two taps | 72.1 ms | 27.5 ms | 147 ns |
| one tap | 61.8 ms | 18.0 ms | 96 ns |
| no gather (`enableSpatialReuse` 0) | 52.0 ms | 7.2 ms | 38 ns |
| five taps, `maxGatherRadius` 1 | 93.6 ms | 49.6 ms | 264 ns |
| no limit on far weights (`motionFarWeightStrength` 0) | 98.6 ms | 54.4 ms | 289 ns |

A tap costs 9 to 11 ms at 188,000 glossy pixels, and nearly as much when the taps are the pixel's own
neighbours, so it is the work of a tap (the reads and the arithmetic) and not cache misses. Without the
smooth takeover (`smoothTakeover` 0 in both passes) the frames after the stop go from 119.0 / 119.8 to 97.2 /
96.9 ms; with two taps as well, moving 71.7 ms, after the stop 69.7 ms, and they last 2.2 instead of 3.7 s.
**None of this is in the code: both change the picture, and the picture quality has not been looked at.**

**For recordings** the app takes `--camera=<position>,<target>`, `--camera-sway=<yaw>,<right>,<forward>,<period>[,<first
frame>[,<frames>]]` (the camera swings about the starting view at constant speed, its place a function of time
alone) and `--uniform=<pass>.<member>:<value>` (also `ncr_replay --uniform`: a uniform that wins over the
bake's and the runtime's). The log gives the glossy pixels and the camera with every frame it lists, and the
timeline file the glossy pixels and whether the view changed, per frame. The trained weights are identical
to the byte with and without these changes (PC, 31 frames with `--overlap`). `timeline_chart.py`: `"moves"` in the
meta file makes the page's section on a moving camera, and the entry marked `"main"` (the view of the page's own
run) gives the main flowchart its column of moving times; a flowchart now averages every item's place and
length over all frames that hold the same work and makes the steps from that, instead of taking only the
frames whose steps come in the same order. Scripts and recordings: `ohos/_build/s14` (`record.sh`, `parts.sh`,
`stop.sh`; `lib.sh` holds a lock: two recording scripts on one phone stop each other's app and bring back
each other's files, which spoiled two runs here before they were made again).

### Pass names in frame captures (2026-12-16)

The user's request: FrameProfiler's captures of the app showed the passes without names. Every pass the
runtime records is now a `VK_EXT_debug_utils` label around its commands (`vkCmdBeginDebugUtilsLabelEXT` /
`vkCmdEndDebugUtilsLabelEXT`, `Device::labelPass` in `replay_vk.h`), which FrameProfiler and RenderDoc show
as the name of every dispatch, draw, fill and copy under it, and the Vulkan objects have names
(`vkSetDebugUtilsObjectNameEXT`, `Device::nameObject`). The Mate 90 Pro Max's Vulkan offers the extension
without a capture layer (its implicit layers are `VK_LAYER_HUAWEI_iGraphics`, `VK_LAYER_HUAWEI_GameAware`,
`VK_LAYER_OHOS_surface`; there is no `VK_EXT_debug_marker`; `ohos/_build/s16/vk_ext_check.cpp` lists them), so
the labels are there in every run, captured or not. The log says `vulkan: pass labels and object names for
frame captures on (VK_EXT_debug_utils)`; `NCR_DEBUG_LABELS=0` switches them off (the replayer), the app's
launch argument `--labels=0` likewise. They change no command.

- **A call of a baked pass** is its pass and the ray batch it works on: `GBufferFinish (render)`,
  `TrainSample (lhs)`, `SampleRHS (rhs)`, `CompactBatch (rhs)` and `CompactBatch (lhs)` (one pass, two calls),
  `ConeTraceScreen (render)`, `ResolvePass (render)`, `PostFXAAPass` (a call without a batch). The render
  window's passes add `, window k of n` when a frame has more than one window (the phone's bakes have one).
  The G-buffer draw `GBufferRaster` has its two rounds inside it: `GBufferRaster: geometry without alpha test`
  and `GBufferRaster: alpha-tested geometry` (only where the scene has such geometry).
- **The runtime's own passes** have the timeline's names: `grid lookups to tiles (render), tile 0`,
  `outputs to rows (render)`, `training inputs and targets (lhs)`, `grid gradients (lhs)`,
  `optimizer (primary grid)`, `prefix sum (render, spec)`, `clear counts (render)`, `clear ray-budget counters`,
  `previous-frame copies`, `DiffuseLookup (beside the networks)` (the lookup in its own command buffer beside
  the NPU; in the frame's own command buffer it is `DiffuseLookup`), `TLAS rebuild` (a scene whose objects
  move), and in the app `Display: tone mapping to 8 bits` and `copy to the swapchain image`. The timeline's
  names are unchanged (a call's timeline name is its pass alone).
- **One label level per pass, per command buffer**: a pass's label ends where the next pass of the same
  command buffer begins, or before `vkEndCommandBuffer` (`Device::submit`, `submitAsync`, the app's present);
  a kept command buffer begun again starts without one (`Device::labelsReset`). FrameProfiler's tools keep a
  label stack per command buffer too (`fp_eid.py` of the `maleoon-perf-counters` skill).
- **Object names**: every buffer and texture of the bake by its role or the shader variable it is first
  bound to, with its id (`render.specIndex (buffer 16)`, `gPos (texture 2)`,
  `gScene.materials.materialTextures[3] (texture 11)`), the second instances of the overlapping frames
  (`..., second instance`), the uniform blocks (`gConeTraceScreen (uniforms of ConeTraceScreen, step 24)`), each
  pass's pipeline (its name; `GBufferRaster (geometry without alpha test)` / `(alpha-tested geometry)`), the
  render pass and framebuffers, the depth buffer, the acceleration structures, the runtime's own pipelines
  (`EncodeSpec (runtime's own pass)`), the grids' buffers (`primary grid (master, fp32)`, `... (Adam first
  moment)`), the NPU tiles (`render specular network input tiles`, `lhs specular training target tiles`), the
  prefix sums' block sums and the kept command buffers (`group from ClusterReproject`).

**Checked on the PC** (bathroom `static-dgi`, the same runtime code): a RenderDoc capture of replayed frame 2
holds 900 GPU commands (851 draws, 41 dispatches, four fills, three copies, one render pass), every one under
a pass label, in the frame's order, and 231 object names; the trained weights are identical to the byte with
the labels on and off (four pairs of runs, three to six frames each), the pictures 58.3-58.5 dB apart either
way, as two runs of one mode are (the cluster history's atomic counters); the PC replayer's frame times
(660-1220 ms, the MLPs on the CPU) show no difference beyond their noise. **On the phone** (Mate 90 Pro
Max, bathroom `static-dgi`, the app, later the same day): the log has the line above, no error; with
`--labels=0` and with the labels, run in turn, a frame took 48.4 ms both times (the app's 30-frame averages,
frames 300 on), so the labels cost nothing measurable and a capture with them times the passes as a run
without. **That phone's GPU ran slowly that day, labels or not:** the governor (`gpu_scene_aware`) held it at
its lowest step, 334 MHz, under full load, and since that boot (about 10 hours) it had never been above
537 MHz (`/sys/class/devfreq/gpufreq/trans_stat`), where on 2026-12-11 it gave 856 MHz; a frame 48-51 ms and
the loop 70-79 ms against 35 and 54 ms on 2026-12-15, SoC at 46-49 C, the status bar's performance-mode
icon on. What holds it down was not found (the thermal service's dumps are for engineers only on this
build). **The user then flashed the phone again** (system `NCH 6.0.0.611`, OpenHarmony 7.1.0.29; the flash
removed every user app and its data, so the HAP was installed and the 25 bakes pushed again, 1,667 files
checked by name and size): the governor gave 581-838 MHz under the same load (725 on average), the loop
took 53.0 ms, as on 2026-12-15 (54 ms), the picture as then, no error, pipelines 7.7 s. Read `trans_stat`
before measuring on that phone.

**Capturing the PC replayer**: run under RenderDoc with `NCR_RENDERDOC_FRAME=N` (RenderDoc's own triggers
need a present, which the replayer never makes): `NCR_RENDERDOC_FRAME=2 renderdoccmd capture -w -c <file>
ncr_replay.exe <bake> bake <out> --frames 3`, then `renderdoccmd convert -f <file>.rdc -o <file>.zip.xml -c
zip.xml` for the structured export. RenderDoc 1.47 writes `chunkIndex` where FrameProfiler's export writes
`index`; the copy of `fp_eid.py` in `ohos/_build/s16` reads both. Scratch: `ohos/_build/s16`.

## Stages

1. Device probes (done).
2. The network split on the PC against the CUDA implementation (done, above).
3. Bake and replay. Done: the bake; the replayer rendering the baked frame on the PC and on the phone
   in agreement with Falcor, with the grid lookups on the GPU and the MLPs on the NPU; online training
   in the replayer, frame after frame, with the MLP gradients on the NPU, the grids trained on the GPU
   and the result in agreement with Falcor's training (above); the tiles shared by Vulkan and NNRt.
   The prefix sums run on the GPU.
4. The HarmonyOS app. Done: the runtime as a library with Falcor's training schedule and the display
   pass; the app (`ohos/app`) that runs it on the phone, trains on the NPU and shows the image, with
   its build, signing and deployment scripts (above); the panel, every scene in its static and
   animated variant, the animation played back from the bake's track, the camera on its path or under
   the fingers.
   The desktop's "stage 4" preset (2026-11-18): SpecNet with three hidden layers, and the cluster-reuse
   render path with its state kept across frames by the runtime (above).
   The stage 4 snapshots ver2-ver4 (2026-11-26): the runtime follows the pass's new host-side state,
   loss normalisation and schedule rule; checked on the PC and on the phone against Falcor (above).
   The stage4-ver5 snapshot and the ray budget change (2026-12-02): render windows, the shared network
   buffers, the deferred training step, the Rolling modes' depth bank, Mirror Albedo at half
   resolution; checked on the PC and on the phone, and D3D12, Vulkan and the phone compared (above).
   Diffuse GI from the table baked offline (2026-12-05): a second bake per scene file that has a
   table, picked in the app's panel; checked on the PC and on the phone, from several views (above).
   The G-buffer by rasterization (2026-12-06): Falcor's two draws and the finishing pass replace
   FirstSmoothPass, baked and replayed like the compute passes; no ray for the G-buffer, mirrors
   are glossy surfaces (above).
   The table's lookup beside the networks (2026-12-07): the draw makes the G-buffer only, the lookup
   for the rough pixels is a pass of its own that the runtime gives to the GPU while the NPU works;
   10-17 ms a frame in online training (above).
   Training samples from the screen and a pool (2026-12-07): with the table, a fixed 8,192 glossy
   samples a frame from the G-buffer and a pool baked offline, no ray to find them; driver
   behaviour 7 found and worked around on the way (above).
   The table in bricks (2026-12-09): the baked table's lookups cost 42 ms of GPU time a frame in
   bathroom because a hash spread them over 178 MB; in a layout that keeps neighbours together the
   same lookups, with the same results to the bit, take 4.5 ms, and the tables are an eighth of the size.
   Next, when frame rate matters again: sample counts for the phone, training across frames.
