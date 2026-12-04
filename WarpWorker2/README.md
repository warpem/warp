# WarpWorker2 — Filesystem Queue Worker

Queue-consuming worker binary. Lifts the `WarpCore` branch's reflection-based
command dispatch and command bodies, drops all REST/controller networking. Reads
commands from claimed task files instead.

---

## File layout

```
WarpWorker2/
  WarpWorker2.csproj       — exe; Debug=AnyCPU (no CUDA), Release=x64
  OptionsCLI.cs            — --device, --queue-dir, --stages, --mock, --debug, …
  WorkerProcess.cs         — Main, GPU bind, claim loop, exception taxonomy,
                             heartbeats, blacklist check, RegisterCommands()
  GpuHealthProbe.cs        — small FFT round-trip to detect dead GPU hardware
  Commands/
    CommandAttribute.cs    — [Command] / [MockCommand] attributes
    Movie.cs               — LoadStack, MovieProcessCTF, MovieProcessMovement,
                             MovieExportMovie, MovieCreateThumbnail, MoviePickBoxNet,
                             MovieExportParticles (real GPU handlers)
    MovieLive.cs           — movie denoiser training, denoising, junk segmentation,
                             particle extraction from STAR
    Service.cs             — LoadGainRef, SetHeaderlessParams, GcCollect,
                             WaitAsyncTasks (shared service commands)
    Tomo.cs                — tilt-series handlers, including LoadTomoDenoiser,
                             TrainTomoDenoiser, EstimateDefocusHand and TomoSlabThumbnail
    TomoExternal.cs        — handlers that run external tools: AreTomo, AreTomo3,
                             Etomo, MissAlignment (TomoMissAlignment)
    Reconstruction.cs, MPA.cs — averaged reconstruction and multi-particle refinement
  MockCommands/
    MovieMock.cs           — deterministic motion, CTF, averages and thumbnails
    MovieDenoisingPickingMock.cs — preparation, mock training, denoising, picking, extraction
    MockImages.cs          — managed MRC/PNG writers and explicit service mocks
    TomoMock.cs            — tilt-series mocks that write the real commands' files
  DataLoading.cs           — shared data-loading helpers
```

---

## Worker lifecycle

```
Main()
  │
  ├─ Parse --mock before any GPU calls
  │
  ├─ if !mock: GPU.SetDevice(device)
  │
  ├─ RegisterCommands()  ← scans [Command] / [MockCommand] attributes
  │
  ├─ Create running/<wid>/ dir, write hostname file
  │
  ├─ if !mock: GpuHealthProbe.Probe()
  │     └─ fail → write sick/ marker, exit(3)
  │
  └─ Claim loop ──────────────────────────────────────────────────────┐
       │                                                              │
       ├─ HeartbeatWriter.WriteTick()   (running/<wid>/hb-N)         │
       ├─ HeartbeatMonitor.Observe()    (heartbeat/tick-N)           │
       ├─ if stalled && !debug → exit ("manager heartbeat stalled")  │
       ├─ if host blacklisted → exit ("host blacklisted")            │
       │                                                              │
       ├─ queue.ClaimOne() ─── null ──► consecutiveEmpty++           │
       │                                  ≥ 2 → exit ("queue empty") │
       │                                  else sleep(500ms)  ─────── ┘
       │
       ├─ if task.InitFingerprint != lastFingerprint:
       │     run Init sequence
       │     exception → probe
       │       probe FAIL  → sick + exit (leave task for sweep)
       │       probe PASS  → ResetResourceState + clear fp + MarkFailed + continue
       │     success       → lastFingerprint = task.InitFingerprint
       │
       └─ run Main sequence
             exception → probe
               probe FAIL  → sick + exit (leave task for sweep)
               probe PASS  → MarkFailed + continue  (NO reset — init state preserved)
             success       → MarkDone + continue ──────────────────────────────────┘
```

---

## Command dispatch

Commands are registered at startup by scanning `WorkerProcess` methods for
`[Command(name)]` / `[MockCommand(name)]` attributes, building two dictionaries.

```csharp
if (MockMode)
{
    if (!MockCommandMethods.TryGetValue(cmd.Name, out var mock))
        throw new NotSupportedException($"No CPU mock handler for {cmd.Name}");
    mock.Invoke(null, new object[] { cmd });
}
else
    CommandMethods[cmd.Name].Invoke(null, new object[] { cmd });
```

Command names are `nameof(WorkerWrapper.X)` so a rename in `WorkerWrapper` is
caught at compile time. `WorkerCommands` (WarpLib) uses the same names — a task
file built by `WorkerCommands.LoadStack(...)` is dispatched to the worker's
`LoadStack` handler without any string duplication.

---

## External tools

Handlers in `TomoExternal.cs` run their tool through `ExternalProcesses` (WarpLib),
which streams its stdout and stderr to the per-item log and fails the command on a
nonzero exit code. A worker that ends itself (a task past its time limit, a failed
heartbeat, a revoked claim) first kills every running tool with its descendants, so
a retry never shares the working folder or the GPU with it. On Linux, a tool starts
under `setpriv --pdeathsig KILL` where `setpriv` works, so it also dies when the
worker is killed outright; processes the tool starts itself are not covered by that.

`TomoMissAlignment` gives the tool only the worker's GPU (the worker's
`CUDA_VISIBLE_DEVICES` entry at its device index, or the index itself) and merges
the refined axis offsets and warp grids into the series' metadata as it is after the
tool exits. A run that exits 0 without rewriting the working metadata, or without
any `iter<k>` step folder, fails.

---

## Mock mode — fully GPU-free

`--mock` skips every CUDA call:

| Call | Real mode | Mock mode |
|---|---|---|
| `GPU.GetDeviceCount()` | startup | **skipped** |
| `GPU.SetDevice()` | startup + EvaluateCommand + ResetResourceState | **skipped** |
| `GpuHealthProbe.Probe()` | startup + after exceptions | **skipped** |
| Command handlers | real GPU work | explicitly registered CPU-only `MockCommand` handlers |

This lets mock mode run on arm64 dev machines and CI runners without
`NativeAcceleration.dll`. The `--device` argument is accepted but used only as an
identifier in the worker ID (`local-<pid>-gpu<N>`).

---

## Build configuration

| Config | Platform | Output | Notes |
|---|---|---|---|
| Debug \| AnyCPU | AnyCPU | `../bin/` | No CUDA needed; runs on arm64 |
| Release \| AnyCPU | x64 | `../Release/` | CUDA required; production |

The `Tests` project copies all `bin/WarpWorker2*` files to its output directory
via a `CopyWorkerBinary` MSBuild target, so the end-to-end mock test runs without
manual setup.

---

## Adding a new command

1. Add the handler method to the appropriate `Commands/*.cs` or `MockCommands/*.cs`
   file (as a `static partial class WorkerProcess` method).
2. Tag it `[Command(nameof(WorkerWrapper.YourMethod))]` (or `[MockCommand(...)]`).
3. Add the factory method to `WarpLib/Workers/WorkerCommands.cs`.
4. Add the task builder call in the relevant WarpTools command using
   `WorkerCommands.YourMethod(...)`.

No other registration or wiring is needed — the reflection scan at startup picks
up the new attribute automatically.


### Complete on-the-fly Warp session simulation

The filesystem protocol, worker claiming, heartbeats, errors and result collection
are unchanged in mock mode. Movie motion/CTF, averaging, thumbnails, enhancement,
training, denoising, blob picking and extraction produce CPU-generated files.
They exercise Relay's actual readers, filters, exports and processing-state logic.
They do **not** test numerical processing quality or CUDA kernels.

```sh
dotnet Warp/bin/WarpWorker2.dll --device 0 --queue-dir /shared/session/tasks \
  --persistent --mock --mock-delay-ms 0
```

- `--mock-delay-ms N` sets the delay for each movie processing command. `0` runs
  quickly. Omit it (or use `-1`) to retain the historical 3–4 second CTF and
  100–150 millisecond motion delays used by heartbeat tests.
- `--mock-fail-command MicrographPickBlobs` injects a failure for that command.
  `--mock-fail-path failme` restricts failures to a path containing that exact
  substring. Either selector can be used alone, or both must match when combined.
  Restart without those options to test retry/recovery.
- `--mock-skip-command` and `--mock-skip-path` select commands the same way; a
  selected command succeeds without doing anything, as a worker that writes no
  output.
- `--mock-hold-file PATH` makes commands that pause wait while that file exists.
  Training pauses at each progress report, after writing it.
- Readable MRC inputs supply XY/frame geometry; `LoadStack` applies its requested
  scaling. Missing or non-MRC fake inputs use 512×512×16. Average/half images carry
  the requested target sampling. Prepared/denoised images use `max(5 Å, target)`
  with matching even XY dimensions. Extracted stacks have the requested box,
  particle count and sampling, in source-STAR row order.
- A stable hash of the movie basename controls synthetic variation. Names containing
  `highmotion`, `badctf`, `thickice` or `fewparticles` introduce corresponding
  deterministic anomalies. Thickness is reported only when its fitting option is
  enabled. Defocus angles are in degrees; phase is stored in Warp's native units.
- Each normal blob STAR has 20 deterministic positions and varied Pearson
  correlation/local power; `fewparticles` produces three. Coordinates are in the
  enhanced image's pixel units and remain inside the required support margin.
  The mock rejects images too small for the specified blob radius.
- MRC header labels, PNG metadata and STAR comments identify their synthetic
  provenance. The model is JSON with `format: "warpworker2-mock-denoiser"`,
  `synthetic: true`, `trainingMovies` and `epochs`. It is deliberately not a
  Torch model; real processing cannot load it as trained weights.
- `TrainTomoDenoiser` checks each series' odd and even half-tomograms as real
  training does, walks the training progress file, and writes the same marker
  format with `trainingSeries`, `iterations` and the architecture (`depth`,
  `progressiveDepth`, `maxWidth`).
- `EstimateDefocusHand` loads each tilt series and its tilt movies as real estimation
  does. Used tilts whose movie has a local defocus grid of at least 2 × 2 finite
  nodes give samples that follow the series' geometry with a slope of 1 (−1 when the
  series path contains `flipped`) plus small noise; tilts without one are skipped,
  and a series whose detector size cannot be read from its first tilt's average is
  a missing member. The estimate is the real pooled fit, in the real JSON format.
- Micrograph previews (`MicrographCreatePreview`) use the real preview math: box binning
  to the requested size and the browser viewer's mean ± 2.5 SD contrast.
- Saved movie XML includes motion, CTF, 1D spectrum, background/scale and fit-quality
  curves; the 2D spectrum and PNG thumbnail are real readable image files.
- Missing mock handlers fail the task explicitly. They never fall through to GPU
  processing. `TomoAutoLevel`, `TomoPeakAlign`, the averaged-reconstruction and the
  MPA mocks only log. BoxNet initialization is a no-op; BoxNet inference is
  unsupported and fails explicitly.

#### Tilt series

Tilt-series mocks write the files the real commands write, at the same paths, with
the real dimensions and pixel sizes. Volumes and stacks are float32 MRCs where the
real ones may be 16-bit. The specimen is a lattice of Gaussian blobs, one per
320 Å cell with a jittered centre, which reconstructions show and template matching
finds. Like the real commands, they read each tilt's raw header for the geometry and
fail when a tilt average is missing.

- `TomoStack` writes the stack of used tilts at the binned pixel size, the
  `.rawtlt` and a PNG per used tilt.
- `TomoAretomo`, `TomoAretomo3` and the Etomo commands (when `DoTiltAlign` is set)
  write what `ImportAlignments` reads into the tilt-stack folder: an IMOD `.xf` per
  used, uncut tilt with offsets within ±25 Å, a `.tlt` of refined angles and
  `_cutviews0.rawtlt`. A searched axis lands within 1.5° of the requested one; a
  fixed axis is kept exactly. A series path containing `darktilt` cuts the used tilt
  of highest |angle|.
- `TomoProcessCTF` writes per-tilt defocus (1 × 1 × N grids around the middle of
  ZMin–ZMax), astigmatism, phase, 1D spectra, fit quality and backgrounds into the
  series XML, and a window × window/2 × N power-spectrum stack.
- `TomoReconstruct` writes the tomogram, the deconvolved one with `DoDeconv`, the
  odd/even halves with `PrepareDenoising`, and the mid-Z PNG. It skips the 3D CTF
  volume the real reconstruction writes, which nothing reads.
- `TomoSlabThumbnail` draws the named tomogram's slab with the real rendering
  (`TomogramSlab`).
- `TomoDenoise` needs a model loaded by `LoadTomoDenoiser` and writes a 3 × 3
  in-plane average of the tomogram as the denoised one, to the command's output path
  or the denoised folder's usual file. Its second header label is `denoiser ` and
  the loaded model's file name.
- `TomoMatch` reads the templates' headers and writes the correlation and angle-ID
  volumes (unless their `DontSave…` options are set) and the peak STAR, with decoy
  columns when decoys are given. Peaks are the blob centres inside the volume,
  separated by `PeakDistance` and capped at `NResults` as in the real selection. It
  writes no picks PNGs.
- `TomoExportParticleSeries` writes the real table, one stack per particle, the
  average and the premultiplication manifest. Without projecting particles into the
  tilts, it counts every particle as visible in every used export tilt.
  `TomoExportParticleSubtomos` writes subtomograms, their 3D CTFs (a missing wedge in
  Fourier half layout) and the average.
- `TomoMissAlignment` runs the real command's sequence with a simulated tool, which
  leaves `iter0` with the input metadata and eight steps with refined metadata
  (offsets within ±5 Å, 3 × 3 × N image warp grids) and loss files. A series path
  containing `missnan` gives steps 3 and 6 an infinite final loss; `missfail` makes
  the tool exit with code 1.

Aligned movie-stack export (`DoStack`) is currently unsupported by the real movie
exporter. The CPU mock fails that request explicitly rather than manufacturing a
successful stack result. Extracted particle stacks remain fully supported.
