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
    Service.cs             — LoadGainRef, SetHeaderlessParams, GcCollect,
                             WaitAsyncTasks (shared service commands)
    Tomo.cs                — tilt-series handlers, including LoadTomoDenoiser,
                             TrainTomoDenoiser and EstimateDefocusHand
  MockCommands/
    MovieMock.cs           — deterministic motion, CTF, averages and thumbnails
    MovieLiveMock.cs       — preparation, mock training, denoising, picking, extraction
    MockImages.cs          — managed MRC/PNG writers and explicit service mocks
    TomoMock.cs            — tilt-series mocks; TrainTomoDenoiser writes a marker model,
                             EstimateDefocusHand a fixed estimate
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
training, denoising, blob picking and extraction now produce CPU-generated files.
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
- `EstimateDefocusHand` loads each tilt series as real estimation does and writes a
  fixed `NotFlipped` estimate in the real JSON format: k = 1 ± 0.01, every member
  agreeing with a slope of 1, all used tilts usable and none skipped.
- Micrograph previews (`MicrographCreatePreview`) use the real preview math: box binning
  to the requested size and the browser viewer's mean ± 2.5 SD contrast.
- Saved movie XML includes motion, CTF, 1D spectrum, background/scale and fit-quality
  curves; the 2D spectrum and PNG thumbnail are real readable image files.
- Missing mock handlers fail the task explicitly. They never fall through to GPU
  processing. The explicitly registered legacy tomography/MPA log-only mocks remain
  limited to their historical behavior. BoxNet initialization is a no-op;
  BoxNet inference is unsupported and fails explicitly.

Aligned movie-stack export (`DoStack`) is currently unsupported by the real movie
exporter. The CPU mock fails that request explicitly rather than manufacturing a
successful stack result. Extracted particle stacks remain fully supported.
