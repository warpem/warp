using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using CommandLine;
using Warp;
using Warp.Tools;

namespace WarpWorker2
{
    static partial class WorkerProcess
    {
        static readonly Dictionary<string, MethodInfo> CommandMethods = new();
        static readonly Dictionary<string, MethodInfo> MockCommandMethods = new();

        static int DeviceID = 0;
        // This worker's id, used by accumulating commands to name their per-worker
        // output (e.g. reconstruction partials). Set once in Main.
        static string WorkerId = "";
        static bool MockMode = false;
        static int MockDelayMs = -1;
        static string MockFailCommand = "";
        static string MockFailPath = "";
        static string MockSkipCommand = "", MockSkipPath = "", MockHoldFile = "";
        static bool DebugMode = false;
        static bool IsSilent = false;

        // Set by the SIGTERM handler; checked between tasks so the current
        // MarkDone/MarkFailed always completes before we honour the signal.
        static volatile bool _sigTermReceived = false;
        static volatile string _heartbeatError = null;
        // Set with _heartbeatError when the heartbeat stopped because this worker's folder is gone: its claims were taken
        // back (a sweep, or the queue staged anew for another run), which ends the worker as revoked, not as failed.
        static volatile bool _folderRemoved = false;

        // The task currently being executed, or null between tasks. Read by the task watchdog
        // (CheckDeadline) and by commands that name their task.
        static volatile Warp.Workers.Queue.TaskItem _currentTask = null;

        // The current task's time limit as a Stopwatch timestamp (0 for none), and whether its outcome is settled:
        // exactly one of the main thread, the watchdog (CheckDeadline) and the heartbeat records a task's outcome.
        static long _taskDeadline = 0;
        static int _taskSettled = 1;

        /// <summary>
        /// Takes the current task's outcome for the caller; false when another thread has it. Nothing more goes into the
        /// task's log, which its consumer may prune as soon as it has the outcome.
        /// </summary>
        static bool Settle()
        {
            System.Threading.Volatile.Write(ref _taskDeadline, 0);
            if (System.Threading.Interlocked.Exchange(ref _taskSettled, 1) != 0) return false;
            VirtualConsole.FileOutputPath = null;
            return true;
        }

        // Takes the outcome for the main thread; a thread that has it already is ending the process.
        static void SettleOnMain()
        {
            if (!Settle()) System.Threading.Thread.Sleep(System.Threading.Timeout.Infinite);
            _currentTask = null;
        }

        // Removes running/ copies of tasks whose outcome is published, which the sweep would take for crashed attempts once
        // the consumer has pruned the record, and run again; a few tries, a second apart.
        static void RemoveSettledCopies(string wdir, HashSet<string> taskIds, int attempts)
        {
            for (int attempt = 0; taskIds.Count > 0 && attempt < attempts; attempt++)
            {
                if (attempt > 0) System.Threading.Thread.Sleep(1000);
                taskIds.RemoveWhere(id =>
                {
                    try { System.IO.File.Delete(System.IO.Path.Combine(wdir, id + ".json")); return true; }
                    catch (System.IO.DirectoryNotFoundException) { return true; }
                    catch (Exception e) when (e is System.IO.IOException or UnauthorizedAccessException) { return false; }
                });
            }
        }

        // How long the records of a worker that ends itself may take: they go to the shared filesystem, which may be
        // what hangs. Past it the process ends anyway, and the sweep recovers a task left in running/.
        const int EndRecordsTimeoutMs = 20_000;

        /// <summary>
        /// Ends this process from a thread other than the stuck main one, after <paramref name="records"/> or
        /// <see cref="EndRecordsTimeoutMs"/>, whichever comes first. Nothing goes to the console, whose lock the main thread
        /// may hold; nor Environment.Exit, whose handlers and finalizers can block on what that thread holds. An exclusive
        /// task's GPU marker is cleared by the next worker that finds this process gone. External tools the task runs are
        /// killed first, so none still writes to the task's folders or holds the GPU when a retry starts.
        /// </summary>
        /// <param name="revoked">Ends with exit code 0, as a worker whose claim is revoked does from the main thread, so a pool
        /// that relaunches failed workers does not relaunch this one. _exit runs no handlers either.</param>
        static void EndProcess(Action records, bool revoked = false)
        {
            try { Children.EndAll(TimeSpan.FromSeconds(5)); } catch { }
            var recording = new System.Threading.Thread(() => { try { records(); } catch { } }) { IsBackground = true, Name = "worker-end" };
            recording.Start();
            recording.Join(EndRecordsTimeoutMs);
            if (revoked && !OperatingSystem.IsWindows()) ExitNow(0);
            System.Diagnostics.Process.GetCurrentProcess().Kill();
        }

        [System.Runtime.InteropServices.DllImport("libc", EntryPoint = "_exit")]
        static extern void ExitNow(int status);

        /// <summary>
        /// The background heartbeat keeps a worker visibly alive whatever its task does, so the sweep never takes back a
        /// task whose worker is stuck in it (a CUDA call that never returns after a GPU fault, an unresponsive mount, a
        /// native deadlock). A task over its time limit is failed here, with the commands that finished, and the process
        /// is ended at once, so the stuck thread cannot write anything while a retry runs. Runs on its own thread, which
        /// does nothing else: a heartbeat write that hangs cannot hold it up.
        /// </summary>
        static void CheckDeadline(Warp.Workers.Queue.QueueLayout layout, Warp.Workers.Queue.TaskQueue queue, string workerId)
        {
            long deadline = System.Threading.Volatile.Read(ref _taskDeadline);
            var task = _currentTask;
            if (deadline == 0 || task == null || System.Diagnostics.Stopwatch.GetTimestamp() < deadline || !Settle()) return;
            // Not charged to the host: slow storage or a large input runs over on any host, and blacklisting them all would
            // stop the pool, while a GPU that hangs fails the next worker's startup probe. The retry cap still applies.
            string error = $"The task ran past its time limit of {task.MaxRuntimeSeconds} s on {Environment.MachineName}; its worker stopped responding and was ended";
            EndProcess(() =>
            {
                // With nothing published, the running copy is the sweep's to recover.
                var settled = Warp.Workers.Queue.Settlement.Recorded;
                try { settled = queue.MarkFailed(workerId, task, error); }
                catch (Exception e) when (e is System.IO.IOException or UnauthorizedAccessException) { }
                if (settled == Warp.Workers.Queue.Settlement.CopyLeft)
                    RemoveSettledCopies(layout.RunningFor(workerId), [task.TaskId], 5);
                WriteExit(layout, workerId, (settled == Warp.Workers.Queue.Settlement.Revoked ? "claim revoked; " : "") + "task time limit exceeded: " + task.TaskId);
            });
        }

        /// <summary>
        /// Frees what this worker keeps on its GPU between tasks (a resident stack, cached models, libtorch's cache), for
        /// another worker's exclusive task or before training. The next task that needs them reloads them.
        /// </summary>
        static void ReleaseGpuMemory()
        {
            FinishErasure();
            if (MockMode) return;
            try
            {
                GPU.SetDevice(DeviceID);
                OriginalStack?.Dispose(); OriginalStack = null; OriginalStackOwner = ""; OriginalStackSource = null; StackResident = false;
                MicrographDenoiserModel?.Dispose(); MicrographDenoiserModel = null; MicrographDenoiserPath = "";
                JunkModel?.Dispose(); JunkModel = null; JunkModelPath = "";
                EmptyTorchCache();
            }
            catch (Exception ex) { Console.WriteLine("Releasing GPU memory failed: " + Flatten(ex)); }
        }

        // libtorch's cache would keep its peak reserved for the rest of this long-lived worker, out of reach of Warp and of
        // other processes. Only on a GPU that works: on a faulted one freeing fails in native code and aborts the worker.
        static void EmptyTorchCache() { if (GpuHealthProbe.Probe(DeviceID)) TorchSharp.Torch.CudaEmptyCache(); }

        // Worker resource state (loaded by init commands; survives across tasks).
        static Image GainRef = null;
        static DefectModel DefectMap = null;
        static int2 HeaderlessDims = new int2(2);
        static long HeaderlessOffset = 0;
        static string HeaderlessType = "float32";
        static float[][] RawLayers = null;
        static string OriginalStackOwner = "";
        static Image OriginalStack = null;
        // What LoadStack loaded OriginalStack from, and in which task; null while it holds no complete load.
        static StackSource OriginalStackSource = null;
        // LoadStack left OriginalStack on the GPU; movie commands then keep it there rather than freeing it.
        static bool StackResident = false;
        // The queue and stages this worker claims from, for LoadStack to prefetch the next movie (see MoviePrefetch).
        static Warp.Workers.Queue.TaskQueue PrefetchQueue = null;
        static string[] PrefetchStages = null;
        static BoxNetTorch BoxNetModel = null;
        static NoiseNet3DTorch DenoiserModel = null;
        // Fourier-space accumulators for averaged reconstruction. Allocated by the
        // InitReconstructions init command (amortized once per worker) and added to by
        // each TomoAddToReconstructionAndSave task — so a worker keeps accumulating
        // across the tilt series it claims, and safe-saves its running partial each time.
        static Projector[] Reconstructions = null;
        // Resident population for multi-particle refinement. Loaded once per data source
        // by the MPAPreparePopulation init command and accumulated into by each
        // MPARefineAndSave task (half-map reconstructions + updated poses), which then
        // safe-saves the worker's running progress. Reloaded (and freed) per source.
        static Warp.Sociology.Population MPAPopulation = null;

        static void RegisterCommands()
        {
            var methods = typeof(WorkerProcess).GetMethods(
                BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public);
            foreach (var method in methods)
            {
                var cmd = method.GetCustomAttribute<CommandAttribute>();
                if (cmd != null) CommandMethods[cmd.Name] = method;
                var mock = method.GetCustomAttribute<MockCommandAttribute>();
                if (mock != null) MockCommandMethods[mock.Name] = method;
            }
        }

        /// <summary>
        /// Execute one command. In mock mode, only MockCommand handlers run — real
        /// GPU commands are skipped entirely so mock mode needs no GPU. Throws on an
        /// unknown (non-mock) command or on handler failure.
        /// </summary>
        static void EvaluateCommand(NamedSerializableObject command)
        {
            if (!MockMode) GPU.SetDevice(DeviceID);
            if (string.IsNullOrWhiteSpace(command?.Name))
                throw new ArgumentException("Command name cannot be null or empty");

            if (MockMode)
            {
                if (MockSelects(command, MockFailCommand, MockFailPath)) throw new InvalidOperationException($"[MOCK] Injected failure for {command.Name}");
                if (MockSelects(command, MockSkipCommand, MockSkipPath)) { Console.WriteLine($"[MOCK] Skipped {command.Name}"); return; }
                if (MockCommandMethods.TryGetValue(command.Name, out var mockMethod))
                    mockMethod.Invoke(null, new object[] { command });
                else
                    throw new NotSupportedException($"No CPU mock handler for command '{command.Name}'.");
                return;
            }

            if (CommandMethods.TryGetValue(command.Name, out var method))
                method.Invoke(null, new object[] { command });
            else
                throw new ArgumentException($"Unknown command: '{command.Name}'");
        }

        /// <summary>
        /// Whether an injection selects the command: by its exact name, by a path substring in its content, or by both when
        /// both are set; nothing when neither is.
        /// </summary>
        static bool MockSelects(NamedSerializableObject command, string name, string path) =>
            (!string.IsNullOrEmpty(name) || !string.IsNullOrEmpty(path)) &&
            (string.IsNullOrEmpty(name) || command.Name == name) &&
            (string.IsNullOrEmpty(path) || command.Content.OfType<string>().Any(p => p.Contains(path, StringComparison.Ordinal)) ||
             command.Content.OfType<string[]>().SelectMany(paths => paths).Any(p => p.Contains(path, StringComparison.Ordinal)));

        /// <summary>
        /// Runs a command and logs its wall time, so per-item logs show where a task spends its time, and how much of
        /// it the garbage collector paused the process for.
        /// </summary>
        static void EvaluateTimed(NamedSerializableObject command, string prefix)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            TimeSpan paused = GC.GetTotalPauseDuration();
            int fullCollections = GC.CollectionCount(2);
            EvaluateCommand(command);
            double pausedMs = (GC.GetTotalPauseDuration() - paused).TotalMilliseconds;
            Console.WriteLine($"[time] {prefix}{command.Name} {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms" +
                              (pausedMs >= 1 ? $", GC paused {pausedMs:F0} ms ({GC.CollectionCount(2) - fullCollections} full)" : ""));
        }

        static readonly System.Diagnostics.Stopwatch UpSince = System.Diagnostics.Stopwatch.StartNew();

        static void Main(string[] args)
        {
            CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
            CultureInfo.DefaultThreadCurrentUICulture = CultureInfo.InvariantCulture;

            OptionsCLI opts = null;
            var parseResult = CommandLine.Parser.Default.ParseArguments<OptionsCLI>(args).WithParsed(o => opts = o);
            if (opts == null)
            {
                CommandLineParserHelper.SetExitCode(parseResult);
                return;
            }

            if (opts.DebugAttach && !System.Diagnostics.Debugger.IsAttached)
                System.Diagnostics.Debugger.Launch();

            if (opts.MockDelayMs < -1)
            {
                Console.Error.WriteLine("--mock-delay-ms must be -1 or nonnegative.");
                Environment.ExitCode = 2;
                return;
            }
            MockMode = opts.Mock;
            MockDelayMs = opts.MockDelayMs;
            MockFailCommand = opts.MockFailCommand ?? "";
            MockFailPath = opts.MockFailPath ?? "";
            MockSkipCommand = opts.MockSkipCommand ?? "";
            MockSkipPath = opts.MockSkipPath ?? "";
            MockHoldFile = opts.MockHoldFile ?? "";
            DebugMode = opts.Debug;
            IsSilent = opts.Silent;

            // In mock mode we never touch the GPU, so don't call GetDeviceCount or
            // SetDevice — the native CUDA library may not be present on the test machine.
            string deviceProblem = null;
            if (MockMode)
                DeviceID = opts.Device;
            else if (Warp.Workers.DeviceSelection.TryChoose(opts.Device, GPU.GetDeviceCount, out int device, out string problem))
            {
                DeviceID = device;
                GPU.SetDevice(DeviceID);
            }
            else
            {
                // Said now, before VirtualConsole takes over stderr; the sick and exit markers follow once the folder exists.
                DeviceID = opts.Device;
                deviceProblem = $"{Environment.MachineName} cannot use GPU {opts.Device} (" +
                                string.Join(", ", new[] { "CUDA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS" }
                                    .Select(v => $"{v}={Environment.GetEnvironmentVariable(v) ?? "unset"}")) +
                                "): " + problem;
                Console.Error.WriteLine(deviceProblem);
            }
            // What other workers on this host call the GPU, for the exclusive-task lock; read once, from this process.
            string hostGpu = Warp.Workers.Queue.DeviceLock.HostGpu(DeviceID);

            RegisterCommands();

            string workerId = string.IsNullOrEmpty(opts.WorkerId)
                ? $"local-{Environment.ProcessId}-gpu{DeviceID}"
                : opts.WorkerId;
            WorkerId = workerId;

            var layout = new Warp.Workers.Queue.QueueLayout(opts.QueueDir);
            var queue = new Warp.Workers.Queue.TaskQueue(layout);
            PrefetchStages = opts.Stages != null && opts.Stages.Any() ? opts.Stages.ToArray() : null;
            PrefetchQueue = MockMode ? null : queue;
            string wdir = layout.RunningFor(workerId);
            System.IO.Directory.CreateDirectory(wdir);

            // Per-item processing logs. Capture command-body Console output into a
            // VirtualConsole buffer that is flushed to <logDir>/<task_id>.log after
            // every write (mirrors the old WorkerWrapper per-item log files). Run
            // silent so this child process does not write through to the manager's
            // inherited stdout; everything of interest lives in the per-item log.
            string logDir = string.IsNullOrEmpty(opts.LogDir) ? layout.Logs : opts.LogDir;
            System.IO.Directory.CreateDirectory(logDir);
            VirtualConsole.IsSilent = true;
            VirtualConsole.AttachToConsole();

            // Record hostname for the manager's failure matrix (spec §12.3).
            System.IO.File.WriteAllText(System.IO.Path.Combine(wdir, "hostname"), Environment.MachineName);

            // No usable GPU, or the startup health probe (spec §9.3) fails => sick + exit.
            if (deviceProblem != null || (!MockMode && !GpuHealthProbe.Probe(DeviceID)))
            {
                // stderr has the whole text; a library that does not load lists every path it tried, kilobytes of them.
                string reason = deviceProblem ?? "startup health probe failed";
                MarkSick(layout, wdir, workerId, reason.Length > 300 ? reason[..300] + "..." : reason);
                Environment.Exit(3);
            }

            // SIGTERM handler (spec §A3): set a flag checked between tasks so the
            // current MarkDone/MarkFailed always completes before we honour the signal.
            // Preempted tasks are left in running/ for the sweep — not marked failed.
            // The registration is kept alive for the process lifetime via `using`.
            using var _ = PosixSignalRegistration.Create(PosixSignal.SIGTERM, ctx =>
            {
                ctx.Cancel = true;   // suppress default termination; we exit cleanly below
                _sigTermReceived = true;
            });

            // Heartbeats (spec §8). Worker writes its own; monitors the manager's.
            // Timeout is generous (120 s, not 30 s) because the manager's single
            // scheduler thread refreshes the tick from the same shared filesystem the
            // workers hammer: with many workers listing/moving files in pending/ and
            // running/ on a contended NFS/GPFS mount, an individual metadata syscall on
            // the manager can block for tens of seconds. A 30 s window made every such
            // hiccup look like a dead manager, so all live workers exited at once and the
            // external pool churned (re-provisioned wave after wave). 120 s tolerates the
            // stalls while still catching a genuinely dead manager within ~2 min.
            var myHeartbeat = new Warp.Workers.Queue.HeartbeatWriter(wdir, "hb-");
            var managerMonitor = new Warp.Workers.Queue.HeartbeatMonitor(
                layout.Heartbeat, "tick-", timeoutMs: 120_000, startupGraceMs: 120_000);

            string lastFingerprint = null;
            int consecutiveEmpty = 0;

            // Heartbeat on a dedicated background thread, NOT once per claim. A single
            // task can run for minutes (e.g. a tomogram reconstruction); if the only
            // tick happened at the top of the claim loop, the heartbeat would go stale
            // mid-task, the manager's stall sweep would declare the (still-alive) worker
            // dead, re-pend its task and delete running/<wid>/ — after which the worker
            // crashes writing into the vanished dir and the task is redone concurrently.
            // The background ticker keeps a busy worker visibly alive. It is the sole
            // caller of WriteTick (HeartbeatWriter is not safe for concurrent writers),
            // and stops quietly if the dir is removed by a genuine sweep.
            // A write that fails (quota, a full disk, NFS) is retried every second for up to half the manager's 120 s stall
            // timeout. Once the heartbeat stops, the sweep takes the task back, so a task still running is abandoned with
            // the process rather than run twice. Nothing goes to the console, whose lock a stuck task may hold.
            const int HeartbeatIntervalMs = 5000, HeartbeatRetryMs = 1000, HeartbeatGiveUpMs = 60_000;
            var hbCts = new System.Threading.CancellationTokenSource();
            var hbThread = new System.Threading.Thread(() =>
            {
                long failingSince = 0;
                while (!hbCts.IsCancellationRequested)
                {
                    try { myHeartbeat.WriteTick(); failingSince = 0; }
                    catch (Exception ex)
                    {
                        if (ex is System.IO.DirectoryNotFoundException or not (System.IO.IOException or UnauthorizedAccessException) ||
                            failingSince != 0 && System.Diagnostics.Stopwatch.GetElapsedTime(failingSince).TotalMilliseconds > HeartbeatGiveUpMs)
                        {
                            _folderRemoved = ex is System.IO.DirectoryNotFoundException;
                            _heartbeatError = ex.ToString();
                            // Between tasks the main thread exits at its next check; a task it starts meanwhile is abandoned too.
                            while (!hbCts.IsCancellationRequested)
                            {
                                if (Settle())
                                    EndProcess(() => WriteExit(layout, workerId, (_folderRemoved ? "claim revoked: worker folder removed during task " : "worker heartbeat failed during task ") +
                                                                                 _currentTask?.TaskId + ": " + _heartbeatError), revoked: _folderRemoved);
                                System.Threading.Thread.Sleep(100);
                            }
                            return;
                        }
                        if (failingSince == 0) failingSince = System.Diagnostics.Stopwatch.GetTimestamp();
                    }
                    int interval = failingSince != 0 ? HeartbeatRetryMs : HeartbeatIntervalMs;
                    for (int slept = 0; slept < interval && !hbCts.IsCancellationRequested; slept += 100)
                        System.Threading.Thread.Sleep(100);
                }
            }) { IsBackground = true, Name = "worker-heartbeat" };
            hbThread.Start();
            var watchdog = new System.Threading.Thread(() =>
            {
                while (!hbCts.IsCancellationRequested) { CheckDeadline(layout, queue, workerId); System.Threading.Thread.Sleep(100); }
            }) { IsBackground = true, Name = "worker-watchdog" };
            watchdog.Start();

            // Exclusive (training) tasks wait this long for the other workers on their GPU to finish and release memory.
            var exclusiveDrainTimeout = TimeSpan.FromMinutes(10);
            // Tasks whose running/ copy outlived their published outcome, and whether this worker's folder may hold a file
            // it is not executing (a claim cut short): both are put right between tasks.
            var settledLeftovers = new HashSet<string>();
            bool leftovers = false;
            // Whether this process marked itself as holding memory on its GPU, for an exclusive task to wait on.
            bool markedBusy = false;
            long queueFailingSince = 0;

            try
            {
            while (true)
            {
                if (_heartbeatError != null)
                {
                    // As found by the check before claiming below, whichever thread notices first.
                    if (_folderRemoved) { WriteExit(layout, workerId, "worker folder removed"); return; }
                    WriteExit(layout, workerId, "worker heartbeat failed: " + _heartbeatError);
                    CommandLineParserHelper.SetErrorExitCode();
                    return;
                }

                // Check SIGTERM first — after any prior task completed, before claiming.
                if (_sigTermReceived)
                {
                    WriteExit(layout, workerId, "SIGTERM received");
                    return;
                }

                Warp.Workers.Queue.TaskItem task;
                try
                {
                    managerMonitor.Observe();
                    if (!DebugMode && managerMonitor.IsStalled())
                    {
                        WriteExit(layout, workerId, "manager heartbeat stalled");
                        return;
                    }

                    // Self-exclusion: if this host is blacklisted, stop claiming GPU
                    // work and exit (spec §12.3). CPU-only fallback is Phase 2.
                    bool hostBlacklisted = System.IO.File.Exists(
                        System.IO.Path.Combine(layout.Blacklist, Environment.MachineName));
                    if (hostBlacklisted && !MockMode)
                    {
                        WriteExit(layout, workerId, "host blacklisted");
                        return;
                    }

                    // A worker on this GPU is running an exclusive task (training): leave the GPU to it, with the memory
                    // this worker holds, which the task waits for.
                    if (Warp.Workers.Queue.DeviceLock.IsHeldByOther(layout, Environment.MachineName, hostGpu, Environment.ProcessId))
                    {
                        if (markedBusy)
                        {
                            ReleaseGpuMemory();
                            Warp.Workers.Queue.DeviceLock.ClearBusy(layout, Environment.MachineName, hostGpu, Environment.ProcessId);
                            markedBusy = false;
                        }
                        System.Threading.Thread.Sleep(500);
                        continue;
                    }

                    // Marked before claiming, then the lock read again: an exclusive task that took the lock meanwhile
                    // either sees the mark and waits, or is seen here.
                    if (!markedBusy)
                    {
                        Warp.Workers.Queue.DeviceLock.MarkBusy(layout, Environment.MachineName, hostGpu, Environment.ProcessId);
                        markedBusy = true;
                        if (Warp.Workers.Queue.DeviceLock.IsHeldByOther(layout, Environment.MachineName, hostGpu, Environment.ProcessId)) continue;
                    }

                    if (leftovers) { queue.ReturnLeftovers(workerId, settledLeftovers); leftovers = false; }
                    // A folder that is gone was taken back, by a sweep or with the whole queue when a new run was staged:
                    // claiming would make it again, and this worker would join a run that knows nothing of it.
                    if (!queue.WorkerFolderPresent(workerId))
                    {
                        WriteExit(layout, workerId, "worker folder removed");
                        return;
                    }
                    // Nor may the claim make it: the queue can be staged anew just after the check.
                    task = queue.ClaimOne(workerId, PrefetchStages, MoviePrefetch.PreferredTaskId, createWorkerFolder: false);
                    queueFailingSince = 0;
                }
                // Over NFS a queue folder can fail to read while other hosts change it ("Stale file handle"), as the manager
                // side found: try again shortly, and give up only once the queue has stayed unreadable as long as a dead
                // manager takes to notice. A claim cut short may have left its task in this worker's folder.
                catch (Exception ex) when (ex is System.IO.IOException or UnauthorizedAccessException)
                {
                    leftovers = true;
                    if (queueFailingSince == 0) queueFailingSince = System.Diagnostics.Stopwatch.GetTimestamp();
                    else if (System.Diagnostics.Stopwatch.GetElapsedTime(queueFailingSince).TotalSeconds > 120)
                    {
                        WriteExit(layout, workerId, "task queue unreadable: " + ex.Message);
                        CommandLineParserHelper.SetErrorExitCode();
                        return;
                    }
                    System.Threading.Thread.Sleep(500);
                    continue;
                }
                if (task == null)
                {
                    // An idle worker holds no task, so anything in its folder is a claim that went wrong unnoticed (a
                    // rename reported failed while it happened, and a stale attribute cache hiding the result).
                    leftovers = true;
                    // Persistent workers keep polling instead of exiting on an empty
                    // queue. This avoids end-of-run churn under an externally managed
                    // pool (Relay relaunches a worker that quits before the manager has
                    // exited) and is required for online processing, where the queue is
                    // transiently empty between bursts. The SIGTERM and manager-heartbeat
                    // checks at the loop top still let a persistent worker exit cleanly
                    // when it is torn down or the manager goes away.
                    if (!opts.Persistent)
                    {
                        consecutiveEmpty++;
                        if (consecutiveEmpty >= 2) { WriteExit(layout, workerId, "queue empty"); return; }
                    }
                    System.Threading.Thread.Sleep(500);
                    continue;
                }
                consecutiveEmpty = 0;

                // Start a fresh per-item log: detach the previous file, reset the
                // buffer, then point at this task's log so init+main output for this
                // item lands in its own <task_id>.log.
                VirtualConsole.FileOutputPath = null;
                VirtualConsole.ClearAll();
                VirtualConsole.FileOutputPath = System.IO.Path.Combine(logDir, task.TaskId + ".log");

                // Counts this attempt's commands only, from the start: an init failure must not report an earlier attempt's.
                task.CompletedCommands = 0;
                _currentTask = task;
                System.Threading.Volatile.Write(ref _taskSettled, 0);
                System.Threading.Volatile.Write(ref _taskDeadline, task.MaxRuntimeSeconds > 0
                    ? System.Diagnostics.Stopwatch.GetTimestamp() + task.MaxRuntimeSeconds * System.Diagnostics.Stopwatch.Frequency : 0);

                // The claim is gone: the queue was staged anew for another run, or a sweep took the task back and may be
                // running it elsewhere. Nothing more is computed or recorded for it, and this worker belongs to no run.
                void ClaimRevoked()
                {
                    WriteExit(layout, workerId, "claim revoked: " + task.TaskId);
                    FinishErasure();
                }

                // Records the task's outcome; false when that fails or the claim is gone, and the worker exits.
                bool Record(Func<Warp.Workers.Queue.Settlement> mark)
                {
                    Warp.Workers.Queue.Settlement settled;
                    try { settled = mark(); }
                    catch (Exception ex) when (ex is System.IO.IOException or UnauthorizedAccessException)
                    {
                        WriteExit(layout, workerId, "recording a task's outcome failed: " + ex.Message);
                        CommandLineParserHelper.SetErrorExitCode();
                        return false; // the task stays in running/ for the sweep
                    }
                    if (settled == Warp.Workers.Queue.Settlement.Revoked) { ClaimRevoked(); return false; }
                    if (settled == Warp.Workers.Queue.Settlement.CopyLeft) { settledLeftovers.Add(task.TaskId); leftovers = true; }
                    return true;
                }

                bool RecordFailure(string error)
                {
                    // Writes the task left running in the background (particle stacks) belong to it: one that fails would
                    // otherwise fail the next task on this worker, and one still running would overlap with a retry.
                    try { GlobalTasks.WaitAll(); }
                    catch (Exception ex) { error += "\nA background write of this task failed too: " + Flatten(ex); }
                    SettleOnMain();
                    return Record(() => queue.MarkFailed(workerId, task, error, Environment.MachineName));
                }

                // ---- init sequence (skip if fingerprint matches) ----
                if (task.InitFingerprint != lastFingerprint)
                {
                    try
                    {
                        foreach (var cmd in task.Init) EvaluateTimed(cmd, "init:");
                        lastFingerprint = task.InitFingerprint;
                    }
                    catch (Exception ex)
                    {
                        if (!MockMode && !GpuHealthProbe.Probe(DeviceID))
                        {
                            SettleOnMain();
                            MarkSick(layout, wdir, workerId, "GPU fault during init: " + Flatten(ex));
                            CommandLineParserHelper.SetErrorExitCode(3);
                            return; // leave task in running/ for the sweep
                        }
                        // Healthy hardware, but init half-ran: reset state, clear fp, fail task, continue.
                        ResetResourceState();
                        lastFingerprint = null;
                        if (!RecordFailure("init failed: " + Flatten(ex))) return;
                        continue;
                    }
                }

                // ---- main sequence ----
                Warp.Workers.Queue.DeviceLock exclusive = null;
                try
                {
                    Exception fault = null;
                    try
                    {
                        if (task.Exclusive)
                        {
                            exclusive = Warp.Workers.Queue.DeviceLock.Acquire(layout, Environment.MachineName, hostGpu, Environment.ProcessId);
                            // The lock only stops other workers on this GPU from claiming: wait for those in a task to finish it
                            // and release their memory, so the exclusive task has the memory as well as the time to itself.
                            if (!Warp.Workers.Queue.DeviceLock.WaitForOthers(layout, Environment.MachineName, hostGpu, Environment.ProcessId, exclusiveDrainTimeout))
                                Console.WriteLine($"Other workers on this GPU still hold it after {exclusiveDrainTimeout.TotalMinutes:F0} min; starting anyway");
                        }
                        for (int i = 0; i < task.Main.Length; i++)
                        {
                            // Checked before each command, so a worker whose claim was revoked writes at most the outputs of
                            // the command it was in, not those of the whole task.
                            if (!queue.StillClaimed(workerId, task.TaskId))
                            {
                                SettleOnMain();
                                ClaimRevoked();
                                return;
                            }
                            StartErasureAhead(task.Main, i);
                            EvaluateTimed(task.Main[i], ""); task.CompletedCommands++;
                        }
                    }
                    catch (Exception ex) { fault = ex; }

                    if (fault == null)
                    {
                        // Outside the commands' try: once done/ is published the task is finished, and an error after that
                        // (removing the running copy) must not report it failed, which would run it again.
                        SettleOnMain();
                        if (!Record(() =>
                            {
                                try { return queue.MarkDone(workerId, task, null); }
                                // A rename whose reply was lost can fail after it happened; only an unpublished record is a failure.
                                catch (Exception ex) when (ex is System.IO.IOException or UnauthorizedAccessException)
                                {
                                    if (System.IO.File.Exists(System.IO.Path.Combine(layout.Done, task.TaskId + ".json"))) return Warp.Workers.Queue.Settlement.CopyLeft;
                                    return queue.MarkFailed(workerId, task, "Recording the task's completion failed: " + Flatten(ex), Environment.MachineName);
                                }
                            })) return;
                    }
                    else
                    {
                        if (!MockMode && !GpuHealthProbe.Probe(DeviceID))
                        {
                            SettleOnMain();
                            MarkSick(layout, wdir, workerId, "GPU fault during main: " + Flatten(fault));
                            CommandLineParserHelper.SetErrorExitCode(3);
                            return; // leave task in running/ for the sweep
                        }
                        // Healthy hardware: init state intact, do NOT reset. Fail task, continue.
                        if (!RecordFailure(Flatten(fault))) return;
                    }
                }
                finally { exclusive?.Dispose(); }
                // Outside the try: the task's outcome is recorded, and a failing release must not turn a finished
                // task into a failed one. Idle workers, and those waiting on another's GPU lock, hold no stack.
                FinishErasure();
                if (!MockMode)
                    try { ReleaseResidentStack(); }
                    catch (Exception ex) { Console.WriteLine("Releasing the resident stack failed: " + Flatten(ex)); }
            }
            }
            finally
            {
                RemoveSettledCopies(wdir, settledLeftovers, 3);
                if (markedBusy) Warp.Workers.Queue.DeviceLock.ClearBusy(layout, Environment.MachineName, hostGpu, Environment.ProcessId);
                hbCts.Cancel();
                try { hbThread.Join(1000); } catch { }
            }
        }

        static string Flatten(Exception ex) =>
            ex is TargetInvocationException tie && tie.InnerException != null
                ? tie.InnerException.ToString() : ex.ToString();

        static void ResetResourceState()
        {
            GainRef?.Dispose(); GainRef = null;
            MicrographDenoiserModel?.Dispose(); MicrographDenoiserModel = null; MicrographDenoiserPath = "";
            OriginalStack?.Dispose(); OriginalStack = null; OriginalStackSource = null;
            DefectMap?.Dispose(); DefectMap = null;
            if (Reconstructions != null)
            {
                foreach (var rec in Reconstructions) rec?.Dispose();
                Reconstructions = null;
            }
            if (MPAPopulation != null)
            {
                MPAPopulation.FreeRefinementResources();
                MPAPopulation = null;
            }
            if (!MockMode) GPU.SetDevice(DeviceID);
        }

        static void MarkSick(Warp.Workers.Queue.QueueLayout layout, string wdir, string workerId, string reason)
        {
            try { System.IO.File.WriteAllText(System.IO.Path.Combine(wdir, "sick"), Environment.MachineName + "\n" + reason); } catch { }
            try { System.IO.File.WriteAllText(System.IO.Path.Combine(layout.Sick, workerId), Environment.MachineName + "\n" + reason); } catch { }
            WriteExit(layout, workerId, "sick: " + reason);
        }

        static void WriteExit(Warp.Workers.Queue.QueueLayout layout, string workerId, string reason)
        {
            try { System.IO.File.WriteAllText(System.IO.Path.Combine(layout.Logs, workerId + ".exit"), reason); } catch { }
        }
    }
}
