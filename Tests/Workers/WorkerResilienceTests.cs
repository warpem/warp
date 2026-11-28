using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using Warp.Tools;
using Warp.Workers;
using Warp.Workers.Queue;
using Xunit;

namespace Tests.Workers;

/// <summary>
/// A real WarpWorker2 process in mock mode against a queue whose filesystem misbehaves for a while, a task that hangs,
/// and workers that share a GPU with an exclusive task.
/// </summary>
public sealed class WorkerResilienceTests() : QueueFixture("workerresilience")
{
    // A named pipe nobody reads: opening it to write blocks, as a write to a hung mount does.
    static void MakeFifo(string path) => Run("mkfifo", path);

    // Over NFS, listing the manager's heartbeat folder while the manager swaps its tick can fail ("Stale file handle");
    // an unreadable folder stands in for that. The worker carries on rather than crash.
    [Fact]
    public void WorkerSurvivesAManagerHeartbeatFolderItCannotReadForAWhile()
    {
        if (!PermissionsApply()) return;
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "0");
        try
        {
            Assert.True(Until(() => Directory.Exists(_layout.RunningFor("t1")) && Directory.GetFiles(_layout.RunningFor("t1"), "hb-*").Length > 0, 15000));
            File.SetUnixFileMode(_layout.Heartbeat, UnixFileMode.None);
            Thread.Sleep(2000);
            File.SetUnixFileMode(_layout.Heartbeat, Full);
            EnqueueMovie("0000001-a");

            Assert.True(Until(() => File.Exists(Done("0000001-a")), 15000), "the worker did not process the task");
            Assert.False(worker.HasExited);
        }
        finally { File.SetUnixFileMode(_layout.Heartbeat, Full); Stop(worker); }
    }

    // A heartbeat that cannot be written for a few seconds is written again once it can: the worker is not left
    // looking dead to the sweep, which would run its task a second time.
    [Fact]
    public void HeartbeatResumesAfterItCouldNotBeWrittenForAWhile()
    {
        if (!PermissionsApply()) return;
        EnqueueMovie("0000001-a", commands: 4);
        var worker = StartWorker("t1", "--mock-delay-ms", "6000");
        string wdir = _layout.RunningFor("t1");
        try
        {
            Assert.True(Until(() => File.Exists(Path.Combine(wdir, "0000001-a.json")), 15000));
            File.SetUnixFileMode(wdir, ReadOnly);
            Thread.Sleep(7000);
            long before = HeartbeatReader.MaxSequence(wdir, "hb-");
            File.SetUnixFileMode(wdir, Full);

            Assert.True(Until(() => HeartbeatReader.MaxSequence(wdir, "hb-") > before, 12000), "the heartbeat did not resume");
            Assert.True(Until(() => File.Exists(Done("0000001-a")), 40000), "the worker did not finish its task");
            Assert.Equal(0, TaskItem.FromJson(File.ReadAllText(Done("0000001-a"))).RetryCount);
        }
        finally { File.SetUnixFileMode(wdir, Full); Stop(worker); }
    }

    // A worker whose task hangs (a CUDA call that never returns, an unresponsive mount) keeps heartbeating from its
    // background thread, so the sweep never takes the task back. A task with a time limit is failed when it runs over,
    // with the commands that finished, and its worker stops so a retry cannot overlap with it.
    [Fact]
    public void ATaskOverItsTimeLimitIsFailedAndItsWorkerStops()
    {
        EnqueueMovie("0000001-slow", configure: t => t.MaxRuntimeSeconds = 2);
        var worker = StartWorker("t1", "--mock-delay-ms", "600000");
        try
        {
            Assert.True(worker.WaitForExit(20000), "the worker kept running its task past the limit");
            Assert.NotEqual(0, worker.ExitCode);
            var failed = TaskItem.FromJson(File.ReadAllText(Failed("0000001-slow")));
            Assert.Contains("time limit", failed.Error);
            Assert.Null(failed.FailedOnHost); // slow storage runs over on every host: not grounds to blacklist one
            Assert.Equal(1, failed.CompletedCommands);
            Assert.Empty(Directory.GetFiles(_layout.RunningFor("t1"), "*.json"));
            Assert.False(File.Exists(Done("0000001-slow")));
        }
        finally { Stop(worker); }
    }

    // Training takes its GPU alone: a worker in the middle of a movie task on that GPU finishes it, and releases what it
    // holds, before the training starts.
    [Fact]
    public void AnExclusiveTaskWaitsForTheOtherWorkersOnItsGpu()
    {
        EnqueueMovie("0000001-movie");
        var busy = StartWorker("busy", "--mock-delay-ms", "4000");
        Process trainer = null;
        try
        {
            Assert.True(Until(() => File.Exists(Path.Combine(_layout.RunningFor("busy"), "0000001-movie.json")), 15000));
            EnqueueMovie("0000002-train", configure: t => { t.Exclusive = true; t.Priority = true; });
            trainer = StartWorker("trainer", "--mock-delay-ms", "0");

            Assert.True(Until(() => File.Exists(Done("0000001-movie")) && File.Exists(Done(TaskQueue.PriorityPrefix + "0000002-train")), 30000));
            Assert.True(File.GetLastWriteTimeUtc(Done(TaskQueue.PriorityPrefix + "0000002-train")) >= File.GetLastWriteTimeUtc(Done("0000001-movie")),
                "the exclusive task finished while the other worker on its GPU was still busy");
        }
        finally { Stop(busy); if (trainer != null) Stop(trainer); }
    }

    // A failed task's background write that also fails belongs to that task, not to the next one on the worker.
    [Fact]
    public void AFailedTasksBackgroundWriteDoesNotFailTheNextTask()
    {
        Enqueue(new TaskItem { TaskId = "0000001-bad", Priority = true, Main = [new NamedSerializableObject("MockFailInBackground")] });
        Enqueue(new TaskItem { TaskId = "0000002-good", Main = [WorkerCommands.WaitAsyncTasks()] });
        var worker = StartWorker("t1", "--mock-delay-ms", "0");
        try
        {
            Assert.True(worker.WaitForExit(30000));
            Assert.True(File.Exists(Done("0000002-good")), File.Exists(Failed("0000002-good")) ? File.ReadAllText(Failed("0000002-good")) : "no record");
            Assert.True(File.Exists(Failed(TaskQueue.PriorityPrefix + "0000001-bad")));
        }
        finally { Stop(worker); }
    }

    // Commands an earlier attempt finished say nothing about this attempt, whose init failed before any ran.
    [Fact]
    public void AnInitFailureReportsNoCompletedCommands()
    {
        Enqueue(new TaskItem { TaskId = "0000001-a", CompletedCommands = 3, Init = [new NamedSerializableObject("FutureProcessingCommand")], Main = [WorkerCommands.WaitAsyncTasks()] });
        var worker = StartWorker("t1", "--mock-delay-ms", "0");
        try
        {
            Assert.True(worker.WaitForExit(30000));
            var failed = TaskItem.FromJson(File.ReadAllText(Failed("0000001-a")));
            Assert.StartsWith("init failed", failed.Error);
            Assert.Equal(0, failed.CompletedCommands);
        }
        finally { Stop(worker); }
    }

    // A task stuck writing its log holds the console's lock; a heartbeat that then fails must not hold up the watchdog
    // behind it, as it did when it shared the watchdog's thread and said so on the console.
    [Fact]
    public void ATaskStuckInItsLogIsEndedWhileTheHeartbeatFails()
    {
        if (!PermissionsApply()) return;
        EnqueueMovie("0000001-stuck", configure: t => t.MaxRuntimeSeconds = 8);
        MakeFifo(Path.Combine(_layout.Logs, "0000001-stuck.log"));
        var worker = StartWorker("t1", "--mock-delay-ms", "0");
        string wdir = _layout.RunningFor("t1");
        try
        {
            Assert.True(Until(() => File.Exists(Path.Combine(wdir, "0000001-stuck.json")), 15000));
            File.SetUnixFileMode(wdir, ReadOnly);
            Assert.True(worker.WaitForExit(40000), "the watchdog did not end the stuck worker");
            Assert.Contains("time limit", TaskItem.FromJson(File.ReadAllText(Failed("0000001-stuck"))).Error);
        }
        finally { File.SetUnixFileMode(wdir, Full); Stop(worker); }
    }

    // Recording the timeout goes to the shared filesystem, which may be what hangs: the stuck worker ends regardless.
    [Fact]
    public void AStuckTaskIsEndedEvenWhenRecordingItHangs()
    {
        if (OperatingSystem.IsWindows()) return;
        EnqueueMovie("0000001-slow", configure: t => t.MaxRuntimeSeconds = 2);
        MakeFifo(Path.Combine(_layout.Logs, "t1.exit"));
        var worker = StartWorker("t1", "--mock-delay-ms", "600000");
        try
        {
            Assert.True(worker.WaitForExit(45000), "the worker hung recording its timeout");
            Assert.Contains("time limit", TaskItem.FromJson(File.ReadAllText(Failed("0000001-slow"))).Error);
        }
        finally { Stop(worker); }
    }

    // A finished task whose running copy could not be removed must not be left there when its worker exits: the sweep
    // would take it for a crashed attempt once the done/ record is pruned, and run it again.
    [Fact]
    public void AWorkerExitingRemovesTheRunningCopyOfAFinishedTask()
    {
        if (!PermissionsApply()) return;
        EnqueueMovie("0000001-a", commands: 2);
        var worker = StartWorker("t1", "--mock-delay-ms", "2000");
        string wdir = _layout.RunningFor("t1");
        try
        {
            Assert.True(Until(() => File.Exists(Path.Combine(wdir, "0000001-a.json")), 15000));
            File.SetUnixFileMode(wdir, ReadOnly);
            Run("kill", "-TERM", worker.Id.ToString());
            Assert.True(Until(() => File.Exists(Done("0000001-a")), 20000), "the worker did not finish its task");
            File.SetUnixFileMode(wdir, Full);

            Assert.True(worker.WaitForExit(15000));
            Assert.Empty(Directory.GetFiles(wdir, "*.json"));
        }
        finally { File.SetUnixFileMode(wdir, Full); Stop(worker); }
    }

    // Once a task's outcome is recorded its log is the consumer's, which may prune it: nothing recreates it.
    [Fact]
    public void ATasksLogIsNotWrittenAfterItsOutcomeIsRecorded()
    {
        if (!PermissionsApply()) return;
        Enqueue(new TaskItem { TaskId = "0000001-a", Init = [new NamedSerializableObject("FutureProcessingCommand")], Main = [WorkerCommands.WaitAsyncTasks()] });
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "0");
        string wdir = _layout.RunningFor("t1"), log = Path.Combine(_layout.Logs, "0000001-a.log");
        try
        {
            Assert.True(Until(() => File.Exists(Failed("0000001-a")), 15000));
            File.Delete(log);
            // A heartbeat that cannot be written for a while.
            File.SetUnixFileMode(wdir, ReadOnly);
            Thread.Sleep(7000);
            File.SetUnixFileMode(wdir, Full);
            Thread.Sleep(1000);

            Assert.False(File.Exists(log), File.Exists(log) ? File.ReadAllText(log) : "");
            Assert.False(worker.HasExited);
        }
        finally { File.SetUnixFileMode(wdir, Full); Stop(worker); }
    }

    // A claim that went wrong unnoticed (an NFS rename reported failed although it happened, and a stale attribute cache
    // hiding the result) leaves a task in the worker's folder, which no sweep recovers while the worker lives.
    [Fact]
    public void AnIdleWorkerReturnsATaskLeftInItsFolder()
    {
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "0");
        string wdir = _layout.RunningFor("t1");
        try
        {
            Assert.True(Until(() => Directory.Exists(wdir) && Directory.GetFiles(wdir, "hb-*").Length > 0, 15000));
            var stray = new TaskItem { TaskId = "0000001-a", Main = [WorkerCommands.WaitAsyncTasks()] };
            stray.ComputeInitFingerprint();
            File.WriteAllText(Path.Combine(wdir, "0000001-a.json"), stray.ToJson());

            Assert.True(Until(() => File.Exists(Done("0000001-a")), 15000), "the task stayed in the idle worker's folder");
        }
        finally { Stop(worker); }
    }

    // A worker whose folder the sweep removed (its heartbeat looked stalled, its task was taken back) must not finish the
    // task beside the retry.
    [Fact]
    public void AWorkerWhoseFolderWasSweptAbandonsItsTask()
    {
        EnqueueMovie("0000001-a");
        var worker = StartWorker("t1", "--mock-delay-ms", "20000");
        string wdir = _layout.RunningFor("t1");
        try
        {
            Assert.True(Until(() => File.Exists(Path.Combine(wdir, "0000001-a.json")), 15000));
            File.Move(Path.Combine(wdir, "0000001-a.json"), Path.Combine(_layout.Pending, "0000001-a.json"));
            Assert.True(Until(() => { try { Directory.Delete(wdir, true); return true; } catch (IOException) { return false; } }, 5000));

            Assert.True(worker.WaitForExit(15000), "the worker kept running a task the sweep took back");
            Assert.False(File.Exists(Done("0000001-a")));
        }
        finally { Stop(worker); }
    }
}
