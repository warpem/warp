using System;
using System.IO;
using System.Threading;
using Warp.Workers;
using Warp.Workers.Queue;
using Xunit;

namespace Tests.Workers;

/// <summary>
/// A worker whose claim is taken away (the queue moved aside to stage a new run, or a sweep that took the task back)
/// records nothing and stops; and taking a task back twice under the same id works.
/// </summary>
public sealed class ClaimRevocationTests() : QueueFixture("claimrevocation")
{
    string Staged => _root + ".old";
    public override void Dispose() { base.Dispose(); try { Directory.Delete(Staged, true); } catch { } }

    // What staging a new run does to the queue a worker is using: the folder is moved aside and a fresh one made.
    void StageAnew()
    {
        Directory.Move(_root, Staged);
        _layout.EnsureDirectories();
    }

    [Fact]
    public void AStaleHeldFileDoesNotStopTheSameTaskFromBeingTakenBack()
    {
        // Left by an earlier withdrawal of this id whose delete failed on the shared filesystem.
        File.WriteAllText(Path.Combine(_layout.Pending, "0000001-a.json.withdrawn"), "");
        Enqueue(new TaskItem { TaskId = "0000001-a" });

        Assert.True(_queue.TryWithdraw("0000001-a"));
        Assert.Empty(Directory.GetFiles(_layout.Pending, "*.json"));
    }

    [Fact]
    public void AClaimTakenBackBySweepRecordsNothing()
    {
        var claimed = Claimed("0000001-a", "w");
        File.Delete(Path.Combine(_layout.RunningFor("w"), "0000001-a.json"));

        Assert.Equal("Revoked", _queue.MarkDone("w", claimed, null).ToString());
        Assert.Equal("Revoked", _queue.MarkFailed("w", claimed, "boom", "node").ToString());
        Assert.False(File.Exists(Done("0000001-a")));
        Assert.False(File.Exists(Failed("0000001-a")));
        Assert.Empty(Directory.GetFiles(_layout.RunningFor("w")));
    }

    // A record published into the new queue would be taken for one of its tasks: a failure would even be retried there.
    [Fact]
    public void AQueueStagedAnewGetsNoRecordFromTheOldClaim()
    {
        var done = Claimed("0000001-a", "w");
        var failed = Claimed("0000002-b", "w");
        StageAnew();

        Assert.Equal("Revoked", _queue.MarkDone("w", done, null).ToString());
        Assert.Equal("Revoked", _queue.MarkFailed("w", failed, "boom", "node").ToString());
        Assert.Empty(Directory.GetFiles(_layout.Done));
        Assert.Empty(Directory.GetFiles(_layout.Failed));
        Assert.False(Directory.Exists(_layout.RunningFor("w")));
    }

    [Fact]
    public void ARecordedOutcomeLeavesNothingBehindInTheWorkersFolder()
    {
        var claimed = Claimed("0000001-a", "w");
        Assert.Equal(Settlement.Recorded, _queue.MarkDone("w", claimed, new { ok = true }));
        Assert.True(File.Exists(Done("0000001-a")));
        Assert.Empty(Directory.GetFiles(_layout.RunningFor("w")));
    }

    [Fact]
    public void ClaimingFromAQueueMovedAsideDoesNotMakeTheWorkersFolderAgain()
    {
        Claimed("0000001-a", "w");
        Directory.Move(_root, Staged);
        Directory.CreateDirectory(_root);

        Assert.Null(_queue.ClaimOne("w"));
        Assert.False(Directory.Exists(_layout.RunningFor("w")));
    }

    // The worker checks its folder before it claims, but a queue staged anew between that check and the claim must not
    // get the folder back either: without it, the claim takes nothing.
    [Fact]
    public void AClaimThatMayNotMakeTheWorkersFolderTakesNothingWithoutIt()
    {
        Enqueue(new TaskItem { TaskId = "0000001-a" });

        Assert.Null(_queue.ClaimOne("w", createWorkerFolder: false));
        Assert.False(Directory.Exists(_layout.RunningFor("w")));
        Assert.True(File.Exists(Path.Combine(_layout.Pending, "0000001-a.json")));

        Directory.CreateDirectory(_layout.RunningFor("w"));
        Assert.Equal("0000001-a", _queue.ClaimOne("w", createWorkerFolder: false)?.TaskId);
    }

    // Over NFS a file that exists can fail to stat for a moment: only "not found" means the claim is gone.
    [Fact]
    public void AClaimThatCannotBeCheckedCountsAsHeld()
    {
        if (OperatingSystem.IsWindows()) return;
        Claimed("0000001-a", "w");
        string wdir = _layout.RunningFor("w");
        File.SetUnixFileMode(wdir, UnixFileMode.None);
        try
        {
            if (Directory.Exists(Path.Combine(wdir, "."))) return; // permissions do not apply (root)
            Assert.True(_queue.StillClaimed("w", "0000001-a"));
            Assert.True(_queue.WorkerFolderPresent("w"));
        }
        finally { File.SetUnixFileMode(wdir, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute); }
        Assert.False(_queue.StillClaimed("w", "0000002-b"));
    }

    // The sweep took the task back (the worker looked stalled) and may be running it elsewhere: the worker stops at its
    // next command instead of finishing the task beside the retry.
    [Fact]
    public void AWorkerWhoseClaimIsTakenBackStopsBeforeItsNextCommand()
    {
        EnqueueMovie("0000001-a", commands: 4);
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "1500");
        string claim = Path.Combine(_layout.RunningFor("t1"), "0000001-a.json"), log = Path.Combine(_layout.Logs, "0000001-a.log");
        try
        {
            Assert.True(Until(() => File.Exists(claim), 15000));
            File.Delete(claim);

            Assert.True(worker.WaitForExit(15000), "the worker kept running a task whose claim was taken back");
            Assert.False(File.Exists(Done("0000001-a")));
            Assert.False(File.Exists(Failed("0000001-a")));
            Assert.True(CommandsRun(log) <= 2, File.Exists(log) ? File.ReadAllText(log) : "no log");
            Assert.StartsWith("claim revoked", File.ReadAllText(Path.Combine(_layout.Logs, "t1.exit")));
        }
        finally { Stop(worker); }
    }

    // A worker the run no longer tracks (its submission's receipt was lost) is mid-task when the next run is staged: it
    // must neither finish the task nor record it in the new queue.
    [Fact]
    public void AWorkerMidTaskRecordsNothingInAQueueStagedAnew()
    {
        EnqueueMovie("0000001-a", commands: 3);
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "1500");
        try
        {
            Assert.True(Until(() => File.Exists(Path.Combine(_layout.RunningFor("t1"), "0000001-a.json")), 15000));
            StageAnew();
            // Its folder made again in the new queue, so its heartbeat carries on and only the claim says the task is gone.
            Directory.CreateDirectory(_layout.RunningFor("t1"));

            Assert.True(worker.WaitForExit(15000), "the worker kept running a task of a queue staged anew");
            Assert.Empty(Directory.GetFiles(_layout.Done));
            Assert.Empty(Directory.GetFiles(_layout.Failed));
            Assert.Empty(Directory.GetFiles(_layout.Pending));
            Assert.StartsWith("claim revoked", File.ReadAllText(Path.Combine(_layout.Logs, "t1.exit")));
        }
        finally { Stop(worker); }
    }

    // An idle worker of the old run used to make its folder again in the new queue and claim the new run's tasks.
    [Fact]
    public void AnIdleWorkerDoesNotJoinAQueueStagedAnew()
    {
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "0");
        try
        {
            string wdir = _layout.RunningFor("t1");
            Assert.True(Until(() => HeartbeatReader.MaxSequence(wdir, "hb-") > 0, 15000));
            // Just after a heartbeat, which would otherwise find the folder gone before the next claim made it again.
            long beat = HeartbeatReader.MaxSequence(wdir, "hb-");
            Assert.True(Until(() => HeartbeatReader.MaxSequence(wdir, "hb-") > beat, 10000));
            StageAnew();
            EnqueueMovie("0000001-a", commands: 1);

            Assert.True(worker.WaitForExit(15000), "the idle worker kept polling a queue staged anew");
            Assert.True(File.Exists(Path.Combine(_layout.Pending, "0000001-a.json")));
            Assert.False(Directory.Exists(_layout.RunningFor("t1")));
        }
        finally { Stop(worker); }
    }

    // Whichever thread notices a removed folder first, the worker exits the same way: as revoked, not failed, so a pool
    // that relaunches failed workers does not start one that makes its folder again and joins a run that knows nothing
    // of it. Here the heartbeat notices, in the middle of a long command.
    [Fact]
    public void AWorkerWhoseFolderIsRemovedMidCommandExitsAsRevoked()
    {
        if (OperatingSystem.IsWindows()) return;
        EnqueueMovie("0000001-a", commands: 1);
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "30000");
        string wdir = _layout.RunningFor("t1"), log = Path.Combine(_layout.Logs, "0000001-a.log");
        try
        {
            // The stack is loaded (no delay), and the claim checked before the long command that follows.
            Assert.True(Until(() => CommandsRun(log) >= 1, 15000));
            Thread.Sleep(1000);
            Directory.Delete(wdir, true);

            Assert.True(worker.WaitForExit(15000), "the worker kept running a task whose folder was removed");
            Assert.Equal(0, worker.ExitCode);
            Assert.False(File.Exists(Done("0000001-a")));
            Assert.False(File.Exists(Failed("0000001-a")));
            Assert.StartsWith("claim revoked", File.ReadAllText(Path.Combine(_layout.Logs, "t1.exit")));
        }
        finally { Stop(worker); }
    }

    // Between tasks, here while another worker's exclusive task holds the GPU, the heartbeat notices first too.
    [Fact]
    public void AWorkerWhoseFolderIsRemovedBetweenTasksExitsAsRevoked()
    {
        using var held = DeviceLock.Acquire(_layout, Environment.MachineName, DeviceLock.HostGpu(0), Environment.ProcessId);
        var worker = StartWorker("t1", "--persistent", "--mock-delay-ms", "0");
        try
        {
            string wdir = _layout.RunningFor("t1");
            Assert.True(Until(() => HeartbeatReader.MaxSequence(wdir, "hb-") > 0, 15000));
            Directory.Delete(wdir, true);

            Assert.True(worker.WaitForExit(15000), "the worker kept waiting with its folder removed");
            Assert.Equal(0, worker.ExitCode);
            Assert.StartsWith("worker folder removed", File.ReadAllText(Path.Combine(_layout.Logs, "t1.exit")));
        }
        finally { Stop(worker); }
    }
}
