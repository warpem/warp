using System;
using System.IO;
using System.Linq;
using Warp.Workers.Queue;
using Warp.Workers.Scheduling;
using Xunit;

namespace Tests.Workers;

/// <summary>
/// The queue and the sweep on a shared filesystem whose writes can fail for a while (quota, a full disk, NFS errors):
/// a task must end up somewhere every time, and a finished one must not run again.
/// </summary>
public class QueueResilienceTests() : QueueFixture("queueresilience")
{
    Scheduler DeadWorkerScheduler(int retryCap = 4) => new(_layout, _queue, new LocalProvisionerStub(), target: 1,
        workerStallTimeoutMs: 0, workerStartupGraceMs: 0, failureMatrix: new FailureMatrix(99, 99, retryCap));

    sealed class LocalProvisionerStub : IWorkerProvisioner
    {
        public void EnsureWorkers(int target) { }
        public int LiveWorkerCount() => 0;
        public void Shutdown() { }
        public bool IsSingleHost => true;
    }

    [Fact]
    public void SweepKeepsAStalledWorkersTaskWhenRependingItFails()
    {
        if (!PermissionsApply()) return;
        Claimed("0000001-a", "local-dead-gpu0");
        using var sched = DeadWorkerScheduler();
        File.SetUnixFileMode(_layout.Pending, ReadOnly);
        try { sched.Tick(); } catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        finally { File.SetUnixFileMode(_layout.Pending, Full); }

        sched.Tick();
        sched.Tick();

        var pending = Directory.GetFiles(_layout.Pending, "*.json");
        Assert.Single(pending);
        Assert.Equal(1, TaskItem.FromJson(File.ReadAllText(pending[0])).RetryCount);
        Assert.Equal(0, _queue.Summary().Running);
    }

    [Fact]
    public void SweepKeepsAStalledWorkersTaskWhenPoisoningItFails()
    {
        if (!PermissionsApply()) return;
        Claimed("0000001-a", "local-dead-gpu0");
        using var sched = DeadWorkerScheduler(retryCap: 1);
        File.SetUnixFileMode(_layout.Poisoned, ReadOnly);
        try { sched.Tick(); } catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        finally { File.SetUnixFileMode(_layout.Poisoned, Full); }

        sched.Tick();

        string poisoned = Path.Combine(_layout.Poisoned, "0000001-a.json");
        Assert.True(File.Exists(poisoned));
        Assert.Equal(1, TaskItem.FromJson(File.ReadAllText(poisoned)).RetryCount);
        Assert.Equal(0, _queue.Summary().Running);
    }

    // A task file the sweep cannot read this tick stays, and so does its worker's folder, for the next sweep.
    [Fact]
    public void SweepLeavesATaskFileItCannotReadInItsWorkersFolder()
    {
        if (!PermissionsApply()) return;
        Claimed("0000001-a", "local-dead-gpu0");
        string wdir = _layout.RunningFor("local-dead-gpu0"), task = Path.Combine(wdir, "0000001-a.json");
        File.WriteAllText(Path.Combine(wdir, "hostname"), "node");
        using var sched = DeadWorkerScheduler();
        File.SetUnixFileMode(task, UnixFileMode.None);
        try { sched.Tick(); }
        finally { File.SetUnixFileMode(task, UnixFileMode.UserRead | UnixFileMode.UserWrite); }
        Assert.True(File.Exists(task));

        sched.Tick();

        Assert.Single(Directory.GetFiles(_layout.Pending, "*.json"));
        Assert.False(Directory.Exists(wdir));
    }

    [Fact]
    public void RependedTaskForgetsTheCommandsOfTheFailedAttempt()
    {
        var claimed = Claimed("0000001-a", "w");
        claimed.CompletedCommands = 5;
        _queue.MarkFailed("w", claimed, "boom", "nodeA");
        using var sched = new Scheduler(_layout, _queue, new LocalProvisionerStub(), 1, failureMatrix: new FailureMatrix(99, 99, 4));

        sched.Tick();

        var pending = TaskItem.FromJson(File.ReadAllText(Directory.GetFiles(_layout.Pending, "*.json").Single()));
        Assert.Equal((1, 0), (pending.RetryCount, pending.CompletedCommands));
    }

    // A crashed attempt reports nothing finished, whatever an earlier attempt that failed had finished.
    [Fact]
    public void StallPoisonedTaskReportsNoCompletedCommands()
    {
        Claimed("0000001-a", "local-dead-gpu0", retries: 3, completed: 5);
        using var sched = DeadWorkerScheduler(retryCap: 4);

        sched.Tick();

        var poisoned = TaskItem.FromJson(File.ReadAllText(Path.Combine(_layout.Poisoned, "0000001-a.json")));
        Assert.Equal((4, 0), (poisoned.RetryCount, poisoned.CompletedCommands));
        Assert.Null(poisoned.Error);
    }

    [Fact]
    public void MarkDoneSucceedsWhenTheRunningCopyCannotBeRemoved()
    {
        if (!PermissionsApply()) return;
        var claimed = Claimed("0000001-a", "w1");
        File.SetUnixFileMode(_layout.RunningFor("w1"), ReadOnly);
        try { _queue.MarkDone("w1", claimed, null); }
        finally { File.SetUnixFileMode(_layout.RunningFor("w1"), Full); }

        Assert.True(File.Exists(Path.Combine(_layout.Done, "0000001-a.json")));
        Assert.Empty(Directory.GetFiles(_layout.Failed));
    }

    // A worker whose cleanup failed after publishing done/ puts the task back only if nothing records it as finished.
    [Fact]
    public void LeftoverTasksOfAWorkerAreDroppedWhenFinishedAndReturnedOtherwise()
    {
        var finished = Claimed("0000001-a", "w1");
        Claimed("0000002-b", "w1");
        Claimed("0000003-c", "w1");
        File.WriteAllText(Path.Combine(_layout.Done, "0000001-a.json"), finished.ToJson());
        // Finished too, but its done/ record was already taken and pruned by the consumer.
        var settled = new System.Collections.Generic.HashSet<string> { "0000003-c" };

        Assert.Equal(3, _queue.ReturnLeftovers("w1", settled));

        Assert.Empty(Directory.GetFiles(_layout.RunningFor("w1"), "*.json"));
        Assert.Empty(settled);
        Assert.Equal("0000002-b", Path.GetFileNameWithoutExtension(Directory.GetFiles(_layout.Pending, "*.json").Single()));
    }

    // A task that finished but was also reported failed (its cleanup failed after done/ was published) is not run again.
    [Fact]
    public void AFailureOfAFinishedTaskIsNotRetried()
    {
        var claimed = Claimed("0000001-a", "w1");
        File.WriteAllText(Path.Combine(_layout.Done, "0000001-a.json"), claimed.ToJson());
        _queue.MarkFailed("w1", claimed, "cleanup failed", "nodeA");
        var matrix = new FailureMatrix(hostBlacklistThreshold: 1, taskPoisonThreshold: 99, retryCap: 4);
        using var sched = new Scheduler(_layout, _queue, new LocalProvisionerStub(), 1, failureMatrix: matrix, hostBlacklistEnabled: true);

        sched.Tick();

        Assert.Empty(Directory.GetFiles(_layout.Pending));
        Assert.Empty(Directory.GetFiles(_layout.Failed));
        Assert.DoesNotContain("nodeA", matrix.BlacklistedHosts());
    }

    [Fact]
    public void ClaimFindsNothingWhilePendingCannotBeListed()
    {
        if (!PermissionsApply()) return;
        Enqueue(new TaskItem { TaskId = "0000001-a" });
        File.SetUnixFileMode(_layout.Pending, UnixFileMode.UserWrite);
        try { Assert.Null(_queue.ClaimOne("w")); }
        finally { File.SetUnixFileMode(_layout.Pending, Full); }

        Assert.Empty(Directory.GetFiles(_layout.RunningFor("w")));
        Assert.Equal("0000001-a", _queue.ClaimOne("w").TaskId);
    }

    // A task file that cannot be parsed is poisoned with a readable record, not left in the worker's folder.
    [Fact]
    public void AMalformedTaskIsPoisonedRatherThanClaimed()
    {
        File.WriteAllText(Path.Combine(_layout.Pending, "0000001-bad.json"), "{not json");

        Assert.Null(_queue.ClaimOne("w"));

        Assert.Empty(Directory.GetFiles(_layout.RunningFor("w"), "*.json"));
        var poisoned = TaskItem.FromJson(File.ReadAllText(Path.Combine(_layout.Poisoned, "0000001-bad.json")));
        Assert.Equal("0000001-bad", poisoned.TaskId);
        Assert.Contains("cannot be read", poisoned.Error);
    }

    // When the crash cannot be attributed this tick, the folder keeps what attributes it (hostname, sick) for the next.
    [Fact]
    public void SweepKeepsTheHostOfACrashWhoseTaskFileItCouldNotRead()
    {
        if (!PermissionsApply()) return;
        Claimed("0000001-a", "local-dead-gpu0");
        string wdir = _layout.RunningFor("local-dead-gpu0"), task = Path.Combine(wdir, "0000001-a.json");
        File.WriteAllText(Path.Combine(wdir, "hostname"), "node");
        var matrix = new FailureMatrix(hostBlacklistThreshold: 1, taskPoisonThreshold: 99, retryCap: 4);
        using var sched = new Scheduler(_layout, _queue, new LocalProvisionerStub(), 1, workerStallTimeoutMs: 0, workerStartupGraceMs: 0,
                                        failureMatrix: matrix, hostBlacklistEnabled: true);
        File.SetUnixFileMode(task, UnixFileMode.None);
        try { sched.Tick(); }
        finally { File.SetUnixFileMode(task, UnixFileMode.UserRead | UnixFileMode.UserWrite); }
        Assert.True(File.Exists(Path.Combine(wdir, "hostname")));

        sched.Tick();

        Assert.True(matrix.IsHostBlacklisted("node"));
        Assert.Single(Directory.GetFiles(_layout.Pending, "*.json"));
    }

    // A dead worker's copy of a task that was settled and retried meanwhile (its worker published the outcome but could
    // not remove the copy) is stale: re-pended, the task would run beside the retry another worker has.
    [Fact]
    public void SweepDropsADeadWorkersCopyOfATaskAnotherWorkerHas()
    {
        var stale = Claimed("0000001-a", "local-dead-gpu0");
        string live = _layout.RunningFor("local-live-gpu0");
        Directory.CreateDirectory(live);
        File.WriteAllText(Path.Combine(live, "0000001-a.json"), stale.ToJson());
        new HeartbeatWriter(live, "hb-").WriteTick();
        using var sched = new Scheduler(_layout, _queue, new LocalProvisionerStub(), 1, workerStallTimeoutMs: 60_000, workerStartupGraceMs: 0,
                                        failureMatrix: new FailureMatrix(99, 99, 4));

        sched.Tick();

        Assert.Empty(Directory.GetFiles(_layout.Pending, "*.json"));
        Assert.True(File.Exists(Path.Combine(live, "0000001-a.json")));
        Assert.False(Directory.Exists(_layout.RunningFor("local-dead-gpu0")));
    }
}
