using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using Warp;
using Warp.Workers;
using Warp.Workers.Queue;
using Xunit;

namespace Tests.Workers;

/// <summary>A queue in a temporary folder, and real WarpWorker2 processes in mock mode working on it.</summary>
public abstract class QueueFixture : IDisposable
{
    protected readonly string _root;
    protected readonly QueueLayout _layout;
    protected readonly TaskQueue _queue;

    protected QueueFixture(string prefix)
    {
        _root = Path.Combine(Path.GetTempPath(), prefix + "-" + Guid.NewGuid().ToString("N"));
        _layout = new QueueLayout(_root);
        _layout.EnsureDirectories();
        _queue = new TaskQueue(_layout);
    }

    public virtual void Dispose()
    {
        if (!Directory.Exists(_root)) return;
        foreach (string dir in Directory.GetDirectories(_root, "*", SearchOption.AllDirectories).Prepend(_root))
            try { File.SetUnixFileMode(dir, Full); } catch { }
        try { Directory.Delete(_root, true); } catch { }
    }

    protected const UnixFileMode Full = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;
    protected const UnixFileMode ReadOnly = UnixFileMode.UserRead | UnixFileMode.UserExecute;

    /// <summary>Whether permissions restrict this process (not on Windows, and not as root).</summary>
    protected bool PermissionsApply()
    {
        if (OperatingSystem.IsWindows()) return false;
        string scratch = Path.Combine(_root, "probe");
        Directory.CreateDirectory(scratch);
        File.SetUnixFileMode(scratch, ReadOnly);
        try { File.WriteAllText(Path.Combine(scratch, "probe"), ""); return false; }
        catch (UnauthorizedAccessException) { return true; }
        finally { File.SetUnixFileMode(scratch, Full); Directory.Delete(scratch, true); }
    }

    protected string Done(string id) => Path.Combine(_layout.Done, id + ".json");
    protected string Failed(string id) => Path.Combine(_layout.Failed, id + ".json");

    protected TaskItem Claimed(string id, string worker, int retries = 0, int completed = 0)
    {
        var t = new TaskItem { TaskId = id, RetryCount = retries, CompletedCommands = completed };
        t.ComputeInitFingerprint();
        _queue.Enqueue(t);
        return _queue.ClaimOne(worker);
    }

    protected TaskItem Enqueue(TaskItem task)
    {
        task.ComputeInitFingerprint();
        _queue.Enqueue(task);
        return task;
    }

    /// <summary>Loads a stack, then runs <paramref name="commands"/> mock motion fits, each taking --mock-delay-ms.</summary>
    protected TaskItem EnqueueMovie(string id, int commands = 1, Action<TaskItem> configure = null)
    {
        string movie = Path.Combine(_root, id + ".mrc");
        var task = new TaskItem { TaskId = id, Main = [WorkerCommands.LoadStack(movie, 1, 1),
            ..Enumerable.Range(0, commands).Select(_ => WorkerCommands.MovieProcessMovement(movie, new ProcessingOptionsMovieMovement { PixelSize = 1 }))] };
        configure?.Invoke(task);
        return Enqueue(task);
    }

    /// <summary>The commands a task's log says ran.</summary>
    protected static int CommandsRun(string log) =>
        File.Exists(log) ? File.ReadAllLines(log).Count(l => l.Contains("[time] ", StringComparison.Ordinal)) : 0;

    protected Process StartWorker(string id, params string[] extra)
    {
        var info = new ProcessStartInfo { FileName = Path.Combine(AppContext.BaseDirectory, "WarpWorker2"), UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (string arg in new[] { "--device", "0", "--queue-dir", _root, "--mock", "--debug", "--worker-id", id }.Concat(extra)) info.ArgumentList.Add(arg);
        var process = Process.Start(info)!;
        process.OutputDataReceived += (_, _) => { }; process.ErrorDataReceived += (_, _) => { };
        process.BeginOutputReadLine(); process.BeginErrorReadLine();
        return process;
    }

    protected static void Stop(Process process) { try { if (!process.HasExited) { process.Kill(true); process.WaitForExit(); } } catch { } process.Dispose(); }

    protected static bool Until(Func<bool> condition, int timeoutMs)
    {
        var timer = Stopwatch.StartNew();
        while (!condition()) { if (timer.ElapsedMilliseconds > timeoutMs) return false; Thread.Sleep(50); }
        return true;
    }

    protected static void Run(string command, params string[] args)
    {
        var info = new ProcessStartInfo(command) { UseShellExecute = false };
        foreach (string arg in args) info.ArgumentList.Add(arg);
        using var process = Process.Start(info)!;
        process.WaitForExit();
        Assert.Equal(0, process.ExitCode);
    }
}
