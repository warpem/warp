using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Warp.Workers;
using Xunit;

namespace Tests.Workers;

public sealed class ExternalProcessesTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "external " + Guid.NewGuid().ToString("N"));

    public ExternalProcessesTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    [Fact]
    public void EndingKillsEachRunningToolWithItsChildrenAndStartsNoMore()
    {
        if (OperatingSystem.IsWindows()) return;
        string tool = Path.Combine(root, "tool.sh");
        File.WriteAllText(tool, "#!/bin/sh\nsleep 60 &\necho $! > child.pid\necho $$ > tool.pid\nwait\n");
        File.SetUnixFileMode(tool, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        var processes = new ExternalProcesses();

        Task run = Task.Run(() => processes.Run(new ProcessStartInfo(tool) { WorkingDirectory = root }, "tool", _ => { }));
        int toolId = ReadPid("tool.pid"), childId = ReadPid("child.pid");
        Assert.False(Exited(toolId, TimeSpan.Zero));

        processes.EndAll(TimeSpan.FromSeconds(5));

        Assert.Matches("^tool exited with code [1-9]", Assert.Throws<AggregateException>(() => run.Wait(TimeSpan.FromSeconds(10))).InnerException!.Message);
        Assert.True(Exited(toolId, TimeSpan.FromSeconds(5)));
        Assert.True(Exited(childId, TimeSpan.FromSeconds(5)));
        Assert.Throws<InvalidOperationException>(() => processes.Run(new ProcessStartInfo(tool) { WorkingDirectory = root }, "tool", _ => { }));
    }

    // A failing tool's message carries the last line it printed that reports an error, as Etomo's submfg prints the
    // program that failed inside it.
    [Fact]
    public void AFailedToolNamesTheErrorItPrinted()
    {
        if (OperatingSystem.IsWindows()) return;
        string tool = Path.Combine(root, "submfg.sh");
        File.WriteAllText(tool, "#!/bin/sh\necho 'Running align.com ... Error executing align.com'\necho 'ERROR: tiltalign -StandardInput: exited with status 134'\necho 'done' >&2\nexit 1\n");
        File.SetUnixFileMode(tool, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);

        var e = Assert.Throws<ExternalToolException>(() => new ExternalProcesses().Run(new ProcessStartInfo(tool) { WorkingDirectory = root }, "submfg", _ => { }));

        Assert.Equal("submfg exited with code 1: ERROR: tiltalign -StandardInput: exited with status 134", e.Message);
        Assert.Equal(1, e.ExitCode);
    }

    int ReadPid(string name)
    {
        string path = Path.Combine(root, name);
        var clock = Stopwatch.StartNew();
        while (clock.Elapsed < TimeSpan.FromSeconds(10))
        {
            if (File.Exists(path) && int.TryParse(File.ReadAllText(path).Trim(), out int id))
                return id;
            Thread.Sleep(20);
        }
        throw new TimeoutException($"{name} was not written.");
    }

    static bool Exited(int id, TimeSpan wait)
    {
        var clock = Stopwatch.StartNew();
        do
        {
            try
            {
                using var process = Process.GetProcessById(id);
                if (process.HasExited) return true;
            }
            catch (ArgumentException) { return true; }
            Thread.Sleep(20);
        } while (clock.Elapsed < wait);
        return false;
    }
}
