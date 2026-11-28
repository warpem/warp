using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using Xunit;

namespace Tests.Workers;

public sealed class WorkerStartupTests() : QueueFixture("worker-startup")
{
    // CUDA counts no devices on a node whose GPU has failed. The worker must then say where it ran and leave its sick and
    // exit markers, rather than crash before writing anything. Hiding every device gets there on a CUDA host; without the
    // native library the worker cannot ask CUDA at all, which it reports the same way, with a message of kilobytes that
    // only stderr keeps whole. DeviceSelectionTests cover each way there.
    [Fact]
    public async Task AWorkerThatCannotSeeItsGpuSaysWhereAndIsMarkedSick()
    {
        var info = new ProcessStartInfo(Path.Combine(AppContext.BaseDirectory, "WarpWorker2")) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (string arg in new[] { "--device", "0", "--queue-dir", _root, "--worker-id", "w0" })
            info.ArgumentList.Add(arg);
        info.Environment["CUDA_VISIBLE_DEVICES"] = "-1";
        info.Environment["SLURM_JOB_GPUS"] = "7";
        using var process = Process.Start(info)!;
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        try { Assert.True(process.WaitForExit(30000), "worker did not exit"); }
        finally { if (!process.HasExited) { process.Kill(true); process.WaitForExit(); } }
        string output = await stdout, errors = await stderr;

        Assert.True(process.ExitCode == 3, $"exit {process.ExitCode}\n{output}\n{errors}");
        string error = Assert.Single(errors.Split('\n', StringSplitOptions.RemoveEmptyEntries));
        foreach (string part in new[] { Environment.MachineName, "GPU 0", "CUDA_VISIBLE_DEVICES=-1", "SLURM_JOB_GPUS=7", "SLURM_STEP_GPUS=" })
            Assert.Contains(part, error);
        Assert.Equal(Environment.MachineName, File.ReadAllText(Path.Combine(_layout.RunningFor("w0"), "hostname")));
        string sick = File.ReadAllText(Path.Combine(_layout.Sick, "w0"));
        Assert.StartsWith(Environment.MachineName + "\n" + error[..Math.Min(error.Length, 300)], sick);
        Assert.True(sick.Length <= Environment.MachineName.Length + 1 + 303, $"sick marker of {sick.Length} characters");
        Assert.StartsWith("sick: ", File.ReadAllText(Path.Combine(_layout.Logs, "w0.exit")));
    }
}
