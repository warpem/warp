using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Warp.Workers.Queue;
using Xunit;

namespace Tests.Workers;

public class DeviceLockTests : IDisposable
{
    readonly string _root = Path.Combine(Path.GetTempPath(), "devicelock-" + Guid.NewGuid().ToString("N"));
    readonly QueueLayout _layout;
    public DeviceLockTests() { _layout = new QueueLayout(_root); _layout.EnsureDirectories(); }
    public void Dispose() => Directory.Delete(_root, true);

    // Only the variables a test sets, so the runner's own Slurm or CUDA variables cannot change which GPU it names.
    static Func<string, string> Variables(params (string Name, string Value)[] set) => name => set.FirstOrDefault(v => v.Name == name).Value;

    [Fact]
    public void OtherWorkersOnTheSameGpuWaitWhileATaskHoldsIt()
    {
        int me = Environment.ProcessId;
        using (DeviceLock.Acquire(_layout, "host", "0", me))
        {
            Assert.True(DeviceLock.IsHeldByOther(_layout, "host", "0", me + 1));
            Assert.False(DeviceLock.IsHeldByOther(_layout, "host", "0", me));
            Assert.False(DeviceLock.IsHeldByOther(_layout, "host", "1", me + 1));
            Assert.False(DeviceLock.IsHeldByOther(_layout, "other-host", "0", me + 1));
        }
        Assert.False(DeviceLock.IsHeldByOther(_layout, "host", "0", me + 1));
    }

    // Every Slurm job numbers its GPUs from 0, so device 0 of two single-GPU jobs on a node is two GPUs; Slurm's lists give
    // the node's own index. The processes of one job still share theirs.
    [Fact]
    public void SingleGpuSlurmJobsOnOneNodeHoldOnlyTheirOwnGpu()
    {
        string gpu7 = DeviceLock.HostGpu(0, Variables(("SLURM_JOB_GPUS", "7"), ("CUDA_VISIBLE_DEVICES", "0")));
        string gpu3 = DeviceLock.HostGpu(0, Variables(("SLURM_JOB_GPUS", "3"), ("CUDA_VISIBLE_DEVICES", "0")));
        Assert.Equal(("7", "3"), (gpu7, gpu3));

        int me = Environment.ProcessId;
        using (DeviceLock.Acquire(_layout, "host", gpu7, me))
        {
            Assert.False(DeviceLock.IsHeldByOther(_layout, "host", gpu3, me + 1));
            Assert.True(DeviceLock.IsHeldByOther(_layout, "host", gpu7, me + 1));
        }

        // A step's own list comes first: its device 1 is the node's GPU 6.
        Assert.Equal("6", DeviceLock.HostGpu(1, Variables(("SLURM_STEP_GPUS", "4,6"), ("SLURM_JOB_GPUS", "4,5,6,7"))));
        Assert.Equal("6", DeviceLock.HostGpu(1, Variables(("SLURM_STEP_GPUS", "4,6"))));
    }

    // sbatch can pass on the submitter's SLURM_* variables, so a job submitted from inside a GPU step can see that step's
    // list. Its own GPUs are the job's; otherwise every worker submitted from there would name the submitter's GPU.
    [Fact]
    public void AStepListThatIsNotAmongTheJobsGpusIsIgnored()
    {
        Assert.Equal("5", DeviceLock.HostGpu(0, Variables(("SLURM_STEP_GPUS", "0,1"), ("SLURM_JOB_GPUS", "5"))));
        Assert.Equal("2", DeviceLock.HostGpu(0, Variables(("SLURM_STEP_GPUS", "0"), ("SLURM_JOB_GPUS", "2"), ("CUDA_VISIBLE_DEVICES", "0"))));
    }

    // Outside Slurm, CUDA_VISIBLE_DEVICES gives each device's index on the node or its UUID, which for a MIG instance has
    // slashes; the marker stays one file. With nothing set, the device is the node's own.
    [Fact]
    public void OutsideSlurmTheVisibleDevicesNameTheGpu()
    {
        Assert.Equal("MIG-GPU-8a1b_1_0", DeviceLock.HostGpu(1, Variables(("CUDA_VISIBLE_DEVICES", "2,MIG-GPU-8a1b/1/0"))));
        Assert.Equal("3", DeviceLock.HostGpu(1, Variables(("CUDA_VISIBLE_DEVICES", "2,3"))));
        Assert.Equal("1", DeviceLock.HostGpu(1, Variables()));

        using (DeviceLock.Acquire(_layout, "host", DeviceLock.HostGpu(1, Variables(("CUDA_VISIBLE_DEVICES", "2,MIG-GPU-8a1b/1/0"))), Environment.ProcessId))
            Assert.Single(Directory.GetFiles(_layout.Exclusive));
    }

    [Fact]
    public void ALockFromAProcessThatDiedIsCleared()
    {
        var finished = Process.Start(new ProcessStartInfo("true") { UseShellExecute = false })!;
        finished.WaitForExit();
        DeviceLock.Acquire(_layout, Environment.MachineName, "0", finished.Id); // never released: its process is gone
        Assert.False(DeviceLock.IsHeldByOther(_layout, Environment.MachineName, "0", Environment.ProcessId));
        Assert.Empty(Directory.GetFiles(_layout.Exclusive));
    }
}
