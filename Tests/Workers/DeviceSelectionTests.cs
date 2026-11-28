using System;
using Warp.Workers;
using Xunit;

namespace Tests.Workers;

public class DeviceSelectionTests
{
    [Theory]
    [InlineData(0, 1, 0)]
    [InlineData(1, 2, 1)]
    [InlineData(3, 2, 1)]   // launchers may pass a device past the visible count; it wraps
    public void ARequestedDeviceWrapsOntoTheVisibleOnes(int requested, int count, int expected)
    {
        Assert.True(DeviceSelection.TryChoose(requested, () => count, out int device, out string problem));
        Assert.Equal(expected, device);
        Assert.Null(problem);
    }

    // A failed GPU, or CUDA_VISIBLE_DEVICES hiding them all, leaves CUDA counting no device to wrap onto.
    [Fact]
    public void NoVisibleDeviceIsAProblemNotACrash()
    {
        Assert.False(DeviceSelection.TryChoose(0, () => 0, out int device, out string problem));
        Assert.Equal(0, device);
        Assert.Equal("CUDA sees 0 device(s)", problem);
    }

    [Fact]
    public void ANegativeDeviceIsAProblem()
    {
        Assert.False(DeviceSelection.TryChoose(-1, () => 2, out int device, out string problem));
        Assert.Equal(-1, device);
        Assert.Contains("negative", problem);
    }

    // Without its native library CUDA cannot be asked; that is reported like a missing device. Anything else is a bug and
    // must not be recorded as the GPU's fault.
    [Fact]
    public void OnlyALibraryThatDoesNotLoadIsReportedAsAProblem()
    {
        Assert.False(DeviceSelection.TryChoose(0, () => throw new DllNotFoundException("no\nNativeAcceleration"), out _, out string problem));
        Assert.Equal("CUDA could not be queried: DllNotFoundException: no NativeAcceleration", problem);

        Assert.Throws<InvalidOperationException>(() => DeviceSelection.TryChoose(0, () => throw new InvalidOperationException(), out _, out _));
    }
}
