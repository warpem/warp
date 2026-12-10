using System;
using System.IO;
using System.Reflection;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>Managed checks of tilt contrast normalization; the guard fails before any GPU operation.</summary>
public class TiltContrastNormalizationTests
{
    [Fact]
    public void IntensityComesFromTheCentralHalfAndIgnoresDarkSpecks()
    {
        // Unequal dimensions put the central 50% at x 10..29, y 6..17; an axis swap would include bright periphery.
        int2 dims = new(40, 24);
        float[] data = new float[dims.Elements()];
        for (int y = 0; y < dims.Y; y++)
            for (int x = 0; x < dims.X; x++)
            {
                bool central = x >= 10 && x < 30 && y >= 6 && y < 18;
                data[y * dims.X + x] = central ? 100 + (x + y) % 3 - 1 : 1000;
            }
        // Gold beads over a sixth of the central region.
        for (int y = 6; y < 8; y++)
            for (int x = 10; x < 30; x++)
                data[y * dims.X + x] = 0;

        MethodInfo method = typeof(TiltSeries).GetMethod("GetTiltIntensity", BindingFlags.Static | BindingFlags.NonPublic);
        Assert.NotNull(method);
        object[] args = { data, dims, 0f };
        float intensity = (float)method.Invoke(null, args);

        Assert.Equal(100f, intensity);
        Assert.InRange((float)args[2], 30f, 45f); // standard deviation of the central region, beads included
        Assert.Equal(1000f, data[0]); // the caller's pixels are not reordered
    }

    [Fact]
    public void LegacyRangeScaleUsesUsedTiltsAndIsSharedWithinAGroup()
    {
        // Set 0 is the full average; sets 1 and 2 are odd/even halves sharing a factor. Tilt 3 is excluded.
        float[][] stds = { new[] { 1f, 2f, 3f, 100f }, new[] { 2f, 2f, 2f, 50f }, new[] { 4f, 4f, 4f, 50f } };
        bool[] useTilt = { true, true, true, false };

        MethodInfo method = typeof(TiltSeries).GetMethod("GetLegacyRangeScales", BindingFlags.Static | BindingFlags.NonPublic);
        Assert.NotNull(method);
        var scales = (float[])method.Invoke(null, new object[] { stds, new[] { 0, 1, 1 }, useTilt });

        Assert.InRange(scales[0], 1 / MathF.Sqrt(14f / 3) - 1e-6f, 1 / MathF.Sqrt(14f / 3) + 1e-6f);
        Assert.InRange(scales[1], 1 / MathF.Sqrt(10f) - 1e-6f, 1 / MathF.Sqrt(10f) + 1e-6f);
        Assert.Equal(scales[1], scales[2]);
    }

    [Fact]
    public void ImagesWithoutMeanIntensityAreRejected()
    {
        // A high-passed average has no mean intensity left to divide by.
        int2 dims = new(32, 32);
        var random = new Random(3);
        float[] data = new float[dims.Elements()];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)(random.NextDouble() * 2 - 1);
        using Image tilt = new(data, new int3(dims));

        MethodInfo method = typeof(TiltSeries).GetMethod("PrepareTiltForReconstruction", BindingFlags.Static | BindingFlags.NonPublic);
        Assert.NotNull(method);
        var error = Assert.Throws<TargetInvocationException>(() =>
            method.Invoke(null, new object[] { tilt, null, 7, true, false, .01f }));
        Assert.IsType<InvalidDataException>(error.InnerException);
        Assert.StartsWith("Tilt 7:", error.InnerException.Message);
    }
}
