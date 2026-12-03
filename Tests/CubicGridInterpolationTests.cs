using System;
using System.Linq;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>
/// CubicGrid interpolates with an interpolating cubic B-spline with natural boundaries (einspline). Where the native
/// library is missing, the same spline is evaluated in managed code; both are compared here with an independent
/// tensor-product natural cubic spline computed in double precision, and with each other where the native library loads.
/// </summary>
public class CubicGridInterpolationTests
{
    /// <summary>A natural cubic spline through equally spaced nodes, extended beyond the end nodes by the end cells' cubics.</summary>
    static double NaturalSpline(double[] y, double start, double end, double x)
    {
        int m = y.Length;
        if (m == 1)
            return y[0];
        double h = (end - start) / (m - 1);
        // Second derivatives from the tridiagonal system with zero curvature at both ends.
        double[] second = new double[m], c = new double[m], d = new double[m];
        for (int i = 1; i < m - 1; i++)
        {
            double rhs = 6 * (y[i + 1] - 2 * y[i] + y[i - 1]) / (h * h);
            double denominator = 4 - c[i - 1];
            c[i] = 1 / denominator;
            d[i] = (rhs - d[i - 1]) / denominator;
        }
        for (int i = m - 2; i > 0; i--)
            second[i] = d[i] - c[i] * second[i + 1];

        int k = Math.Clamp((int)Math.Floor((x - start) / h), 0, m - 2);
        double x0 = start + k * h, a = (start + (k + 1) * h - x) / h, b = (x - x0) / h;
        return a * y[k] + b * y[k + 1] + ((a * a * a - a) * second[k] + (b * b * b - b) * second[k + 1]) * h * h / 6;
    }

    /// <summary>The tensor-product interpolant: splines along X, then Y, then Z through the intermediate values.</summary>
    static double Reference(float[] values, int3 dims, float3 margins, float3 at)
    {
        double[] alongY = new double[dims.Y * dims.Z];
        for (int z = 0; z < dims.Z; z++)
            for (int yy = 0; yy < dims.Y; yy++)
                alongY[z * dims.Y + yy] = NaturalSpline(Enumerable.Range(0, dims.X).Select(x => (double)values[(z * dims.Y + yy) * dims.X + x]).ToArray(),
                                                        margins.X, 1 - margins.X, at.X);
        double[] alongZ = new double[dims.Z];
        for (int z = 0; z < dims.Z; z++)
            alongZ[z] = NaturalSpline(alongY.Skip(z * dims.Y).Take(dims.Y).ToArray(), margins.Y, 1 - margins.Y, at.Y);
        return NaturalSpline(alongZ, margins.Z, 1 - margins.Z, at.Z);
    }

    static float[] Field(int3 dims, int seed)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, (int)dims.Elements()).Select(_ => (float)(2 + random.NextDouble() * 3)).ToArray();
    }

    static float3[] Positions(int seed)
    {
        // Inside the nodes, on them, and beyond them where the end cells extrapolate.
        var random = new Random(seed);
        var positions = Enumerable.Range(0, 40).Select(_ => new float3((float)(random.NextDouble() * 1.3 - .15),
                                                                         (float)(random.NextDouble() * 1.3 - .15),
                                                                         (float)(random.NextDouble() * 1.3 - .15))).ToList();
        positions.Add(new float3(0, 0, 0));
        positions.Add(new float3(1, 1, 1));
        positions.Add(new float3(.5f, .5f, .5f));
        return positions.ToArray();
    }

    public static TheoryData<int, int, int, bool> Grids => new()
    {
        { 5, 1, 1, false }, { 1, 4, 1, false }, { 1, 1, 6, true },
        { 5, 5, 1, false }, { 2, 2, 1, false }, { 4, 1, 3, true }, { 1, 3, 5, false },
        { 3, 4, 5, false }, { 4, 3, 2, true }
    };

    [Theory]
    [MemberData(nameof(Grids))]
    public void ManagedSplineMatchesTheNaturalCubicInterpolant(int x, int y, int z, bool centered)
    {
        var dims = new int3(x, y, z);
        float[] values = Field(dims, x * 100 + y * 10 + z);
        using var grid = new CubicGrid(dims, values, centered);
        var spline = new ManagedEinspline(values, dims, grid.DimensionSet, grid.Margins);

        foreach (float3 at in Positions(7))
            Assert.InRange(spline.Evaluate(at) - Reference(values, dims, grid.Margins, at), -2e-5, 2e-5);
    }

    [Theory]
    [MemberData(nameof(Grids))]
    public void CubicGridInterpolatesLikeTheNaturalCubicInterpolantWithOrWithoutTheNativeLibrary(int x, int y, int z, bool centered)
    {
        var dims = new int3(x, y, z);
        float[] values = Field(dims, x * 7 + y * 3 + z);
        using var grid = new CubicGrid(dims, values, centered);
        float3[] positions = Positions(11);
        float[] interpolated = grid.GetInterpolated(positions);
        Span<float> spanned = grid.GetInterpolated(positions.AsSpan(), new float[positions.Length]);

        for (int i = 0; i < positions.Length; i++)
        {
            double expected = Reference(values, dims, grid.Margins, positions[i]);
            Assert.InRange(interpolated[i] - expected, -2e-5, 2e-5);
            Assert.InRange(spanned[i] - expected, -2e-5, 2e-5);
            Assert.InRange(grid.GetInterpolated(positions[i]) - expected, -2e-5, 2e-5);
        }
    }

    [NativeCpuFact]
    public void ManagedSplineMatchesTheNativeOne()
    {
        foreach (object[] grid in Grids)
        {
            var dims = new int3((int)grid[0], (int)grid[1], (int)grid[2]);
            float[] values = Field(dims, dims.X * 5 + dims.Y * 2 + dims.Z);
            using var native = new CubicGrid(dims, values, (bool)grid[3]);
            var managed = new ManagedEinspline(values, dims, native.DimensionSet, native.Margins);
            float3[] positions = Positions(13);
            float[] interpolated = native.GetInterpolated(positions);
            for (int i = 0; i < positions.Length; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(interpolated[i]), BitConverter.SingleToInt32Bits(managed.Evaluate(positions[i])));
                float value = managed.EvaluateWithGradient(positions[i], out float3 gradient);
                float nativeValue = native.GetInterpolatedWithGradient(positions[i], out float3 nativeGradient);
                Assert.InRange(value - nativeValue, -2e-6, 2e-6);
                Assert.InRange((gradient - nativeGradient).Length(), 0, 1e-5);
            }
        }
    }

    [Fact]
    public void ATwoByTwoGridInterpolatesBilinearly()
    {
        var dims = new int3(2, 2, 1);
        float[] values = { 2.1f, 2.5f, 1.9f, 2.8f };
        using var grid = new CubicGrid(dims, values);
        foreach (var (u, v) in new[] { (0.25f, 0.6f), (0.9f, 0.1f), (0.5f, 0.5f) })
        {
            double expected = values[0] * (1 - u) * (1 - v) + values[1] * u * (1 - v) + values[2] * (1 - u) * v + values[3] * u * v;
            Assert.InRange(grid.GetInterpolated(new float3(u, v, 0.5f)) - expected, -1e-6, 1e-6);
        }
    }

    [Theory]
    [MemberData(nameof(Grids))]
    public void GradientsAreTheDerivativesOfTheInterpolant(int x, int y, int z, bool centered)
    {
        var dims = new int3(x, y, z);
        float[] values = Field(dims, x + y + z);
        using var grid = new CubicGrid(dims, values, centered);
        const double step = 1e-4;
        foreach (float3 at in Positions(3).Take(15))
        {
            float value = grid.GetInterpolatedWithGradient(at, out float3 gradient);
            Assert.InRange(value - Reference(values, dims, grid.Margins, at), -2e-5, 2e-5);
            double Derivative(float3 d) => (Reference(values, dims, grid.Margins, at + d * (float)step) -
                                            Reference(values, dims, grid.Margins, at - d * (float)step)) / (2 * step);
            Assert.InRange(gradient.X - Derivative(new float3(1, 0, 0)), -2e-2, 2e-2);
            Assert.InRange(gradient.Y - Derivative(new float3(0, 1, 0)), -2e-2, 2e-2);
            Assert.InRange(gradient.Z - Derivative(new float3(0, 0, 1)), -2e-2, 2e-2);
        }
    }

    [Fact]
    public void AGridOfOneValueIsConstant()
    {
        using var grid = new CubicGrid(new int3(1, 1, 1), new[] { 3.5f });
        Assert.Equal(new[] { 3.5f, 3.5f }, grid.GetInterpolated(new[] { new float3(0.2f), new float3(0.9f) }));
    }
}
