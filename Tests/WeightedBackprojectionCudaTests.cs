using System;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

public class WeightedBackprojectionCudaTests
{
    [TemplateMatchCudaFact]
    public void DensityWeightsCountOverlappingSlabSlicesOfUsedTilts()
    {
        lock (GPU.Sync)
        {
            GPU.SetDevice(0);
            // Unequal sides: a swapped frequency axis would move the overlap from columns to rows.
            int2 im = new(64, 48);
            const float thickness = 16, angle = 60 * MathF.PI / 180;
            float s = MathF.Sin(angle), c = MathF.Cos(angle);
            // Column-major specimen-to-image rotations: untilted, tilted 60 degrees about y, and an unused copy of the first.
            float[] rotations = { 1, 0, 0, 0, 1, 0, 0, 0, 1, c, 0, -s, 0, 1, 0, s, 0, c, 1, 0, 0, 0, 1, 0, 0, 0, 1 };
            int width = im.X / 2 + 1;
            using Image weights = new(IntPtr.Zero, new int3(im.X, im.Y, 3), true);
            Assert.Equal(0, GPU.WbpDensityWeights(weights.GetDevice(Intent.Write), im, 3, rotations, new[] { 1f, 1, 0 }, thickness));
            float[][] w = weights.GetHost(Intent.Read);
            for (int y = 0; y < im.Y; y++)
                for (int x = 0; x < width; x++)
                {
                    int ky = y <= im.Y / 2 ? y : y - im.Y;
                    float u = x / (float)im.X, v = ky / (float)im.Y;
                    bool inside = u * u + v * v < .25f;
                    // Each view's point lies s*u from the other slice; the slab footprint along the tilted slice's
                    // normal is narrower by cos(tilt).
                    float untilted = inside ? 1 / (1 + MathF.Max(0, 1 - thickness * s * u / c)) : 0;
                    float tilted = inside ? 1 / (1 + MathF.Max(0, 1 - thickness * s * u)) : 0;
                    Assert.InRange(w[0][y * width + x] - untilted, -1e-5f, 1e-5f);
                    Assert.InRange(w[1][y * width + x] - tilted, -1e-5f, 1e-5f);
                    Assert.InRange(w[2][y * width + x] - untilted, -1e-5f, 1e-5f);
                }
            Assert.InRange(w[0][0], .49999f, .50001f);
            Assert.InRange(w[0][3], .99999f, 1.00001f);
        }
    }

    [TemplateMatchCudaFact]
    public void SliceTransferPlacesTiltedSlicesWithTheirSlabFootprint()
    {
        lock (GPU.Sync)
        {
            GPU.SetDevice(0);
            const int n = 32, width = n / 2 + 1;
            const float angle = 60 * MathF.PI / 180;
            float s = MathF.Sin(angle), c = MathF.Cos(angle);
            float[] rotation = { c, 0, -s, 0, 1, 0, s, 0, c };
            using Image slice = new(new int3(n, n, 1), true);
            float[] values = slice.GetHost(Intent.Write)[0];
            // 1 + 0.02|u| is even, as a real filter's half-plane requires, and kinks on a sample, so bilinear lookup
            // reproduces it exactly, also for u < 0 through the Hermitian half.
            for (int y = 0; y < n; y++) for (int x = 0; x < width; x++) values[y * width + x] = 1 + .02f * x;
            using Image transfer = new(new int3(n), true);
            // A thickness of n/2 at cos(tilt) = 1/2 makes the footprint exactly one voxel wide along the slice normal.
            Assert.Equal(0, GPU.WbpSliceTransfer(slice.GetDevice(Intent.Read), transfer.GetDevice(Intent.Write), n, 1, rotation, n / 2f));
            float[][] o = transfer.GetHost(Intent.Read);
            int covered = 0;
            for (int z = 0; z < n; z++) for (int y = 0; y < n; y++) for (int x = 0; x < width; x++)
            {
                int ky = y <= n / 2 ? y : y - n, kz = z <= n / 2 ? z : z - n;
                float u = c * x + s * kz, w = -s * x + c * kz;
                if (MathF.Abs(u) > n / 2 - 1 || Math.Abs(ky) > n / 2 - 1) continue;
                float expected = x == 0 && ky == 0 && kz == 0 ? 0 : MathF.Max(0, 1 - MathF.Abs(w)) * (1 + .02f * MathF.Abs(u));
                Assert.InRange(o[z][y * width + x] - expected, -2e-5f, 2e-5f);
                if (expected > 0) covered++;
            }
            Assert.True(covered > 500, $"{covered} covered samples");
        }
    }

    // A cosine at 3/8 cycles/px goes through the production filter, inverse FFT at twice the size and backprojection.
    // Cubic B-spline sampling of the oversampled stack alone would pass 0.79 of it; with the inverse kernel the transfer
    // is 1. Sample positions advance by 1/7 px, so the projection onto the cosine cancels all aliases. The filter flips
    // phases by the sign of each bin's CTF and ignores its magnitude. Two tilts with different bin counts and first
    // defoci share one batch; a second call adds the first tilt again.
    [TemplateMatchCudaFact]
    public void BackprojectionSamplesFilteredTiltsWithUnitTransferAndInterpolatesDefocus()
    {
        lock (GPU.Sync)
        {
            GPU.SetDevice(0);
            int2 im = new(64, 48), stackDims = im * 2;
            const int spacing = 7, layers = 5;
            const float amplitude = 1.5f, phase = .7f, weight = .8f, first = 1.7f, step = .05f;
            int3 dims = new(140, 4, 2), grid = (dims + spacing - 1) / spacing + 1;
            float[] firsts = { first, first - step };
            int[] bins = { 2, 3 };
            // CTF values per layer: the first tilt's two bins, then the second tilt's three. Every voxel sits 0.3 of a bin
            // above `first`: 0.7*(+1) + 0.3*(-1) from the first tilt and 0.7*(+1) + 0.3*(+1) from the second; then the
            // first tilt once more. Multiplying by the CTF values instead would give 0.5 + 3.25 + 0.5.
            float[] ctfValues = { 2, -3, -.5f, 4, 1.5f };
            const double factor = .4 + 1 + .4;
            foreach (bool alongY in new[] { false, true })
            {
                float frequency = alongY ? 18f / im.Y : 24f / im.X;
                using Image tilt = new(new int3(im.X, im.Y, 1));
                float[] pixels = tilt.GetHost(Intent.Write)[0];
                for (int y = 0; y < im.Y; y++) for (int x = 0; x < im.X; x++)
                    pixels[y * im.X + x] = amplitude * MathF.Cos(2 * MathF.PI * frequency * (alongY ? y : x) + phase);
                using Image ft = tilt.AsFFT();
                using Image weights = new(new int3(im.X, im.Y, 1), true);
                weights.Fill(weight);
                using Image ctfs = new(new int3(im.X, im.Y, layers), true);
                float[][] ctf = ctfs.GetHost(Intent.Write);
                for (int l = 0; l < layers; l++) Array.Fill(ctf[l], ctfValues[l]);
                using Image filtered = new(IntPtr.Zero, new int3(stackDims.X, stackDims.Y, layers), true, true);
                Assert.Equal(0, GPU.WbpFilterStack(ft.GetDevice(Intent.Read), weights.GetDevice(Intent.Read),
                    ctfs.GetDevice(Intent.Read), filtered.GetDevice(Intent.Write), im, stackDims, layers));
                Assert.NotEqual(0, GPU.WbpFilterStack(ft.GetDevice(Intent.Read), weights.GetDevice(Intent.Read),
                    ctfs.GetDevice(Intent.Read), filtered.GetDevice(Intent.Write), im, im - 1, layers));
                using Image stacks = new(IntPtr.Zero, new int3(stackDims.X, stackDims.Y, layers));
                int plan = GPU.CreateIFFTPlan(new int3(stackDims), layers);
                GPU.IFFT(filtered.GetDevice(Intent.Read), stacks.GetDevice(Intent.Write), new int3(stackDims), layers, plan, true);
                GPU.DestroyFFTPlan(plan);

                // Voxel x advances the sampled image axis by 1/7 px and voxel y moves along the other axis, in both tilts.
                using Image geometry = new(new int3(grid.X * 3, grid.Y, grid.Z * 2));
                float[][] g = geometry.GetHost(Intent.Write);
                for (int z = 0; z < grid.Z * 2; z++) for (int y = 0; y < grid.Y; y++) for (int x = 0; x < grid.X; x++)
                {
                    float along = 10.3f + x * spacing / 7f, across = 11.6f + y * spacing * .3f;
                    int i = (y * grid.X + x) * 3;
                    g[z][i] = alongY ? across : along;
                    g[z][i + 1] = alongY ? along : across;
                    g[z][i + 2] = first + .3f * step;
                }
                using Image volume = new(dims);
                volume.Fill(0);
                IntPtr stackData = stacks.GetDevice(Intent.Read), geometryData = geometry.GetDevice(Intent.Read);
                Assert.Equal(0, GPU.WbpBackprojectStacks(stackData, stackDims, layers, 2, firsts, bins, step, im,
                    volume.GetDevice(Intent.ReadWrite), dims, geometryData, grid, spacing));
                Assert.Equal(0, GPU.WbpBackprojectStacks(stackData, stackDims, 2, 1, firsts, bins, step, im,
                    volume.GetDevice(Intent.ReadWrite), dims, geometryData, grid, spacing));
                Assert.NotEqual(0, GPU.WbpBackprojectStacks(stackData, stackDims, layers - 1, 2, firsts, bins, step, im,
                    volume.GetDevice(Intent.ReadWrite), dims, geometryData, grid, spacing));

                float[][] result = volume.GetHost(Intent.Read);
                double expected = amplitude * weight * factor;
                for (int z = 0; z < dims.Z; z++) for (int y = 0; y < dims.Y; y++)
                {
                    double re = 0, imaginary = 0;
                    for (int x = 0; x < dims.X; x++)
                    {
                        double position = 10.3 + x / 7.0, value = result[z][y * dims.X + x];
                        re += value * Math.Cos(2 * Math.PI * frequency * position);
                        imaginary -= value * Math.Sin(2 * Math.PI * frequency * position);
                    }
                    double measured = 2 * Math.Sqrt(re * re + imaginary * imaginary) / dims.X;
                    double measuredPhase = Math.Atan2(imaginary, re);
                    Assert.True(Math.Abs(measured / expected - 1) < .02, $"{(alongY ? "y" : "x")}: transfer {measured / expected:F4}");
                    Assert.True(Math.Abs(measuredPhase - phase) < .02, $"{(alongY ? "y" : "x")}: phase {measuredPhase:F4}, expected {phase}");
                }
            }
        }
    }
}
