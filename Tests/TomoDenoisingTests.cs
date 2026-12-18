using System;
using System.IO;
using System.Text.Json;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Warp.Workers;
using Xunit;

namespace Tests;

public sealed class TomoDenoisingTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "tomo-denoising-" + Guid.NewGuid().ToString("N"));

    public TomoDenoisingTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    /// <summary>Noise2Map's schedule as its trainer computes it, with separate counters for the decay and the warm-up.</summary>
    static double Noise2MapLearningRate(int iter, int iterFine, int nIterations, double start, double finish)
    {
        double rate = MathHelper.Lerp((float)start, (float)finish, Math.Min(1.0f, iter / (float)nIterations));
        if (iterFine < 100)
            rate = MathHelper.Lerp(0, (float)rate, iterFine / 99f);
        return rate;
    }

    // Denoising copies each tile's voxels as a box: along each axis the boxes cover the tomogram once, and each voxel
    // comes from the tile whose centre is closest, as when every tile was kept and each voxel picked afterwards.
    [Theory]
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(100)]
    [InlineData(442)]
    [InlineData(1180)]
    public void EachVoxelComesFromTheClosestTileOnce(int dim)
    {
        const int Window = 64;
        int valid = Window / 2, positions = (dim + valid - 1) / valid;
        float step = (float)(dim - Window) / Math.Max(positions - 1, 1);

        var ranges = NoiseNet3DTorch.OwnedRanges(dim, positions, step, Window);

        int next = 0;
        for (int t = 0; t < positions; t++)
        {
            if (ranges[t].End == ranges[t].Start) continue;
            Assert.Equal(next, ranges[t].Start);
            for (int x = ranges[t].Start; x < ranges[t].End; x++)
                Assert.Equal(t, (int)Math.Max(0, Math.Min(positions - 1, (int)(((float)x - Window / 2) / step + 0.5f))));
            next = ranges[t].End;
        }
        Assert.Equal(dim, next);
    }

    // The loaded half pairs and the preloaded ones take half the GPU's free memory: small tomograms load as many as
    // training ever keeps, large ones fewer, and never fewer than two.
    [Fact]
    public void LargeTomogramsLoadFewerAtOnce()
    {
        const long GB = 1L << 30;
        Assert.Equal(10, TomoDenoising.LoadedTomograms(GB / 2, 75 * GB));
        // The halves of a 1180 × 1180 × 442 tomogram, 4.9 GB, on an 80 GB GPU and on a 40 GB one.
        long pair = 1180L * 1180 * 442 * 2 * sizeof(float);
        Assert.Equal(6, TomoDenoising.LoadedTomograms(pair, 75 * GB));
        Assert.Equal(2, TomoDenoising.LoadedTomograms(pair, 35 * GB));
    }

    [Fact]
    public void LearningRateWarmsUpThenDecaysLinearlyAsNoise2MapTrains()
    {
        const int iterations = 1000;
        for (int i = 0; i < iterations; i++)
            Assert.Equal(Noise2MapLearningRate(i, i, iterations, 1e-4, 1e-6), TomoDenoising.LearningRate(i, iterations));

        Assert.Equal(0, TomoDenoising.LearningRate(0, iterations));
        // The warm-up ends at iteration 99 on the decaying rate: 1e-4 + (1e-6 - 1e-4) * 99 / 1000.
        Assert.Equal(9.0199e-5, TomoDenoising.LearningRate(99, iterations), 1e-10);
        Assert.Equal(5.05e-5, TomoDenoising.LearningRate(500, iterations), 1e-10);
        Assert.Equal(1e-6, TomoDenoising.LearningRate(iterations, iterations), 1e-12);
        // Past the decay the rate stays at its end, as in Noise2Map's online mode.
        Assert.Equal(TomoDenoising.LearningRate(iterations, iterations), TomoDenoising.LearningRate(3 * iterations, iterations));
    }

    [Fact]
    public void ProgressIsReportedEveryTenIterationsThenEveryHundredAndAtTheEnd()
    {
        int[] reported = Array.FindAll(Helper.ArrayOfSequence(1, 351, 1), i => TomoDenoising.ReportsProgress(i, 350));
        Assert.Equal(new[] { 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 350 }, reported);
        Assert.True(TomoDenoising.ReportsProgress(7, 7));
    }

    [Fact]
    public void ArchitecturesMatchNoise2MapsModels()
    {
        Assert.Equal(new TomoDenoiserArchitecture(2, true, 99999), TomoDenoiserArchitecture.Default);
        Assert.Equal(new TomoDenoiserArchitecture(1, false, 64), TomoDenoiserArchitecture.Mini);
    }

    /// <summary>A volume whose voxels outside the central region are far off, and whose central slices differ in level.</summary>
    static Image Volume(int3 dims, int3 regionStart, int3 region, float level)
    {
        var volume = new Image(dims);
        float[][] data = volume.GetHost(Intent.Write);
        for (int z = 0; z < dims.Z; z++)
            for (int y = 0; y < dims.Y; y++)
                for (int x = 0; x < dims.X; x++)
                {
                    bool inside = x >= regionStart.X && x < regionStart.X + region.X &&
                                  y >= regionStart.Y && y < regionStart.Y + region.Y &&
                                  z >= regionStart.Z && z < regionStart.Z + region.Z;
                    data[z][y * dims.X + x] = inside ? level + 3 * z + 0.5f * x - 0.25f * y : 1000;
                }
        return volume;
    }

    static float2 MeanStd(Image[] volumes, int3 regionStart, int3 region, int slices)
    {
        double sum = 0, sum2 = 0;
        long count = 0;
        foreach (Image volume in volumes)
        {
            float[][] data = volume.GetHost(Intent.Read);
            for (int z = regionStart.Z; z < regionStart.Z + slices; z++)
                for (int y = regionStart.Y; y < regionStart.Y + region.Y; y++)
                    for (int x = regionStart.X; x < regionStart.X + region.X; x++)
                    {
                        double v = data[z][y * volume.Dims.X + x];
                        sum += v;
                        sum2 += v * v;
                        count++;
                    }
        }
        double mean = sum / count;
        return new float2((float)mean, (float)Math.Sqrt(sum2 / count - mean * mean));
    }

    [Fact]
    public void NormalizationStatisticsCoverTheWholeCentralRegionOfEveryVolume()
    {
        // 11×8×13 has a 5×4×6 central region starting at (3, 2, 3), as a centred crop places it.
        int3 dims = new int3(11, 8, 13), start = new int3(3, 2, 3), region = new int3(5, 4, 6);
        using Image odd = Volume(dims, start, region, 10);
        using Image even = Volume(dims, start, region, 14);

        float2 single = TomoDenoising.CentralMeanStd(odd);
        float2 expected = MeanStd(new[] { odd }, start, region, region.Z);
        Assert.Equal(expected.X, single.X, 1e-3f);
        Assert.Equal(expected.Y, single.Y, 1e-3f);
        float2 firstSlice = MeanStd(new[] { odd }, start, region, 1);
        Assert.True(Math.Abs(firstSlice.X - single.X) > 5 && Math.Abs(firstSlice.Y - single.Y) > 3);

        float2 both = TomoDenoising.CentralMeanStd(odd, even);
        float2 expectedBoth = MeanStd(new[] { odd, even }, start, region, region.Z);
        Assert.Equal(expectedBoth.X, both.X, 1e-3f);
        Assert.Equal(expectedBoth.Y, both.Y, 1e-3f);
    }

    [Fact]
    public void NormalizationStandardizesAndClampsToThirtyStandardDeviations()
    {
        using var volume = new Image(new float[] { 2, 4, 400, -400 }, new int3(4, 1, 1));
        TomoDenoising.Normalize(volume, new float2(2, 2));
        Assert.Equal(new float[] { 0, 1, 30, -30 }, volume.GetHost(Intent.Read)[0]);
    }

    static NamedSerializableObject RoundTrip(NamedSerializableObject command) =>
        JsonSerializer.Deserialize<NamedSerializableObject>(JsonSerializer.Serialize(command));

    [Fact]
    public void LoadingWithoutAnArchitectureKeepsTheCommandAndTheDefaultModel()
    {
        var plain = WorkerCommands.LoadTomoDenoiser("model.pt", new int3(64), 4);
        Assert.Equal(WorkerCommandNames.LoadTomoDenoiser, plain.Name);
        Assert.Equal(new object[] { "model.pt", new int3(64), 4 }, plain.Content);
        Assert.Equal(TomoDenoiserArchitecture.Default, TomoDenoiserArchitecture.FromContent(RoundTrip(plain).Content, 3));

        var mini = RoundTrip(WorkerCommands.LoadTomoDenoiser(TomoDenoising.PretrainedModel, new int3(64), 4, TomoDenoiserArchitecture.Mini));
        Assert.Equal(new object[] { "pretrained", new int3(64), 4, 1, false, 64 }, mini.Content);
        Assert.Equal(TomoDenoiserArchitecture.Mini, TomoDenoiserArchitecture.FromContent(mini.Content, 3));
    }

    [Fact]
    public void TrainingCommandCarriesItsInputsThroughSerialization()
    {
        var command = RoundTrip(WorkerCommands.TrainTomoDenoiser(new[] { "a.tomostar", "b.tomostar" }, 10M, "models/tomo.pt", null, 2000, TomoDenoiserArchitecture.Mini));
        Assert.Equal(WorkerCommandNames.TrainTomoDenoiser, command.Name);
        Assert.Equal(new[] { "a.tomostar", "b.tomostar" }, (string[])command.Content[0]);
        Assert.Equal(10M, (decimal)command.Content[1]);
        Assert.Equal("models/tomo.pt", command.Content[2]);
        Assert.Equal("", command.Content[3]);
        Assert.Equal(2000, command.Content[4]);
        Assert.Equal(TomoDenoiserArchitecture.Mini, TomoDenoiserArchitecture.FromContent(command.Content, 5));
    }

    string Series(string name)
    {
        string path = Path.Combine(root, name + ".tomostar");
        new Star(new[]
        {
            new[] { "frames/a.tif", "frames/b.tif", "frames/c.tif" },
            new[] { "-3.00", "0.00", "3.00" },
            new[] { "85.000", "85.000", "85.000" },
            new[] { "3", "0", "6" }
        }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);
        return path;
    }

    void Half(string series, string half, int3 dims)
    {
        string path = Path.Combine(root, TiltSeries.ReconstructionDirName, half, Path.GetFileNameWithoutExtension(series) + "_10.00Apx.mrc");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        IOHelper.WriteMapFloat(path, new HeaderMRC { Dimensions = dims, PixelSize = new float3(10) }, new float[dims.Elements()]);
    }

    [Fact]
    public void HalfTomogramsAreTheOddAndEvenReconstructionsAtThePixelSize()
    {
        string a = Series("tsA"), b = Series("tsB");
        foreach (string series in new[] { a, b })
        {
            Half(series, "odd", new int3(96, 80, 72));
            Half(series, "even", new int3(96, 80, 72));
        }

        var pairs = TomoDenoising.HalfTomograms(new[] { a, b }, 10M);
        Assert.Equal(Path.Combine(root, "reconstruction", "odd", "tsA_10.00Apx.mrc"), pairs[0].Odd);
        Assert.Equal(Path.Combine(root, "reconstruction", "even", "tsA_10.00Apx.mrc"), pairs[0].Even);
        Assert.Equal(Path.Combine(root, "reconstruction", "odd", "tsB_10.00Apx.mrc"), pairs[1].Odd);

        Assert.Throws<FileNotFoundException>(() => TomoDenoising.HalfTomograms(new[] { a }, 12M));
        Assert.Throws<ArgumentException>(() => TomoDenoising.HalfTomograms(Array.Empty<string>(), 10M));
    }

    [Fact]
    public void SeriesWithAMissingOrMismatchedHalfAreRejected()
    {
        string missing = Series("tsMissing");
        Half(missing, "odd", new int3(96, 80, 72));
        var error = Assert.Throws<FileNotFoundException>(() => TomoDenoising.HalfTomograms(new[] { missing }, 10M));
        Assert.Contains(Path.Combine("even", "tsMissing_10.00Apx.mrc"), error.Message);

        string mismatched = Series("tsMismatched");
        Half(mismatched, "odd", new int3(96, 80, 72));
        Half(mismatched, "even", new int3(96, 80, 70));
        Assert.Throws<InvalidDataException>(() => TomoDenoising.HalfTomograms(new[] { mismatched }, 10M));
    }

    [Theory]
    [InlineData(63, 80, 72)]
    [InlineData(96, 63, 72)]
    [InlineData(96, 80, 48)]
    public void HalvesSmallerThanTheTrainingWindowInAnyDimensionAreRejected(int x, int y, int z)
    {
        string thin = Series("tsThin");
        Half(thin, "odd", new int3(x, y, z));
        Half(thin, "even", new int3(x, y, z));
        var error = Assert.Throws<InvalidDataException>(() => TomoDenoising.HalfTomograms(new[] { thin }, 10M));
        Assert.Contains($"tsThin ({x}×{y}×{z}) are smaller than the 64³ training window", error.Message);

        string exact = Series("tsExact");
        Half(exact, "odd", new int3(64));
        Half(exact, "even", new int3(64));
        Assert.Single(TomoDenoising.HalfTomograms(new[] { exact }, 10M));
    }
}
