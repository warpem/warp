using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>
/// The names, table columns and rows that tilt-series commands write, pinned to literal values, and metadata that reads
/// back the same whatever the culture it was written under.
/// </summary>
public sealed class TiltSeriesOutputFormatTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "tsformat " + Guid.NewGuid().ToString("N"));
    readonly CultureInfo culture = CultureInfo.CurrentCulture;

    public TiltSeriesOutputFormatTests()
    {
        Directory.CreateDirectory(root);
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("en-US");
    }

    public void Dispose()
    {
        CultureInfo.CurrentCulture = culture;
        Directory.Delete(root, true);
    }

    [Fact]
    public void MatchingOutputsHaveTheirNamesAndColumns()
    {
        var series = Series("ts 1", 3);
        var options = new ProcessingOptionsTomoFullMatch { PixelSize = 2.5M, BinTimes = 1, TemplateName = "ribo" };

        Assert.Equal(Path.Combine(root, "matching", "ts 1_5.00Apx_ribo_corr.mrc"), series.MatchCorrelationPath(options));
        Assert.Equal(Path.Combine(root, "matching", "ts 1_5.00Apx_ribo_angleid.mrc"), series.MatchAngleIDPath(options));
        Assert.Equal(Path.Combine(root, "matching", "ts 1_5.00Apx_ribo.star"), series.MatchTablePath(options));
        options.OverrideSuffix = "_picked";
        Assert.Equal(Path.Combine(root, "matching", "ts 1_5.00Apx_picked.star"), series.MatchTablePath(options));

        string[] columns =
        [
            "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
            "rlnMicrographName", "rlnAutopickFigureOfMerit", "wrpTemplateMatchProjectionZ", "wrpTemplateMatchAmplitude"
        ];
        Assert.Equal(columns, TiltSeries.MatchTableColumns(0));
        Assert.Equal(columns.Concat(["wrpTemplateMatchAnchorIndex", "wrpTemplateMatchTargetScore", "wrpTemplateMatchDecoyMeanScore",
                                     "wrpTemplateMatchDecoyScore1", "wrpTemplateMatchDecoyScore2"]),
                     TiltSeries.MatchTableColumns(2));
    }

    [Fact]
    public void AMatchRowHoldsTheFractionalPositionAndTheDecoyScores()
    {
        var series = Series("ts 1", 3);
        series.VolumeDimensionsPhysical = new float3(400, 300, 200);
        var position = new float3(100, 75, 150);
        var angles = new float3(10.5f, -20.25f, 30);

        Assert.Equal(["0.25", "0.25", "0.75", "10.5", "-20.25", "30", "ts 1.tomostar", "0.125", "2.5", "3"],
                     series.MatchTableRow(position, angles, 0.125f, 2.5f, 3, null));
        Assert.Equal(["0.25", "0.25", "0.75", "10.5", "-20.25", "30", "ts 1.tomostar", "0.125", "2.5", "3", "7", "0.1", "0.05", "0.2", "-0.3"],
                     series.MatchTableRow(position, angles, 0.125f, 2.5f, 3, (7, 0.1f, 0.05f, [0.2f, -0.3f])));
    }

    [Fact]
    public void AMatchRowsFractionalPositionReadsBackAsTheSamePositionInAngstroms()
    {
        var options = new OptionsWarp();
        options.Import.PixelSize = 1.5M;
        options.Tomo.DimensionsX = 4000; options.Tomo.DimensionsY = 3800; options.Tomo.DimensionsZ = 1500;
        var series = Series("ts 1", 3);
        series.VolumeDimensionsPhysical = new float3(6000, 5700, 2250);

        // The far corner too, where decoding by one voxel fewer than the volume's size would be off by a whole pixel
        foreach (var position in new[] { new float3(4500, 1425, 750), new float3(6000, 5700, 2250) })
        {
            string[] row = series.MatchTableRow(position, new float3(0, 0, 0), 1, 0, 1, null);
            var fraction = new float3(float.Parse(row[0], CultureInfo.InvariantCulture), float.Parse(row[1], CultureInfo.InvariantCulture),
                                      float.Parse(row[2], CultureInfo.InvariantCulture));
            var decoded = options.NormalizedTomoPositionAngstrom(fraction);
            Assert.Equal(position.X, decoded.X, 0.01f);
            Assert.Equal(position.Y, decoded.Y, 0.01f);
            Assert.Equal(position.Z, decoded.Z, 0.01f);
        }
    }

    [Fact]
    public void PeaksAreKeptByDescendingScoreInInputOrderForTiesAndListedInZYXOrder()
    {
        // At 12.5 Å per voxel; peak 1 ties with peak 0 and is too close to it, peak 3 sits exactly at the minimum distance from peak 2.
        int3[] voxels = [new(0, 0, 4), new(1, 0, 4), new(0, 0, 0), new(2, 0, 0), new(0, 1, 0), new(0, 0, 3), new(5, 5, 2)];
        float[] scores = [5, 5, 4, 4, 3, 2, 1];

        Assert.Equal([2, 3, 6, 0], TiltSeries.SelectMatchPeaks(voxels, scores, 12.5M, 25, 10));
        Assert.Equal([2, 0], TiltSeries.SelectMatchPeaks(voxels, scores, 12.5M, 25, 2));
        Assert.Equal([2, 3, 4, 6, 5, 0, 1], TiltSeries.SelectMatchPeaks(voxels, scores, 12.5M, 0, 10));
    }

    [Fact]
    public void ParticleSeriesRowsDescribeTheMiddleTiltAndTheVisibleTilts()
    {
        var series = Series("ts 1", 3);
        var options = new ProcessingOptionsTomoSubReconstruction { PixelSize = 2.5M, BinTimes = 1 };
        float3[] positions = Enumerable.Range(0, 6).Select(i => new float3(i)).ToArray();
        float3[] angles = Enumerable.Range(0, 6).Select(i => new float3(-i)).ToArray();
        positions[4] = new float3(101, 50.5f, 25.25f);
        angles[4] = new float3(10, 20.5f, -30.25f);
        string stack = Path.Combine(root, TiltSeries.ToParticleSeriesFilePath(series.RootName, options.BinnedPixelSizeMean, 2));

        Assert.Equal(["rlnTomoName", "rlnTomoParticleId", "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ", "rlnAngleRot",
                      "rlnAngleTilt", "rlnAnglePsi", "rlnTomoParticleName", "rlnOpticsGroup", "rlnImageName", "rlnOriginXAngst",
                      "rlnOriginYAngst", "rlnOriginZAngst", "rlnTomoVisibleFrames"],
                     TiltSeries.ParticleSeriesColumns);
        Assert.Equal(["ts 1.tomostar", "2", "20.200", "10.100", "5.050", "10.000", "20.500", "-30.250", "ts 1/2", "ts 1",
                      "../particleseries/ts%201/ts%201_5.00A_000002.mrcs", "0.0", "0.0", "0.0", "[1,0,1]"],
                     series.ParticleSeriesRow(options, positions, angles, 1, stack, Path.Combine(root, "tables", "all.star"), [true, false, true]));
    }

    [Fact]
    public void SubtomogramsAreNamedByParticleAndPixelSize()
    {
        var series = Series("ts 1", 3);
        var options = new ProcessingOptionsTomoSubReconstruction { PixelSize = 2.5M, BinTimes = 1, Suffix = "_x" };

        Assert.Equal(Path.Combine(root, "subtomo", "ts 1", "ts 1_x_0000041_5.00A.mrc"), series.SubtomoPath(options, 41));
        Assert.Equal(Path.Combine(root, "subtomo", "ts 1", "ts 1_x_0000041_ctf_5.00A.mrc"), series.SubtomoCTFPath(options, 41));
        Assert.Equal(Path.Combine(root, "subtomo", "ts 1", "ts 1_x_5.00A_average.mrc"), series.SubtomoAveragePath(options));
    }

    [Fact]
    public void ANegativeLowestDoseTiltCountIsRejected()
    {
        var series = Series("ts", 3);
        var options = new ProcessingOptionsTomoSubReconstruction { DoLimitDose = true, NTilts = 2 };

        Assert.Equal([0, 1], ParticleSeriesExportManifest.GetExportTiltIndices(series, options));
        options.NTilts = 5;
        Assert.Equal([0, 1, 2], ParticleSeriesExportManifest.GetExportTiltIndices(series, options));
        options.NTilts = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => ParticleSeriesExportManifest.GetExportTiltIndices(series, options));
        options.DoLimitDose = false;
        Assert.Equal([0, 1, 2], ParticleSeriesExportManifest.GetExportTiltIndices(series, options));
    }

    [Fact]
    public void MetadataIsWrittenTheSameUnderEveryCultureAndReadsBackUnderACommaDecimalOne()
    {
        string[] cultures = ["", "en-US", "de-DE"];
        var saved = cultures.Select(name =>
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo(name);
            TiltSeries series = Series("ts", 3);
            series.TiltAxisAngles = [85.5f, 85.25f, -84.75f];
            series.TiltAxisOffsetX = [1.5f, -2.25f, 0.125f];
            series.TiltAxisOffsetY = [-0.5f, 3.75f, 1e-3f];
            series.FOVFraction = [0.75f, 1, 0.5f];
            series.PlaneNormal = new float3(0.1f, -0.2f, 0.975f);
            series.ImageDimensionsPhysical = new float2(409.6f, 307.2f);
            series.VolumeDimensionsPhysical = new float3(409.6f, 307.2f, 102.4f);
            series.SaveMeta();
            byte[] bytes = File.ReadAllBytes(series.XMLPath);
            return (Bytes: bytes, Loaded: new TiltSeries(series.Path));
        }).ToArray();

        Assert.Equal(saved[0].Bytes, saved[1].Bytes);
        Assert.Equal(saved[0].Bytes, saved[2].Bytes);
        string xml = Encoding.UTF8.GetString(saved[0].Bytes);
        Assert.Contains("PlaneNormal=\"0.1, -0.2, 0.975\"", xml);
        Assert.Contains("ImageDimensionsAngstrom=\"409.6, 307.2\"", xml);
        Assert.Contains("VolumeDimensionsAngstrom=\"409.6, 307.2, 102.4\"", xml);
        Assert.Contains("<AxisAngle>85.5\n85.25\n-84.75</AxisAngle>", xml);
        Assert.Contains("<AxisOffsetX>1.5\n-2.25\n0.125</AxisOffsetX>", xml);
        Assert.Contains("<AxisOffsetY>-0.5\n3.75\n0.001</AxisOffsetY>", xml);
        Assert.Contains("<FOVFraction>0.75\n1\n0.5</FOVFraction>", xml);

        TiltSeries loaded = saved[2].Loaded;
        Assert.Equal([85.5f, 85.25f, -84.75f], loaded.TiltAxisAngles);
        Assert.Equal([1.5f, -2.25f, 0.125f], loaded.TiltAxisOffsetX);
        Assert.Equal([-0.5f, 3.75f, 1e-3f], loaded.TiltAxisOffsetY);
        Assert.Equal([0.75f, 1, 0.5f], loaded.FOVFraction);
        Assert.Equal(new float3(0.1f, -0.2f, 0.975f), loaded.PlaneNormal);
        Assert.Equal(new float2(409.6f, 307.2f), loaded.ImageDimensionsPhysical);
        Assert.Equal(new float3(409.6f, 307.2f, 102.4f), loaded.VolumeDimensionsPhysical);
    }

    /// <summary>A series of <paramref name="nTilts"/> tilts at increasing dose, saved under <see cref="root"/>.</summary>
    TiltSeries Series(string name, int nTilts)
    {
        string path = Path.Combine(root, name + ".tomostar");
        new Star(new[]
        {
            Enumerable.Range(0, nTilts).Select(t => $"frames/{name}_{t}.tif").ToArray(),
            Enumerable.Range(0, nTilts).Select(t => (10 * t).ToString(CultureInfo.InvariantCulture)).ToArray(),
            Enumerable.Range(0, nTilts).Select(t => "85").ToArray(),
            Enumerable.Range(0, nTilts).Select(t => (3 * t).ToString(CultureInfo.InvariantCulture)).ToArray()
        }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);
        return new TiltSeries(path);
    }
}
