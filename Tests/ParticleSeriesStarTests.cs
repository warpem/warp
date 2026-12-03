using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>
/// STAR tables and files of tilt-series particle exports as ts_export_particles writes them. The expected files were
/// produced by the ts_export_particles code path for the same inputs.
/// </summary>
public class ParticleSeriesStarTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "warp-ps-star-" + Guid.NewGuid().ToString("N"));

    public ParticleSeriesStarTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    TiltSeries Series(string name, bool inverted)
    {
        string dir = Path.Combine(root, "processing");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, name + ".tomostar");
        new Star(new[]
        {
            new[] { "frames/a.tif", "frames/b.tif", "frames/c.tif", "frames/d.tif", "frames/e.tif" },
            new[] { "-6.00", "-3.00", "0.00", "3.00", "6.00" },
            new[] { "85.000", "85.000", "85.000", "85.000", "85.000" },
            new[] { "12", "6", "0", "3", "9" }
        }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);

        var series = new TiltSeries(path);
        series.CTF.Voltage = 200;
        series.CTF.Cs = 2.7M;
        series.CTF.Amplitude = 0.1M;
        series.CTFResolutionEstimate = 4.25M;
        series.AreAnglesInverted = inverted;
        return series;
    }

    static ProcessingOptionsTomoSubReconstruction Options(int? nTilts = null, bool dontPremultiply = false) => new()
    {
        PixelSize = 1.5M,
        BinTimes = 2,
        BoxSize = 32,
        ParticleDiameter = 140,
        Dimensions = new float3(4000, 3800, 1500),
        DoLimitDose = nTilts != null,
        NTilts = nTilts ?? 0,
        DontPremultiply = dontPremultiply
    };

    /// <summary>A per-series table as the particle-series export writes it.</summary>
    string WorkerTable(TiltSeries series)
    {
        string path = Path.Combine(root, "processing", "particleseries", series.RootName, series.RootName + "_temp.star");
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        string[] visibility = { "[1,1,1,1,1]", "[0,0,0,0,0]", "[1,0,0,1,1]", "[1,0,0,0,1]" };
        int n = visibility.Length;
        string[] Col(Func<int, string> f) => Enumerable.Range(0, n).Select(f).ToArray();
        new Star(new[]
        {
            Col(_ => series.Name),
            Col(i => (i + 1).ToString()),
            Col(i => (10.5 + i).ToString(System.Globalization.CultureInfo.InvariantCulture)),
            Col(i => (20 + i).ToString()),
            Col(i => (30 + i).ToString()),
            Col(i => (5 * i).ToString()),
            Col(i => (90 - i).ToString()),
            Col(i => (-10 * i).ToString()),
            Col(i => $"{series.RootName}/{i + 1}"),
            Col(_ => "1"),
            Col(i => $"../processing/particleseries/{series.RootName}/{series.RootName}_{i + 1:D7}_6.00A.mrcs"),
            Col(_ => "0.0"), Col(_ => "0.0"), Col(_ => "0.0"),
            Col(i => visibility[i])
        }, "rlnTomoName", "rlnTomoParticleId", "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ",
           "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnTomoParticleName", "rlnOpticsGroup", "rlnImageName",
           "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst", "rlnTomoVisibleFrames").Save(path);
        return path;
    }

    static Dictionary<string, string[]> ExtraColumns(int n) => new()
    {
        ["rlnAutopickFigureOfMerit"] = Enumerable.Range(0, n).Select(i => (0.5 + i).ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray(),
        ["rlnCtfDataAreCtfPremultiplied"] = Enumerable.Range(0, n).Select(_ => "7").ToArray(),
        ["rlnTomoName"] = Enumerable.Range(0, n).Select(_ => "stale").ToArray(),
        ["rlnMicrographName"] = Enumerable.Range(0, n).Select(_ => "stale").ToArray()
    };

    static readonly float3[] Positions = { new(600, 1200.5f, 300), new(6000, 5700, 2250), new(1.234f, 2, 3) };
    static readonly float3[] Angles = { new(10, 20, 30), new(-45.5f, 90, 180), new(0, 0, 0) };


    string Text(Star table)
    {
        string path = Path.Combine(root, Guid.NewGuid().ToString("N") + ".star");
        table.Save(path);
        return File.ReadAllText(path);
    }

    string WorkingDir()
    {
        string path = Path.Combine(root, "work");
        Directory.CreateDirectory(path);
        return path;
    }

    [Fact]
    public void SubvolumeTableHasRelionColumnsPathsRelativeToTheStarFolderAndExtraColumns()
    {
        var series = Series("tsA", true);
        var table = ParticleSeriesStar.SubvolumeTable(series, Positions, Angles, true, 6f, Path.Combine(root, "out3d"), ExtraColumns(3));
        Assert.Equal(SubvolumeWithAngles, Text(table));
    }

    [Fact]
    public void SubvolumeTableWithoutInputAnglesHasNoAngleColumns()
    {
        var series = Series("tsB", false);
        var table = ParticleSeriesStar.SubvolumeTable(series, Positions, Angles, false, 6f, WorkingDir(), null);
        Assert.Equal(SubvolumeWithoutAngles, Text(table));
    }

    [Fact]
    public void OpticsTableUsesTheParticlePixelSizeAndPremultiplication()
    {
        var series = Series("tsA", true);
        Assert.Equal(OpticsPremultiplied, Text(ParticleSeriesStar.OpticsTable(series, Options(), 3)));
        Assert.Equal(OpticsNotPremultiplied, Text(ParticleSeriesStar.OpticsTable(series, Options(dontPremultiply: true), 3)));
    }

    [Fact]
    public void ParticleTableTakesTheOpticsGroupExtraColumnsAndPremultiplication()
    {
        var series = Series("tsA", true);
        Assert.Equal(ParticlesPremultiplied, Text(ParticleSeriesStar.ParticleTable(WorkerTable(series), Options(), 3, ExtraColumns(4))));
        Assert.Equal(ParticlesNotPremultiplied, Text(ParticleSeriesStar.ParticleTable(WorkerTable(series), Options(dontPremultiply: true), 3, ExtraColumns(4))));
    }

    [Fact]
    public void TomogramGeneralTableCountsUsedTiltsAndLeavesTheSeriesUnchanged()
    {
        var seriesA = Series("tsA", true);
        var seriesB = Series("tsB", false);
        float3 dimensionsBefore = seriesA.VolumeDimensionsPhysical;

        Assert.Equal(GeneralAllTilts, Text(ParticleSeriesStar.TomogramGeneralTable(seriesA, Options(), 3)));
        Assert.Equal(GeneralThreeTilts, Text(ParticleSeriesStar.TomogramGeneralTable(seriesB, Options(3), 4)));
        Assert.Equal(GeneralOneTilt, Text(ParticleSeriesStar.TomogramGeneralTable(seriesB, Options(1), 5)));
        Assert.Equal(dimensionsBefore, seriesA.VolumeDimensionsPhysical);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Write2DCombinesSeriesFiltersVisibilityAndWritesTheTomogramFiles(bool starRelative)
    {
        string outDir = Path.Combine(root, starRelative ? "out2d" : "out2d_cwd");
        string starPath = Path.Combine(outDir, "particles.star");
        var tables = new List<ParticleSeriesTables>();
        int group = 0;
        foreach (var series in new[] { Series("tsA", true), Series("tsB", false) })
        {
            int g = ++group;
            tables.Add(new ParticleSeriesTables(series.RootName,
                                                ParticleSeriesStar.ParticleTable(WorkerTable(series), Options(), g, null),
                                                ParticleSeriesStar.OpticsTable(series, Options(), g),
                                                ParticleSeriesStar.TomogramGeneralTable(series, Options(), g),
                                                new Star(new[] { new[] { $"[{g},0,0,0]" } }, "rlnTomoProjX")));
        }

        ParticleSeriesStar.Write2D(tables, starPath, 2, starRelative ? starPath : WorkingDir());

        Assert.Equal(new[] { "dummy_tiltseries.mrc", "particles.star", "particles_optimisation_set.star", "particles_tomograms.star" },
                     Directory.GetFiles(outDir).Select(Path.GetFileName).OrderBy(n => n, StringComparer.Ordinal));
        Assert.Equal(starRelative ? Particles2D : Particles2DWorkingDir, File.ReadAllText(starPath));
        Assert.Equal(starRelative ? Tomograms2D : Tomograms2DWorkingDir, File.ReadAllText(Path.Combine(outDir, "particles_tomograms.star")));
        Assert.Equal(starRelative ? OptimisationSet2D : OptimisationSet2DWorkingDir, File.ReadAllText(Path.Combine(outDir, "particles_optimisation_set.star")));
        Assert.Equal("BD319383788A76B37FDB7B7196AF4B0555FF767351FEF3628B3CEA0BAF46D568",
                     Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(outDir, "dummy_tiltseries.mrc")))));
    }

    [Fact]
    public void Write3DCombinesTheSubvolumeTables()
    {
        string starPath = Path.Combine(root, "out3d", "particles.star");
        string folder = Path.GetDirectoryName(starPath);
        var seriesA = Series("tsA", true);
        var seriesB = Series("tsB", false);

        ParticleSeriesStar.Write3D(new[]
        {
            ParticleSeriesStar.SubvolumeTable(seriesA, Positions, Angles, true, 6f, folder, ExtraColumns(3)),
            ParticleSeriesStar.SubvolumeTable(seriesB, Positions.Take(2).ToArray(), Angles.Take(2).ToArray(), true, 6f, folder, ExtraColumns(2))
        }, starPath);

        Assert.Equal(new[] { "particles.star" }, Directory.GetFiles(folder).Select(Path.GetFileName));
        Assert.Equal(Subvolumes3D, File.ReadAllText(starPath));
    }

    [Fact]
    public void NothingToWriteThrowsAfterCreatingTheFolder()
    {
        var e2 = Assert.Throws<InvalidOperationException>(() => ParticleSeriesStar.Write2D(Array.Empty<ParticleSeriesTables>(), Path.Combine(root, "empty2", "p.star"), 2, root));
        var e3 = Assert.Throws<InvalidOperationException>(() => ParticleSeriesStar.Write3D(Array.Empty<Star>(), Path.Combine(root, "empty3", "p.star")));
        Assert.Equal("No particles to write out. Check that rlnMicrographName entries match tomostar file for each tilt series.", e2.Message);
        Assert.Equal(e2.Message, e3.Message);
        Assert.True(Directory.Exists(Path.Combine(root, "empty2")));
        Assert.True(Directory.Exists(Path.Combine(root, "empty3")));
    }

    const string SubvolumeWithAngles = @"
data_

loop_
_rlnCoordinateX #1
_rlnCoordinateY #2
_rlnCoordinateZ #3
_rlnAngleRot #4
_rlnAngleTilt #5
_rlnAnglePsi #6
_rlnMicrographName #7
_rlnMagnification #8
_rlnDetectorPixelSize #9
_rlnCtfMaxResolution #10
_rlnImageName #11
_rlnCtfImage #12
_rlnPixelSize #13
_rlnVoltage #14
_rlnSphericalAberration #15
_rlnAutopickFigureOfMerit #16
_rlnCtfDataAreCtfPremultiplied #17
_rlnTomoName #18
   100.000  200.083   50.000     10  20   30  tsA.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsA/tsA_0000000_6.00A.mrc  ../processing/subtomo/tsA/tsA_0000000_ctf_6.00A.mrc  6.00000  200.000  2.700  0.5  7  stale
  1000.000  950.000  375.000  -45.5  90  180  tsA.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsA/tsA_0000001_6.00A.mrc  ../processing/subtomo/tsA/tsA_0000001_ctf_6.00A.mrc  6.00000  200.000  2.700  1.5  7  stale
     0.206    0.333    0.500      0   0    0  tsA.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsA/tsA_0000002_6.00A.mrc  ../processing/subtomo/tsA/tsA_0000002_ctf_6.00A.mrc  6.00000  200.000  2.700  2.5  7  stale
";

    const string SubvolumeWithoutAngles = @"
data_

loop_
_rlnCoordinateX #1
_rlnCoordinateY #2
_rlnCoordinateZ #3
_rlnMicrographName #4
_rlnMagnification #5
_rlnDetectorPixelSize #6
_rlnCtfMaxResolution #7
_rlnImageName #8
_rlnCtfImage #9
_rlnPixelSize #10
_rlnVoltage #11
_rlnSphericalAberration #12
   100.000  200.083   50.000  tsB.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsB/tsB_0000000_6.00A.mrc  ../processing/subtomo/tsB/tsB_0000000_ctf_6.00A.mrc  6.00000  200.000  2.700
  1000.000  950.000  375.000  tsB.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsB/tsB_0000001_6.00A.mrc  ../processing/subtomo/tsB/tsB_0000001_ctf_6.00A.mrc  6.00000  200.000  2.700
     0.206    0.333    0.500  tsB.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsB/tsB_0000002_6.00A.mrc  ../processing/subtomo/tsB/tsB_0000002_ctf_6.00A.mrc  6.00000  200.000  2.700
";

    const string OpticsPremultiplied = @"
data_

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnSphericalAberration #3
_rlnVoltage #4
_rlnTomoTiltSeriesPixelSize #5
_rlnCtfDataAreCtfPremultiplied #6
_rlnImageDimensionality #7
_rlnTomoSubtomogramBinning #8
_rlnImagePixelSize #9
_rlnImageSize #10
_rlnAmplitudeContrast #11
  3  opticsGroup3  2.700  200.000  6.00000  1  2  1.00000  6.00000  32  0.100
";

    const string OpticsNotPremultiplied = @"
data_

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnSphericalAberration #3
_rlnVoltage #4
_rlnTomoTiltSeriesPixelSize #5
_rlnCtfDataAreCtfPremultiplied #6
_rlnImageDimensionality #7
_rlnTomoSubtomogramBinning #8
_rlnImagePixelSize #9
_rlnImageSize #10
_rlnAmplitudeContrast #11
  3  opticsGroup3  2.700  200.000  6.00000  0  2  1.00000  6.00000  32  0.100
";

    const string ParticlesPremultiplied = @"
data_

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnCoordinateX #3
_rlnCoordinateY #4
_rlnCoordinateZ #5
_rlnAngleRot #6
_rlnAngleTilt #7
_rlnAnglePsi #8
_rlnTomoParticleName #9
_rlnOpticsGroup #10
_rlnImageName #11
_rlnOriginXAngst #12
_rlnOriginYAngst #13
_rlnOriginZAngst #14
_rlnTomoVisibleFrames #15
_rlnAutopickFigureOfMerit #16
_rlnCtfDataAreCtfPremultiplied #17
_rlnMicrographName #18
  tsA.tomostar  1  10.5  20  30   0  90    0  tsA/1  3  ../processing/particleseries/tsA/tsA_0000001_6.00A.mrcs  0.0  0.0  0.0  [1,1,1,1,1]  0.5  1  stale
  tsA.tomostar  2  11.5  21  31   5  89  -10  tsA/2  3  ../processing/particleseries/tsA/tsA_0000002_6.00A.mrcs  0.0  0.0  0.0  [0,0,0,0,0]  1.5  1  stale
  tsA.tomostar  3  12.5  22  32  10  88  -20  tsA/3  3  ../processing/particleseries/tsA/tsA_0000003_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,1,1]  2.5  1  stale
  tsA.tomostar  4  13.5  23  33  15  87  -30  tsA/4  3  ../processing/particleseries/tsA/tsA_0000004_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,0,1]  3.5  1  stale
";

    const string ParticlesNotPremultiplied = @"
data_

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnCoordinateX #3
_rlnCoordinateY #4
_rlnCoordinateZ #5
_rlnAngleRot #6
_rlnAngleTilt #7
_rlnAnglePsi #8
_rlnTomoParticleName #9
_rlnOpticsGroup #10
_rlnImageName #11
_rlnOriginXAngst #12
_rlnOriginYAngst #13
_rlnOriginZAngst #14
_rlnTomoVisibleFrames #15
_rlnAutopickFigureOfMerit #16
_rlnCtfDataAreCtfPremultiplied #17
_rlnMicrographName #18
  tsA.tomostar  1  10.5  20  30   0  90    0  tsA/1  3  ../processing/particleseries/tsA/tsA_0000001_6.00A.mrcs  0.0  0.0  0.0  [1,1,1,1,1]  0.5  0  stale
  tsA.tomostar  2  11.5  21  31   5  89  -10  tsA/2  3  ../processing/particleseries/tsA/tsA_0000002_6.00A.mrcs  0.0  0.0  0.0  [0,0,0,0,0]  1.5  0  stale
  tsA.tomostar  3  12.5  22  32  10  88  -20  tsA/3  3  ../processing/particleseries/tsA/tsA_0000003_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,1,1]  2.5  0  stale
  tsA.tomostar  4  13.5  23  33  15  87  -30  tsA/4  3  ../processing/particleseries/tsA/tsA_0000004_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,0,1]  3.5  0  stale
";

    const string GeneralAllTilts = @"
data_

loop_
_rlnTomoName #1
_rlnTomoTiltSeriesName #2
_rlnTomoFrameCount #3
_rlnTomoSizeX #4
_rlnTomoSizeY #5
_rlnTomoSizeZ #6
_rlnTomoHand #7
_rlnOpticsGroupName #8
_rlnTomoTiltSeriesPixelSize #9
_rlnVoltage #10
_rlnSphericalAberration #11
_rlnAmplitudeContrast #12
_rlnTomoImportFractionalDose #13
  tsA.tomostar  dummy.mrc  5  1000  950  375  1.0  opticsGroup3  6.00000  200.000  2.700  0.100  3.000
";

    const string GeneralThreeTilts = @"
data_

loop_
_rlnTomoName #1
_rlnTomoTiltSeriesName #2
_rlnTomoFrameCount #3
_rlnTomoSizeX #4
_rlnTomoSizeY #5
_rlnTomoSizeZ #6
_rlnTomoHand #7
_rlnOpticsGroupName #8
_rlnTomoTiltSeriesPixelSize #9
_rlnVoltage #10
_rlnSphericalAberration #11
_rlnAmplitudeContrast #12
_rlnTomoImportFractionalDose #13
  tsB.tomostar  dummy.mrc  3  1000  950  375  -1.0  opticsGroup4  6.00000  200.000  2.700  0.100  3.000
";

    const string GeneralOneTilt = @"
data_

loop_
_rlnTomoName #1
_rlnTomoTiltSeriesName #2
_rlnTomoFrameCount #3
_rlnTomoSizeX #4
_rlnTomoSizeY #5
_rlnTomoSizeZ #6
_rlnTomoHand #7
_rlnOpticsGroupName #8
_rlnTomoTiltSeriesPixelSize #9
_rlnVoltage #10
_rlnSphericalAberration #11
_rlnAmplitudeContrast #12
_rlnTomoImportFractionalDose #13
  tsB.tomostar  dummy.mrc  1  1000  950  375  -1.0  opticsGroup5  6.00000  200.000  2.700  0.100  0.000
";

    const string Particles2D = @"
data_general

_rlnTomoSubTomosAre2DStacks   1




data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnSphericalAberration #3
_rlnVoltage #4
_rlnTomoTiltSeriesPixelSize #5
_rlnCtfDataAreCtfPremultiplied #6
_rlnImageDimensionality #7
_rlnTomoSubtomogramBinning #8
_rlnImagePixelSize #9
_rlnImageSize #10
_rlnAmplitudeContrast #11
  1  opticsGroup1  2.700  200.000  6.00000  1  2  1.00000  6.00000  32  0.100
  2  opticsGroup2  2.700  200.000  6.00000  1  2  1.00000  6.00000  32  0.100




data_particles

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnCoordinateX #3
_rlnCoordinateY #4
_rlnCoordinateZ #5
_rlnAngleRot #6
_rlnAngleTilt #7
_rlnAnglePsi #8
_rlnTomoParticleName #9
_rlnOpticsGroup #10
_rlnImageName #11
_rlnOriginXAngst #12
_rlnOriginYAngst #13
_rlnOriginZAngst #14
_rlnTomoVisibleFrames #15
  tsA.tomostar  1  10.5  20  30   0  90    0  tsA/1  1  ../processing/particleseries/tsA/tsA_0000001_6.00A.mrcs  0.0  0.0  0.0  [1,1,1,1,1]
  tsA.tomostar  3  12.5  22  32  10  88  -20  tsA/3  1  ../processing/particleseries/tsA/tsA_0000003_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,1,1]
  tsB.tomostar  1  10.5  20  30   0  90    0  tsB/1  2  ../processing/particleseries/tsB/tsB_0000001_6.00A.mrcs  0.0  0.0  0.0  [1,1,1,1,1]
  tsB.tomostar  3  12.5  22  32  10  88  -20  tsB/3  2  ../processing/particleseries/tsB/tsB_0000003_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,1,1]
";

    const string Tomograms2D = @"
data_global

loop_
_rlnTomoName #1
_rlnTomoTiltSeriesName #2
_rlnTomoFrameCount #3
_rlnTomoSizeX #4
_rlnTomoSizeY #5
_rlnTomoSizeZ #6
_rlnTomoHand #7
_rlnOpticsGroupName #8
_rlnTomoTiltSeriesPixelSize #9
_rlnVoltage #10
_rlnSphericalAberration #11
_rlnAmplitudeContrast #12
_rlnTomoImportFractionalDose #13
  tsA.tomostar  dummy_tiltseries.mrc  5  1000  950  375   1.0  opticsGroup1  6.00000  200.000  2.700  0.100  3.000
  tsB.tomostar  dummy_tiltseries.mrc  5  1000  950  375  -1.0  opticsGroup2  6.00000  200.000  2.700  0.100  3.000




data_tsA.tomostar

loop_
_rlnTomoProjX #1
  [1,0,0,0]




data_tsB.tomostar

loop_
_rlnTomoProjX #1
  [2,0,0,0]
";

    const string OptimisationSet2D = @"data_

_rlnTomoParticlesFile   
_rlnTomoTomogramsFile   particles_tomograms.star
";

    const string Particles2DWorkingDir = @"
data_general

_rlnTomoSubTomosAre2DStacks   1




data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnSphericalAberration #3
_rlnVoltage #4
_rlnTomoTiltSeriesPixelSize #5
_rlnCtfDataAreCtfPremultiplied #6
_rlnImageDimensionality #7
_rlnTomoSubtomogramBinning #8
_rlnImagePixelSize #9
_rlnImageSize #10
_rlnAmplitudeContrast #11
  1  opticsGroup1  2.700  200.000  6.00000  1  2  1.00000  6.00000  32  0.100
  2  opticsGroup2  2.700  200.000  6.00000  1  2  1.00000  6.00000  32  0.100




data_particles

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnCoordinateX #3
_rlnCoordinateY #4
_rlnCoordinateZ #5
_rlnAngleRot #6
_rlnAngleTilt #7
_rlnAnglePsi #8
_rlnTomoParticleName #9
_rlnOpticsGroup #10
_rlnImageName #11
_rlnOriginXAngst #12
_rlnOriginYAngst #13
_rlnOriginZAngst #14
_rlnTomoVisibleFrames #15
  tsA.tomostar  1  10.5  20  30   0  90    0  tsA/1  1  ../processing/particleseries/tsA/tsA_0000001_6.00A.mrcs  0.0  0.0  0.0  [1,1,1,1,1]
  tsA.tomostar  3  12.5  22  32  10  88  -20  tsA/3  1  ../processing/particleseries/tsA/tsA_0000003_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,1,1]
  tsB.tomostar  1  10.5  20  30   0  90    0  tsB/1  2  ../processing/particleseries/tsB/tsB_0000001_6.00A.mrcs  0.0  0.0  0.0  [1,1,1,1,1]
  tsB.tomostar  3  12.5  22  32  10  88  -20  tsB/3  2  ../processing/particleseries/tsB/tsB_0000003_6.00A.mrcs  0.0  0.0  0.0  [1,0,0,1,1]
";

    const string Tomograms2DWorkingDir = @"
data_global

loop_
_rlnTomoName #1
_rlnTomoTiltSeriesName #2
_rlnTomoFrameCount #3
_rlnTomoSizeX #4
_rlnTomoSizeY #5
_rlnTomoSizeZ #6
_rlnTomoHand #7
_rlnOpticsGroupName #8
_rlnTomoTiltSeriesPixelSize #9
_rlnVoltage #10
_rlnSphericalAberration #11
_rlnAmplitudeContrast #12
_rlnTomoImportFractionalDose #13
  tsA.tomostar  ../out2d_cwd/dummy_tiltseries.mrc  5  1000  950  375   1.0  opticsGroup1  6.00000  200.000  2.700  0.100  3.000
  tsB.tomostar  ../out2d_cwd/dummy_tiltseries.mrc  5  1000  950  375  -1.0  opticsGroup2  6.00000  200.000  2.700  0.100  3.000




data_tsA.tomostar

loop_
_rlnTomoProjX #1
  [1,0,0,0]




data_tsB.tomostar

loop_
_rlnTomoProjX #1
  [2,0,0,0]
";

    const string OptimisationSet2DWorkingDir = @"data_

_rlnTomoParticlesFile   ../out2d_cwd/particles.star
_rlnTomoTomogramsFile   ../out2d_cwd/particles_tomograms.star
";

    const string Subvolumes3D = @"
data_

loop_
_rlnCoordinateX #1
_rlnCoordinateY #2
_rlnCoordinateZ #3
_rlnAngleRot #4
_rlnAngleTilt #5
_rlnAnglePsi #6
_rlnMicrographName #7
_rlnMagnification #8
_rlnDetectorPixelSize #9
_rlnCtfMaxResolution #10
_rlnImageName #11
_rlnCtfImage #12
_rlnPixelSize #13
_rlnVoltage #14
_rlnSphericalAberration #15
_rlnAutopickFigureOfMerit #16
_rlnCtfDataAreCtfPremultiplied #17
_rlnTomoName #18
   100.000  200.083   50.000     10  20   30  tsA.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsA/tsA_0000000_6.00A.mrc  ../processing/subtomo/tsA/tsA_0000000_ctf_6.00A.mrc  6.00000  200.000  2.700  0.5  7  stale
  1000.000  950.000  375.000  -45.5  90  180  tsA.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsA/tsA_0000001_6.00A.mrc  ../processing/subtomo/tsA/tsA_0000001_ctf_6.00A.mrc  6.00000  200.000  2.700  1.5  7  stale
     0.206    0.333    0.500      0   0    0  tsA.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsA/tsA_0000002_6.00A.mrc  ../processing/subtomo/tsA/tsA_0000002_ctf_6.00A.mrc  6.00000  200.000  2.700  2.5  7  stale
   100.000  200.083   50.000     10  20   30  tsB.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsB/tsB_0000000_6.00A.mrc  ../processing/subtomo/tsB/tsB_0000000_ctf_6.00A.mrc  6.00000  200.000  2.700  0.5  7  stale
  1000.000  950.000  375.000  -45.5  90  180  tsB.tomostar  10000.0  6.00000  4.25  ../processing/subtomo/tsB/tsB_0000001_6.00A.mrc  ../processing/subtomo/tsB/tsB_0000001_ctf_6.00A.mrc  6.00000  200.000  2.700  1.5  7  stale
";
}
