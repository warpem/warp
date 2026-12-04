using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>MDOC parsing, tilt selection and .tomostar writing as ts_import performs them.</summary>
public class TiltSeriesImportTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "warp-ts-import-" + Guid.NewGuid().ToString("N"));
    readonly Dictionary<string, TiltMovieInfo> movies = new();

    public TiltSeriesImportTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    /// <summary>A tilt movie whose aligned average has a constant value, so its intensity is exactly that value.</summary>
    TiltMovieInfo AddMovie(string mdocName, float intensity, decimal maskPercentage = -1, bool? unselectManual = null, string fileName = null)
    {
        fileName ??= Path.GetFileNameWithoutExtension(mdocName);
        string averagePath = Path.Combine(root, "average", fileName + ".mrc");
        Directory.CreateDirectory(Path.GetDirectoryName(averagePath));

        using (var average = new Image(new int3(16, 12, 1)))
        {
            Array.Fill(average.GetHost(Intent.Write)[0], intensity);
            average.WriteMRC(averagePath, 1.5f, true);
        }

        var info = new TiltMovieInfo
        {
            MoviePath = Path.Combine(root, "frames", mdocName),
            AveragePath = averagePath,
            MaskPercentage = maskPercentage,
            UnselectManual = unselectManual
        };
        movies[mdocName] = info;
        return info;
    }

    TiltMovieInfo Resolve(string name) => movies.TryGetValue(name, out var info) ? info : null;

    /// <summary>Entries acquired in the given order, one second apart.</summary>
    static List<MdocEntry> Entries(params float[] anglesInAcquisitionOrder) =>
        anglesInAcquisitionOrder.Select((a, i) => new MdocEntry
        {
            ZValue = i,
            Name = $"tilt_{i:D3}.tif",
            TiltAngle = a,
            AxisAngle = 85,
            Time = new DateTime(2024, 3, 1, 10, 0, 0).AddSeconds(i)
        }).ToList();

    void AddMovies(List<MdocEntry> entries, Func<float, float> intensity)
    {
        foreach (var e in entries)
            AddMovie(e.Name, intensity(e.TiltAngle));
    }

    string WriteMdoc(string content)
    {
        string path = Path.Combine(root, "series.mdoc");
        File.WriteAllText(path, content);
        return path;
    }

    static float Cos(float degrees) => MathF.Cos(degrees * Helper.ToRad);

    [Fact]
    public void ParserRoundsAnglesReadsBothDateFormatsAndTheAxisLine()
    {
        var log = new List<string>();
        string path = WriteMdoc(
            "PixelSpacing = 1.5\n" +
            "[T = SerialEM: Synthetic   , Tilt axis angle = 85.3, binning = 1]\n\n" +
            "[ZValue = 0]\nTiltAngle = 3.016\nSubFramePath = D:\\frames\\a.tif\nDateTime = 01-Mar-24  10:00:05\n\n" +
            "[ZValue = 1]\nTiltAngle = -2.987\nSubFramePath = /frames/b.tif\nDateTime = 01-Mar-2024 10:00:00\n");

        var entries = TiltSeriesImport.ParseMdoc(path, null, log.Add);

        Assert.Equal(new[] { 3.02f, -2.99f }, entries.Select(e => e.TiltAngle));
        Assert.Equal(new[] { "a.tif", "b.tif" }, entries.Select(e => e.Name));
        Assert.Equal(new DateTime(2024, 3, 1, 10, 0, 5), entries[0].Time);
        Assert.Equal(new DateTime(2024, 3, 1, 10, 0, 0), entries[1].Time);
        Assert.All(entries, e => Assert.Equal(85.3f, e.AxisAngle));
        Assert.Single(log);
        Assert.Contains("85.3", log[0]);
    }

    [Fact]
    public void ParserReadsTiltAxisAngleKeyAndHonoursOverride()
    {
        string path = WriteMdoc("TiltAxisAngle = -94.25  Binning = 1\n\n[ZValue = 0]\nTiltAngle = 0\nSubFramePath = a.tif\nDateTime = 01-Mar-24 10:00:00\n");

        Assert.Equal(-94.25f, TiltSeriesImport.ParseMdoc(path, null).Single().AxisAngle);

        var log = new List<string>();
        Assert.Equal(12.5f, TiltSeriesImport.ParseMdoc(path, 12.5f, log.Add).Single().AxisAngle);
        Assert.Empty(log);
    }

    [Theory]
    [InlineData("[ZValue = 0]\nTiltAngle = 0\nSubFramePath = a.tif\n", "No time stamp found: a.tif")]
    [InlineData("[ZValue = 0]\nTiltAngle = 0\nSubFramePath = a.tif\nDateTime = 2024-03-01 10:00\n", "Incorrect time stamp: 2024-03-01 10:00")]
    [InlineData("[ZValue = 0]\nTiltAngle = 0\nSubFramePath = a.tif\nDateTime = 01-Mar-24 10:00:00\n\n" +
                "[ZValue = 0]\nTiltAngle = 3\nSubFramePath = b.tif\nDateTime = 01-Mar-24 10:00:01\n", "Duplicate ZValue in MDOC file: 0")]
    public void ParserRejectsMissingTimesBadTimesAndDuplicateZValues(string content, string message)
    {
        var exc = Assert.ThrowsAny<Exception>(() => TiltSeriesImport.ParseMdoc(WriteMdoc(content), null));
        Assert.StartsWith(message, exc.Message);
    }

    [Fact]
    public void DoseFollowsAcquisitionTimeOverAllEntriesIncludingExcludedOnes()
    {
        // Dose-symmetric acquisition; the second tilt acquired (+3°) is deselected but still received its exposure
        var entries = Entries(0, 3, -3, 6, -6);
        AddMovies(entries, a => 10 * Cos(a));
        movies["tilt_001.tif"].UnselectManual = true;

        var (rows, exclusions) = TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 2.5f });

        Assert.Equal(new[] { -6f, -3f, 0f, 6f }, rows.Select(r => r.TiltAngle));
        Assert.Equal(new[] { 4 * 2.5f, 2 * 2.5f, 0f, 3 * 2.5f }, rows.Select(r => r.Dose));
        Assert.Equal(TiltExclusionReason.Manual, exclusions.Single().Reason);
        Assert.Equal(3f, exclusions.Single().TiltAngle);
        Assert.Equal(0f, entries[1].Dose);    // the caller's entries are left alone
    }

    [Fact]
    public void AnUnavailableTiltKeepsItsDoseIsExcludedFirstAndNeedsNoAverage()
    {
        // The second tilt acquired (+3°) has no results: later tilts still count its exposure
        var entries = Entries(0, 3, -3, 6, -6);
        AddMovies(entries, a => 10 * Cos(a));
        File.Delete(movies["tilt_001.tif"].AveragePath);
        movies["tilt_001.tif"].Unavailable = true;
        movies["tilt_001.tif"].UnselectManual = true;

        var (rows, exclusions) = TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 2.5f });

        Assert.Equal(new[] { -6f, -3f, 0f, 6f }, rows.Select(r => r.TiltAngle));
        Assert.Equal(new[] { 4 * 2.5f, 2 * 2.5f, 0f, 3 * 2.5f }, rows.Select(r => r.Dose));
        Assert.Equal((3f, TiltExclusionReason.Unavailable), (exclusions.Single().TiltAngle, exclusions.Single().Reason));
    }

    [Fact]
    public void ManualMaxTiltAndMaskExclusionsCarryTheirReason()
    {
        var entries = Entries(0, 10, -10, 50.04f, -50.06f, 20, -20);
        AddMovies(entries, a => 10 * Cos(a));
        movies["tilt_001.tif"].UnselectManual = true;
        movies["tilt_002.tif"].UnselectManual = false;
        movies["tilt_005.tif"].MaskPercentage = 40;
        movies["tilt_006.tif"].MaskPercentage = 20;

        var (rows, exclusions) = TiltSeriesImport.Select(entries, Resolve,
            new TiltSeriesImportSettings { TiltExposure = 3, MaxTilt = 50, MaxMask = 0.3 });

        Assert.Equal(new[] { -20f, -10f, 0f, 50.04f }, rows.Select(r => r.TiltAngle));
        Assert.Equal(0.2f, rows[0].MaskedFraction);
        Assert.Equal(new[] { (10f, TiltExclusionReason.Manual), (-50.06f, TiltExclusionReason.MaxTilt), (20f, TiltExclusionReason.Mask) },
                     exclusions.Select(e => (e.TiltAngle, e.Reason)));
    }

    [Fact]
    public void NothingLeftAfterTheFiltersGivesNoRowsAndReadsNoAverage()
    {
        var entries = Entries(0, 3);
        AddMovies(entries, _ => 5);
        foreach (var m in movies.Values)
        {
            m.UnselectManual = true;
            File.Delete(m.AveragePath);
            File.WriteAllText(m.AveragePath, "");   // present but unreadable
        }

        var (rows, exclusions) = TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 3 });

        Assert.Empty(rows);
        Assert.Equal(2, exclusions.Count);
    }

    [Fact]
    public void ZeroTiltIsTheBrightestOfTheTenLowestAbsoluteAngles()
    {
        // 12 tilts; 3° is brighter than 0°, and 33° (outside the 10 lowest |angle|) is brightest of all
        var entries = Entries(0, 3, -3, 6, -6, 9, -9, 12, -12, 15, -15, 33);
        AddMovies(entries, a => a == 3 ? 11 : a == 33 ? 20 : 10 * Cos(a));

        var (rows, _) = TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 1, AutoZero = true });

        Assert.Equal(0f, rows.Single(r => r.MdocName == "tilt_001.tif").TiltAngle);
        Assert.Equal(-3f, rows.Single(r => r.MdocName == "tilt_000.tif").TiltAngle);
        Assert.Equal(30f, rows.Single(r => r.MdocName == "tilt_011.tif").TiltAngle);
    }

    [Fact]
    public void TiltOffsetIsSubtractedFromAllAngles()
    {
        var entries = Entries(0, 3, -3);
        AddMovies(entries, a => 10 * Cos(a));

        var (rows, _) = TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 1, TiltOffset = 1.5 });

        Assert.Equal(new[] { -4.5f, -1.5f, 1.5f }, rows.Select(r => r.TiltAngle));
    }

    [Fact]
    public void IntensityWalkStopsAtTheFirstFailureOnEachSide()
    {
        // -6° is too dark; -9° is bright enough but lies beyond it. +12° fails, so +15° goes as well.
        var entries = Entries(0, 3, -3, 6, -6, 9, -9, 12, 15);
        AddMovies(entries, a => a == -6 || a == 12 ? 1 : 10 * Cos(a));

        var (rows, exclusions) = TiltSeriesImport.Select(entries, Resolve,
            new TiltSeriesImportSettings { TiltExposure = 1, MinIntensity = 0.9 });

        Assert.Equal(new[] { -3f, 0f, 3f, 6f, 9f }, rows.Select(r => r.TiltAngle));
        Assert.Equal(new[] { -9f, -6f, 12f, 15f }, exclusions.Select(e => e.TiltAngle));
        Assert.All(exclusions, e => Assert.Equal(TiltExclusionReason.Intensity, e.Reason));
        Assert.Equal(10f, rows[1].AverageIntensity);
    }

    [Fact]
    public void IntensityThresholdIsScaledByCosineAndSlightlyRelaxed()
    {
        // Exactly MinIntensity * cos(angle) * zero-tilt intensity passes thanks to the 0.999 factor
        var entries = Entries(0, 60);
        AddMovies(entries, a => a == 0 ? 10 : 0.5f * Cos(60) * 10);

        var (rows, _) = TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 1, MinIntensity = 0.5 });

        Assert.Equal(2, rows.Count);
    }

    [Fact]
    public void TooFewTiltsThrow()
    {
        var entries = Entries(0, 3, -3);
        AddMovies(entries, _ => 5);

        var exc = Assert.ThrowsAny<Exception>(() =>
            TiltSeriesImport.Select(entries, Resolve, new TiltSeriesImportSettings { TiltExposure = 1, MinNTilts = 4 }));
        Assert.Equal("Too few tilts remain: 3", exc.Message);
    }

    [Fact]
    public void ResolverMapsMdocNamesToDifferentlyNamedResults()
    {
        // The frame-series results carry a prefix the MDOC doesn't know about
        var entries = Entries(0, 3);
        foreach (var e in entries)
            AddMovie(e.Name, 5, fileName: "17_" + Path.GetFileNameWithoutExtension(e.Name)).MoviePath = Path.Combine(root, "frames", "17_" + e.Name);

        var requested = new List<string>();
        var (rows, _) = TiltSeriesImport.Select(entries, name => { requested.Add(name); return Resolve(name); },
                                                new TiltSeriesImportSettings { TiltExposure = 1 });

        Assert.Equal(new[] { "tilt_000.tif", "tilt_001.tif" }, requested);
        Assert.Equal(Path.Combine(root, "frames", "17_tilt_000.tif"), rows[0].MoviePath);
    }

    [Fact]
    public void UnresolvedMoviesAndMissingAveragesThrow()
    {
        var entries = Entries(0, 3);
        AddMovie(entries[0].Name, 5);
        var settings = new TiltSeriesImportSettings { TiltExposure = 1 };

        var missing = Assert.ThrowsAny<Exception>(() => TiltSeriesImport.Select(entries, Resolve, settings));
        Assert.Equal("At least one of the referenced frame series could not be found: tilt_001.tif", missing.Message);

        AddMovie(entries[1].Name, 5);
        File.Delete(movies[entries[1].Name].AveragePath);
        var noAverage = Assert.ThrowsAny<Exception>(() => TiltSeriesImport.Select(entries, Resolve, settings));
        Assert.Equal("At least one of the referenced frame series does not have an aligned average result: tilt_001.tif", noAverage.Message);
    }

    [Fact]
    public void TomostarHasRelativeMoviePathsInvertedAnglesAndFixedFormats()
    {
        var rows = new List<TiltImportRow>
        {
            new() { MoviePath = Path.Combine(root, "frames", "a.tif"), TiltAngle = -3.02f, AxisAngle = 85.3f, Dose = 9.299999f, AverageIntensity = 10.4012f, MaskedFraction = 0.45f },
            new() { MoviePath = Path.Combine(root, "frames", "b.eer"), TiltAngle = 0f, AxisAngle = -94.25f, Dose = 0, AverageIntensity = 9.9961f, MaskedFraction = 0 }
        };
        string path = Path.Combine(root, "out", "series.tomostar");
        Directory.CreateDirectory(Path.GetDirectoryName(path));

        TiltSeriesImport.WriteTomostar(path, rows, false);
        var inverted = new Star(path);
        Assert.Equal(new[] { "../frames/a.tif", "../frames/b.eer" }, inverted.GetColumn("wrpMovieName"));
        Assert.Equal(new[] { "3.02", "-0.00" }, inverted.GetColumn("wrpAngleTilt"));
        Assert.Equal(new[] { "85.300", "-94.250" }, inverted.GetColumn("wrpAxisAngle"));
        Assert.Equal(new[] { "9.299999", "0" }, inverted.GetColumn("wrpDose"));
        Assert.Equal(new[] { "10.401", "9.996" }, inverted.GetColumn("wrpAverageIntensity"));
        Assert.Equal(new[] { "0.450", "0.000" }, inverted.GetColumn("wrpMaskedFraction"));

        TiltSeriesImport.WriteTomostar(path, rows, true);
        Assert.Equal(new[] { "-3.02", "0.00" }, new Star(path).GetColumn("wrpAngleTilt"));
    }

    [Theory]
    [InlineData("/mdocs/ts_01.mdoc", "ts_01.tomostar")]
    [InlineData("/mdocs/ts_01.mrc.mdoc", "ts_01.tomostar")]
    public void TomostarIsNamedAfterTheMdoc(string mdocPath, string expected)
    {
        Assert.Equal(expected, TiltSeriesImport.TomostarName(mdocPath));
    }
}
