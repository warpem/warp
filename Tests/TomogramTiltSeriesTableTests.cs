using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>Runs where NativeAcceleration's CPU interpolation, which tilt-series geometry needs, can be loaded.</summary>
public sealed class NativeCpuFactAttribute : FactAttribute
{
    public NativeCpuFactAttribute()
    {
        try
        {
            CPU.EvalLinear4(new int4(1), new float[] { 1 }, new float4(0));
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            Skip = "NativeAcceleration is not available: " + e.Message;
        }
    }
}

/// <summary>
/// The per-series projection and CTF table of the 2D particle-series export, compared with the table ts_export_particles
/// built: there, the general table set the series' volume to the export volume first, and the tilt-series table then used it.
/// </summary>
public sealed class TomogramTiltSeriesTableTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "warp-ts-table-" + Guid.NewGuid().ToString("N"));

    public TomogramTiltSeriesTableTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    static readonly ProcessingOptionsTomoSubReconstruction Options = new()
    {
        PixelSize = 1.5M,
        BinTimes = 2,
        BoxSize = 32,
        ParticleDiameter = 140,
        Dimensions = new float3(4000, 3800, 1500),
        DoLimitDose = true,
        NTilts = 4
    };

    /// <summary>
    /// A series whose volume differs from the export volume in its Y/X ratio, so the angle grids, which are sampled at
    /// Y over the volume's X, read different values for the two volumes.
    /// </summary>
    TiltSeries Series()
    {
        string path = Path.Combine(root, "tsA.tomostar");
        if (!File.Exists(path))
            new Star(new[]
            {
                new[] { "frames/a.tif", "frames/b.tif", "frames/c.tif", "frames/d.tif", "frames/e.tif" },
                new[] { "-6.00", "-3.00", "0.00", "3.00", "6.00" },
                new[] { "77.000", "77.000", "77.000", "77.000", "77.000" },
                new[] { "12", "6", "0", "3", "9" }
            }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);

        var series = new TiltSeries(path);
        series.CTF.Voltage = 300;
        series.CTF.Cs = 2.7M;
        series.CTF.Amplitude = 0.07M;
        series.ImageDimensionsPhysical = new float2(6144, 5760);
        series.VolumeDimensionsPhysical = new float3(4500, 5400, 1800);
        series.GridCTFDefocus = new CubicGrid(new int3(1, 1, 5), new[] { 2.9f, 2.6f, 2.4f, 2.55f, 2.8f });
        series.GridCTFDefocusDelta = new CubicGrid(new int3(1, 1, 5), new[] { 0.04f, 0.06f, 0.05f, 0.07f, 0.03f });
        series.GridCTFDefocusAngle = new CubicGrid(new int3(1, 1, 5), new[] { 31f, 28f, 35f, 40f, 22f });
        series.GridCTFPhase = new CubicGrid(new int3(1, 1, 5), new[] { 0.1f, 0.12f, 0.15f, 0.11f, 0.09f });
        series.GridAngleZ = new CubicGrid(new int3(1, 2, 1), new[] { -4f, 6f });
        series.GridAngleX = new CubicGrid(new int3(1, 2, 1), new[] { 1.5f, -2f });
        return series;
    }

    /// <summary>ts_export_particles' Construct2DTomogramStarTiltSeriesTable.</summary>
    static Star Reference(TiltSeries tiltSeries, ProcessingOptionsTomoSubReconstruction exportOptions)
    {
        Star TiltSeriesTable = new Star(new string[]
        {
            "rlnTomoProjX",
            "rlnTomoProjY",
            "rlnTomoProjZ",
            "rlnTomoProjW",
            "rlnDefocusU",
            "rlnDefocusV",
            "rlnDefocusAngle",
            "rlnPhaseShift",
            "rlnCtfScalefactor",
            "rlnMicrographPreExposure"
        });
        List<int> UsedTilts = exportOptions.DoLimitDose ? tiltSeries.IndicesSortedDose.Take(exportOptions.NTilts).ToList() : tiltSeries.IndicesSortedDose.ToList();
        UsedTilts.Sort();
        float3[] TiltAngles = tiltSeries.GetAngleInAllTilts(tiltSeries.VolumeDimensionsPhysical * 0.5f);
        foreach (var i in UsedTilts)
        {
            Matrix3 M = Matrix3.Euler(TiltAngles[i]);
            float3 ImageCoords = tiltSeries.GetPositionsInOneTilt(coords: new[] { tiltSeries.VolumeDimensionsPhysical * 0.5f },
                                                                  tiltID: i).First();
            CTF TiltCTF = tiltSeries.GetCTFParamsForOneTilt(pixelSize: (float)exportOptions.PixelSize,
                                                            defoci: new[] { ImageCoords.Z },
                                                            coords: new[] { ImageCoords },
                                                            tiltID: i,
                                                            weighted: true).First();

            TiltSeriesTable.AddRow(new string[]
            {
                $"[{M.M11},{M.M12},{M.M13},0]",
                $"[{M.M21},{M.M22},{M.M23},0]",
                $"[{M.M31},{M.M32},{M.M33},0]",
                "[0,0,0,1]",
                ((TiltCTF.Defocus + TiltCTF.DefocusDelta / 2) * 1e4M).ToString("F1", CultureInfo.InvariantCulture),
                ((TiltCTF.Defocus - TiltCTF.DefocusDelta / 2) * 1e4M).ToString("F1", CultureInfo.InvariantCulture),
                TiltCTF.DefocusAngle.ToString("F3", CultureInfo.InvariantCulture),
                RelionParticleSeriesExport.GetPhaseShiftDegrees(TiltCTF.PhaseShift).ToString("F3", CultureInfo.InvariantCulture),
                TiltCTF.Scale.ToString("F3", CultureInfo.InvariantCulture),
                tiltSeries.Dose[i].ToString("F3", CultureInfo.InvariantCulture)
            });
        }

        return TiltSeriesTable;
    }

    static string[][] Rows(Star table) =>
        Enumerable.Range(0, table.RowCount).Select(r => table.GetColumnNames().Select(c => table.GetRowValue(r, c)).ToArray()).ToArray();

    [NativeCpuFact]
    public void TableMatchesTsExportParticlesAtTheExportVolumeCentre()
    {
        // Each side gets its own series, so the reference's volume cannot stand in for one the table failed to set.
        TiltSeries expectedSeries = Series();
        expectedSeries.VolumeDimensionsPhysical = Options.DimensionsPhysical;
        Star expected = Reference(expectedSeries, Options);

        TiltSeries series = Series();
        Assert.NotEqual(Options.DimensionsPhysical, series.VolumeDimensionsPhysical);
        Star table = ParticleSeriesStar.TomogramTiltSeriesTable(series, Options);

        Assert.Equal(Options.DimensionsPhysical, series.VolumeDimensionsPhysical);
        Assert.Equal(expected.GetColumnNames(), table.GetColumnNames());
        Assert.Equal(4, table.RowCount);
        Assert.Equal(Rows(expected), Rows(table));
        // The series' own volume gives other angles, so the comparison above depends on the table using the export volume.
        Assert.NotEqual(Rows(expected), Rows(Reference(Series(), Options)));
    }
}
