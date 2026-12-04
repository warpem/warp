using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using ZLinq;
using Warp.Tools;

namespace Warp;

/// <summary>The tables one tilt series contributes to a RELION 2D particle-series export.</summary>
public sealed record ParticleSeriesTables(string RootName, Star Particles, Star Optics, Star TomogramGeneral, Star TomogramTiltSeries);

/// <summary>
/// STAR tables for particles exported from tilt series: RELION subtomograms (3D) and RELION 5 particle series (2D),
/// and the files that combine them.
/// </summary>
public static class ParticleSeriesStar
{
    /// <summary>
    /// One row per exported subtomogram. Positions are in Å and are written at <paramref name="outputPixelSize"/>.
    /// Image paths are made relative to <paramref name="pathsRelativeToFolder"/>. Additional columns are appended
    /// unless the table already has a column of that name.
    /// </summary>
    public static Star SubvolumeTable(TiltSeries series,
                                      float3[] positionsAngstrom,
                                      float3[] angles,
                                      bool includeAngles,
                                      float outputPixelSize,
                                      string pathsRelativeToFolder,
                                      IReadOnlyDictionary<string, string[]> additionalColumns)
    {
        int nParticles = positionsAngstrom.Length;
        string[] particleCoordinateX = new string[nParticles];
        string[] particleCoordinateY = new string[nParticles];
        string[] particleCoordinateZ = new string[nParticles];
        string[] particleAngleRot = new string[nParticles];
        string[] particleAngleTilt = new string[nParticles];
        string[] particleAnglePsi = new string[nParticles];
        string[] tsIdentifier = new string[nParticles];
        string[] particleMagnification = new string[nParticles];
        string[] particleDetectorPixelSize = new string[nParticles];
        string[] particleResolutionEstimate = new string[nParticles];
        string[] particleImageFilePaths = new string[nParticles];
        string[] particleCtfFilePaths = new string[nParticles];
        string[] particlePixelSize = new string[nParticles];
        string[] particleCtfVoltage = new string[nParticles];
        string[] particleCtfSphericalAberration = new string[nParticles];

        for (int i = 0; i < nParticles; i++)
        {
            particleCoordinateX[i] = FormattableString.Invariant($"{positionsAngstrom[i].X / outputPixelSize:F3}");
            particleCoordinateY[i] = FormattableString.Invariant($"{positionsAngstrom[i].Y / outputPixelSize:F3}");
            particleCoordinateZ[i] = FormattableString.Invariant($"{positionsAngstrom[i].Z / outputPixelSize:F3}");
            particleAngleRot[i] = FormattableString.Invariant($"{angles[i].X}");
            particleAngleTilt[i] = FormattableString.Invariant($"{angles[i].Y}");
            particleAnglePsi[i] = FormattableString.Invariant($"{angles[i].Z}");
            tsIdentifier[i] = series.Name;
            particleMagnification[i] = "10000.0";
            particleDetectorPixelSize[i] = FormattableString.Invariant($"{outputPixelSize:F5}");
            particleResolutionEstimate[i] = FormattableString.Invariant($"{series.CTFResolutionEstimate}");

            string imagePath = Path.Combine(series.SubtomoDir, $"{series.RootName}_{i:D7}_{outputPixelSize:F2}A.mrc");
            particleImageFilePaths[i] = Helper.MakePathRelativeTo(imagePath, pathsRelativeToFolder).Replace("\\", "/");
            string ctfPath = Path.Combine(series.SubtomoDir, $"{series.RootName}_{i:D7}_ctf_{outputPixelSize:F2}A.mrc");
            particleCtfFilePaths[i] = Helper.MakePathRelativeTo(ctfPath, pathsRelativeToFolder);

            particlePixelSize[i] = FormattableString.Invariant($"{outputPixelSize:F5}");
            particleCtfVoltage[i] = FormattableString.Invariant($"{series.CTF.Voltage:F3}");
            particleCtfSphericalAberration[i] = FormattableString.Invariant($"{series.CTF.Cs:F3}");
        }

        Star table = new Star(new[]
                              {
                                  particleCoordinateX,
                                  particleCoordinateY,
                                  particleCoordinateZ,
                                  particleAngleRot,
                                  particleAngleTilt,
                                  particleAnglePsi,
                                  tsIdentifier,
                                  particleMagnification,
                                  particleDetectorPixelSize,
                                  particleResolutionEstimate,
                                  particleImageFilePaths,
                                  particleCtfFilePaths,
                                  particlePixelSize,
                                  particleCtfVoltage,
                                  particleCtfSphericalAberration,
                              },
                              "rlnCoordinateX",
                              "rlnCoordinateY",
                              "rlnCoordinateZ",
                              "rlnAngleRot",
                              "rlnAngleTilt",
                              "rlnAnglePsi",
                              "rlnMicrographName",
                              "rlnMagnification",
                              "rlnDetectorPixelSize",
                              "rlnCtfMaxResolution",
                              "rlnImageName",
                              "rlnCtfImage",
                              "rlnPixelSize",
                              "rlnVoltage",
                              "rlnSphericalAberration");

        if (!includeAngles)
        {
            table.RemoveColumn("rlnAngleRot");
            table.RemoveColumn("rlnAngleTilt");
            table.RemoveColumn("rlnAnglePsi");
        }

        AddMissingColumns(table, additionalColumns);

        return table;
    }

    /// <summary>
    /// The particle table the particle-series export wrote for one series, assigned to
    /// <paramref name="opticsGroup"/>. Additional columns are appended unless the table already has a column of that
    /// name; rlnCtfDataAreCtfPremultiplied, if present, records whether the images are premultiplied.
    /// </summary>
    public static Star ParticleTable(string seriesTablePath,
                                     ProcessingOptionsTomoSubReconstruction options,
                                     int opticsGroup,
                                     IReadOnlyDictionary<string, string[]> additionalColumns)
    {
        Star table = new Star(seriesTablePath);
        table.ModifyAllValuesInColumn("rlnOpticsGroup", v => $"{opticsGroup}");

        AddMissingColumns(table, additionalColumns);

        if (table.HasColumn("rlnCtfDataAreCtfPremultiplied"))
            table.ModifyAllValuesInColumn("rlnCtfDataAreCtfPremultiplied", v => options.DontPremultiply ? "0" : "1");

        return table;
    }

    /// <summary>The optics group of one series.</summary>
    public static Star OpticsTable(TiltSeries series, ProcessingOptionsTomoSubReconstruction options, int opticsGroup)
    {
        // The exported particle stacks define a virtual tomogram sampled at the particle pixel size. This keeps
        // rlnCoordinateX/Y/Z in particle pixels while giving RELION the correct physical scale for its per-particle
        // depth-defocus calculation.
        float particlePixelSize = (float)options.PixelSize * (float)options.DownsampleFactor;

        return new Star(new[]
                        {
                            new[] { $"{opticsGroup}" },
                            new[] { $"opticsGroup{opticsGroup}" },
                            new[] { FormattableString.Invariant($"{series.CTF.Cs:F3}") },
                            new[] { FormattableString.Invariant($"{series.CTF.Voltage:F3}") },
                            new[] { FormattableString.Invariant($"{particlePixelSize:F5}") },
                            new[] { options.DontPremultiply ? "0" : "1" },
                            new[] { "2" },
                            new[] { "1.00000" },
                            new[] { FormattableString.Invariant($"{particlePixelSize:F5}") },
                            new[] { FormattableString.Invariant($"{options.BoxSize}") },
                            new[] { FormattableString.Invariant($"{series.CTF.Amplitude:F3}") },
                        },
                        "rlnOpticsGroup",
                        "rlnOpticsGroupName",
                        "rlnSphericalAberration",
                        "rlnVoltage",
                        "rlnTomoTiltSeriesPixelSize",
                        "rlnCtfDataAreCtfPremultiplied",
                        "rlnImageDimensionality",
                        "rlnTomoSubtomogramBinning",
                        "rlnImagePixelSize",
                        "rlnImageSize",
                        "rlnAmplitudeContrast");
    }

    /// <summary>
    /// The series' row of the tomograms table. The virtual tomogram covers <paramref name="options"/>' physical
    /// volume at the particle pixel size. The fractional dose is the dose step between the two lowest-dose tilts, or
    /// the dose of the only tilt.
    /// </summary>
    public static Star TomogramGeneralTable(TiltSeries series, ProcessingOptionsTomoSubReconstruction options, int opticsGroup)
    {
        Star table = new Star(new[]
        {
            "rlnTomoName",
            "rlnTomoTiltSeriesName",
            "rlnTomoFrameCount",
            "rlnTomoSizeX",
            "rlnTomoSizeY",
            "rlnTomoSizeZ",
            "rlnTomoHand",
            "rlnOpticsGroupName",
            "rlnTomoTiltSeriesPixelSize",
            "rlnVoltage",
            "rlnSphericalAberration",
            "rlnAmplitudeContrast",
            "rlnTomoImportFractionalDose"
        });

        List<int> usedTilts = UsedTilts(series, options);
        float tiltDose = usedTilts.Count > 1 ?
                             series.Dose[usedTilts[1]] - series.Dose[usedTilts[0]] :
                             series.Dose[usedTilts[0]];

        float particlePixelSize = (float)options.BinnedPixelSizeMean;
        int3 virtualTomogramDimensions = RelionParticleSeriesExport.GetVirtualTomogramDimensions(options.DimensionsPhysical,
                                                                                                particlePixelSize);

        table.AddRow(new[]
        {
            series.RootName + ".tomostar",
            "dummy.mrc",
            usedTilts.Count.ToString(),
            virtualTomogramDimensions.X.ToString(CultureInfo.InvariantCulture),
            virtualTomogramDimensions.Y.ToString(CultureInfo.InvariantCulture),
            virtualTomogramDimensions.Z.ToString(CultureInfo.InvariantCulture),
            RelionParticleSeriesExport.GetRelionHand(series.AreAnglesInverted).ToString("F1", CultureInfo.InvariantCulture),
            $"opticsGroup{opticsGroup}",
            particlePixelSize.ToString("F5", CultureInfo.InvariantCulture),
            series.CTF.Voltage.ToString("F3", CultureInfo.InvariantCulture),
            series.CTF.Cs.ToString("F3", CultureInfo.InvariantCulture),
            series.CTF.Amplitude.ToString("F3", CultureInfo.InvariantCulture),
            tiltDose.ToString("F3", CultureInfo.InvariantCulture)
        });

        return table;
    }

    /// <summary>
    /// The series' per-tilt projection and CTF table, in tilt order, evaluated at the centre of the export volume.
    /// Sets <see cref="TiltSeries.VolumeDimensionsPhysical"/> to that volume, as the particle-series export does.
    /// </summary>
    public static Star TomogramTiltSeriesTable(TiltSeries series, ProcessingOptionsTomoSubReconstruction options)
    {
        Star table = new Star(new[]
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

        series.VolumeDimensionsPhysical = options.DimensionsPhysical;

        List<int> usedTilts = UsedTilts(series, options);
        usedTilts.Sort();
        float3 center = series.VolumeDimensionsPhysical * 0.5f;
        float3[] tiltAngles = series.GetAngleInAllTilts(center);
        foreach (var i in usedTilts)
        {
            Matrix3 m = Matrix3.Euler(tiltAngles[i]);
            float3 imageCoords = series.GetPositionsInOneTilt(coords: new[] { center }, tiltID: i).First();
            CTF tiltCTF = series.GetCTFParamsForOneTilt(pixelSize: (float)options.PixelSize,
                                                        defoci: new[] { imageCoords.Z },
                                                        coords: new[] { imageCoords },
                                                        tiltID: i,
                                                        weighted: true).First();

            table.AddRow(new[]
            {
                $"[{m.M11},{m.M12},{m.M13},0]",
                $"[{m.M21},{m.M22},{m.M23},0]",
                $"[{m.M31},{m.M32},{m.M33},0]",
                "[0,0,0,1]",
                ((tiltCTF.Defocus + tiltCTF.DefocusDelta / 2) * 1e4M).ToString("F1", CultureInfo.InvariantCulture),
                ((tiltCTF.Defocus - tiltCTF.DefocusDelta / 2) * 1e4M).ToString("F1", CultureInfo.InvariantCulture),
                tiltCTF.DefocusAngle.ToString("F3", CultureInfo.InvariantCulture),
                RelionParticleSeriesExport.GetPhaseShiftDegrees(tiltCTF.PhaseShift).ToString("F3", CultureInfo.InvariantCulture),
                tiltCTF.Scale.ToString("F3", CultureInfo.InvariantCulture),
                series.Dose[i].ToString("F3", CultureInfo.InvariantCulture)
            });
        }

        return table;
    }

    /// <summary>
    /// Writes the 2D export: the particles STAR at <paramref name="particleStarPath"/> (general, optics and particles
    /// blocks), &lt;name&gt;_tomograms.star, &lt;name&gt;_optimisation_set.star and the dummy tilt series RELION
    /// expects. Particles visible in no tilt, or missing from more than <paramref name="maxMissingTilts"/> tilts, are
    /// left out. File references are made relative to <paramref name="pathsRelativeTo"/>, a folder or a file in it.
    /// </summary>
    public static void Write2D(IReadOnlyCollection<ParticleSeriesTables> series,
                               string particleStarPath,
                               int maxMissingTilts,
                               string pathsRelativeTo)
    {
        string particleStarDirectory = PrepareOutputDirectory(particleStarPath, series.Count);

        Star table2DMode = new StarParameters(new[] { "rlnTomoSubTomosAre2DStacks" }, new[] { "1" });
        Star tableOptics = new Star(series.Select(s => s.Optics).ToArray());
        Star tableParticles = new Star(series.Select(s => s.Particles).ToArray());

        int nParticlesBeforeFiltering = tableParticles.RowCount;
        tableParticles.RemoveRowsWhere(columnName: "rlnTomoVisibleFrames",
                                       match: s => !Visible(s, maxMissingTilts));
        if (Helper.IsDebug)
            Console.WriteLine($"{nParticlesBeforeFiltering} -> {tableParticles.RowCount} particles after removing particles not visible in more than {maxMissingTilts} tilt images");

        Star.SaveMultitable(particleStarPath, new Dictionary<string, Star>
        {
            { "general", table2DMode },
            { "optics", tableOptics },
            { "particles", tableParticles }
        });

        Star tomogramsGlobal = new Star(series.Select(s => s.TomogramGeneral).ToArray());
        string dummyTiltSeriesPath = Helper.PathCombine(particleStarDirectory, "dummy_tiltseries.mrc");
        using (var dummyTiltSeries = new Image(new int3(2, 2, 2)))
            dummyTiltSeries.WriteMRC16b(dummyTiltSeriesPath);
        tomogramsGlobal.ModifyAllValuesInColumn(columnName: "rlnTomoTiltSeriesName",
                                                f: v => Helper.MakePathRelativeTo(dummyTiltSeriesPath, pathsRelativeTo));

        var tomogramTables = new Dictionary<string, Star> { { "global", tomogramsGlobal } };
        foreach (var s in series)
            tomogramTables.Add(s.RootName + ".tomostar", s.TomogramTiltSeries);

        string tomogramsStarPath = Path.Combine(Helper.PathToFolder(particleStarPath),
                                                Helper.PathToName(particleStarPath) + "_tomograms.star");
        Star.SaveMultitable(tomogramsStarPath, tomogramTables);

        string particleFile = Helper.MakePathRelativeTo(particleStarPath, pathsRelativeTo);
        string tomogramsFile = Helper.MakePathRelativeTo(tomogramsStarPath, pathsRelativeTo);
        string optimisationSetPath = Path.Combine(particleStarDirectory,
                                                  Helper.PathToName(particleStarPath) + "_optimisation_set.star");
        File.WriteAllText(optimisationSetPath,
                          "data_\n" +
                          "\n" +
                          $"_rlnTomoParticlesFile   {particleFile}\n" +
                          $"_rlnTomoTomogramsFile   {tomogramsFile}\n");
    }

    /// <summary>
    /// Whether a 2D particle with this rlnTomoVisibleFrames value ("[1,0,1,...]") is exported: visible in at least one
    /// tilt and missing from at most <paramref name="maxMissingTilts"/>.
    /// </summary>
    public static bool Visible(string visibleFrames, int maxMissingTilts)
    {
        int[] visibility = visibleFrames.Trim('[', ']').Split(',').Select(int.Parse).ToArray();
        int nVisible = visibility.Count(value => value != 0);
        int nMissing = visibility.Length - nVisible;
        return nVisible > 0 && nMissing <= maxMissingTilts;
    }

    /// <summary>Writes the 3D export: all series' subvolume tables combined into one STAR file.</summary>
    public static void Write3D(IReadOnlyCollection<Star> tables, string particleStarPath)
    {
        PrepareOutputDirectory(particleStarPath, tables.Count);
        new Star(tables.ToArray()).Save(particleStarPath);
    }

    static string PrepareOutputDirectory(string particleStarPath, int nSeries)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(particleStarPath));
        Directory.CreateDirectory(directory);

        if (nSeries == 0)
            throw new InvalidOperationException("No particles to write out. Check that rlnMicrographName entries match tomostar file for each tilt series.");

        return directory;
    }

    static List<int> UsedTilts(TiltSeries series, ProcessingOptionsTomoSubReconstruction options) =>
        options.DoLimitDose ? series.IndicesSortedDose.Take(options.NTilts).ToList() : series.IndicesSortedDose.ToList();

    static void AddMissingColumns(Star table, IReadOnlyDictionary<string, string[]> columns)
    {
        if (columns != null)
            foreach (var pair in columns)
                if (!table.HasColumn(pair.Key))
                    table.AddColumn(pair.Key, pair.Value);
    }
}
