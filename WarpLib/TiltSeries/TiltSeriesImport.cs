using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Warp.Headers;
using Warp.Tools;

namespace Warp;

/// <summary>The frame-series results a tilt movie named in an MDOC resolves to.</summary>
public class TiltMovieInfo
{
    /// <summary>Path written to the .tomostar, made relative to it there.</summary>
    public string MoviePath;

    /// <summary>The movie's aligned average; its first slice gives the tilt's intensity.</summary>
    public string AveragePath;

    /// <summary>Percentage of masked pixels; 0 or negative when the movie has no masking result.</summary>
    public decimal MaskPercentage;

    public bool? UnselectManual;

    /// <summary>
    /// The tilt was acquired, so it counts towards the dose of later tilts, but has no usable results (its movie is
    /// missing or failed); it is excluded and no average is read.
    /// </summary>
    public bool Unavailable;

    /// <summary>The movie's frame-series results, with the movie file named as in the MDOC next to the movie's XML.</summary>
    public static TiltMovieInfo FromMovie(Movie movie, string mdocMovieName) => new()
    {
        MoviePath = Path.Combine(Path.GetDirectoryName(movie.Path), mdocMovieName),
        AveragePath = movie.AveragePath,
        MaskPercentage = movie.MaskPercentage,
        UnselectManual = movie.UnselectManual
    };
}

public class TiltSeriesImportSettings
{
    /// <summary>Exposure per tilt in e-/Å².</summary>
    public float TiltExposure;

    /// <summary>Tilts with a larger absolute MDOC angle (°) are excluded.</summary>
    public double MaxTilt = 90;

    /// <summary>Tilts with a larger masked fraction (0–1) are excluded.</summary>
    public double MaxMask = 1;

    /// <summary>Fraction of the zero tilt's intensity, scaled by cos(angle), below which the outward walk stops.</summary>
    public double MinIntensity = 0;

    /// <summary>Subtract the zero tilt's angle from all angles.</summary>
    public bool AutoZero;

    /// <summary>Subtracted from all angles (°) unless <see cref="AutoZero"/> is set.</summary>
    public double? TiltOffset;

    /// <summary>A series with fewer remaining tilts fails.</summary>
    public int MinNTilts = 1;
}

public enum TiltExclusionReason
{
    Manual,
    MaxTilt,
    Mask,
    Intensity,
    Unavailable
}

public class TiltExclusion
{
    public string MdocName;

    /// <summary>Tilt angle as in the MDOC (°).</summary>
    public float TiltAngle;

    public TiltExclusionReason Reason;
}

/// <summary>One tilt of an imported series, in IMOD's angle convention.</summary>
public class TiltImportRow
{
    public string MdocName;
    public string MoviePath;

    /// <summary>MDOC angle minus the tilt offset (°).</summary>
    public float TiltAngle;

    public float AxisAngle;

    /// <summary>Exposure accumulated before this tilt (e-/Å²).</summary>
    public float Dose;

    public float AverageIntensity;
    public float MaskedFraction;
}

/// <summary>
/// Turns an MDOC and the frame-series results of its tilt movies into a .tomostar: parsing, tilt selection and writing.
/// </summary>
public static class TiltSeriesImport
{
    /// <summary>
    /// Reads the tilt entries of an MDOC. Angles are rounded to 2 decimals; every entry needs a time stamp in either
    /// dd-MMM-yy or dd-MMM-yyyy form, and ZValues must be unique. The tilt axis comes from "Tilt axis angle = X," or
    /// "TiltAxisAngle = X " lines, applying to the entries after them, unless <paramref name="overrideAxis"/> is given.
    /// </summary>
    /// <param name="log">Receives a warning whenever the MDOC states a tilt axis angle.</param>
    public static List<MdocEntry> ParseMdoc(string path, float? overrideAxis, Action<string> log = null)
    {
        float AxisAngle = 0;
        List<MdocEntry> Entries = new List<MdocEntry>();
        bool FoundTime = false;

        using (TextReader Reader = File.OpenText(path))
        {
            string Line;
            while ((Line = Reader.ReadLine()) != null)
            {
                if (overrideAxis != null)
                {
                    AxisAngle = (float)overrideAxis;
                }
                else if (Line.Contains("Tilt axis angle = "))
                {
                    string Suffix = Line.Substring(Line.IndexOf("Tilt axis angle = ") + "Tilt axis angle = ".Length);
                    Suffix = Suffix.Substring(0, Suffix.IndexOf(","));

                    AxisAngle = float.Parse(Suffix, CultureInfo.InvariantCulture);
                    log?.Invoke(AxisWarning(AxisAngle, path));
                    continue;
                }
                else if (Line.Contains("TiltAxisAngle = "))
                {
                    string Suffix = Line.Substring(Line.IndexOf("TiltAxisAngle = ") + "TiltAxisAngle = ".Length);
                    Suffix = Suffix.Substring(0, Suffix.IndexOf(" "));

                    AxisAngle = float.Parse(Suffix, CultureInfo.InvariantCulture);
                    log?.Invoke(AxisWarning(AxisAngle, path));
                    continue;
                }

                if (Line.Length < 7 || Line.Substring(1, 6) != "ZValue")
                    continue;

                MdocEntry NewEntry = new MdocEntry();

                {
                    string[] Parts = Line.Split(new[] { " = " }, StringSplitOptions.RemoveEmptyEntries);
                    if (Parts[0] == "[ZValue")
                        NewEntry.ZValue = int.Parse(Parts[1].Replace("]", ""));
                }

                // An entry's key-value lines end at the first line without " = ", usually the blank line before the
                // next entry
                while ((Line = Reader.ReadLine()) != null)
                {
                    string[] Parts = Line.Split(new[] { " = " }, StringSplitOptions.RemoveEmptyEntries);
                    if (Parts.Length < 2)
                        break;

                    if (Parts[0] == "TiltAngle")
                        NewEntry.TiltAngle = (float)Math.Round(float.Parse(Parts[1], CultureInfo.InvariantCulture), 2);
                    else if (Parts[0] == "SubFramePath")
                        NewEntry.Name = Mdoc.ExtractMovieName(Parts[1]);
                    else if (Parts[0] == "DateTime")
                    {
                        try
                        {
                            Parts[1] = Parts[1].Replace("  ", " ").Trim();

                            try
                            {
                                NewEntry.Time = DateTime.ParseExact(Parts[1], "dd-MMM-yy HH:mm:ss", CultureInfo.InvariantCulture);
                            }
                            catch
                            {
                                NewEntry.Time = DateTime.ParseExact(Parts[1], "dd-MMM-yyyy HH:mm:ss", CultureInfo.InvariantCulture);
                            }

                            FoundTime = true;
                        }
                        catch (Exception exc)
                        {
                            throw new Exception($"Incorrect time stamp: {Parts[1]}\n" + exc.Message);
                        }
                    }
                }

                // A time stamp seen in any earlier entry counts too
                if (!FoundTime)
                    throw new Exception($"No time stamp found: {NewEntry.Name}");

                if (Entries.Exists(v => v.ZValue == NewEntry.ZValue))
                    throw new Exception($"Duplicate ZValue in MDOC file: {NewEntry.ZValue}");

                NewEntry.AxisAngle = overrideAxis ?? AxisAngle;

                Entries.Add(NewEntry);
            }
        }

        return Entries;
    }

    private static string AxisWarning(float axisAngle, string path) =>
        $"Found tilt axis angle of {axisAngle} in mdoc file for {path}. Please check this value as Tomo5 mdoc files are known to provide incorrect values. You can use --override_axis to provide the correct value.";

    /// <summary>
    /// Selects the tilts to import, sorted by angle. Doses follow acquisition time over all entries: the i-th tilt
    /// acquired gets i × TiltExposure. Tilts are then excluded in this order: unavailable, manually deselected, above
    /// MaxTilt, above MaxMask. If none remain, both lists of the result describe that and no tilt is read. Otherwise the zero tilt
    /// is the brightest of the (up to) 10 tilts with the smallest absolute MDOC angle; the offset (AutoZero or
    /// TiltOffset) is applied; and the series is walked outward from the zero tilt on each side, stopping at the first
    /// tilt whose intensity is below MinIntensity × cos(angle) × zero-tilt intensity × 0.999.
    /// </summary>
    /// <param name="entries">MDOC entries, as <see cref="ParseMdoc"/> returns them; they are not modified.</param>
    /// <param name="resolveMovie">Gives the frame-series results for an MDOC movie name, or null if there are none (which
    /// fails the series); <see cref="TiltMovieInfo.Unavailable"/> results keep the tilt's dose and exclude it.</param>
    public static (List<TiltImportRow> Rows, List<TiltExclusion> Exclusions) Select(IReadOnlyList<MdocEntry> entries,
                                                                                   Func<string, TiltMovieInfo> resolveMovie,
                                                                                   TiltSeriesImportSettings settings)
    {
        List<MdocEntry> Entries = new List<MdocEntry>(entries.Count);
        Dictionary<MdocEntry, TiltMovieInfo> Movies = new();
        Dictionary<MdocEntry, float> MdocAngles = new();

        foreach (var original in entries)
        {
            TiltMovieInfo M = resolveMovie(original.Name);
            if (M == null)
                throw new Exception($"At least one of the referenced frame series could not be found: {original.Name}");
            if (!M.Unavailable && !File.Exists(M.AveragePath))
                throw new Exception($"At least one of the referenced frame series does not have an aligned average result: {original.Name}");

            MdocEntry Entry = new MdocEntry
            {
                ZValue = original.ZValue,
                Name = original.Name,
                TiltAngle = original.TiltAngle,
                AxisAngle = original.AxisAngle,
                Time = original.Time,
                MaskedFraction = M.MaskPercentage > 0 ? (float)M.MaskPercentage / 100f : 0
            };

            Entries.Add(Entry);
            Movies.Add(Entry, M);
            MdocAngles.Add(Entry, original.TiltAngle);
        }

        List<MdocEntry> SortedTime = new List<MdocEntry>(Entries);
        SortedTime.Sort((a, b) => a.Time.CompareTo(b.Time));

        for (int i = 0; i < SortedTime.Count; i++)
            SortedTime[i].Dose = i * settings.TiltExposure;

        List<MdocEntry> SortedAngle = new List<MdocEntry>(Entries);
        SortedAngle.Sort((a, b) => a.TiltAngle.CompareTo(b.TiltAngle));

        List<TiltExclusion> Exclusions = new();
        void Exclude(Predicate<MdocEntry> criterion, TiltExclusionReason reason)
        {
            foreach (var entry in SortedAngle)
                if (criterion(entry))
                    Exclusions.Add(new TiltExclusion { MdocName = entry.Name, TiltAngle = MdocAngles[entry], Reason = reason });

            SortedAngle.RemoveAll(criterion);
        }

        Exclude(v => Movies[v].Unavailable, TiltExclusionReason.Unavailable);
        Exclude(v => Movies[v].UnselectManual != null && (bool)Movies[v].UnselectManual, TiltExclusionReason.Manual);
        Exclude(v => Math.Abs(v.TiltAngle) > settings.MaxTilt + 0.05, TiltExclusionReason.MaxTilt);
        Exclude(v => v.MaskedFraction > settings.MaxMask, TiltExclusionReason.Mask);

        if (SortedAngle.Count == 0)
            return (new List<TiltImportRow>(), Exclusions);

        {
            var SortedAbsoluteAngle = new List<MdocEntry>(SortedAngle);
            SortedAbsoluteAngle.Sort((a, b) => Math.Abs(a.TiltAngle).CompareTo(Math.Abs(b.TiltAngle)));

            // The median of every 10th pixel of the average's first slice, read with the dimensions of the
            // lowest tilt's average
            MapHeader Header = MapHeader.ReadFromFile(Movies[SortedAbsoluteAngle[0]].AveragePath);
            var AverageReadBuffer = new float[Header.Dimensions.ElementsSlice()];
            var AverageSparse = new float[AverageReadBuffer.Length / 10];

            foreach (var entry in SortedAngle)
            {
                IOHelper.ReadMapFloat(Movies[entry].AveragePath, new[] { 0 }, null, new float[][] { AverageReadBuffer });

                for (int i = 0; i < AverageReadBuffer.Length / 10; i++)
                    AverageSparse[i] = AverageReadBuffer[i * 10];

                entry.AverageIntensity = MathHelper.Median(AverageSparse);
            }

            // System.Linq rather than the assembly-wide ZLinq drop-in, for its handling of NaN intensities
            float MaxAverage = System.Linq.Enumerable.Max(Helper.ArrayOfFunction(i => SortedAbsoluteAngle[i].AverageIntensity,
                                                                                Math.Min(10, SortedAbsoluteAngle.Count)));
            MdocEntry ZeroAngleEntry = System.Linq.Enumerable.First(SortedAbsoluteAngle, e => e.AverageIntensity == MaxAverage);
            int ZeroAngleId = SortedAngle.IndexOf(ZeroAngleEntry);
            float ActualZeroAngle = ZeroAngleEntry.TiltAngle;

            foreach (var entry in SortedAngle)
            {
                if (settings.AutoZero)
                    entry.TiltAngle -= ActualZeroAngle;
                else if (settings.TiltOffset != null)
                    entry.TiltAngle -= (float)settings.TiltOffset;
            }

            int LowestAngleId = ZeroAngleId;
            int HighestAngleId = ZeroAngleId;

            bool[] Passed = SortedAngle.ConvertAll(e => e.AverageIntensity >= settings.MinIntensity * MathF.Cos(e.TiltAngle * Helper.ToRad) * MaxAverage * 0.999f).ToArray();
            for (int i = ZeroAngleId - 1; i >= 0; i--)
            {
                if (!Passed[i])
                    break;
                LowestAngleId = i;
            }

            for (int i = ZeroAngleId + 1; i < SortedAngle.Count; i++)
            {
                if (!Passed[i])
                    break;
                HighestAngleId = i;
            }

            for (int i = 0; i < SortedAngle.Count; i++)
                if (i < LowestAngleId || i > HighestAngleId)
                    Exclusions.Add(new TiltExclusion { MdocName = SortedAngle[i].Name, TiltAngle = MdocAngles[SortedAngle[i]], Reason = TiltExclusionReason.Intensity });

            SortedAngle = SortedAngle.GetRange(LowestAngleId, HighestAngleId - LowestAngleId + 1);
        }

        if (SortedAngle.Count < settings.MinNTilts)
            throw new Exception($"Too few tilts remain: {SortedAngle.Count}");

        List<TiltImportRow> Rows = SortedAngle.ConvertAll(e => new TiltImportRow
        {
            MdocName = e.Name,
            MoviePath = Movies[e].MoviePath,
            TiltAngle = e.TiltAngle,
            AxisAngle = e.AxisAngle,
            Dose = e.Dose,
            AverageIntensity = e.AverageIntensity,
            MaskedFraction = e.MaskedFraction
        });

        return (Rows, Exclusions);
    }

    /// <summary>
    /// Writes a .tomostar with movie paths relative to it. Angles are negated unless <paramref name="dontInvert"/> is
    /// set, which flips the geometric handedness relative to IMOD's convention.
    /// </summary>
    public static void WriteTomostar(string path, IEnumerable<TiltImportRow> rows, bool dontInvert)
    {
        Star Table = new Star(new[]
        {
            "wrpMovieName",
            "wrpAngleTilt",
            "wrpAxisAngle",
            "wrpDose",
            "wrpAverageIntensity",
            "wrpMaskedFraction"
        });

        foreach (var row in rows)
            Table.AddRow(new string[]
            {
                Helper.MakePathRelativeTo(row.MoviePath, path),
                (row.TiltAngle * (dontInvert ? 1 : -1)).ToString("F2", CultureInfo.InvariantCulture),
                row.AxisAngle.ToString("F3", CultureInfo.InvariantCulture),
                row.Dose.ToString(CultureInfo.InvariantCulture),
                row.AverageIntensity.ToString("F3", CultureInfo.InvariantCulture),
                row.MaskedFraction.ToString("F3", CultureInfo.InvariantCulture)
            });

        Table.Save(path);
    }

    /// <summary>The .tomostar name for an MDOC: x.mdoc and x.mrc.mdoc both give x.tomostar.</summary>
    public static string TomostarName(string mdocPath) => Path.GetFileNameWithoutExtension(mdocPath.Replace(".mrc.mdoc", ".mdoc")) + ".tomostar";
}
