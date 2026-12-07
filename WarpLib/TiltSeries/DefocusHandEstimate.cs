using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Warp.Tools;
using ZLinq;

namespace Warp;

/// <summary>NotFlipped corresponds to AreAnglesInverted = false, Flipped to AreAnglesInverted = true.</summary>
public enum DefocusHandVerdict { Undecided, NotFlipped, Flipped }

/// <summary>
/// One used tilt's comparison for one pair of specimen points. Direction 0 pairs points along the volume's X axis, 1
/// along its Y axis. Predicted is the depth difference between the two points that Warp's geometry gives with
/// AreAnglesInverted = false, Measured is the difference the tilt movie's own defocus grid shows between their
/// projections; both are in µm of defocus.
/// </summary>
public readonly record struct DefocusHandSample(int Direction, double Predicted, double Measured);

/// <summary>
/// The samples of one tilt series. <see cref="SkippedTilts"/> counts used tilts that gave no sample (no local defocus
/// grid, or no point pair inside the image); excluded tilts are not counted. A measurement with a
/// <see cref="MissingReason"/> has no samples and contributes nothing to the fit.
/// </summary>
public sealed class DefocusHandMeasurement
{
    public IReadOnlyList<DefocusHandSample> Samples { get; }
    public int UsableTilts { get; }
    public int SkippedTilts { get; }
    public string MissingReason { get; }

    private DefocusHandMeasurement(IReadOnlyList<DefocusHandSample> samples, int usableTilts, int skippedTilts, string missingReason)
    {
        Samples = samples;
        UsableTilts = usableTilts;
        SkippedTilts = skippedTilts;
        MissingReason = missingReason;
    }

    public static DefocusHandMeasurement Missing(string reason) => new([], 0, 0, reason);

    /// <summary>Fewer than <see cref="DefocusHandEstimate.MinUsableTilts"/> usable tilts make the measurement missing.</summary>
    public static DefocusHandMeasurement FromSamples(IEnumerable<DefocusHandSample> samples, int usableTilts, int skippedTilts) =>
        usableTilts < DefocusHandEstimate.MinUsableTilts
            ? new([], usableTilts, skippedTilts,
                  $"Only {usableTilts} used tilts have a local defocus grid covering the point pairs; at least {DefocusHandEstimate.MinUsableTilts} are needed.")
            : new(samples.ToArray(), usableTilts, skippedTilts, null);

    /// <summary>
    /// For a flat specimen, defocus across a tilted image follows the depth of each specimen point. Two point pairs
    /// straddle the volume's centre along X and along Y, a quarter of the smaller detector side either side of it, so
    /// they stay inside the image at high tilt. The series needs its detector size (ImageDimensionsPhysical); its
    /// handedness and volume dimensions are changed only during the call and restored afterwards.
    /// </summary>
    /// <param name="tiltMovies">The tilt movies in the series' tilt order.</param>
    /// <param name="volumeDimensionsPhysical">The tomogram's dimensions in Å, which set the specimen's centre.</param>
    public static DefocusHandMeasurement Measure(TiltSeries series, IReadOnlyList<Movie> tiltMovies, float3 volumeDimensionsPhysical)
    {
        if (Unmeasurable(series, tiltMovies, volumeDimensionsPhysical) is { } missing)
            return missing;

        int n = series.NTilts;
        float2 image = series.ImageDimensionsPhysical;
        float offset = Math.Min(image.X, image.Y) / 4;
        float3 centre = volumeDimensionsPhysical / 2;
        float3[] ends =
        [
            centre - new float3(offset, 0, 0), centre + new float3(offset, 0, 0),
            centre - new float3(0, offset, 0), centre + new float3(0, offset, 0)
        ];
        // Block b holds end b for every tilt. GetPositionInAllTilts adds the series' defocus at the first block's
        // positions to every coordinate of the same tilt, so that term cancels in each pair's difference.
        var coords = new float3[ends.Length * n];
        for (int b = 0; b < ends.Length; b++)
            for (int t = 0; t < n; t++)
                coords[b * n + t] = ends[b];

        bool anglesInverted = series.AreAnglesInverted;
        float3 volumeDimensions = series.VolumeDimensionsPhysical;
        float3[] projected;
        try
        {
            series.AreAnglesInverted = false;
            series.VolumeDimensionsPhysical = volumeDimensionsPhysical;
            projected = series.GetPositionInAllTilts(coords);
        }
        finally
        {
            series.VolumeDimensionsPhysical = volumeDimensions;
            series.AreAnglesInverted = anglesInverted;
        }

        var samples = new List<DefocusHandSample>();
        int usable = 0, skipped = 0;
        for (int t = 0; t < n; t++)
        {
            if (!series.UseTilt[t])
                continue;

            CubicGrid grid = tiltMovies[t].GridCTFDefocus;
            bool measured = false;
            if (HasLocalDefocus(grid))
                for (int direction = 0; direction < 2; direction++)
                {
                    float3 p0 = projected[2 * direction * n + t], p1 = projected[(2 * direction + 1) * n + t];
                    var at0 = new float3(p0.X / image.X, p0.Y / image.Y, 0.5f);
                    var at1 = new float3(p1.X / image.X, p1.Y / image.Y, 0.5f);
                    if (!(InImage(at0) && InImage(at1) && float.IsFinite(p0.Z) && float.IsFinite(p1.Z)))
                        continue;

                    samples.Add(new(direction, p1.Z - p0.Z, grid.GetInterpolated(at1) - grid.GetInterpolated(at0)));
                    measured = true;
                }

            if (measured)
                usable++;
            else
                skipped++;
        }

        return FromSamples(samples, usable, skipped);
    }

    /// <summary>
    /// The missing measurement of a series that lacks what <see cref="Measure"/> needs before it evaluates any geometry
    /// (a detector size, a movie for each tilt, enough tilts), or null. Non-positive volume dimensions throw.
    /// </summary>
    public static DefocusHandMeasurement Unmeasurable(TiltSeries series, IReadOnlyList<Movie> tiltMovies, float3 volumeDimensionsPhysical)
    {
        if (!(volumeDimensionsPhysical.X > 0 && volumeDimensionsPhysical.Y > 0 && volumeDimensionsPhysical.Z > 0))
            throw new ArgumentOutOfRangeException(nameof(volumeDimensionsPhysical), "The volume dimensions must be positive.");

        int n = series.NTilts;
        float2 image = series.ImageDimensionsPhysical;
        if (!(image.X > 0 && image.Y > 0))
            return Missing("The tilt series has no detector size.");
        if (tiltMovies.Count != n)
            return Missing($"{tiltMovies.Count} tilt movies for {n} tilts.");
        if (n < DefocusHandEstimate.MinUsableTilts)
            return Missing($"The tilt series has {n} tilts; at least {DefocusHandEstimate.MinUsableTilts} are needed.");
        return null;
    }

    /// <summary>A tilt movie's defocus grid can be compared across the image: at least 2 × 2 nodes, all finite.</summary>
    public static bool HasLocalDefocus(CubicGrid grid) =>
        grid != null && grid.Dimensions.X >= 2 && grid.Dimensions.Y >= 2 && grid.Values.All(float.IsFinite);

    private static bool InImage(float3 normalized) => normalized.X >= 0 && normalized.X <= 1 && normalized.Y >= 0 && normalized.Y <= 1;
}

/// <summary>
/// One member's part of the estimate. <see cref="Slope"/> is the member's own fit, null when its samples cannot
/// determine one or the member is missing.
/// </summary>
public sealed record DefocusHandMember(double? Slope, int UsableTilts, int SkippedTilts, string MissingReason);

/// <summary>
/// The defocus handedness of a set of tilt series. <see cref="Slope"/> (k) and its standard error come from the pooled
/// fit over all usable members, both null when that fit is impossible. <see cref="AgreeingMembers"/> counts the usable
/// members whose own slope has the sign of k, null without k. <see cref="Members"/> follows the input order.
/// </summary>
public sealed record DefocusHandEstimate(DefocusHandVerdict Verdict, double? Slope, double? SlopeStandardError, int? AgreeingMembers,
                                         int UsableMembers, IReadOnlyList<DefocusHandMember> Members)
{
    public const int MinUsableTilts = 3;
    /// <summary>A slope closer to zero than this many standard errors leaves the handedness undecided.</summary>
    public const double MinSlopeSigmas = 3;

    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true, Converters = { new JsonStringEnumConverter() } };

    /// <summary>
    /// The least-squares fit measured = k · predicted + c over all usable members' samples, with one intercept per member
    /// and pair direction: an inclined specimen adds a defocus difference that depends on the direction and changes
    /// slowly with tilt. k ≈ 1 means the series are not flipped, k ≈ −1 that they are.
    /// </summary>
    public static DefocusHandEstimate Fit(IReadOnlyList<DefocusHandMeasurement> members)
    {
        var memberResults = members.Select(m => new DefocusHandMember(m.MissingReason == null ? FitSlope(Grouped(m.Samples, 0)).Slope : null,
                                                                      m.UsableTilts, m.SkippedTilts, m.MissingReason))
                                   .ToArray();
        var pooled = FitSlope(members.Select((m, i) => (Measurement: m, Index: i))
                                     .Where(m => m.Measurement.MissingReason == null)
                                     .SelectMany(m => Grouped(m.Measurement.Samples, m.Index))
                                     .ToArray());

        var verdict = pooled is { Slope: { } k, Error: { } error } && k != 0 && Math.Abs(k) >= MinSlopeSigmas * error
                          ? k > 0 ? DefocusHandVerdict.NotFlipped : DefocusHandVerdict.Flipped
                          : DefocusHandVerdict.Undecided;
        int? agreeing = pooled.Slope is { } slope
                            ? memberResults.Count(m => m.Slope is { } own && Math.Sign(own) == Math.Sign(slope))
                            : null;
        return new(verdict, pooled.Slope, pooled.Error, agreeing, memberResults.Count(m => m.MissingReason == null), memberResults);
    }

    /// <summary>
    /// Loads each tilt series and its tilt movies, reads the detector size from the first tilt's average, and fits the
    /// handedness from <paramref name="measure"/> of each series and its tilt movies. A series whose detector size cannot be
    /// read is a missing member. A relative data directory in a series' metadata is taken relative to
    /// <paramref name="relativeTo"/>, the folder the series was processed in; null keeps it as it is.
    /// </summary>
    public static DefocusHandEstimate FromSeriesFiles(IReadOnlyList<string> seriesPaths, string relativeTo, Func<TiltSeries, Movie[], DefocusHandMeasurement> measure) =>
        Fit(seriesPaths.Select(path =>
        {
            var series = new TiltSeries(path);
            if (!string.IsNullOrEmpty(series.DataDirectoryName) && relativeTo != null)
                series.DataDirectoryName = Path.GetFullPath(series.DataDirectoryName, relativeTo);
            try { series.LoadMovieSizes(); }
            catch (Exception e) { return DefocusHandMeasurement.Missing("The detector size could not be read from the first tilt's average: " + e.Message); }

            var movies = series.TiltMoviePaths.Select(m => new Movie(Path.Combine(series.DataOrProcessingDirectoryName, m))).ToArray();
            return measure(series, movies);
        }).ToArray());

    /// <summary>Atomic, so a reader never sees half a file.</summary>
    public void Save(string path)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(path));
        Directory.CreateDirectory(directory);
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporary, JsonSerializer.Serialize(this, JsonOptions));
            File.Move(temporary, path, true);
        }
        finally
        {
            if (File.Exists(temporary))
                File.Delete(temporary);
        }
    }

    public static DefocusHandEstimate Load(string path) => JsonSerializer.Deserialize<DefocusHandEstimate>(File.ReadAllText(path), JsonOptions);

    private readonly record struct GroupedSample(int Group, double Predicted, double Measured);

    private static GroupedSample[] Grouped(IEnumerable<DefocusHandSample> samples, int member) =>
        samples.Select(s => new GroupedSample(member * 2 + s.Direction, s.Predicted, s.Measured)).ToArray();

    /// <summary>
    /// Least-squares slope of measured on predicted with one intercept per group, and its standard error from the
    /// residuals. The slope is null when the predictions do not vary within any group, the error when no degree of
    /// freedom is left.
    /// </summary>
    private static (double? Slope, double? Error) FitSlope(GroupedSample[] samples)
    {
        var groups = samples.GroupBy(s => s.Group)
                            .Select(g => (Predicted: g.Average(s => s.Predicted), Measured: g.Average(s => s.Measured), Samples: g.ToArray()))
                            .ToArray();
        double sxx = 0, sxy = 0;
        foreach (var group in groups)
            foreach (var s in group.Samples)
            {
                double dx = s.Predicted - group.Predicted;
                sxx += dx * dx;
                sxy += dx * (s.Measured - group.Measured);
            }
        if (!(sxx > 0))
            return (null, null);

        double slope = sxy / sxx;
        int freedom = groups.Sum(g => g.Samples.Length) - groups.Length - 1;
        if (freedom < 1)
            return (slope, null);
        double rss = groups.Sum(g => g.Samples.Sum(s =>
        {
            double r = s.Measured - g.Measured - slope * (s.Predicted - g.Predicted);
            return r * r;
        }));
        return (slope, Math.Sqrt(rss / freedom / sxx));
    }
}
