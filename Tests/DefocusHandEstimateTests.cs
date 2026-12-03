using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Warp;
using Warp.Tools;
using Warp.Workers;
using Xunit;

namespace Tests;

/// <summary>
/// The pooled handedness fit on given samples, and the measurement on synthetic tilt series whose tilt movies carry the
/// 2×2 defocus grid a flat specimen produces through Warp's geometry with a chosen handedness.
/// </summary>
public sealed class DefocusHandEstimateTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "defocus hand " + Guid.NewGuid().ToString("N"));
    int seriesCount;

    public DefocusHandEstimateTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    static readonly float[] TiltAngles = Enumerable.Range(0, 31).Select(i => -60f + 4 * i).ToArray();

    #region Fit

    /// <summary>
    /// Samples for every tilt and both directions. The directions' predictions have different means, as a levelled
    /// specimen gives, so an intercept shared between directions would bias the slope.
    /// </summary>
    static DefocusHandMeasurement Samples(Func<int, int, double, double> measured, int tilts = 31, int skipped = 0) =>
        DefocusHandMeasurement.FromSamples(
            Enumerable.Range(0, tilts).SelectMany(t => new[] { 0, 1 }.Select(d =>
            {
                double angle = TiltAngles[t] * Math.PI / 180;
                double predicted = d == 0 ? 0.12 * Math.Sin(angle) : 0.05 * Math.Sin(angle) + 0.04;
                return new DefocusHandSample(d, predicted, measured(t, d, predicted));
            })),
            tilts, skipped);

    [Fact]
    public void ExactDataGiveTheSignOfTheSlopeDespiteOffsetsPerMemberAndDirection()
    {
        foreach (int sign in new[] { 1, -1 })
        {
            var members = Enumerable.Range(0, 3).Select(m => Samples((t, d, p) => sign * p + 0.3 * (m + 1) * (d == 0 ? 1 : -0.7))).ToArray();
            var estimate = DefocusHandEstimate.Fit(members);

            Assert.Equal(sign > 0 ? DefocusHandVerdict.NotFlipped : DefocusHandVerdict.Flipped, estimate.Verdict);
            Assert.Equal(sign, estimate.Slope!.Value, 9);
            Assert.True(estimate.SlopeStandardError < 1e-9);
            Assert.Equal(3, estimate.AgreeingMembers);
            Assert.Equal(3, estimate.UsableMembers);
            Assert.All(estimate.Members, m => Assert.Equal(sign, m.Slope!.Value, 9));
        }
    }

    [Fact]
    public void NoiseWithoutADefocusGradientIsUndecided()
    {
        var random = new Random(2024);
        var estimate = DefocusHandEstimate.Fit(Enumerable.Range(0, 5).Select(_ => Samples((t, d, p) => 0.05 * Gaussian(random))).ToArray());

        Assert.Equal(DefocusHandVerdict.Undecided, estimate.Verdict);
        Assert.NotNull(estimate.Slope);
        Assert.True(Math.Abs(estimate.Slope!.Value) < DefocusHandEstimate.MinSlopeSigmas * estimate.SlopeStandardError!.Value);
        Assert.Equal(5, estimate.UsableMembers);
    }

    [Fact]
    public void MissingMembersAreListedButLeftOutOfTheFit()
    {
        // The member with too few tilts carries the opposite hand; it would pull k away from 1 if it entered the fit.
        var estimate = DefocusHandEstimate.Fit(
        [
            Samples((t, d, p) => p),
            DefocusHandMeasurement.Missing("The detector size could not be read."),
            Samples((t, d, p) => -p, tilts: 2, skipped: 29),
            Samples((t, d, p) => p + 0.1, skipped: 4)
        ]);

        Assert.Equal(DefocusHandVerdict.NotFlipped, estimate.Verdict);
        Assert.Equal(1, estimate.Slope!.Value, 9);
        Assert.Equal(2, estimate.UsableMembers);
        Assert.Equal(2, estimate.AgreeingMembers);

        Assert.Equal(new DefocusHandMember(null, 0, 0, "The detector size could not be read."), estimate.Members[1]);
        var tooFew = estimate.Members[2];
        Assert.Null(tooFew.Slope);
        Assert.Equal((2, 29), (tooFew.UsableTilts, tooFew.SkippedTilts));
        Assert.Equal("Only 2 used tilts have a local defocus grid covering the point pairs; at least 3 are needed.", tooFew.MissingReason);
        Assert.Equal((31, 4), (estimate.Members[3].UsableTilts, estimate.Members[3].SkippedTilts));
        Assert.Null(estimate.Members[3].MissingReason);
    }

    [Fact]
    public void WithoutUsableMembersTheHandIsUndecidedAndHasNoSlope()
    {
        foreach (var members in new[] { new[] { DefocusHandMeasurement.Missing("No tilts."), Samples((t, d, p) => p, tilts: 1) },
                                        Array.Empty<DefocusHandMeasurement>() })
        {
            var estimate = DefocusHandEstimate.Fit(members);
            Assert.Equal(DefocusHandVerdict.Undecided, estimate.Verdict);
            Assert.Null(estimate.Slope);
            Assert.Null(estimate.SlopeStandardError);
            Assert.Null(estimate.AgreeingMembers);
            Assert.Equal(0, estimate.UsableMembers);
            Assert.Equal(members.Length, estimate.Members.Count);
        }
    }

    [Fact]
    public void SavedEstimatesReadBackWithTheVerdictSpelledOut()
    {
        var estimate = DefocusHandEstimate.Fit([Samples((t, d, p) => -p + 0.01 * Math.Sin(7 * t + d)), DefocusHandMeasurement.Missing("No tilts.")]);
        string path = Path.Combine(root, "estimates", "hand.json");
        estimate.Save(path);

        Assert.Contains("\"Verdict\": \"Flipped\"", File.ReadAllText(path));
        Assert.Equal([path], Directory.GetFiles(Path.GetDirectoryName(path)!));
        var loaded = DefocusHandEstimate.Load(path);
        Assert.Equal((estimate.Verdict, estimate.Slope, estimate.SlopeStandardError, estimate.AgreeingMembers, estimate.UsableMembers),
                     (loaded.Verdict, loaded.Slope, loaded.SlopeStandardError, loaded.AgreeingMembers, loaded.UsableMembers));
        Assert.Equal(estimate.Members, loaded.Members);
    }

    [Fact]
    public void TheWorkerCommandCarriesItsInputsThroughSerialization()
    {
        var command = JsonSerializer.Deserialize<NamedSerializableObject>(JsonSerializer.Serialize(
            WorkerCommands.EstimateDefocusHand(["a.tomostar", "b.tomostar"], new float3(6400, 6000, 2400), "hand.json")));

        Assert.Equal(WorkerCommandNames.EstimateDefocusHand, command.Name);
        Assert.Equal(new[] { "a.tomostar", "b.tomostar" }, (string[])command.Content[0]);
        Assert.Equal(new float3(6400, 6000, 2400), (float3)command.Content[1]);
        Assert.Equal("hand.json", command.Content[2]);
    }

    #endregion

    #region Measurement through Warp's geometry

    static readonly float3 Volume = new(6400, 6000, 2400);
    static readonly float2 Detector = new float2(4096, 2880) * 1.7f;
    static readonly float3 VolumeSentinel = new(1, 2, 3);

    /// <summary>A series with a slightly varying tilt axis near 77°, tilt axis offsets and levelling angles.</summary>
    (TiltSeries Series, Movie[] Movies) Series(int seed, float axis = 77, bool offsetsAndLevels = true, float2? detector = null)
    {
        string name = $"ts{seriesCount++}";
        string path = Path.Combine(root, name + ".tomostar");
        new Star(new[]
        {
            TiltAngles.Select((a, t) => $"frames/{name}_{t}.tif").ToArray(),
            TiltAngles.Select(a => a.ToString("F2", CultureInfo.InvariantCulture)).ToArray(),
            TiltAngles.Select(a => axis.ToString("F3", CultureInfo.InvariantCulture)).ToArray(),
            TiltAngles.Select(a => (0.75f * Math.Abs(a) + (a < 0 ? 1.5f : 0)).ToString("F2", CultureInfo.InvariantCulture)).ToArray()
        }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);

        var series = new TiltSeries(path);
        int n = series.NTilts;
        if (offsetsAndLevels)
        {
            series.TiltAxisAngles = Enumerable.Range(0, n).Select(t => axis + 0.3f * MathF.Sin(t + seed)).ToArray();
            series.TiltAxisOffsetX = Enumerable.Range(0, n).Select(t => 60 * MathF.Sin(0.7f * t + seed)).ToArray();
            series.TiltAxisOffsetY = Enumerable.Range(0, n).Select(t => -45 * MathF.Cos(0.4f * t - seed)).ToArray();
            series.LevelAngleX = 1.5f;
            series.LevelAngleY = -2;
        }
        series.ImageDimensionsPhysical = detector ?? Detector;
        series.GridCTFDefocus = new CubicGrid(new int3(1, 1, n));
        var movies = Enumerable.Range(0, n).Select(t => new Movie(Path.Combine(root, "frames", $"{name}_{t}.tif"))).ToArray();
        return (series, movies);
    }

    /// <summary>
    /// Gives each tilt movie the 2×2 defocus grid of a flat specimen through the volume centre, inclined by the slopes
    /// (Å of height per Å), as Warp's geometry with the given handedness projects it. The projection of a plane is affine,
    /// so the grid's bilinear interpolation reproduces it everywhere. The series is then left with an inverted
    /// handedness flag, a placeholder volume and a spatially varying series defocus, none of which the measurement may use.
    /// </summary>
    static void SynthesizeDefocus(TiltSeries series, Movie[] movies, bool inverted, float3 volume, float slopeX = 0, float slopeY = 0)
    {
        series.AreAnglesInverted = inverted;
        series.VolumeDimensionsPhysical = volume;
        const float step = 1000;
        float3 centre = volume / 2;
        float3[] origin = series.GetPositionInAllTilts(centre);
        float3[] alongX = series.GetPositionInAllTilts(centre + new float3(step, 0, slopeX * step));
        float3[] alongY = series.GetPositionInAllTilts(centre + new float3(0, step, slopeY * step));
        float2 image = series.ImageDimensionsPhysical;

        for (int t = 0; t < series.NTilts; t++)
        {
            float3 dx = (alongX[t] - origin[t]) / step, dy = (alongY[t] - origin[t]) / step;
            var values = new float[4];
            for (int j = 0; j < 2; j++)
                for (int i = 0; i < 2; i++)
                {
                    double x = i * image.X - origin[t].X, y = j * image.Y - origin[t].Y;
                    double det = dx.X * dy.Y - dy.X * dx.Y;
                    double s = (x * dy.Y - dy.X * y) / det, r = (dx.X * y - x * dx.Y) / det;
                    values[j * 2 + i] = (float)(3.2 + 0.02 * t + origin[t].Z + s * dx.Z + r * dy.Z);
                }
            movies[t].GridCTFDefocus = new CubicGrid(new int3(2, 2, 1), values);
        }

        series.AreAnglesInverted = !inverted;
        series.VolumeDimensionsPhysical = VolumeSentinel;
        series.GridCTFDefocus = new CubicGrid(new int3(2, 2, series.NTilts),
                                              Enumerable.Range(0, 4 * series.NTilts).Select(i => 2.5f + 0.4f * MathF.Sin(i)).ToArray());
    }

    [NativeCpuFact]
    public void SynthesizedDefocusFollowsTheTiltedSpecimen()
    {
        // Independent of Warp's code: across the tilt axis a flat specimen's depth changes by tan θ per Å of image, in a
        // sense that one handedness flips; along the axis it does not change. Warp's axis angle runs counter-clockwise
        // from image Y, so the axis points along (−sin α, cos α).
        var senses = new List<int>();
        foreach (bool inverted in new[] { false, true })
        {
            var (series, movies) = Series(0, offsetsAndLevels: false);
            SynthesizeDefocus(series, movies, inverted, Volume);
            int? sense = null;
            for (int t = 0; t < series.NTilts; t++)
            {
                if (Math.Abs(TiltAngles[t]) < 20)
                    continue;
                float[] v = movies[t].GridCTFDefocus.Values;
                double gx = (v[1] - v[0]) / Detector.X, gy = (v[2] - v[0]) / Detector.Y;
                double alpha = series.TiltAxisAngles[t] * Math.PI / 180;
                double across = gx * Math.Cos(alpha) + gy * Math.Sin(alpha), along = -gx * Math.Sin(alpha) + gy * Math.Cos(alpha);
                double tan = 1e-4 * Math.Tan(TiltAngles[t] * Math.PI / 180);

                Assert.True(Math.Abs(along) < 1e-3 * Math.Abs(tan), $"tilt {t}: {along} along the axis");
                Assert.Equal(1, Math.Abs(across / tan), 2);
                sense ??= Math.Sign(across / tan);
                Assert.Equal(sense, Math.Sign(across / tan));
            }
            senses.Add(sense!.Value);
        }
        Assert.Equal(-senses[0], senses[1]);
    }

    [NativeCpuFact]
    public void RecoversEitherHandednessThroughWarpsGeometry()
    {
        foreach (bool inverted in new[] { false, true })
        {
            var members = Enumerable.Range(0, 5).Select(seed =>
            {
                var (series, movies) = Series(seed);
                SynthesizeDefocus(series, movies, inverted, Volume);
                return DefocusHandMeasurement.Measure(series, movies, Volume);
            }).ToArray();
            var estimate = DefocusHandEstimate.Fit(members);

            Assert.Equal(inverted ? DefocusHandVerdict.Flipped : DefocusHandVerdict.NotFlipped, estimate.Verdict);
            Assert.Equal(inverted ? -1 : 1, estimate.Slope!.Value, 2);
            Assert.True(estimate.SlopeStandardError < 0.01);
            Assert.Equal(5, estimate.AgreeingMembers);
            Assert.All(estimate.Members, m => Assert.Equal((31, 0, (string)null), (m.UsableTilts, m.SkippedTilts, m.MissingReason)));
        }
    }

    [NativeCpuFact]
    public void AnInclinedSpecimenKeepsTheSlopeNearOne()
    {
        var members = Enumerable.Range(0, 5).Select(seed =>
        {
            var (series, movies) = Series(seed);
            SynthesizeDefocus(series, movies, false, Volume, 0.05f * (seed - 2), -0.03f);
            return DefocusHandMeasurement.Measure(series, movies, Volume);
        }).ToArray();
        var estimate = DefocusHandEstimate.Fit(members);

        Assert.Equal(DefocusHandVerdict.NotFlipped, estimate.Verdict);
        Assert.Equal(1, estimate.Slope!.Value, 1);
    }

    [NativeCpuFact]
    public void AgreesWithTheDefocusHandCommandsSign()
    {
        // ts_defocus_hand assumes a detector the size of the volume and an axis along image Y, and correlates the defocus
        // change between the volume's left and right edges with the depth change Warp predicts, over tilts.
        var volume = new float3(5000, 5000, 2000);
        foreach (bool inverted in new[] { false, true })
        {
            var (series, movies) = Series(0, axis: 2, offsetsAndLevels: false, detector: new float2(volume.X, volume.Y));
            SynthesizeDefocus(series, movies, inverted, volume);
            var estimate = DefocusHandEstimate.Fit([DefocusHandMeasurement.Measure(series, movies, volume)]);

            // The depth change alone: GetPositionInAllTilts adds the series' own defocus at each position, which the
            // synthetic series scrambles, so it gets a uniform one here.
            series.AreAnglesInverted = false;
            series.VolumeDimensionsPhysical = volume;
            series.GridCTFDefocus = new CubicGrid(new int3(1, 1, series.NTilts), Enumerable.Repeat(2.5f, series.NTilts).ToArray());
            float3[] left = series.GetPositionInAllTilts(new float3(0, volume.Y / 2, volume.Z / 2));
            float3[] right = series.GetPositionInAllTilts(new float3(volume.X, volume.Y / 2, volume.Z / 2));
            float[] measured = new float[series.NTilts], assumed = new float[series.NTilts];
            for (int t = 0; t < series.NTilts; t++)
            {
                measured[t] = movies[t].GridCTFDefocus.GetInterpolated(new float3(right[t].X / volume.X, right[0].Y / volume.Y, 0.5f)) -
                              movies[t].GridCTFDefocus.GetInterpolated(new float3(left[t].X / volume.X, left[0].Y / volume.Y, 0.5f));
                assumed[t] = right[t].Z - left[t].Z;
            }
            float correlation = MathHelper.DotProduct(MathHelper.Normalize(measured), MathHelper.Normalize(assumed)) / series.NTilts;

            Assert.Equal(inverted ? DefocusHandVerdict.Flipped : DefocusHandVerdict.NotFlipped, estimate.Verdict);
            Assert.Equal(Math.Sign(correlation), Math.Sign(estimate.Slope!.Value));
            Assert.True(Math.Abs(correlation) > 0.9);
        }
    }

    [NativeCpuFact]
    public void TiltsWithoutALocalDefocusGridAreSkippedAndCounted()
    {
        var (series, movies) = Series(1);
        SynthesizeDefocus(series, movies, false, Volume);
        foreach (int t in new[] { 3, 7, 11 })
            movies[t].GridCTFDefocus = new CubicGrid(new int3(1));
        movies[15].GridCTFDefocus = new CubicGrid(new int3(2, 2, 1), [3, float.NaN, 3, 3]);
        movies[19].GridCTFDefocus = new CubicGrid(new int3(2, 1, 1), [3, 3.1f]);
        series.UseTilt[5] = false;

        var measurement = DefocusHandMeasurement.Measure(series, movies, Volume);
        Assert.Equal((25, 5, (string)null), (measurement.UsableTilts, measurement.SkippedTilts, measurement.MissingReason));
        Assert.Equal(50, measurement.Samples.Count);
        Assert.Equal(1, DefocusHandEstimate.Fit([measurement]).Slope!.Value, 2);

        foreach (var movie in movies)
            movie.GridCTFDefocus = new CubicGrid(new int3(1));
        var none = DefocusHandMeasurement.Measure(series, movies, Volume);
        Assert.Equal((0, 30), (none.UsableTilts, none.SkippedTilts));
        Assert.Empty(none.Samples);
        Assert.StartsWith("Only 0 used tilts", none.MissingReason);
    }

    [Fact]
    public void SeriesWithoutADetectorSizeOrAMovieForEachTiltAreMissing()
    {
        var (series, movies) = Series(2);
        Assert.Equal("30 tilt movies for 31 tilts.", DefocusHandMeasurement.Measure(series, movies[..30], Volume).MissingReason);
        series.ImageDimensionsPhysical = new float2(0);
        Assert.Equal("The tilt series has no detector size.", DefocusHandMeasurement.Measure(series, movies, Volume).MissingReason);
        Assert.Throws<ArgumentOutOfRangeException>(() => DefocusHandMeasurement.Measure(series, movies, new float3(6400, 6000, 0)));
    }

    [NativeCpuFact]
    public void LeavesItsInputsUnchanged()
    {
        var (series, movies) = Series(3);
        SynthesizeDefocus(series, movies, false, Volume);
        float[][] grids = movies.Select(m => m.GridCTFDefocus.Values.ToArray()).ToArray();
        float[] seriesDefocus = series.GridCTFDefocus.Values.ToArray();

        DefocusHandMeasurement.Measure(series, movies, Volume);

        Assert.True(series.AreAnglesInverted);
        Assert.Equal(VolumeSentinel, series.VolumeDimensionsPhysical);
        Assert.Equal(Detector, series.ImageDimensionsPhysical);
        Assert.Equal(seriesDefocus, series.GridCTFDefocus.Values);
        Assert.Equal(grids, movies.Select(m => m.GridCTFDefocus.Values));
    }

    #endregion

    static double Gaussian(Random random) =>
        Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
}
