using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Xml.XPath;
using Warp;
using Warp.Tools;
using Warp.Workers;
using Xunit;

namespace Tests;

/// <summary>
/// The worker side of a MissAlignment run without the tool: preparing the working folder, reading the steps' losses as
/// Python writes them, and merging a refined alignment into a series whose other metadata must survive.
/// </summary>
public sealed class MissAlignmentTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "missalignment " + Guid.NewGuid().ToString("N"));

    public MissAlignmentTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    static readonly float[] Angles = [-20, -10, 0, 10, 20];
    static readonly float[] PreviousX = [10, 20, 30, 40, 50], PreviousY = [-1, -2, -3, -4, -5];

    [Theory]
    [InlineData("""{"final_loss": 0.25}""", 0.25)]
    [InlineData("""{"losses": [1.5, NaN, [Infinity]], "final_loss": -3e-2, "name": "x"}""", -0.03)]
    [InlineData("""{"note": "NaN \"Infinity\" -Infinity", "final_loss": 2}""", 2.0)]
    public void FiniteLossesAreReadDespiteNamedLiteralsElsewhere(string json, double expected)
    {
        double? loss = MissAlignment.ParseFinalLoss(json);
        Assert.Equal(expected, loss!.Value, 12);
        Assert.False(MissAlignment.IsFailed(loss));
    }

    [Theory]
    [InlineData("""{"final_loss": Infinity}""")]
    [InlineData("""{"final_loss": -Infinity}""")]
    [InlineData("""{"final_loss": NaN}""")]
    [InlineData("""{"final_loss": null}""")]
    [InlineData("""{"initial_loss": 1}""")]
    public void NonFiniteOrAbsentLossesMarkTheStepFailed(string json) =>
        Assert.True(MissAlignment.IsFailed(MissAlignment.ParseFinalLoss(json)));

    [Fact]
    public void TheToolSeesOnlyTheWorkersDevice()
    {
        Assert.Equal("0", MissAlignment.VisibleDevices(null, 0));
        Assert.Equal("2", MissAlignment.VisibleDevices(" ", 2));
        Assert.Equal("5", MissAlignment.VisibleDevices("3,5", 1));
        Assert.Equal("GPU-b", MissAlignment.VisibleDevices(" GPU-a , GPU-b ", 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => MissAlignment.VisibleDevices("3,5", 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => MissAlignment.VisibleDevices(null, -1));
    }

    [Fact]
    public void ArgumentsUseAbsolutePathsAndAnInvariantPixelSize()
    {
        var culture = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            string[] arguments = MissAlignment.Arguments("config.yaml", 4.5M, "work");
            Assert.Equal(["infer", "--config-file", Path.GetFullPath("config.yaml"), "--prepare-stacks", "4.5", "--data-directory", Path.GetFullPath("work")], arguments);
        }
        finally { CultureInfo.CurrentCulture = culture; }
    }

    [Fact]
    public void StepsAreTheNumberedIterationsAfterTheInputInNumericOrder()
    {
        string work = Path.Combine(root, "work");
        foreach (string name in new[] { "iter0", "iter1", "iter2", "iter10", "iter3", "iterate", "other" })
            Directory.CreateDirectory(Path.Combine(work, name));
        File.WriteAllText(Path.Combine(work, "iter0", "ts" + MissAlignment.LossFileSuffix), """{"final_loss": 9}""");
        File.WriteAllText(Path.Combine(work, "iter1", "ts" + MissAlignment.LossFileSuffix), """{"final_loss": 1}""");
        File.WriteAllText(Path.Combine(work, "iter2", "ts" + MissAlignment.LossFileSuffix), """{"final_loss": Infinity}""");
        File.WriteAllText(Path.Combine(work, "iter10", "ts" + MissAlignment.LossFileSuffix), """{"final_loss": 0.5}""");
        File.WriteAllText(Path.Combine(work, "iter3", "other" + MissAlignment.LossFileSuffix), """{"final_loss": 1}""");

        var steps = MissAlignment.ReadSteps(work, "ts");

        Assert.Equal([1, 2, 3, 10], steps.Select(s => s.Step));
        Assert.Equal(1, steps[0].FinalLoss);
        Assert.Equal(double.PositiveInfinity, steps[1].FinalLoss);
        Assert.Null(steps[2].FinalLoss);
        Assert.Equal(0.5, steps[3].FinalLoss);
    }

    [Fact]
    public void PreparationReplacesTheWorkingFolderWithAnAbsoluteCopyOfTheMetadata()
    {
        TiltSeries series = Series();
        string config = Path.Combine(root, "infer.yaml");
        File.WriteAllText(config, "synthetic: true\n");
        string stale = Path.Combine(series.MissAlignmentDir, "iter4");
        Directory.CreateDirectory(stale);

        Assert.Throws<FileNotFoundException>(() => MissAlignment.Prepare(series, new float3(4000, 3000, 1200), Path.Combine(root, "absent.yaml")));
        Assert.Throws<ArgumentOutOfRangeException>(() => MissAlignment.Prepare(series, new float3(4000, 0, 1200), config));
        string work = MissAlignment.Prepare(series, new float3(4000, 3000, 1200), config).Directory;

        Assert.Equal(series.MissAlignmentDir, work);
        Assert.False(Directory.Exists(stale));
        Assert.True(File.Exists(MissAlignment.WorkingMetadataPath(series)));
        var copy = new TiltSeries(Path.Combine(work, series.Name));
        Assert.Equal(Path.GetFullPath(root), copy.DataDirectoryName);
        Assert.Equal(new float3(4000, 3000, 1200), copy.VolumeDimensionsPhysical);
        Assert.Equal(PreviousX, copy.TiltAxisOffsetX);
        Assert.Equal(series.UseTilt, copy.UseTilt);
        // The series' own metadata is untouched.
        Assert.Equal(new float3(1, 1, 1), new TiltSeries(series.Path).VolumeDimensionsPhysical);
    }

    [Fact]
    public void CollectingMergesOnlyTheRefinedAlignmentAndSummarizesTheChange()
    {
        TiltSeries series = Series();
        MissAlignmentWork work = Prepare(series);
        WriteWork(series, RefinedXml([11, 22, 33, 44, 150], [-1, -2, 1, -4, -5], MovementGrid("GridMovementX", t => t)),
                  ("iter1", """{"final_loss": 0.5}"""), ("iter2", """{"final_loss": Infinity}"""), ("iter3", null));
        string resultPath = Path.Combine(root, "results", "ts.json");

        MissAlignmentResult result = MissAlignment.Collect(series, work, resultPath);

        Assert.Equal(3, result.StepsTotal);
        Assert.Equal(2, result.StepsFailed);
        Assert.Equal([2, 3], result.FailedSteps);
        // Used tilts 0-3 moved by 1, 2, 5 (3 and 4 combined) and 4 Å; the unused tilt's 100 Å does not count.
        Assert.Equal(3, result.MedianCorrectionAngstrom!.Value, 5);
        Assert.Equal([1, 2, 3, 4, 100], result.Tilts.Select(t => t.CorrectionXAngstrom));
        Assert.Equal([0, 0, 4, 0, 0], result.Tilts.Select(t => t.CorrectionYAngstrom));
        Assert.Equal([true, true, true, true, false], result.Tilts.Select(t => t.Used));
        Assert.Equal(Angles, result.Tilts.Select(t => t.Angle));
        for (int t = 0; t < Angles.Length; t++)
            Assert.Equal(t, result.Tilts[t].WarpDisplacementAngstrom, 4);
        Assert.Equal(result.Tilts, MissAlignmentResult.Load(resultPath).Tilts);

        var merged = new TiltSeries(series.Path);
        Assert.Equal([11, 22, 33, 44, 150], merged.TiltAxisOffsetX);
        Assert.Equal([-1, -2, 1, -4, -5], merged.TiltAxisOffsetY);
        Assert.Equal(new int3(2, 2, 5), merged.GridMovementX.Dimensions);
        Assert.Equal(Enumerable.Range(0, 20).Select(i => (float)(i / 4)), merged.GridMovementX.Values);
        Assert.Equal(new int3(1), merged.GridMovementY.Dimensions);
        // Everything the tool does not refine stays as it was, though its copy dropped it.
        Assert.Equal([true, true, true, true, false], merged.UseTilt);
        Assert.Equal(Angles, merged.Angles);
        Assert.Equal(new float[] { 3.1f, 3.2f, 3.3f, 3.4f, 3.5f }, merged.GridCTFDefocus.Values);
        var reliability = Assert.Single(merged.CTFFitReliability);
        Assert.Equal([0.1f, 0.3f], reliability.Agreement);
        Assert.Equal(12, reliability.IndependentPatches);
        Assert.Equal(5, merged.TiltCTFQuality.Count);
        Assert.Equal(new float2(0.2f, 0.4f), merged.TiltCTFQuality[3][1]);
    }

    [Fact]
    public void AToolThatRefinedNothingOrLeftUnreadableResultsLeavesTheSeriesUnchanged()
    {
        TiltSeries series = Series();
        byte[] original = File.ReadAllBytes(series.XMLPath);
        string working = MissAlignment.WorkingMetadataPath(series);
        const string step = """{"final_loss": 0.5}""";

        MissAlignmentWork work = Prepare(series);
        File.Delete(working);
        Assert.Throws<FileNotFoundException>(() => MissAlignment.Collect(series, work, Path.Combine(root, "missing.json")));

        work = Prepare(series);
        Directory.CreateDirectory(Path.Combine(series.MissAlignmentDir, "iter1"));
        File.WriteAllText(Path.Combine(series.MissAlignmentDir, "iter1", series.RootName + MissAlignment.LossFileSuffix), step);
        Assert.Contains("did not rewrite", Assert.Throws<InvalidDataException>(() => MissAlignment.Collect(series, work, Path.Combine(root, "unchanged.json"))).Message);

        work = Prepare(series);
        WriteWork(series, RefinedXml([11, 22, 33, 44, 150], PreviousY, ""));
        Assert.Contains("no refinement steps", Assert.Throws<InvalidDataException>(() => MissAlignment.Collect(series, work, Path.Combine(root, "nosteps.json"))).Message);

        WriteWork(series, RefinedXml([11, 22, float.NaN, 44, 150], PreviousY, ""), ("iter1", step));
        Assert.Throws<InvalidDataException>(() => MissAlignment.Collect(series, work, Path.Combine(root, "nan.json")));

        WriteWork(series, RefinedXml([11, 22, 33, 44], PreviousY, ""), ("iter1", step));
        Assert.Contains("4 values for 5 tilts", Assert.Throws<InvalidDataException>(() => MissAlignment.Collect(series, work, Path.Combine(root, "short.json"))).Message);

        WriteWork(series, RefinedXml(PreviousX, PreviousY, """<GridMovementX Width="1" Height="1" Depth="1"><Node X="0" Y="0" Z="0" Value="inf" /></GridMovementX>"""), ("iter1", step));
        Assert.Throws<InvalidDataException>(() => MissAlignment.Collect(series, work, Path.Combine(root, "grid.json")));

        Assert.Equal(original, File.ReadAllBytes(series.XMLPath));
        Assert.Empty(Directory.EnumerateFiles(root, "*.json"));
    }

    [Fact]
    public void TheToolRunsOnTheWorkersDeviceAndItsRefinementJoinsTheSeriesAsItIsAfterTheRun()
    {
        if (OperatingSystem.IsWindows()) return;
        TiltSeries series = Series();
        string fixtures = Directory.CreateDirectory(Path.Combine(root, "fixtures")).FullName;
        File.WriteAllText(Path.Combine(fixtures, "refined.xml"), RefinedXml([11, 22, 33, 44, 150], [-1, -2, 1, -4, -5], MovementGrid("GridMovementX", t => t)));
        string tool = Tool($$"""
            printf '%s\n' "$@" > "$FIXTURES/arguments"
            printf '%s' "$CUDA_VISIBLE_DEVICES" > "$FIXTURES/devices"
            echo "refining {{series.RootName}}"
            echo "step 2 diverged" >&2
            cp "$FIXTURES/refined.xml" {{series.RootName}}.xml
            mkdir iter0 iter1 iter2
            printf '{"final_loss": 0.5}' > iter1/{{series.RootName}}{{MissAlignment.LossFileSuffix}}
            printf '{"final_loss": NaN}' > iter2/{{series.RootName}}{{MissAlignment.LossFileSuffix}}
            """);
        string config = Path.Combine(root, "infer.yaml");
        File.WriteAllText(config, "synthetic: true\n");
        string resultPath = Path.Combine(root, "results", "ts.json");
        var output = new System.Collections.Concurrent.ConcurrentQueue<string>();

        MissAlignmentResult result = MissAlignment.Run(series.Path, tool, config, 4.5M, new float3(4000, 3000, 1200), resultPath, 1, "3,5", info =>
        {
            info.Environment["FIXTURES"] = fixtures;
            // Another command saves the series while the tool runs.
            var meanwhile = new TiltSeries(series.Path) { GridCTFDefocus = new CubicGrid(new int3(1, 1, 5), [4.1f, 4.2f, 4.3f, 4.4f, 4.5f]) };
            meanwhile.SaveMeta();
            new ExternalProcesses().Run(info, "MissAlignment", output.Enqueue);
        });

        Assert.Equal("5", File.ReadAllText(Path.Combine(fixtures, "devices")));
        Assert.Equal(["infer", "--config-file", config, "--prepare-stacks", "4.5", "--data-directory", series.MissAlignmentDir],
                     File.ReadAllLines(Path.Combine(fixtures, "arguments")));
        Assert.Contains($"refining {series.RootName}", output);
        Assert.Contains("step 2 diverged", output);
        Assert.Equal((2, 1), (result.StepsTotal, result.StepsFailed));
        Assert.Equal([2], result.FailedSteps);
        Assert.Equal(3, result.MedianCorrectionAngstrom!.Value, 5);
        Assert.True(File.Exists(resultPath));

        var merged = new TiltSeries(series.Path);
        Assert.Equal([11, 22, 33, 44, 150], merged.TiltAxisOffsetX);
        Assert.Equal([-1, -2, 1, -4, -5], merged.TiltAxisOffsetY);
        Assert.Equal(new int3(2, 2, 5), merged.GridMovementX.Dimensions);
        Assert.Equal(new float[] { 4.1f, 4.2f, 4.3f, 4.4f, 4.5f }, merged.GridCTFDefocus.Values);
        Assert.Equal([true, true, true, true, false], merged.UseTilt);
    }

    [Fact]
    public void AToolThatFailsAfterWritingPartOfItsResultLeavesTheSeriesUnchanged()
    {
        if (OperatingSystem.IsWindows()) return;
        TiltSeries series = Series();
        byte[] original = File.ReadAllBytes(series.XMLPath);
        string partial = RefinedXml([11, 22, 33, 44, 150], PreviousY, "");
        string tool = Tool($"""
            echo "loading"
            printf '%s' '{partial[..(partial.Length / 2)]}' > {series.RootName}.xml
            mkdir iter1
            echo "out of memory" >&2
            exit 1
            """);
        var output = new System.Collections.Concurrent.ConcurrentQueue<string>();

        MissAlignmentResult result = RunTool(series, tool, output);

        Assert.Equal("MissAlignment exited with code 1: out of memory", result.Error);
        Assert.Equal((0, 0), (result.StepsTotal, result.StepsFailed));
        Assert.Contains("out of memory", output);
        Assert.Equal(original, File.ReadAllBytes(series.XMLPath));
        Assert.Equal(result.Error, MissAlignmentResult.Load(Path.Combine(root, "result.json")).Error);
    }

    [Fact]
    public void AToolThatExitsCleanlyWithoutRefiningIsAFailure()
    {
        if (OperatingSystem.IsWindows()) return;
        TiltSeries series = Series();
        byte[] original = File.ReadAllBytes(series.XMLPath);

        Assert.Contains("did not rewrite", RunTool(series, Tool("mkdir iter1 iter2"), new()).Error);
        Assert.Contains("no refinement steps", RunTool(series, Tool($"printf '%s' '{RefinedXml([11, 22, 33, 44, 150], PreviousY, "")}' > {series.RootName}.xml"), new()).Error);

        Assert.Equal(original, File.ReadAllBytes(series.XMLPath));
        Assert.Contains("no refinement steps", MissAlignmentResult.Load(Path.Combine(root, "result.json")).Error);
    }

    MissAlignmentResult RunTool(TiltSeries series, string tool, System.Collections.Concurrent.ConcurrentQueue<string> output)
    {
        string config = Path.Combine(root, "infer.yaml");
        File.WriteAllText(config, "synthetic: true\n");
        return MissAlignment.Run(series.Path, tool, config, 4.5M, new float3(4000, 3000, 1200), Path.Combine(root, "result.json"), 0, null,
                                 info => new ExternalProcesses().Run(info, "MissAlignment", output.Enqueue));
    }

    /// <summary>An executable shell script with <paramref name="body"/>, standing in for the tool.</summary>
    string Tool(string body)
    {
        string path = Path.Combine(root, "tools", Guid.NewGuid().ToString("N") + ".sh");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, "#!/bin/sh\nset -e\n" + body + "\n");
        if (!OperatingSystem.IsWindows())
            File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        return path;
    }

    MissAlignmentWork Prepare(TiltSeries series)
    {
        string config = Path.Combine(root, "infer.yaml");
        File.WriteAllText(config, "synthetic: true\n");
        return MissAlignment.Prepare(series, new float3(4000, 3000, 1200), config);
    }

    /// <summary>A saved five-tilt series with offsets, an excluded tilt and CTF diagnostics the tool knows nothing about.</summary>
    TiltSeries Series()
    {
        string path = Path.Combine(root, "ts.tomostar");
        new Star(new[]
        {
            Angles.Select((a, t) => $"frames/ts_{t}.tif").ToArray(),
            Angles.Select(a => a.ToString("F2", CultureInfo.InvariantCulture)).ToArray(),
            Angles.Select(a => "85.000").ToArray(),
            Angles.Select((a, t) => (3 * t).ToString(CultureInfo.InvariantCulture)).ToArray()
        }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);

        var series = new TiltSeries(path)
        {
            TiltAxisOffsetX = PreviousX.ToArray(),
            TiltAxisOffsetY = PreviousY.ToArray(),
            UseTilt = [true, true, true, true, false],
            ImageDimensionsPhysical = new float2(4096, 4096),
            VolumeDimensionsPhysical = new float3(1, 1, 1),
            GridCTFDefocus = new CubicGrid(new int3(1, 1, 5), [3.1f, 3.2f, 3.3f, 3.4f, 3.5f]),
            CTFFitReliability = [new CtfFitReliability.Curve([0.01, 0.02], [0.1f, 0.3f], [0.9f, 0.7f], 12)]
        };
        for (int t = 0; t < Angles.Length; t++)
            series.TiltCTFQuality.Add([new float2(0.1f, 0.5f), new float2(0.2f, 0.1f * (t + 1))]);
        series.SaveMeta();
        return new TiltSeries(path);
    }

    /// <summary>The metadata as the tool writes it: attributes Warp's own reader rejects, offsets one per line.</summary>
    static string RefinedXml(float[] x, float[] y, string grids) =>
        $"""
        <TiltSeries AreAnglesInverted="False" UnselectManual="" DataDirectory="/elsewhere">
          <Angles>{string.Join("\n", Angles.Select(a => a.ToString(CultureInfo.InvariantCulture)))}</Angles>
          <AxisOffsetX>{string.Join("\n", x.Select(v => v.ToString(CultureInfo.InvariantCulture)))}</AxisOffsetX>
          <AxisOffsetY>{string.Join("\n", y.Select(v => v.ToString(CultureInfo.InvariantCulture)))}</AxisOffsetY>
          <UseTilt>True
        True
        True
        True
        True</UseTilt>
          {grids}
        </TiltSeries>
        """;

    static string MovementGrid(string name, Func<int, float> value)
    {
        var xml = new StringBuilder($"""<{name} Width="2" Height="2" Depth="5" MarginX="0" MarginY="0" MarginZ="0">""");
        for (int z = 0; z < 5; z++)
            for (int yy = 0; yy < 2; yy++)
                for (int xx = 0; xx < 2; xx++)
                    xml.Append($"""<Node X="{xx}" Y="{yy}" Z="{z}" Value="{value(z).ToString(CultureInfo.InvariantCulture)}" />""");
        return xml.Append($"</{name}>").ToString();
    }

    static void WriteWork(TiltSeries series, string xml, params (string Iteration, string Loss)[] steps)
    {
        Directory.CreateDirectory(series.MissAlignmentDir);
        File.WriteAllText(MissAlignment.WorkingMetadataPath(series), xml);
        foreach (var (iteration, loss) in steps)
        {
            Directory.CreateDirectory(Path.Combine(series.MissAlignmentDir, iteration));
            if (loss != null)
                File.WriteAllText(Path.Combine(series.MissAlignmentDir, iteration, series.RootName + MissAlignment.LossFileSuffix), loss);
        }
    }
}
