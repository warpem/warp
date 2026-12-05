using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Warp.Workers;
using Warp.Workers.Queue;
using Xunit;

namespace Tests.Workers;

/// <summary>
/// The tilt-series mocks on a synthetic series of seven tilt movies, 400 × 300 pixels at 4 Å, processed at 8 Å into a
/// 1600 × 1200 × 560 Å volume, deep enough for the denoiser's 64-voxel training window. Every output is read back with the reader the real pipeline uses.
/// </summary>
public sealed partial class WarpMockWorkerTests
{
    static readonly float[] TomoAngles = [-36, -24, -12, 0, 12, 24, 36];
    static readonly int3 TomoRaw = new(400, 300, 1);
    const decimal TomoRawPixel = 4, TomoPixel = 8;
    static readonly float3 TomoVolume = new(1600, 1200, 560);

    static T TomoOptions<T>() where T : TomoProcessingOptionsBase, new() =>
        new() { PixelSize = TomoRawPixel, BinTimes = 1, Dimensions = TomoVolume / (float)TomoRawPixel };

    /// <summary>
    /// A tomostar whose tilts were motion-corrected, CTF-fitted on a <paramref name="ctfGrid"/> and averaged by the movie
    /// mocks, acquired from 0° outward, positive side first. <paramref name="unused"/> tilts are excluded in its metadata.
    /// </summary>
    string TomoSeries(string name, int2? ctfGrid = null, params int[] unused)
    {
        Directory.CreateDirectory(Path.Combine(root, "frames"));
        string[] movies = TomoAngles.Select((_, t) => $"frames/{name}_{t}.mrc").ToArray();
        foreach (string movie in movies)
            IOHelper.WriteMapFloat(Path.Combine(root, movie), new HeaderMRC { Dimensions = TomoRaw, PixelSize = new float3((float)TomoRawPixel) }, new float[TomoRaw.Elements()]);
        int[] order = Enumerable.Range(0, TomoAngles.Length).OrderBy(t => Math.Abs(TomoAngles[t])).ThenBy(t => TomoAngles[t] < 0).ToArray();
        string path = Path.Combine(root, name + ".tomostar");
        new Star(new[]
        {
            movies,
            TomoAngles.Select(a => a.ToString("F2", CultureInfo.InvariantCulture)).ToArray(),
            TomoAngles.Select(_ => "85.000").ToArray(),
            TomoAngles.Select((_, t) => (3 * Array.IndexOf(order, t)).ToString(CultureInfo.InvariantCulture)).ToArray()
        }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(path);

        var ctf = new ProcessingOptionsMovieCTF { PixelSize = TomoRawPixel, Window = 128, Voltage = 300, Cs = 2.7M, Amplitude = .07M, GridDims = ctfGrid ?? new int2(2, 2) };
        var export = new ProcessingOptionsMovieExport { PixelSize = TomoRawPixel, DoAverage = true };
        RunTask(name + "-tilts", movies.Select(m => Path.Combine(root, m)).SelectMany(m => new[]
        {
            WorkerCommands.LoadStack(m, 1, 1), WorkerCommands.MovieProcessCTF(m, ctf), WorkerCommands.MovieExportMovie(m, export)
        }).Append(WorkerCommands.WaitAsyncTasks()).ToArray());

        if (unused.Length > 0)
        {
            var series = new TiltSeries(path);
            series.UseTilt = TomoAngles.Select((_, t) => !unused.Contains(t)).ToArray();
            series.SaveMeta();
        }
        return path;
    }

    string TomoFailure(string id, NamedSerializableObject[] main, NamedSerializableObject[] init = null)
    {
        var layout = new QueueLayout(Path.Combine(root, "tasks")); layout.EnsureDirectories(); var queue = new TaskQueue(layout);
        var task = new TaskItem { TaskId = id, Init = init ?? [], Main = main }; task.ComputeInitFingerprint(); queue.Enqueue(task);
        RunWorker(layout.Root);
        string failed = Path.Combine(layout.Failed, id + ".json");
        Assert.True(File.Exists(failed), $"{id} did not fail");
        return File.ReadAllText(failed);
    }

    string TomoOutput(string seriesPath, string relative) => Path.Combine(Path.GetDirectoryName(seriesPath)!, relative);

    /// <summary>
    /// Each .xf line's tilt axis (°) and axis offset (Å) as ImportAlignments reads them: the line is a11 a12 a21 a22 dx dy,
    /// the axis is atan2(−a21, a11), and the offset is Aᵀ·(−dx, −dy) times the stack's pixel size.
    /// </summary>
    static (float Axis, float2 Offset)[] ReadXf(string path, float stackPixel) =>
        File.ReadAllLines(path).Where(l => l.Length > 0).Select(line =>
        {
            float[] p = line.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(v => float.Parse(v, CultureInfo.InvariantCulture)).ToArray();
            float x = -p[4], y = -p[5];
            return (MathF.Atan2(-p[2], p[0]) * 180 / MathF.PI, new float2(p[0] * x + p[2] * y, p[1] * x + p[3] * y) * stackPixel);
        }).ToArray();

    [Fact]
    public void TiltSeriesPipelineWritesReadableArtifacts()
    {
        Directory.CreateDirectory(root);
        string path = TomoSeries("tsA", unused: 2);
        int[] used = [0, 1, 3, 4, 5, 6];

        // Stack
        RunTask("stack", [WorkerCommands.TomoStack(path, TomoOptions<ProcessingOptionsTomoStack>())]);
        var series = new TiltSeries(path);
        var stack = MapHeader.ReadFromFile(series.TiltStackPath);
        Assert.Equal(new int3(200, 150, used.Length), stack.Dimensions);
        Assert.Equal((float)TomoPixel, stack.PixelSize.X);
        Assert.Equal(used.Select(t => TomoAngles[t].ToString("F2", CultureInfo.InvariantCulture)), File.ReadAllLines(series.AngleFilePath));
        Assert.Equal(TomoVolume, series.VolumeDimensionsPhysical);
        Assert.Equal(new float2(1600, 1200), series.ImageDimensionsPhysical);
        // The static helpers name the files the stack wrote, relative to the processing folder.
        Assert.True(File.Exists(Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToTiltStackPath(path))));
        Assert.Equal(Path.GetFullPath(series.TiltStackPath), Path.GetFullPath(Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToTiltStackPath(path))));
        Assert.Equal(Path.GetFullPath(series.AngleFilePath), Path.GetFullPath(Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToAngleFilePath(path))));
        foreach (int t in used)
            ValidatePng(series.TiltStackThumbnailPath(series.TiltMoviePaths[t]), 200, 150);
        Assert.False(File.Exists(series.TiltStackThumbnailPath(series.TiltMoviePaths[2])));

        // Alignment: a fixed axis is kept, a searched one lands near it; every aligner writes the same files.
        string xf = Path.Combine(series.TiltStackDir, "tsA.xf"), tlt = Path.Combine(series.TiltStackDir, "tsA.tlt");
        var aretomo = TomoOptions<ProcessingOptionsTomoAretomo>(); aretomo.AxisAngle = 85;
        RunTask("aretomo", [WorkerCommands.TomoAretomo(path, aretomo)]);
        var fixedAxis = ReadXf(xf, (float)TomoPixel);
        Assert.Equal(used.Length, fixedAxis.Length);
        Assert.All(fixedAxis, line => Assert.Equal(85, line.Axis, 3));
        Assert.All(fixedAxis, line => Assert.True(Math.Abs(line.Offset.X) <= 25.01f && Math.Abs(line.Offset.Y) <= 25.01f, $"{line.Offset}"));
        Assert.True(fixedAxis.Select(l => l.Offset).Distinct().Count() > 1);
        float[] refined = File.ReadAllLines(tlt).Select(v => float.Parse(v, CultureInfo.InvariantCulture)).ToArray();
        Assert.Equal(used.Length, refined.Length);
        Assert.All(used.Zip(refined), p => Assert.InRange(p.Second, TomoAngles[p.First] - .31f, TomoAngles[p.First] + .31f));
        Assert.Contains(used.Zip(refined), p => Math.Abs(p.Second - TomoAngles[p.First]) > .05f);
        Assert.Empty(File.ReadAllLines(Path.Combine(series.TiltStackDir, "tsA_cutviews0.rawtlt")));

        var aretomo3 = TomoOptions<ProcessingOptionsTomoAretomo3>(); aretomo3.AxisAngle = 85; aretomo3.DoAxisSearch = true;
        RunTask("aretomo3", [WorkerCommands.TomoAretomo3(path, aretomo3)]);
        var searched = ReadXf(xf, (float)TomoPixel);
        Assert.InRange(searched[0].Axis, 83.5f, 86.5f);
        Assert.All(searched, line => Assert.Equal(searched[0].Axis, line.Axis, 3));

        File.Delete(xf);
        var patch = TomoOptions<ProcessingOptionsTomoEtomoPatch>(); patch.AxisAngle = 85; patch.DoPatchTracking = true;
        RunTask("patch-tracking", [WorkerCommands.TomoEtomoPatchTrack(path, patch)]);
        Assert.False(File.Exists(xf));
        patch.DoTiltAlign = true;
        RunTask("patch-align", [WorkerCommands.TomoEtomoPatchTrack(path, patch)]);
        Assert.All(ReadXf(xf, (float)TomoPixel), line => Assert.Equal(85, line.Axis, 3));

        // CTF
        RunTask("ts-ctf", [WorkerCommands.TomoProcessCTF(path, new ProcessingOptionsMovieCTF { PixelSize = TomoRawPixel, BinTimes = 1, Window = 128, ZMin = 2, ZMax = 4, Voltage = 300, Cs = 2.7M, Amplitude = .07M })]);
        series = new TiltSeries(path);
        Assert.Equal(new int3(1, 1, 7), series.GridCTFDefocus.Dimensions);
        Assert.All(series.GridCTFDefocus.Values, d => Assert.InRange(d, 2.95f, 3.05f));
        Assert.Equal(7, series.TiltPS1D.Count);
        Assert.Equal(7, series.TiltCTFQuality.Count);
        Assert.NotNull(series.OptionsCTF);
        Assert.Equal(new int3(128, 64, 7), MapHeader.ReadFromFile(series.PowerSpectrumPath).Dimensions);
        Assert.Equal(TomoAngles.Select((_, t) => t != 2), series.UseTilt);

        // Reconstruction
        var reconstruction = TomoOptions<ProcessingOptionsTomoFullReconstruction>(); reconstruction.Invert = true; reconstruction.PrepareDenoising = true;
        RunTask("reconstruct", [WorkerCommands.TomoReconstruct(path, reconstruction)]);
        string tomogram = TomoOutput(path, TiltSeries.ToReconstructionTomogramPath("tsA", TomoPixel));
        foreach (string volume in new[] { tomogram, TomoOutput(path, TiltSeries.ToReconstructionOddPath("tsA", TomoPixel)), TomoOutput(path, TiltSeries.ToReconstructionEvenPath("tsA", TomoPixel)) })
        {
            var header = MapHeader.ReadFromFile(volume);
            Assert.Equal(new int3(200, 150, 70), header.Dimensions);
            Assert.Equal((float)TomoPixel, header.PixelSize.X);
        }
        Assert.False(File.Exists(TomoOutput(path, TiltSeries.ToReconstructionDeconvPath("tsA", TomoPixel))));
        string rawThumbnail = TomoOutput(path, TiltSeries.ToReconstructionThumbnailPath("tsA", TomoPixel));
        ValidatePng(rawThumbnail, 200, 150);

        // Slab thumbnails and denoising
        var slab = TomogramSlab.RenderFile(tomogram, 5, 64);
        string slabThumbnail = TomoOutput(path, TiltSeries.ToReconstructionSlabThumbnailPath("tsA", TomoPixel));
        string denoisedThumbnail = TomoOutput(path, TiltSeries.ToReconstructionDenoisedSlabThumbnailPath("tsA", TomoPixel));
        RunTask("slab-raw", [WorkerCommands.TomoSlabThumbnail(tomogram, slabThumbnail, 64, 5)]);
        ValidatePng(slabThumbnail, slab.Width, slab.Height);
        // The reconstruction's own preview is left as it was.
        ValidatePng(rawThumbnail, 200, 150);
        Assert.True(slab.Width <= 64 && slab.Height <= 64);
        Assert.False(File.Exists(denoisedThumbnail));

        var denoise = new ProcessingOptionsTomoDenoise { PixelSize = TomoPixel };
        Assert.Contains("No denoiser model loaded", TomoFailure("denoise-without-model", [WorkerCommands.TomoDenoise(path, denoise)]));
        string model = Path.Combine(root, "models", "tomo.pt");
        var layout = new QueueLayout(Path.Combine(root, "tasks")); layout.EnsureDirectories(); var queue = new TaskQueue(layout);
        // A hold file keeps training at its first progress report, before it writes the model.
        string hold = Path.Combine(root, "hold");
        File.WriteAllText(hold, "");
        var training = new TaskItem { TaskId = "train", Main = [WorkerCommands.TrainTomoDenoiser([path], TomoPixel, model, "", 30, TomoDenoiserArchitecture.Mini)] };
        training.ComputeInitFingerprint(); queue.Enqueue(training);
        var trainer = StartWorker(layout.Root, "--mock-hold-file", hold);
        string progress = TrainingProgress.PathFor(model);
        var deadline = DateTime.UtcNow.AddSeconds(20);
        while (TrainingProgress.TryRead(progress) == null && DateTime.UtcNow < deadline) System.Threading.Thread.Sleep(20);
        System.Threading.Thread.Sleep(300);
        Assert.Equal(10, TrainingProgress.TryRead(progress)?.Step);
        Assert.False(File.Exists(model));
        File.Delete(hold);
        FinishWorker(trainer);
        Assert.True(File.Exists(Path.Combine(layout.Done, "train.json")));

        string named = Path.Combine(root, "denoised", "tsA_v2.mrc");
        var denoising = new TaskItem { TaskId = "denoise", Init = [WorkerCommands.LoadTomoDenoiser(model, new int3(64), 1, TomoDenoiserArchitecture.Mini)],
                                       Main = [WorkerCommands.TomoDenoise(path, denoise), WorkerCommands.TomoDenoise(path, denoise, named)] };
        denoising.ComputeInitFingerprint(); queue.Enqueue(denoising); RunWorker(layout.Root);
        Assert.True(File.Exists(Path.Combine(layout.Done, "denoise.json")));
        string denoised = TomoOutput(path, TiltSeries.ToReconstructionDenoisedTomogramPath("tsA", TomoPixel));
        foreach (string volume in new[] { denoised, named })
        {
            var denoisedHeader = (HeaderMRC)MapHeader.ReadFromFile(volume);
            Assert.Equal(new int3(200, 150, 70), denoisedHeader.Dimensions);
            Assert.Equal((float)TomoPixel, denoisedHeader.PixelSize.X);
            // The mock labels its output with the denoiser it loaded.
            Assert.Equal("denoiser tomo.pt", new string(denoisedHeader.Labels[1]).TrimEnd('\0'));
        }
        Assert.NotEqual(IOHelper.ReadMapFloat(tomogram, [35])[0], IOHelper.ReadMapFloat(denoised, [35])[0]);
        Assert.Equal(IOHelper.ReadMapFloat(denoised, [35])[0], IOHelper.ReadMapFloat(named, [35])[0]);
        RunTask("slab-both", [WorkerCommands.TomoSlabThumbnail(denoised, denoisedThumbnail, 64, 5)]);
        ValidatePng(denoisedThumbnail, slab.Width, slab.Height);

        // Template matching against one decoy
        string template = Path.Combine(root, "templates", "blob.mrc"), decoy = Path.Combine(root, "templates", "decoy.mrc");
        Directory.CreateDirectory(Path.GetDirectoryName(template)!);
        foreach (string map in new[] { template, decoy })
            IOHelper.WriteMapFloat(map, new HeaderMRC { Dimensions = new int3(16), PixelSize = new float3(8) }, new float[16 * 16 * 16]);
        var match = TomoOptions<ProcessingOptionsTomoFullMatch>();
        match.TemplateName = "blob"; match.PeakDistance = 200; match.NResults = 50; match.DecoyTemplatePaths = [decoy];
        RunTask("match", [WorkerCommands.TomoMatch(path, match, template)]);
        series = new TiltSeries(path);
        foreach (string volume in new[] { series.MatchCorrelationPath(match), series.MatchAngleIDPath(match) })
            Assert.Equal(new int3(200, 150, 70), MapHeader.ReadFromFile(volume).Dimensions);
        var peaks = new Star(series.MatchTablePath(match));
        Assert.Equal(TiltSeries.MatchTableColumns(1), peaks.GetColumnNames());
        Assert.InRange(peaks.RowCount, 3, 50);
        float3[] positions = Enumerable.Range(0, peaks.RowCount).Select(r => new float3(
            float.Parse(peaks.GetRowValue(r, "rlnCoordinateX"), CultureInfo.InvariantCulture),
            float.Parse(peaks.GetRowValue(r, "rlnCoordinateY"), CultureInfo.InvariantCulture),
            float.Parse(peaks.GetRowValue(r, "rlnCoordinateZ"), CultureInfo.InvariantCulture)) * TomoVolume).ToArray();
        Assert.All(positions, p => Assert.True(p.X >= 0 && p.Y >= 0 && p.Z >= 0 && p.X < TomoVolume.X && p.Y < TomoVolume.Y && p.Z < TomoVolume.Z, $"{p}"));
        for (int i = 0; i < positions.Length; i++)
            for (int j = i + 1; j < positions.Length; j++)
                Assert.True((positions[i] - positions[j]).Length() >= 199.99f, $"peaks {i} and {j} are {(positions[i] - positions[j]).Length()} Å apart");
        Assert.Equal(positions.OrderBy(p => p.Z).ThenBy(p => p.Y).ThenBy(p => p.X), positions);
        Assert.Equal(peaks.GetColumn("rlnAutopickFigureOfMerit").Select(v => float.Parse(v, CultureInfo.InvariantCulture)),
                     peaks.GetColumn("wrpTemplateMatchTargetScore").Select(v => float.Parse(v, CultureInfo.InvariantCulture)));
        Assert.All(Enumerable.Range(0, peaks.RowCount), r => Assert.True(float.Parse(peaks.GetRowValue(r, "wrpTemplateMatchDecoyScore1"), CultureInfo.InvariantCulture) <
                                                                          float.Parse(peaks.GetRowValue(r, "rlnAutopickFigureOfMerit"), CultureInfo.InvariantCulture)));

        // Particle export: the three first peaks, as 2D series of the five lowest-dose tilts, and as subtomograms.
        float3[] angles = Enumerable.Range(0, peaks.RowCount).Select(r => new float3(
            float.Parse(peaks.GetRowValue(r, "rlnAngleRot"), CultureInfo.InvariantCulture),
            float.Parse(peaks.GetRowValue(r, "rlnAngleTilt"), CultureInfo.InvariantCulture),
            float.Parse(peaks.GetRowValue(r, "rlnAnglePsi"), CultureInfo.InvariantCulture))).ToArray();
        float3[] trajectories = positions.Take(3).SelectMany(p => Enumerable.Repeat(p, TomoAngles.Length)).ToArray();
        float3[] trajectoryAngles = angles.Take(3).SelectMany(a => Enumerable.Repeat(a, TomoAngles.Length)).ToArray();

        var particles = TomoOptions<ProcessingOptionsTomoSubReconstruction>();
        particles.BoxSize = 32; particles.ParticleDiameter = 150; particles.DoLimitDose = true; particles.NTilts = 5; particles.DontPremultiply = true;
        string table = Path.Combine(root, "export", "tsA_temp.star");
        Directory.CreateDirectory(Path.GetDirectoryName(table)!);
        RunTask("particle-series", [WorkerCommands.TomoExportParticleSeries(path, particles, trajectories, trajectoryAngles, Path.GetDirectoryName(table), table)]);
        var particleTable = ParticleSeriesStar.ParticleTable(table, particles, 3, new Dictionary<string, string[]>());
        Assert.Equal(3, particleTable.RowCount);
        Assert.All(particleTable.GetColumn("rlnOpticsGroup"), g => Assert.Equal("3", g));
        // The five lowest-dose tilts are 1-5; tilt 2 is excluded.
        Assert.All(particleTable.GetColumn("rlnTomoVisibleFrames"), v => Assert.Equal("[1,0,1,1,1]", v));
        Assert.Equal(positions[0].X / (float)TomoPixel, float.Parse(particleTable.GetRowValue(0, "rlnCoordinateX"), CultureInfo.InvariantCulture), 2);
        foreach (string image in particleTable.GetColumn("rlnImageName"))
        {
            var header = MapHeader.ReadFromFile(Path.Combine(Path.GetDirectoryName(table)!, image));
            Assert.Equal(new int3(32, 32, 4), header.Dimensions);
            Assert.Equal((float)TomoPixel, header.PixelSize.X);
        }
        Assert.Equal(new int3(32, 32, 5), MapHeader.ReadFromFile(TomoOutput(path, TiltSeries.ToParticleSeriesAveragePath("tsA", TomoPixel))).Dimensions);
        using (var sidecar = JsonDocument.Parse(File.ReadAllText(ParticleSeriesExportManifest.SidecarPath(table))))
        {
            Assert.Equal([1, 2, 3, 4, 5], sidecar.RootElement.GetProperty("tilt_indices").EnumerateArray().Select(e => e.GetInt32()));
            Assert.True(File.Exists(sidecar.RootElement.GetProperty("xml").GetString()));
        }

        var subtomos = TomoOptions<ProcessingOptionsTomoSubReconstruction>();
        subtomos.BoxSize = 24; subtomos.ParticleDiameter = 150; subtomos.Suffix = "_sub";
        RunTask("subtomos", [WorkerCommands.TomoExportParticleSubtomos(path, subtomos, trajectories, trajectoryAngles)]);
        series = new TiltSeries(path);
        for (int p = 0; p < 3; p++)
        {
            var volume = MapHeader.ReadFromFile(series.SubtomoPath(subtomos, p));
            Assert.Equal(new int3(24), volume.Dimensions);
            Assert.Equal((float)TomoPixel, volume.PixelSize.X);
            Assert.Equal(new int3(13, 24, 24), MapHeader.ReadFromFile(series.SubtomoCTFPath(subtomos, p)).Dimensions);
        }
        Assert.False(File.Exists(series.SubtomoPath(subtomos, 3)));
        Assert.Equal(new int3(24), MapHeader.ReadFromFile(series.SubtomoAveragePath(subtomos)).Dimensions);
    }

    [Fact]
    public void TiltSeriesMocksFailWhereTheRealCommandsWould()
    {
        Directory.CreateDirectory(root);
        string path = TomoSeries("tsF");
        Assert.Contains("Tilt stack not found", TomoFailure("align-without-stack", [WorkerCommands.TomoAretomo(path, TomoOptions<ProcessingOptionsTomoAretomo>())]));
        string tomogram = TomoOutput(path, TiltSeries.ToReconstructionTomogramPath("tsF", TomoPixel));
        Assert.Contains("Tomogram not found", TomoFailure("slab-without-tomogram", [WorkerCommands.TomoSlabThumbnail(tomogram, Path.Combine(root, "slab.png"), 64, 5)]));

        File.Delete(new Movie(Path.Combine(root, "frames", "tsF_3.mrc")).AveragePath);
        Assert.Contains("Tilt average not found", TomoFailure("stack-without-average", [WorkerCommands.TomoStack(path, TomoOptions<ProcessingOptionsTomoStack>())]));
    }

    [Fact]
    public void ASkippedCommandSucceedsWithoutOutput()
    {
        Directory.CreateDirectory(root);
        string path = TomoSeries("tsS");
        string tomogram = TomoOutput(path, TiltSeries.ToReconstructionTomogramPath("tsS", TomoPixel));
        var layout = new QueueLayout(Path.Combine(root, "tasks")); layout.EnsureDirectories(); var queue = new TaskQueue(layout);
        foreach (string id in new[] { "skipped", "run" })
        {
            var task = new TaskItem { TaskId = id, Main = [WorkerCommands.TomoSlabThumbnail(tomogram, Path.Combine(root, id, "slab.png"), 64, 5)] };
            task.ComputeInitFingerprint(); queue.Enqueue(task);
        }
        RunWorker(layout.Root, "--mock-skip-command", WorkerCommandNames.TomoSlabThumbnail, "--mock-skip-path", "skipped");
        Assert.True(File.Exists(Path.Combine(layout.Done, "skipped.json")));
        Assert.False(File.Exists(Path.Combine(root, "skipped", "slab.png")));
        // The path selects which commands are skipped; the other still fails on its missing tomogram.
        Assert.Contains("Tomogram not found", File.ReadAllText(Path.Combine(layout.Failed, "run.json")));
    }

    [Fact]
    public void AnAlignerThatCutsADarkTiltListsItForImport()
    {
        Directory.CreateDirectory(root);
        string path = TomoSeries("tsDarktilt");
        RunTask("stack", [WorkerCommands.TomoStack(path, TomoOptions<ProcessingOptionsTomoStack>())]);
        var aretomo = TomoOptions<ProcessingOptionsTomoAretomo>(); aretomo.AxisAngle = 85;
        RunTask("aretomo", [WorkerCommands.TomoAretomo(path, aretomo)]);

        var series = new TiltSeries(path);
        Assert.Equal(["-36.00"], File.ReadAllLines(Path.Combine(series.TiltStackDir, series.RootName + "_cutviews0.rawtlt")));
        Assert.Equal(6, ReadXf(Path.Combine(series.TiltStackDir, series.RootName + ".xf"), (float)TomoPixel).Length);
        Assert.Equal(6, File.ReadAllLines(Path.Combine(series.TiltStackDir, series.RootName + ".tlt")).Length);
    }

    [Fact]
    public void EtomoLeavesTiltalignResidualsByStackViewAndCutsNoTilt()
    {
        Directory.CreateDirectory(root);
        // Tilt 2 (−12°) is not in the stack; the path asks AreTomo to cut its darkest tilt, which Etomo never does.
        string path = TomoSeries("tsDarktiltLog", unused: 2);
        RunTask("stack", [WorkerCommands.TomoStack(path, TomoOptions<ProcessingOptionsTomoStack>())]);
        var series = new TiltSeries(path);
        string log = Path.Combine(series.TiltStackDir, "align.log");
        var aretomo = TomoOptions<ProcessingOptionsTomoAretomo>(); aretomo.AxisAngle = 85;
        RunTask("aretomo", [WorkerCommands.TomoAretomo(path, aretomo)]);
        Assert.False(File.Exists(log));

        var patch = TomoOptions<ProcessingOptionsTomoEtomoPatch>(); patch.AxisAngle = 85; patch.DoTiltAlign = true;
        RunTask("patch-align", [WorkerCommands.TomoEtomoPatchTrack(path, patch)]);
        Assert.Empty(File.ReadAllLines(Path.Combine(series.TiltStackDir, series.RootName + "_cutviews0.rawtlt")));

        string[] lines = File.ReadAllLines(log);
        int header = Array.FindIndex(lines, l => l.Split(' ', StringSplitOptions.RemoveEmptyEntries) is [.., "resid-nm"]);
        Assert.True(header >= 0);
        var rows = lines.Skip(header + 1).TakeWhile(l => l.Trim().Length > 0).Select(l => l.Split(' ', StringSplitOptions.RemoveEmptyEntries)).ToArray();
        Assert.All(rows, r => Assert.Equal(8, r.Length));
        // View k is the stack's k-th image: the tilts in the stack, in order.
        Assert.Equal([1, 2, 3, 4, 5, 6], rows.Select(r => int.Parse(r[0], CultureInfo.InvariantCulture)));
        Assert.Equal(TomoAngles.Where((_, t) => t != 2).Select(a => (float)a), rows.Select(r => float.Parse(r[2], CultureInfo.InvariantCulture)));
        float[] residuals = rows.Select(r => float.Parse(r[7], CultureInfo.InvariantCulture)).ToArray();
        Assert.All(residuals, r => Assert.InRange(r, .4f, 1f));
        string mean = Assert.Single(lines, l => l.Contains("Residual error mean and sd:"));
        Assert.Equal(residuals.Average(), float.Parse(mean.Split(':')[1].Split(' ', StringSplitOptions.RemoveEmptyEntries)[0], CultureInfo.InvariantCulture), 2);
    }

    [Fact]
    public void ImportedMockAlignmentsCarryTheirAxisAndOffsets()
    {
        Directory.CreateDirectory(root);
        string path = TomoSeries("tsDarktiltImport");
        RunTask("stack", [WorkerCommands.TomoStack(path, TomoOptions<ProcessingOptionsTomoStack>())]);
        var aretomo = TomoOptions<ProcessingOptionsTomoAretomo>(); aretomo.AxisAngle = 85;
        RunTask("aretomo", [WorkerCommands.TomoAretomo(path, aretomo)]);

        var series = new TiltSeries(path);
        var expected = ReadXf(Path.Combine(series.TiltStackDir, series.RootName + ".xf"), (float)TomoPixel);
        series.ImportAlignments(TomoOptions<ProcessingOptionsTomoImportAlignments>());

        Assert.Equal(TomoAngles.Select((_, t) => t != 0), series.UseTilt);
        for (int t = 1, line = 0; t < TomoAngles.Length; t++, line++)
        {
            Assert.Equal(85, series.TiltAxisAngles[t], 3);
            Assert.Equal(expected[line].Offset.X, series.TiltAxisOffsetX[t], 3);
            Assert.Equal(expected[line].Offset.Y, series.TiltAxisOffsetY[t], 3);
        }
    }

    [Fact]
    public void MissAlignmentMergesItsRefinementAndReportsFailedSteps()
    {
        Directory.CreateDirectory(root);
        string config = Path.Combine(root, "infer.yaml");
        File.WriteAllText(config, "synthetic: true\n");
        string Run(string name, string id)
        {
            string path = TomoSeries(name);
            RunTask(id + "-ctf", [WorkerCommands.TomoProcessCTF(path, new ProcessingOptionsMovieCTF { PixelSize = TomoRawPixel, BinTimes = 1, Window = 128, Voltage = 300, Cs = 2.7M, Amplitude = .07M })]);
            return path;
        }

        string path = Run("tsMiss", "refine");
        string resultPath = Path.Combine(root, "missalignment-results", "tsMiss.json");
        var before = new TiltSeries(path);
        RunTask("refine", [WorkerCommands.TomoMissAlignment(path, "miss-alignment", config, TomoPixel, TomoVolume, resultPath)]);

        var result = MissAlignmentResult.Load(resultPath);
        Assert.Equal(8, result.StepsTotal);
        Assert.Equal(0, result.StepsFailed);
        Assert.Equal(7, result.Tilts.Count);
        Assert.All(result.Tilts, t => Assert.True(Math.Abs(t.CorrectionXAngstrom) <= 5 && Math.Abs(t.CorrectionYAngstrom) <= 5));
        Assert.NotNull(result.MedianCorrectionAngstrom);
        Assert.Contains(result.Tilts, t => t.WarpDisplacementAngstrom > 0);
        var after = new TiltSeries(path);
        Assert.Equal(result.Tilts.Select(t => t.CorrectionXAngstrom), after.TiltAxisOffsetX.Zip(before.TiltAxisOffsetX, (a, b) => a - b));
        Assert.Equal(new int3(3, 3, 7), after.GridMovementX.Dimensions);
        Assert.Equal(before.GridCTFDefocus.Values, after.GridCTFDefocus.Values);
        Assert.Equal(7, after.TiltCTFQuality.Count);
        Assert.Equal(before.TiltCTFQuality[4], after.TiltCTFQuality[4]);

        string nanPath = Run("tsMissnan", "diverge");
        string nanResult = Path.Combine(root, "missalignment-results", "tsMissnan.json");
        RunTask("diverge", [WorkerCommands.TomoMissAlignment(nanPath, "miss-alignment", config, TomoPixel, TomoVolume, nanResult)]);
        Assert.Equal([3, 6], MissAlignmentResult.Load(nanResult).FailedSteps);

        string failPath = Run("tsMissfail", "crash");
        byte[] failXml = File.ReadAllBytes(new TiltSeries(failPath).XMLPath);
        string failResult = Path.Combine(root, "missalignment-results", "tsMissfail.json");
        // The tool's own failure is its result; the task succeeds.
        RunTask("crash", [WorkerCommands.TomoMissAlignment(failPath, "miss-alignment", config, TomoPixel, TomoVolume, failResult)]);
        Assert.Equal("miss-alignment exited with code 1", MissAlignmentResult.Load(failResult).Error);
        Assert.Equal(failXml, File.ReadAllBytes(new TiltSeries(failPath).XMLPath));
    }

    [Fact]
    public void DefocusHandEstimationUsesTheTiltMoviesLocalDefocus()
    {
        Directory.CreateDirectory(root);
        string measured = TomoSeries("tsHand"), flat = TomoSeries("tsFlat", new int2(1, 1)), flipped = TomoSeries("tsHandflipped");

        string output = Path.Combine(root, "hand", "estimate.json");
        RunTask("hand", [WorkerCommands.EstimateDefocusHand([measured, flat], TomoVolume, output)]);
        var estimate = DefocusHandEstimate.Load(output);
        Assert.Equal(DefocusHandVerdict.NotFlipped, estimate.Verdict);
        Assert.InRange(estimate.Slope!.Value, .9, 1.1);
        Assert.Equal(7, estimate.Members[0].UsableTilts);
        Assert.Equal((0, 7), (estimate.Members[1].UsableTilts, estimate.Members[1].SkippedTilts));
        Assert.Null(estimate.Members[1].Slope);

        RunTask("hand-flipped", [WorkerCommands.EstimateDefocusHand([flipped], TomoVolume, output)]);
        Assert.Equal(DefocusHandVerdict.Flipped, DefocusHandEstimate.Load(output).Verdict);
    }
}
