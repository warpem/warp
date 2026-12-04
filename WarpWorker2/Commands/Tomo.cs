using System;
using System.Collections.Generic;
using System.IO;
using Warp;
using Warp.Tools;
using Warp.Workers;

namespace WarpWorker2;

static partial class WorkerProcess
{
    [Command(WorkerCommandNames.TomoStack)]
    static void TomoStack(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        ProcessingOptionsTomoStack Options = (ProcessingOptionsTomoStack)Command.Content[1];

        TiltSeries T = new TiltSeries(Path);
        T.StackTilts(Options);
        T.SaveMeta();

        Console.WriteLine($"Created tilt stack for {Path}");
    }

    [Command(WorkerCommandNames.TomoProcessCTF)]
    static void TomoProcessCTF(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        ProcessingOptionsMovieCTF Options = (ProcessingOptionsMovieCTF)Command.Content[1];

        TiltSeries T = new TiltSeries(Path);
        T.ProcessCTFSimultaneous(Options);
        T.SaveMeta();

        Console.WriteLine($"Processed CTF for {Path}");
    }

    [Command(WorkerCommandNames.TomoMatch)]
    static void TomoMatch(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        var Options = (ProcessingOptionsTomoFullMatch)Command.Content[1];
        var TemplatePath = (string)Command.Content[2];

        Image Template = Image.FromFile(TemplatePath);

        string LastMessage = "";
        TiltSeries T = new TiltSeries(Path);
        T.MatchLargeVolume(Options, Template, (fraction, message) =>
        {
            if (message != LastMessage)
            {
                LastMessage = message;
                Console.WriteLine(message);
            }
            return false;
        });

        Template.Dispose();

        Console.WriteLine($"Template-matched {Path}");
    }

    [Command(WorkerCommandNames.TomoReconstruct)]
    static void TomoReconstruct(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        var Options = (ProcessingOptionsTomoFullReconstruction)Command.Content[1];

        string LastMessage = "";
        TiltSeries T = new TiltSeries(Path);
        T.ReconstructFull(Options, (grid, gridElements, message) =>
        {
            if (message != LastMessage)
            {
                LastMessage = message;
                Console.WriteLine(message);
            }
            return false;
        });

        Console.WriteLine($"Reconstructed full tomogram for {Path}");
    }

    [Command(WorkerCommandNames.TomoAutoLevel)]
    static void TomoAutoLevel(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        ProcessingOptionsTomoAutoLevel Options = (ProcessingOptionsTomoAutoLevel)Command.Content[1];

        TiltSeries T = new TiltSeries(Path);
        T.AutoLevel(Options);
        T.SaveMeta();

        Console.WriteLine($"Processed auto-leveling for {Path}");
    }

    [Command(WorkerCommandNames.LoadTomoDenoiser)]
    static void LoadTomoDenoiser(NamedSerializableObject Command)
    {
        DenoiserModel?.Dispose();

        string Path = (string)Command.Content[0];
        int3 WindowSize = (int3)Command.Content[1];
        int BatchSize = (int)Command.Content[2];

        var Architecture = TomoDenoiserArchitecture.FromContent(Command.Content, 3);

        DenoiserModel = Architecture.Create(WindowSize, new[] { DeviceID }, BatchSize);
        DenoiserModel.Load(TomoDenoising.ResolvePath(Path));

        Console.WriteLine($"Denoiser model with window size = {WindowSize}, batch size = {BatchSize} loaded from {Path}" +
                          (Command.Content.Length > 3 ? $", {Architecture}" : ""));
    }

    [Command(WorkerCommandNames.TrainTomoDenoiser)]
    static void TrainTomoDenoiser(NamedSerializableObject command)
    {
        // Training is a standalone queue task; release a prior movie/model before allocating its batches. That includes
        // the resident tomogram denoiser: a task with no Init has a different init fingerprint from the denoising tasks
        // that load it, so the next of those runs LoadTomoDenoiser again.
        ReleaseGpuMemory();
        DenoiserModel?.Dispose();
        DenoiserModel = null;
        try
        {
            TomoDenoising.Train((string[])command.Content[0], (decimal)command.Content[1], (string)command.Content[2], (string)command.Content[3],
                                (int)command.Content[4], DeviceID, TomoDenoiserArchitecture.FromContent(command.Content, 5));
        }
        finally { EmptyTorchCache(); } // the training's peak: activations, gradients, optimizer state
    }

    [Command(WorkerCommandNames.EstimateDefocusHand)]
    static void EstimateDefocusHand(NamedSerializableObject command)
    {
        string[] seriesPaths = (string[])command.Content[0];
        string outputPath = (string)command.Content[2];

        var estimate = DefocusHandEstimate.FromSeriesFiles(seriesPaths, (float3)command.Content[1]);
        estimate.Save(outputPath);

        Console.WriteLine($"Defocus handedness of {seriesPaths.Length} tilt series: {estimate.Verdict}, k = {estimate.Slope:F3} ± {estimate.SlopeStandardError:F3}");
    }

    [Command(WorkerCommandNames.TomoDenoise)]
    static void TomoDenoise(NamedSerializableObject Command)
    {
        if (DenoiserModel == null)
            throw new Exception("No denoiser model loaded");

        string Path = (string)Command.Content[0];
        ProcessingOptionsTomoDenoise Options = (ProcessingOptionsTomoDenoise)Command.Content[1];

        TiltSeries T = new TiltSeries(Path);
        T.Denoise(Options, DenoiserModel);

        Console.WriteLine($"Denoised {Path}");
    }

    [Command(WorkerCommandNames.TomoSlabThumbnails)]
    static void TomoSlabThumbnails(NamedSerializableObject Command)
    {
        int MaxSize = (int)Command.Content[2], SlabVoxels = (int)Command.Content[3];
        foreach (var (Tomogram, Png) in SlabThumbnailTargets((string)Command.Content[0], (decimal)Command.Content[1]))
        {
            var (Gray, Width, Height) = TomogramSlab.RenderFile(Tomogram, SlabVoxels, MaxSize);
            Directory.CreateDirectory(Path.GetDirectoryName(Png)!);
            using Image Thumbnail = new Image(Gray, new int3(Width, Height, 1));
            Thumbnail.WritePNG(Png);
            Console.WriteLine($"Created slab thumbnail {Png}");
        }
    }

    /// <summary>The series' tomogram at <paramref name="pixelSize"/> and, where it exists, its denoised counterpart, each with its slab thumbnail's path. A missing tomogram throws.</summary>
    static IEnumerable<(string Tomogram, string Png)> SlabThumbnailTargets(string seriesPath, decimal pixelSize)
    {
        var T = new TiltSeries(seriesPath);
        string Raw = Path.Combine(T.ProcessingDirectoryName, TiltSeries.ToReconstructionTomogramPath(T.RootName, pixelSize));
        if (!File.Exists(Raw))
            throw new FileNotFoundException($"Reconstruction not found at {Raw}", Raw);
        var Targets = new List<(string, string)> { (Raw, Path.Combine(T.ProcessingDirectoryName, TiltSeries.ToReconstructionSlabThumbnailPath(T.RootName, pixelSize))) };
        string Denoised = Path.Combine(T.ProcessingDirectoryName, TiltSeries.ToReconstructionDenoisedTomogramPath(T.RootName, pixelSize));
        if (File.Exists(Denoised))
            Targets.Add((Denoised, Path.Combine(T.ProcessingDirectoryName, TiltSeries.ToReconstructionDenoisedSlabThumbnailPath(T.RootName, pixelSize))));
        return Targets;
    }

    [Command(WorkerCommandNames.TomoPeakAlign)]
    static void TomoPeakAlign(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        ProcessingOptionsTomoPeakAlign Options = (ProcessingOptionsTomoPeakAlign)Command.Content[1];
        var TemplatePath = (string)Command.Content[2];
        float3[] Positions = (float3[])Command.Content[3];
        float3[] Angles = (float3[])Command.Content[4];

        Image Template = Image.FromFile(TemplatePath);

        TiltSeries T = new TiltSeries(Path);
        T.PeakAlign(Options, Template, Positions, Angles);
        T.SaveMeta();

        Template.Dispose();

        Console.WriteLine($"Performed alignment to peaks for {Path}");
    }

    [Command(WorkerCommandNames.TomoExportParticleSubtomos)]
    static void TomoExportParticleSubtomos(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        var Options = (ProcessingOptionsTomoSubReconstruction)Command.Content[1];
        float3[] Coordinates = (float3[])Command.Content[2];
        float3[] Angles = Command.Content[3] != null ? (float3[])Command.Content[3] : null;

        TiltSeries T = new TiltSeries(Path);
        T.ReconstructSubtomos(Options, Coordinates, Angles);
        T.SaveMeta();

        Console.WriteLine($"Exported {Coordinates.Length / T.NTilts} particles for {Path}");
    }

    [Command(WorkerCommandNames.TomoExportParticleSeries)]
    static void TomoExportParticleSeries(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        var Options = (ProcessingOptionsTomoSubReconstruction)Command.Content[1];
        float3[] Coordinates = (float3[])Command.Content[2];
        float3[] Angles = Command.Content[3] != null ? (float3[])Command.Content[3] : null;
        string PathsRelativeTo = (string)Command.Content[4];
        string PathTableOut = (string)Command.Content[5];

        TiltSeries T = new TiltSeries(Path);
        T.ReconstructParticleSeries(Options, Coordinates, Angles, PathsRelativeTo, out Star TableOut);
        T.SaveMeta();

        if (!string.IsNullOrEmpty(PathTableOut))
            TableOut.Save(PathTableOut);

        ParticleSeriesExportManifest.Capture(T, Options, PathTableOut);

        Console.WriteLine($"Exported {Coordinates.Length / T.NTilts} particles for {Path}");
    }
}
