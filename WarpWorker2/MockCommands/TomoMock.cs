using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Warp;
using Warp.Tools;
using Warp.Workers;

namespace WarpWorker2;

static partial class WorkerProcess
{
    // Mock TomoStack: the real StackTilts does heavy GPU/I-O to write a .st stack.
    // In mock mode just touch the metadata so downstream collection has something to
    // load, and skip the actual stacking — no GPU required.
    [MockCommand(WorkerCommandNames.TomoStack)]
    static void MockTomoStack(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped tilt stack for {Path}");
    }

    [MockCommand(WorkerCommandNames.TomoReconstruct)]
    static void MockTomoReconstruct(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped full reconstruction for {Path}");
    }

    [MockCommand(WorkerCommandNames.TomoAutoLevel)]
    static void MockTomoAutoLevel(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped auto-leveling for {Path}");
    }

    [MockCommand(WorkerCommandNames.LoadTomoDenoiser)]
    static void MockLoadTomoDenoiser(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped denoiser load from {Path}");
    }

    [MockCommand(WorkerCommandNames.EstimateDefocusHand)]
    static void MockEstimateDefocusHand(NamedSerializableObject command)
    {
        string[] seriesPaths = (string[])command.Content[0];
        float3 volume = (float3)command.Content[1];
        string outputPath = (string)command.Content[2];
        if (!(volume.X > 0 && volume.Y > 0 && volume.Z > 0)) throw new ArgumentOutOfRangeException(nameof(volume));

        // Real estimation loads the same series, so the mock fails where it would; every member then agrees on k = 1.
        var members = seriesPaths.Select(path => new DefocusHandMember(1, new TiltSeries(path).UseTilt.Count(u => u), 0, null)).ToArray();
        new DefocusHandEstimate(DefocusHandVerdict.NotFlipped, 1, 0.01, members.Length, members.Length, members).Save(outputPath);
        Console.WriteLine($"[MOCK] Wrote a NotFlipped defocus handedness for {seriesPaths.Length} tilt series to {outputPath}");
    }

    [MockCommand(WorkerCommandNames.TomoDenoise)]
    static void MockTomoDenoise(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped denoising for {Path}");
    }

    [MockCommand(WorkerCommandNames.TrainTomoDenoiser)]
    static void MockTrainTomoDenoiser(NamedSerializableObject command)
    {
        string[] series = (string[])command.Content[0];
        decimal pixelSize = (decimal)command.Content[1];
        string output = (string)command.Content[2], previous = (string)command.Content[3];
        int iterations = (int)command.Content[4];
        var architecture = TomoDenoiserArchitecture.FromContent(command.Content, 5);
        if (iterations < 1) throw new ArgumentOutOfRangeException(nameof(iterations));

        // Real training reads the same half-tomograms, so the mock fails where it would.
        TomoDenoising.HalfTomograms(series, pixelSize);
        // The mock has no pretrained weights to read; it accepts the token real workers resolve to their installation's model.
        if (!string.IsNullOrEmpty(previous) && previous != TomoDenoising.PretrainedModel) MockValidateModel(previous);
        MockDirectory(output);
        // Real training reports progress beside its model at these iterations; the mock walks the same file through them.
        for (int iteration = 1; iteration <= iterations; iteration++)
            if (TomoDenoising.ReportsProgress(iteration, iterations))
            {
                new TrainingProgress(iteration, iterations, 1, 1, 1f / iteration).Write(TrainingProgress.PathFor(output));
                MockPause();
            }
        File.WriteAllText(output, JsonSerializer.Serialize(new
        {
            format = MockModelFormat, synthetic = true, provenance = MockProvenance, trainingSeries = series, iterations,
            depth = architecture.Depth, progressiveDepth = architecture.ProgressiveDepth, maxWidth = architecture.MaxWidth
        }));
        File.Delete(TrainingProgress.PathFor(output));
        Console.WriteLine($"[MOCK] Wrote synthetic tomogram denoiser marker for {series.Length} series (not a Torch model): {output}");
    }

    [MockCommand(WorkerCommandNames.TomoPeakAlign)]
    static void MockTomoPeakAlign(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped peak alignment for {Path}");
    }

    // Touch the metadata so the orchestrator's onSuccess hook (which builds the 3D
    // output STAR table from the loaded tilt-series meta) has something to load.
    [MockCommand(WorkerCommandNames.TomoExportParticleSubtomos)]
    static void MockTomoExportParticleSubtomos(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped subtomo export for {Path}");
    }

    // 2D export is not exercised in mock mode: the real worker writes the per-series
    // temp STAR file that onSuccess reads back, which the mock does not produce.
    [MockCommand(WorkerCommandNames.TomoExportParticleSeries)]
    static void MockTomoExportParticleSeries(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped particle-series export for {Path}");
    }

    // Touch the metadata so anything downstream that loads it has a file to read.
    [MockCommand(WorkerCommandNames.TomoProcessCTF)]
    static void MockTomoProcessCTF(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped CTF for {Path}");
    }

    [MockCommand(WorkerCommandNames.TomoMatch)]
    static void MockTomoMatch(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped template matching for {Path}");
    }

    // The external alignment tools (AreTomo/Etomo) are not exercisable in mock mode:
    // the orchestrator's onSuccess imports the alignment files they produce, which the
    // mock does not generate. Touch the meta so a LoadMeta downstream still succeeds.
    [MockCommand(WorkerCommandNames.TomoAretomo)]
    static void MockTomoAretomo(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped AreTomo for {Path}");
    }

    [MockCommand(WorkerCommandNames.TomoAretomo3)]
    static void MockTomoAretomo3(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped AreTomo3 for {Path}");
    }

    [MockCommand(WorkerCommandNames.TomoEtomoFiducials)]
    static void MockTomoEtomoFiducials(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped Etomo fiducials for {Path}");
    }

    [MockCommand(WorkerCommandNames.TomoEtomoPatchTrack)]
    static void MockTomoEtomoPatchTrack(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];

        TiltSeries T = new TiltSeries(Path);
        T.SaveMeta();

        Console.WriteLine($"[MOCK] Skipped Etomo patch tracking for {Path}");
    }
}
