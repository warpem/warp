using System;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Warp.Workers;

namespace WarpWorker2;

static partial class WorkerProcess
{
    [Command(WorkerCommandNames.WaitAsyncTasks)]
    static void WaitAsyncTasks(NamedSerializableObject command)
    {
        Console.Write("Waiting for all async tasks to finish...");

        GlobalTasks.WaitAll();

        Console.WriteLine($" Done");
    }

    [Command(WorkerCommandNames.GcCollect)]
    static void GcCollect(NamedSerializableObject command)
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);

        Console.WriteLine("Garbage collection performed");
    }

    [Command(WorkerCommandNames.SetHeaderlessParams)]
    static void SetHeaderlessParams(NamedSerializableObject command)
    {
        HeaderlessDims = (int2)command.Content[0];
        HeaderlessOffset = (long)command.Content[1];
        HeaderlessType = (string)command.Content[2];

        Console.WriteLine($"Set headerless parameters to {HeaderlessDims}, {HeaderlessOffset}, {HeaderlessType}");
    }

    [Command(WorkerCommandNames.LoadGainRef)]
    static void LoadGainRef(NamedSerializableObject command)
    {
        // Cleared, not only disposed: an Init without a gain or defect map, or one that fails below, must not leave the
        // next movie a disposed map to apply.
        GainRef?.Dispose(); GainRef = null;
        DefectMap?.Dispose(); DefectMap = null;

        string GainPath = (string)command.Content[0];
        bool FlipX = (bool)command.Content[1];
        bool FlipY = (bool)command.Content[2];
        bool Transpose = (bool)command.Content[3];
        string DefectsPath = (string)command.Content[4];

        if (!string.IsNullOrEmpty(GainPath))
        {
            GainRef = LoadAndPrepareGainReference(GainPath, FlipX, FlipY, Transpose);
        }
        if (!string.IsNullOrEmpty(DefectsPath))
        {
            DefectMap = LoadAndPrepareDefectMap(DefectsPath, FlipX, FlipY, Transpose);
        }

        Console.WriteLine($"Loaded gain reference and defect map: {GainRef}, {FlipX}, {FlipY}, {Transpose}, {DefectsPath}");
    }

    [Command(WorkerCommandNames.LoadStack)]
    static void LoadStack(NamedSerializableObject command)
    {
        string Path = (string)command.Content[0];
        decimal ScaleFactor = (decimal)command.Content[1];
        int EERGroupFrames = (int)command.Content[2];
        bool CorrectGain = (bool)command.Content[3];

        HeaderEER.GroupNFrames = EERGroupFrames;

        // A load that fails half-way leaves a stack that holds no movie in full.
        OriginalStackSource = null;
        OriginalStack = LoadAndPrepareStack(Path, ScaleFactor, CorrectGain);
        OriginalStackOwner = Helper.PathToNameWithExtension(Path);
        OriginalStackSource = new StackSource(System.IO.Path.GetFullPath(Path), ScaleFactor, EERGroupFrames, CorrectGain, _currentTask?.TaskId);
        // Storage is idle while this movie is processed: read the next one meanwhile.
        MoviePrefetch.StartNext(PrefetchQueue, PrefetchStages, Path);

        Console.WriteLine($"Loaded stack: {OriginalStack}, {ScaleFactor}, {(StackResident ? "kept on the GPU" : "on the host")}");
    }
}
