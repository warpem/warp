using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Xml.XPath;
using Warp.Tools;
using Warp.Workers;
using ZLinq;

namespace Warp;

/// <summary>
/// The parts of a tilt series' alignment that MissAlignment refines, read from the metadata it writes: per-tilt axis
/// offsets (Å), and the image and volume warp grids (Å). A grid the file does not contain is null.
/// </summary>
public sealed class MissAlignmentAlignment
{
    public float[] AxisOffsetX { get; init; }
    public float[] AxisOffsetY { get; init; }
    public CubicGrid MovementX { get; init; }
    public CubicGrid MovementY { get; init; }
    public LinearGrid4D VolumeWarpX { get; init; }
    public LinearGrid4D VolumeWarpY { get; init; }
    public LinearGrid4D VolumeWarpZ { get; init; }

    /// <summary>
    /// Reads the refined alignment of a series with <paramref name="nTilts"/> tilts. The file is read on its own terms,
    /// not through <see cref="TiltSeries.LoadMeta"/>: MissAlignment writes attributes Warp's reader rejects, and that
    /// reader falls back to defaults on any error. Missing offsets, a tilt count that differs, or non-finite values throw.
    /// </summary>
    public static MissAlignmentAlignment Read(string xmlPath, int nTilts)
    {
        try
        {
            XPathNavigator root;
            using (Stream stream = File.OpenRead(xmlPath))
                root = new XPathDocument(stream).CreateNavigator();

            float[] Offsets(string name)
            {
                XPathNavigator node = root.SelectSingleNode("//" + name) ?? throw new InvalidDataException($"{name} is missing.");
                float[] values = node.Value.Split((char[])null, StringSplitOptions.RemoveEmptyEntries)
                                     .Select(v => float.Parse(v, CultureInfo.InvariantCulture)).ToArray();
                if (values.Length != nTilts)
                    throw new InvalidDataException($"{name} has {values.Length} values for {nTilts} tilts.");
                return Finite(values, name);
            }
            CubicGrid Cubic(string name) => root.SelectSingleNode("//" + name) is { } node ? Checked(CubicGrid.Load(node), name) : null;
            LinearGrid4D Linear(string name) => root.SelectSingleNode("//" + name) is { } node ? Checked(LinearGrid4D.Load(node), name) : null;

            return new MissAlignmentAlignment
            {
                AxisOffsetX = Offsets("AxisOffsetX"), AxisOffsetY = Offsets("AxisOffsetY"),
                MovementX = Cubic("GridMovementX"), MovementY = Cubic("GridMovementY"),
                VolumeWarpX = Linear("GridVolumeWarpX"), VolumeWarpY = Linear("GridVolumeWarpY"), VolumeWarpZ = Linear("GridVolumeWarpZ")
            };
        }
        catch (Exception e) when (e is FormatException or OverflowException or ArgumentNullException or IndexOutOfRangeException or System.Xml.XmlException)
        {
            throw new InvalidDataException($"The refined alignment in {xmlPath} cannot be read: {e.Message}", e);
        }
        catch (InvalidDataException e)
        {
            throw new InvalidDataException($"The refined alignment in {xmlPath} cannot be read: {e.Message}", e);
        }
    }

    static float[] Finite(float[] values, string name) =>
        values.All(float.IsFinite) ? values : throw new InvalidDataException($"{name} has non-finite values.");
    static CubicGrid Checked(CubicGrid grid, string name) { Finite(grid.Values, name); return grid; }
    static LinearGrid4D Checked(LinearGrid4D grid, string name) { Finite(grid.Values, name); return grid; }
}

/// <summary>
/// One tilt's change from a MissAlignment run: the axis offset correction (refined minus previous, Å) and the largest
/// change of the image warp grid among its nodes for this tilt (Å). Volume warp grids are merged but not summarized here.
/// </summary>
public sealed record MissAlignmentTilt(int Index, float Angle, bool Used, float CorrectionXAngstrom, float CorrectionYAngstrom,
                                       float WarpDisplacementAngstrom);

/// <summary>
/// The outcome of a MissAlignment run on one series. A step is one refinement iteration; it failed when its final loss
/// is not finite or absent, in which case MissAlignment kept the alignment it started that step with.
/// <see cref="MedianCorrectionAngstrom"/> is the median length of the axis offset corrections over used tilts, null
/// when no tilt is used. <see cref="FailedSteps"/> are 1-based iteration numbers. <see cref="Error"/> says why the tool
/// itself failed, exiting with an error or leaving no usable refinement; the series is then unchanged and the other
/// values are empty.
/// </summary>
public sealed record MissAlignmentResult(int StepsTotal, int StepsFailed, IReadOnlyList<int> FailedSteps, float? MedianCorrectionAngstrom,
                                         IReadOnlyList<MissAlignmentTilt> Tilts, string Error = "")
{
    static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    public static MissAlignmentResult Failed(string error) => new(0, 0, [], null, [], error);

    /// <summary>Atomic, so a reader never sees half a file.</summary>
    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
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

    public static MissAlignmentResult Load(string path) => JsonSerializer.Deserialize<MissAlignmentResult>(File.ReadAllText(path), JsonOptions);
}

/// <summary>A prepared working folder and the SHA-256 of the metadata copy in it, which a run that refines anything rewrites.</summary>
public sealed record MissAlignmentWork(string Directory, string MetadataHash);

/// <summary>
/// Runs of MissAlignment's <c>infer</c> on one tilt series at a time. Each series gets a private working folder,
/// <see cref="TiltSeries.MissAlignmentDir"/>, holding a copy of its metadata; the tool rewrites that copy and leaves one
/// <c>iter{k}</c> folder per refinement step. Only the refined offsets and warp grids come back into the series' own
/// metadata, so everything else in it (CTF diagnostics, excluded tilts, extensions) stays as it was.
/// </summary>
public static class MissAlignment
{
    public const string LossFileSuffix = "_alignment_loss.json";

    public static string WorkingMetadataPath(TiltSeries series) => Path.Combine(series.MissAlignmentDir, series.RootName + ".xml");

    /// <summary>
    /// Empties the series' working folder and writes its metadata there, with an absolute data directory so the tool finds
    /// the tilt averages, and the volume dimensions the tool requires. A series without a detector size reads it from its
    /// first tilt's average.
    /// </summary>
    public static MissAlignmentWork Prepare(TiltSeries series, float3 volumeDimensionsPhysical, string configPath)
    {
        if (!(volumeDimensionsPhysical.X > 0 && volumeDimensionsPhysical.Y > 0 && volumeDimensionsPhysical.Z > 0))
            throw new ArgumentOutOfRangeException(nameof(volumeDimensionsPhysical), "The volume dimensions must be positive.");
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"MissAlignment configuration not found: {configPath}", configPath);

        string directory = series.MissAlignmentDir;
        if (Directory.Exists(directory))
            Directory.Delete(directory, true);
        Directory.CreateDirectory(directory);

        var copy = new TiltSeries(series.Path);
        if (!(copy.ImageDimensionsPhysical.X > 0 && copy.ImageDimensionsPhysical.Y > 0))
            copy.LoadMovieSizes();
        copy.DataDirectoryName = Path.GetFullPath(copy.DataOrProcessingDirectoryName);
        copy.VolumeDimensionsPhysical = volumeDimensionsPhysical;
        copy.Path = Path.Combine(directory, copy.Name);
        copy.SaveMeta();
        return new(directory, MetadataHash(WorkingMetadataPath(series)));
    }

    /// <summary>
    /// One run on the series at <paramref name="seriesPath"/>: prepares its working folder, runs the tool on the GPU
    /// <paramref name="device"/> through <paramref name="runTool"/>, and collects the result into the series' metadata as
    /// it is on disk after the run. The tool's own failure, an <see cref="ExternalToolException"/> from
    /// <paramref name="runTool"/> or a refinement <see cref="Collect"/> rejects, is saved as a result with an
    /// <see cref="MissAlignmentResult.Error"/> and leaves the series unchanged; anything else throws.
    /// </summary>
    /// <param name="parentVisibleDevices">The worker's own CUDA_VISIBLE_DEVICES, see <see cref="VisibleDevices"/>.</param>
    public static MissAlignmentResult Run(string seriesPath, string executable, string configPath, decimal stackPixelSize,
                                          float3 volumeDimensionsPhysical, string resultPath, int device, string parentVisibleDevices,
                                          Action<ProcessStartInfo> runTool)
    {
        var series = new TiltSeries(seriesPath);
        series.ThrowIfMetaUnreadable();
        MissAlignmentWork work = Prepare(series, volumeDimensionsPhysical, configPath);

        var info = new ProcessStartInfo { FileName = executable, WorkingDirectory = work.Directory };
        foreach (string argument in Arguments(configPath, stackPixelSize, work.Directory))
            info.ArgumentList.Add(argument);
        // MissAlignment otherwise spreads over every visible device.
        info.Environment["CUDA_VISIBLE_DEVICES"] = VisibleDevices(parentVisibleDevices, device);
        string error = null;
        try { runTool(info); }
        catch (ExternalToolException e) { error = e.Message; }

        var current = new TiltSeries(seriesPath);
        current.ThrowIfMetaUnreadable();
        if (error == null)
            try { return Collect(current, work, resultPath); }
            catch (Exception e) when (e is FileNotFoundException or InvalidDataException) { error = e.Message; }

        var failed = MissAlignmentResult.Failed(error);
        failed.Save(resultPath);
        return failed;
    }

    /// <summary>
    /// The arguments for one run. <paramref name="configPath"/> is the caller's inference configuration; the working
    /// folder overrides the data directory it names, so one configuration serves every series.
    /// </summary>
    public static string[] Arguments(string configPath, decimal stackPixelSize, string workingDirectory) =>
    [
        "infer", "--config-file", Path.GetFullPath(configPath),
        "--prepare-stacks", stackPixelSize.ToString(CultureInfo.InvariantCulture),
        "--data-directory", Path.GetFullPath(workingDirectory)
    ];

    /// <summary>
    /// The CUDA_VISIBLE_DEVICES that leaves the tool only <paramref name="device"/>, numbered as the worker sees devices:
    /// the worker's own list, if it has one, maps that index to a physical device.
    /// </summary>
    public static string VisibleDevices(string parentVisibleDevices, int device)
    {
        if (device < 0) throw new ArgumentOutOfRangeException(nameof(device));
        if (string.IsNullOrWhiteSpace(parentVisibleDevices))
            return device.ToString(CultureInfo.InvariantCulture);
        string[] visible = parentVisibleDevices.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (device >= visible.Length)
            throw new ArgumentOutOfRangeException(nameof(device), $"Device {device} is not among the visible devices '{parentVisibleDevices}'.");
        return visible[device];
    }

    /// <summary>
    /// The final loss in one step's loss file, null when it has none. Python's JSON writer spells non-finite floats as
    /// bare NaN, Infinity and -Infinity, which standard JSON does not allow; those are read as the values they name.
    /// </summary>
    public static double? ParseFinalLoss(string json)
    {
        var options = new JsonSerializerOptions { NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals };
        return JsonSerializer.Deserialize<LossFile>(QuoteNamedFloats(json), options)?.FinalLoss;
    }

    public static bool IsFailed(double? finalLoss) => !(finalLoss is { } loss && double.IsFinite(loss));

    /// <summary>The final loss of each refinement step in the working folder, by 1-based step number; a step without a loss file has none.</summary>
    public static (int Step, double? FinalLoss)[] ReadSteps(string workingDirectory, string rootName)
    {
        var steps = new List<(int, double?)>();
        foreach (string directory in Directory.EnumerateDirectories(workingDirectory, "iter*"))
        {
            if (!int.TryParse(Path.GetFileName(directory).AsSpan(4), NumberStyles.None, CultureInfo.InvariantCulture, out int step) || step < 1)
                continue;
            string loss = Path.Combine(directory, rootName + LossFileSuffix);
            steps.Add((step, File.Exists(loss) ? ParseFinalLoss(File.ReadAllText(loss)) : null));
        }
        return steps.OrderBy(s => s.Item1).ToArray();
    }

    /// <summary>
    /// Replaces the series' axis offsets and the warp grids the refined alignment contains, and summarizes the change.
    /// The series is changed in memory only.
    /// </summary>
    public static MissAlignmentResult Merge(TiltSeries series, MissAlignmentAlignment refined, IReadOnlyList<(int Step, double? FinalLoss)> steps)
    {
        int n = series.NTilts;
        if (refined.AxisOffsetX.Length != n || refined.AxisOffsetY.Length != n)
            throw new InvalidDataException($"The refined alignment has {refined.AxisOffsetX.Length} tilts; the series has {n}.");

        float[] displacement = WarpDisplacement(series.GridMovementX, series.GridMovementY,
                                                refined.MovementX ?? series.GridMovementX, refined.MovementY ?? series.GridMovementY, n);
        var tilts = new MissAlignmentTilt[n];
        for (int t = 0; t < n; t++)
            tilts[t] = new(t, series.Angles[t], series.UseTilt[t],
                           refined.AxisOffsetX[t] - series.TiltAxisOffsetX[t], refined.AxisOffsetY[t] - series.TiltAxisOffsetY[t], displacement[t]);

        series.TiltAxisOffsetX = refined.AxisOffsetX.ToArray();
        series.TiltAxisOffsetY = refined.AxisOffsetY.ToArray();
        if (refined.MovementX != null) series.GridMovementX = refined.MovementX;
        if (refined.MovementY != null) series.GridMovementY = refined.MovementY;
        if (refined.VolumeWarpX != null) series.GridVolumeWarpX = refined.VolumeWarpX;
        if (refined.VolumeWarpY != null) series.GridVolumeWarpY = refined.VolumeWarpY;
        if (refined.VolumeWarpZ != null) series.GridVolumeWarpZ = refined.VolumeWarpZ;

        float[] corrections = tilts.Where(t => t.Used).Select(t => MathF.Sqrt(t.CorrectionXAngstrom * t.CorrectionXAngstrom + t.CorrectionYAngstrom * t.CorrectionYAngstrom))
                                   .OrderBy(v => v).ToArray();
        float? median = corrections.Length == 0 ? null
                        : corrections.Length % 2 == 1 ? corrections[corrections.Length / 2]
                        : (corrections[corrections.Length / 2 - 1] + corrections[corrections.Length / 2]) / 2;
        int[] failed = steps.Where(s => IsFailed(s.FinalLoss)).Select(s => s.Step).ToArray();
        return new(steps.Count, failed.Length, failed, median, tilts);
    }

    /// <summary>
    /// After the tool finished: reads the refined alignment and the steps from the working folder, merges them into the
    /// series' own metadata and saves both it and the result. A refined alignment that is missing, unreadable or still the
    /// prepared copy, or a folder without refinement steps, throws and changes nothing.
    /// </summary>
    public static MissAlignmentResult Collect(TiltSeries series, MissAlignmentWork work, string resultPath)
    {
        string refinedPath = WorkingMetadataPath(series);
        if (!File.Exists(refinedPath))
            throw new FileNotFoundException($"MissAlignment left no refined alignment for {series.RootName} at {refinedPath}.", refinedPath);
        if (MetadataHash(refinedPath) == work.MetadataHash)
            throw new InvalidDataException($"MissAlignment did not rewrite the alignment of {series.RootName} at {refinedPath}.");
        var steps = ReadSteps(series.MissAlignmentDir, series.RootName);
        if (steps.Length == 0)
            throw new InvalidDataException($"MissAlignment left no refinement steps for {series.RootName} in {series.MissAlignmentDir}.");
        var refined = MissAlignmentAlignment.Read(refinedPath, series.NTilts);
        var result = Merge(series, refined, steps);
        series.SaveMeta();
        result.Save(resultPath);
        return result;
    }

    static string MetadataHash(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));

    /// <summary>For each tilt, the largest change of the image warp among the grid nodes, both grids sampled on the refined grid's nodes and one layer per tilt.</summary>
    static float[] WarpDisplacement(CubicGrid previousX, CubicGrid previousY, CubicGrid refinedX, CubicGrid refinedY, int nTilts)
    {
        var dims = new int3(Math.Max(refinedX.Dimensions.X, refinedY.Dimensions.X), Math.Max(refinedX.Dimensions.Y, refinedY.Dimensions.Y), nTilts);
        float[] OnNodes(CubicGrid grid) => grid.Dimensions == dims ? grid.Values : grid.Resize(dims).Values;
        float[] px = OnNodes(previousX), py = OnNodes(previousY), rx = OnNodes(refinedX), ry = OnNodes(refinedY);
        int slice = dims.X * dims.Y;
        var result = new float[nTilts];
        for (int t = 0; t < nTilts; t++)
            for (int i = t * slice; i < (t + 1) * slice; i++)
            {
                float dx = rx[i] - px[i], dy = ry[i] - py[i];
                result[t] = Math.Max(result[t], MathF.Sqrt(dx * dx + dy * dy));
            }
        return result;
    }

    sealed record LossFile([property: JsonPropertyName("final_loss")] double? FinalLoss);

    /// <summary>Quotes bare NaN, Infinity and -Infinity outside strings, as <see cref="JsonNumberHandling.AllowNamedFloatingPointLiterals"/> expects them.</summary>
    static string QuoteNamedFloats(string json)
    {
        var output = new StringBuilder(json.Length + 16);
        bool inString = false;
        for (int i = 0; i < json.Length; i++)
        {
            char c = json[i];
            if (inString)
            {
                output.Append(c);
                if (c == '\\' && i + 1 < json.Length) output.Append(json[++i]);
                else if (c == '"') inString = false;
                continue;
            }
            if (c == '"') { inString = true; output.Append(c); continue; }
            string literal = new[] { "-Infinity", "Infinity", "NaN" }.FirstOrDefault(l => string.CompareOrdinal(json, i, l, 0, l.Length) == 0);
            if (literal != null)
            {
                output.Append('"').Append(literal).Append('"');
                i += literal.Length - 1;
                continue;
            }
            output.Append(c);
        }
        return output.ToString();
    }
}
