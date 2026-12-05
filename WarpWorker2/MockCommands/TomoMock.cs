using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Warp.Workers;

namespace WarpWorker2;

// Tilt-series mocks write the files the real commands write, at the same paths, dimensions and pixel sizes, with
// synthetic content: float32 MRCs where the real ones are 16-bit, and a specimen of Gaussian blobs, one per cell of a
// lattice in Å, that the reconstruction shows and template matching finds.
static partial class WorkerProcess
{
    const float MockBlobCellAngstrom = 320, MockBlobSigmaAngstrom = 40;
    // The denoiser LoadTomoDenoiser loaded; null like the real worker's model when none is.
    static string MockTomoDenoiser;

    /// <summary>The tilt movies and the geometry the real LoadMovieData sets from them. Their averages must exist, as for the real load.</summary>
    static (Movie[] Movies, int2 Scaled) MockLoadTilts(TiltSeries series, ProcessingOptionsBase options)
    {
        if (series.TiltMoviePaths.Length != series.NTilts)
            throw new Exception("A valid path is needed for each tilt.");
        var movies = series.TiltMoviePaths.Select(m => new Movie(Path.Combine(series.DataOrProcessingDirectoryName, m))).ToArray();
        int2 scaled = series.SetScaledImageGeometry(options, MapHeader.ReadFromFile(movies[0].DataPath).Dimensions);
        foreach (Movie movie in movies)
            if (!File.Exists(movie.AveragePath))
                throw new FileNotFoundException($"Tilt average not found at {movie.AveragePath}", movie.AveragePath);
        return (movies, scaled);
    }

    static int[] MockUsedTilts(TiltSeries series) => Enumerable.Range(0, series.NTilts).Where(t => series.UseTilt[t]).ToArray();

    static int3 MockBlobCell(float3 angstrom) =>
        new((int)MathF.Floor(angstrom.X / MockBlobCellAngstrom), (int)MathF.Floor(angstrom.Y / MockBlobCellAngstrom), (int)MathF.Floor(angstrom.Z / MockBlobCellAngstrom));

    static float3 MockBlobCentre(uint seed, int3 cell)
    {
        uint layout = seed ^ 0x9E3779B9u;
        return (new float3(cell) + .5f) * MockBlobCellAngstrom +
               new float3(MockNoise(layout, cell.X, cell.Y, cell.Z * 3), MockNoise(layout, cell.X, cell.Y, cell.Z * 3 + 1), MockNoise(layout, cell.X, cell.Y, cell.Z * 3 + 2)) * 60;
    }

    /// <summary>The specimen's density at a position in Å, between 0 and 1.</summary>
    static float MockBlob(uint seed, float3 angstrom)
    {
        float3 d = angstrom - MockBlobCentre(seed, MockBlobCell(angstrom));
        return MathF.Exp(-d.LengthSq() / (2 * MockBlobSigmaAngstrom * MockBlobSigmaAngstrom));
    }

    /// <summary>The blobs whose centres lie inside a volume of <paramref name="dims"/> voxels at <paramref name="pixelSize"/>, as cells.</summary>
    static int3[] MockBlobCells(uint seed, int3 dims, float pixelSize)
    {
        float3 extent = new float3(dims) * pixelSize;
        int3 cells = MockBlobCell(extent) + 1;
        var inside = new List<int3>();
        for (int z = 0; z < cells.Z; z++)
            for (int y = 0; y < cells.Y; y++)
                for (int x = 0; x < cells.X; x++)
                {
                    float3 c = MockBlobCentre(seed, new int3(x, y, z));
                    if (c.X >= 0 && c.Y >= 0 && c.Z >= 0 && c.X < extent.X && c.Y < extent.Y && c.Z < extent.Z)
                        inside.Add(new int3(x, y, z));
                }
        return inside.ToArray();
    }

    [MockCommand(WorkerCommandNames.TomoStack)]
    static void MockTomoStack(NamedSerializableObject command)
    {
        string path = (string)command.Content[0];
        var options = (ProcessingOptionsTomoStack)command.Content[1];

        var series = new TiltSeries(path);
        var (_, scaled) = MockLoadTilts(series, options);
        series.VolumeDimensionsPhysical = options.DimensionsPhysical;

        int[] used = MockUsedTilts(series);
        float[][] tilts = used.Select(t =>
        {
            uint seed = MockSeed(series.TiltMoviePaths[t]);
            var plane = new float[scaled.X * scaled.Y];
            for (int y = 0; y < scaled.Y; y++)
                for (int x = 0; x < scaled.X; x++)
                    plane[y * scaled.X + x] = MockMicrograph(seed, x, y, scaled.X, scaled.Y);
            return plane;
        }).ToArray();

        MockWriteMrc(series.TiltStackPath, new int3(scaled.X, scaled.Y, used.Length), (float)options.BinnedPixelSizeMean, (x, y, z) => tilts[z][y * scaled.X + x]);
        File.WriteAllLines(series.AngleFilePath, used.Select(t => series.Angles[t].ToString("F2", CultureInfo.InvariantCulture)));
        for (int i = 0; i < used.Length; i++)
        {
            var (gray, width, height) = MicrographPreview.Render(tilts[i], scaled.X, scaled.Y, Math.Max(scaled.X, scaled.Y));
            MockWritePng(series.TiltStackThumbnailPath(series.TiltMoviePaths[used[i]]), width, height, (x, y) => (byte)gray[(height - 1 - y) * width + x]);
        }
        series.SaveMeta();

        Console.WriteLine($"[MOCK] Synthetic tilt stack of {used.Length} tilts for {path}");
    }

    /// <summary>
    /// What an aligner leaves for ImportAlignments, all in the tilt-stack folder: an IMOD .xf with one line per used,
    /// uncut tilt (shifts in stack pixels), a .tlt of angles refined by up to 0.3°, and a _cutviews0.rawtlt of the angles
    /// it excluded, which is empty unless AreTomo aligns a series whose path contains "darktilt"; Etomo cuts none. A
    /// searched axis lands within 1.5° of the requested one; a fixed axis is kept exactly. The Etomo tools also leave
    /// tiltalign's align.log, whose per-view residual table numbers the views by their place in the stack.
    /// </summary>
    static void MockAlign(string path, decimal axisAngle, bool searchAxis, string tool)
    {
        var series = new TiltSeries(path);
        if (!File.Exists(series.TiltStackPath))
            throw new FileNotFoundException($"Tilt stack not found at {series.TiltStackPath}", series.TiltStackPath);
        MapHeader stack = MapHeader.ReadFromFile(series.TiltStackPath);
        int[] used = MockUsedTilts(series);
        if (stack.Dimensions.Z != used.Length)
            throw new InvalidDataException($"{series.TiltStackPath} holds {stack.Dimensions.Z} images; the series uses {used.Length} tilts.");

        uint seed = MockSeed(path);
        float axis = (float)axisAngle + (searchAxis ? 1.5f * MockNoise(seed, 0, 0, 7) : 0);
        int[] cut = tool.StartsWith("AreTomo", StringComparison.Ordinal) && MockVariant(path, "darktilt") ? [used.OrderByDescending(t => Math.Abs(series.Angles[t])).First()] : [];
        // An .xf line rotates the tilt image by −axis (ImportAlignments reads the axis as atan2(−a21, a11)).
        Matrix3 rotation = Matrix3.RotateZ(-axis * Helper.ToRad);
        float stackPixel = stack.PixelSize.X;

        var xf = new List<string>();
        var tlt = new List<string>();
        foreach (int t in used.Except(cut))
        {
            // ImportAlignments reads the offset in Å as Rᵀ·(−dx, −dy) times the stack's pixel size.
            float3 offset = new float3(25 * MockNoise(seed, t, 0, 8), 25 * MockNoise(seed, t, 0, 9), 0);
            float3 shift = rotation * (offset / stackPixel);
            xf.Add(string.Join(' ', new[] { rotation.M11, rotation.M12, rotation.M21, rotation.M22, -shift.X, -shift.Y }
                                        .Select(v => v.ToString("F7", CultureInfo.InvariantCulture))));
            tlt.Add((series.Angles[t] + .3f * MockNoise(seed, t, 0, 10)).ToString("F2", CultureInfo.InvariantCulture));
        }
        File.WriteAllLines(Path.Combine(series.TiltStackDir, series.RootName + ".xf"), xf);
        File.WriteAllLines(Path.Combine(series.TiltStackDir, series.RootName + ".tlt"), tlt);
        File.WriteAllLines(Path.Combine(series.TiltStackDir, series.RootName + "_cutviews0.rawtlt"),
                           cut.Select(t => series.Angles[t].ToString("F2", CultureInfo.InvariantCulture)));
        if (tool.StartsWith("Etomo", StringComparison.Ordinal))
            File.WriteAllLines(Path.Combine(series.TiltStackDir, "align.log"), MockTiltAlignLog(series, used, axis, seed));

        Console.WriteLine($"[MOCK] Synthetic {tool} alignment for {path}: axis {axis:F2}°, {cut.Length} tilts cut");
    }

    /// <summary>tiltalign's solution table (residuals in nm, growing towards high tilt) and its mean residual line.</summary>
    static IEnumerable<string> MockTiltAlignLog(TiltSeries series, int[] used, float axis, uint seed)
    {
        var residuals = new List<float>();
        yield return " Projection points used in this fit";
        yield return "";
        yield return " view   rotation    tilt    deltilt     mag      dmag      skew    resid-nm";
        for (int view = 0; view < used.Length; view++)
        {
            int t = used[view];
            float residual = 0.4f + 0.1f * MathF.Abs(MockNoise(seed, t, 0, 11)) + MathF.Abs(series.Angles[t]) / 200;
            residuals.Add(residual);
            yield return string.Format(CultureInfo.InvariantCulture, "{0,5} {1,9:F1} {2,9:F2} {3,8:F2} {4,9:F4} {5,9:F4} {6,8:F2} {7,9:F3}",
                                       view + 1, axis, series.Angles[t], 0f, 1f, 0f, 0f, residual);
        }
        float mean = residuals.Count == 0 ? 0 : residuals.Average();
        float sd = residuals.Count == 0 ? 0 : MathF.Sqrt(residuals.Select(r => (r - mean) * (r - mean)).Average());
        yield return "";
        yield return string.Format(CultureInfo.InvariantCulture, " Residual error mean and sd:   {0,8:F3} {1,8:F3} nm", mean, sd);
    }

    [MockCommand(WorkerCommandNames.TomoAretomo)]
    static void MockTomoAretomo(NamedSerializableObject command)
    {
        var options = (ProcessingOptionsTomoAretomo)command.Content[1];
        MockAlign((string)command.Content[0], options.AxisAngle, options.DoAxisSearch, "AreTomo");
    }

    [MockCommand(WorkerCommandNames.TomoAretomo3)]
    static void MockTomoAretomo3(NamedSerializableObject command)
    {
        var options = (ProcessingOptionsTomoAretomo3)command.Content[1];
        MockAlign((string)command.Content[0], options.AxisAngle, options.DoAxisSearch, "AreTomo3");
    }

    // Etomo produces the alignment files in its tilt-alignment step only.
    [MockCommand(WorkerCommandNames.TomoEtomoFiducials)]
    static void MockTomoEtomoFiducials(NamedSerializableObject command)
    {
        var options = (ProcessingOptionsTomoEtomoFiducials)command.Content[1];
        if (options.DoTiltAlign)
            MockAlign((string)command.Content[0], options.AxisAngle, options.DoAxisAngleSearch, "Etomo fiducial");
    }

    [MockCommand(WorkerCommandNames.TomoEtomoPatchTrack)]
    static void MockTomoEtomoPatchTrack(NamedSerializableObject command)
    {
        var options = (ProcessingOptionsTomoEtomoPatch)command.Content[1];
        if (options.DoTiltAlign)
            MockAlign((string)command.Content[0], options.AxisAngle, options.DoAxisAngleSearch, "Etomo patch-tracking");
    }

    [MockCommand(WorkerCommandNames.TomoProcessCTF)]
    static void MockTomoProcessCTF(NamedSerializableObject command)
    {
        string path = (string)command.Content[0];
        var options = (ProcessingOptionsMovieCTF)command.Content[1];

        var series = new TiltSeries(path);
        MockLoadTilts(series, options);
        int n = series.NTilts;
        uint seed = MockSeed(path);
        float sampling = MockSampling(options.BinnedPixelSizeMean);

        double centre = options.ZMax > options.ZMin ? (double)(options.ZMin + options.ZMax) / 2 : 3.5;
        float[] defocus = Enumerable.Range(0, n).Select(t => (float)(centre + .05 * MockNoise(seed, t, 0, 11))).ToArray();
        float delta = .03f + (seed % 120) / 1000f, angle = seed % 180;
        float[] phase = Enumerable.Range(0, n).Select(_ => options.DoPhase ? .3f + (seed % 30) / 100f : 0).ToArray();
        series.GridCTFDefocus = new CubicGrid(new int3(1, 1, n), defocus);
        series.GridCTFDefocusDelta = new CubicGrid(new int3(1, 1, n), Enumerable.Repeat(delta, n).ToArray());
        series.GridCTFDefocusAngle = new CubicGrid(new int3(1, 1, n), Enumerable.Repeat(angle, n).ToArray());
        series.GridCTFPhase = new CubicGrid(new int3(1, 1, n), phase);
        series.PlaneNormal = new float3(0, 0, 1);
        series.CTFSpecimenThicknessAngstrom = 1500 + seed % 1000;
        series.CTFFitReliability = Array.Empty<CtfFitReliability.Curve>();
        CTF Tilt(int t) => new()
        {
            PixelSize = (decimal)sampling, Amplitude = options.Amplitude > 0 ? options.Amplitude : .07m, Defocus = (decimal)defocus[t],
            DefocusDelta = (decimal)delta, DefocusAngle = (decimal)angle, Cs = options.Cs > 0 ? options.Cs : 2.7m,
            Voltage = options.Voltage > 0 ? options.Voltage : 300, PhaseShift = (decimal)phase[t]
        };
        series.CTF = Tilt(0);
        series.CTF.Defocus = (decimal)defocus.Average();

        series.CTFResolutionEstimate = 4 + (seed % 30) / 10m;
        float cutoff = sampling / (float)series.CTFResolutionEstimate;
        series.TiltPS1D = new ObservableCollection<float2[]>(Enumerable.Range(0, n).Select(t => MockPS1D(Tilt(t), cutoff, 1, seed, 2 * t + 1)));
        series.TiltCTFQuality = new ObservableCollection<float2[]>(Enumerable.Range(0, n).Select(_ => MockCTFQuality(cutoff)));
        series.TiltSimulatedBackground = new ObservableCollection<Cubic1D>(Enumerable.Range(0, n).Select(_ => MockSpectrumBackground));
        series.TiltSimulatedScale = new ObservableCollection<Cubic1D>(Enumerable.Range(0, n).Select(_ => MockSpectrumScale));
        series.PS1D = MockPS1D(series.CTF, cutoff, 1, seed, 0);
        series.SimulatedBackground = MockSpectrumBackground;
        series.SimulatedScale = MockSpectrumScale;
        series.CTFQuality = MockCTFQuality(cutoff);

        int window = options.Window > 0 ? Math.Clamp(options.Window, 64, 512) : 256;
        float[][] spectra = Enumerable.Range(0, n).Select(t => MockSpectrum2D(Tilt(t), cutoff, 1, seed, window, 2 * t)).ToArray();
        MockWriteMrc(series.PowerSpectrumPath, new int3(window, window / 2, n), sampling, (x, y, z) => spectra[z][y * window + x]);

        series.OptionsCTF = options;
        series.SaveMeta();
        Console.WriteLine($"[MOCK] Synthetic tilt-series CTF for {path}");
    }

    [MockCommand(WorkerCommandNames.TomoReconstruct)]
    static void MockTomoReconstruct(NamedSerializableObject command)
    {
        string path = (string)command.Content[0];
        var options = (ProcessingOptionsTomoFullReconstruction)command.Content[1];

        var series = new TiltSeries(path);
        decimal pixelSize = options.BinnedPixelSizeMean;
        string Output(string relative) => Path.Combine(series.ProcessingDirectoryName, relative);
        string tomogram = Output(TiltSeries.ToReconstructionTomogramPath(series.RootName, pixelSize));
        if (File.Exists(tomogram) && !options.OverwriteFiles)
            return;

        MockLoadTilts(series, options);
        int3 dims = options.BinnedVolumeDimensions();
        uint seed = MockSeed(path);
        float sampling = (float)pixelSize, sign = options.Invert ? 1 : -1;
        float Voxel(int x, int y, int z, int half, float noise) =>
            sign * MockBlob(seed, new float3(x, y, z) * sampling) + noise * MockNoise(seed, x, y, z * 4 + half);

        MockWriteMrc(tomogram, dims, sampling, (x, y, z) => Voxel(x, y, z, 0, .3f));
        if (options.DoDeconv)
            MockWriteMrc(Output(TiltSeries.ToReconstructionDeconvPath(series.RootName, pixelSize)), dims, sampling, (x, y, z) => Voxel(x, y, z, 3, .1f));
        if (options.PrepareDenoising)
        {
            MockWriteMrc(Output(TiltSeries.ToReconstructionOddPath(series.RootName, pixelSize)), dims, sampling, (x, y, z) => Voxel(x, y, z, 1, .45f));
            MockWriteMrc(Output(TiltSeries.ToReconstructionEvenPath(series.RootName, pixelSize)), dims, sampling, (x, y, z) => Voxel(x, y, z, 2, .45f));
        }

        // The middle layer, as the real reconstruction's thumbnail shows it.
        var (gray, width, height) = TomogramSlab.RenderFile(tomogram, 1, Math.Max(dims.X, dims.Y));
        MockWritePng(Output(TiltSeries.ToReconstructionThumbnailPath(series.RootName, pixelSize)), width, height, (x, y) => (byte)gray[(height - 1 - y) * width + x]);

        Console.WriteLine($"[MOCK] Synthetic {dims} tomogram at {pixelSize} Å/px for {path}");
    }

    [MockCommand(WorkerCommandNames.TomoSlabThumbnail)]
    static void MockTomoSlabThumbnail(NamedSerializableObject command)
    {
        string png = (string)command.Content[1];
        var (gray, width, height) = TomogramSlab.RenderFile(SlabTomogram(command), (int)command.Content[3], (int)command.Content[2]);
        MockWritePng(png, width, height, (x, y) => (byte)gray[(height - 1 - y) * width + x]);
        Console.WriteLine($"[MOCK] Slab thumbnail {png}");
    }

    [MockCommand(WorkerCommandNames.TomoAutoLevel)]
    static void MockTomoAutoLevel(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped auto-leveling for {Path}");
    }

    [MockCommand(WorkerCommandNames.LoadTomoDenoiser)]
    static void MockLoadTomoDenoiser(NamedSerializableObject command)
    {
        string path = (string)command.Content[0];
        // The mock has no pretrained weights to read; it accepts the token real workers resolve to their installation's model.
        if (path != TomoDenoising.PretrainedModel)
            MockValidateModel(path);
        MockTomoDenoiser = path;
        Console.WriteLine($"[MOCK] Tomogram denoiser marker loaded from {path}");
    }

    /// <summary>The second label of a mock denoised tomogram's header: the file name of the denoiser that made it.</summary>
    internal const string MockDenoiserLabel = "denoiser ";

    // A 3 × 3 in-plane average stands in for the network.
    [MockCommand(WorkerCommandNames.TomoDenoise)]
    static void MockTomoDenoise(NamedSerializableObject command)
    {
        if (MockTomoDenoiser == null)
            throw new Exception("No denoiser model loaded");

        string path = (string)command.Content[0];
        var options = (ProcessingOptionsTomoDenoise)command.Content[1];
        var series = new TiltSeries(path);
        string tomogram = Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToReconstructionTomogramPath(series.RootName, options.PixelSize));
        if (!File.Exists(tomogram))
            throw new Exception($"Reconstruction not found at {tomogram}");

        int3 dims = MapHeader.ReadFromFile(tomogram).Dimensions;
        float[][] volume = IOHelper.ReadMapFloat(tomogram, Enumerable.Range(0, dims.Z).ToArray());
        float Smoothed(int x, int y, int z)
        {
            float sum = 0; int count = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                {
                    int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= dims.X || yy >= dims.Y) continue;
                    sum += volume[z][yy * dims.X + xx]; count++;
                }
            return sum / count;
        }
        string output = command.Content.Length > 2 && (string)command.Content[2] is { Length: > 0 } named ? named
            : Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToReconstructionDenoisedTomogramPath(series.RootName, options.PixelSize));
        MockWriteMrc(output, dims, (float)options.PixelSize, Smoothed, MockDenoiserLabel + Path.GetFileName(MockTomoDenoiser));
        Console.WriteLine($"[MOCK] Smoothed tomogram as denoised for {path}");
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
        // Real training releases the resident denoiser first.
        MockTomoDenoiser = null;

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

    /// <summary>
    /// Real estimation compares each used tilt's local defocus grid with the geometry; the mock checks for the same grids
    /// and synthesizes the comparison for the tilts that have one, with the sign flipped when the series path contains
    /// "flipped". Series without such grids are missing members, as they are for the real estimate.
    /// </summary>
    [MockCommand(WorkerCommandNames.EstimateDefocusHand)]
    static void MockEstimateDefocusHand(NamedSerializableObject command)
    {
        string[] seriesPaths = (string[])command.Content[0];
        float3 volume = (float3)command.Content[1];
        string outputPath = (string)command.Content[2];
        MockPause();

        var estimate = DefocusHandEstimate.FromSeriesFiles(seriesPaths, (series, movies) =>
        {
            if (DefocusHandMeasurement.Unmeasurable(series, movies, volume) is { } missing)
                return missing;

            uint seed = MockSeed(series.Path);
            float sign = MockVariant(series.Path, "flipped") ? -1 : 1;
            float offset = Math.Min(series.ImageDimensionsPhysical.X, series.ImageDimensionsPhysical.Y) / 4;
            var samples = new List<DefocusHandSample>();
            int usable = 0, skipped = 0;
            foreach (int t in MockUsedTilts(series))
            {
                if (!DefocusHandMeasurement.HasLocalDefocus(movies[t].GridCTFDefocus)) { skipped++; continue; }
                float sin = MathF.Sin(series.Angles[t] * Helper.ToRad), axis = series.TiltAxisAngles[t] * Helper.ToRad;
                for (int direction = 0; direction < 2; direction++)
                {
                    // The depth difference, in µm, between two points 2·offset apart along X or Y: the axis points along
                    // (−sin α, cos α), so only their separation across it, along (cos α, sin α), tilts out of the plane.
                    double predicted = 2 * offset * sin * (direction == 0 ? MathF.Cos(axis) : MathF.Sin(axis)) * 1e-4;
                    samples.Add(new(direction, predicted, sign * predicted + .001 * MockNoise(seed, t, direction, 12)));
                }
                usable++;
            }
            return DefocusHandMeasurement.FromSamples(samples, usable, skipped);
        });
        estimate.Save(outputPath);
        Console.WriteLine($"[MOCK] Defocus handedness of {seriesPaths.Length} tilt series: {estimate.Verdict}");
    }

    /// <summary>
    /// Leaves what MissAlignment's infer leaves in the prepared working folder: iter0 with the input alignment, then eight
    /// steps, each with the rewritten alignment and a loss file, the last of which is the working copy. A series path
    /// containing "missnan" makes steps 3 and 6 end at an infinite loss; "missfail" makes the tool exit with an error.
    /// </summary>
    [MockCommand(WorkerCommandNames.TomoMissAlignment)]
    static void MockTomoMissAlignment(NamedSerializableObject command)
    {
        string path = (string)command.Content[0], executable = (string)command.Content[1], configPath = (string)command.Content[2];
        decimal stackPixelSize = (decimal)command.Content[3];
        float3 volume = (float3)command.Content[4];
        string resultPath = (string)command.Content[5];

        // The real command releases the resident denoiser for the tool.
        MockTomoDenoiser = null;
        var result = MissAlignment.Run(path, executable, configPath, stackPixelSize, volume, resultPath, DeviceID,
                                       Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES"), info => MockMissAlignmentTool(info, path));
        Console.WriteLine($"[MOCK] Synthetic MissAlignment for {path}: {result.StepsTotal - result.StepsFailed}/{result.StepsTotal} steps succeeded");
    }

    /// <summary>What the tool leaves in its working folder: the rewritten metadata, and one folder per step after the input.</summary>
    static void MockMissAlignmentTool(System.Diagnostics.ProcessStartInfo info, string path)
    {
        if (MockVariant(path, "missfail"))
            throw new ExternalToolException(info.FileName, 1);

        string directory = info.WorkingDirectory;
        string name = Path.GetFileName(path), rootName = Path.GetFileNameWithoutExtension(path);
        string working = Path.Combine(directory, rootName + ".xml");
        string input = File.ReadAllText(working);
        var refined = new TiltSeries(Path.Combine(directory, name));
        refined.ThrowIfMetaUnreadable();
        uint seed = MockSeed(path);
        int n = refined.NTilts;
        refined.TiltAxisOffsetX = refined.TiltAxisOffsetX.Select((v, t) => v + 5 * MockNoise(seed, t, 0, 20)).ToArray();
        refined.TiltAxisOffsetY = refined.TiltAxisOffsetY.Select((v, t) => v + 5 * MockNoise(seed, t, 0, 21)).ToArray();
        refined.GridMovementX = new CubicGrid(new int3(3, 3, n), Enumerable.Range(0, 9 * n).Select(i => 3 * MockNoise(seed, i, 0, 22)).ToArray());
        refined.GridMovementY = new CubicGrid(new int3(3, 3, n), Enumerable.Range(0, 9 * n).Select(i => 3 * MockNoise(seed, i, 0, 23)).ToArray());
        refined.SaveMeta();
        string output = File.ReadAllText(working);

        const int steps = 8;
        for (int step = 0; step <= steps; step++)
        {
            string iteration = Path.Combine(directory, $"iter{step}");
            Directory.CreateDirectory(iteration);
            File.WriteAllText(Path.Combine(iteration, rootName + ".xml"), step == 0 ? input : output);
            if (step == 0)
                continue;
            bool diverged = MockVariant(path, "missnan") && step is 3 or 6;
            string final = diverged ? "Infinity" : (1.0 / (step + 1)).ToString("R", CultureInfo.InvariantCulture);
            string all = string.Join(", ", Enumerable.Range(0, 4).Select(i => (2.0 / (step + i + 1)).ToString("R", CultureInfo.InvariantCulture)).Append(final));
            File.WriteAllText(Path.Combine(iteration, rootName + MissAlignment.LossFileSuffix),
                              $"{{\"tilt_series\": \"{rootName}\", \"final_loss\": {final}, \"all_loss_values\": [{all}], \"n_optimization_steps\": 5}}");
        }
    }

    [MockCommand(WorkerCommandNames.TomoMatch)]
    static void MockTomoMatch(NamedSerializableObject command)
    {
        MockPause();
        string path = (string)command.Content[0];
        var options = (ProcessingOptionsTomoFullMatch)command.Content[1];
        string templatePath = (string)command.Content[2];

        // The real matching reads the templates and reconstructs from the tilts.
        foreach (string template in options.DecoyTemplatePaths.Prepend(templatePath))
            MapHeader.ReadFromFile(template);
        var series = new TiltSeries(path);
        MockLoadTilts(series, options);
        series.VolumeDimensionsPhysical = options.DimensionsPhysical;
        Directory.CreateDirectory(series.MatchingDir);

        int3 dims = options.BinnedVolumeDimensions();
        float pixelSize = (float)options.BinnedPixelSizeMean;
        uint seed = MockSeed(path), scoring = seed ^ 0x85EBCA6Bu;
        // A "strongmatch" series scores 20 times higher; in an "unscored" one, every fourth peak in the table has no score.
        float scale = MockVariant(path, "strongmatch") ? 20 : 1;
        bool unscored = MockVariant(path, "unscored");
        float Score(int3 cell) => scale * (.3f + .25f * (1 + MockNoise(scoring, cell.X, cell.Y, cell.Z * 4)));
        float3 Angles(int3 cell) => new(180 * MockNoise(scoring, cell.X, cell.Y, cell.Z * 4 + 1),
                                        90 + 90 * MockNoise(scoring, cell.X, cell.Y, cell.Z * 4 + 2),
                                        180 * MockNoise(scoring, cell.X, cell.Y, cell.Z * 4 + 3));

        if (!options.DontSaveCorrVolume)
            MockWriteMrc(series.MatchCorrelationPath(options), dims, pixelSize, (x, y, z) =>
            {
                float3 at = new float3(x, y, z) * pixelSize;
                int3 cell = MockBlobCell(at);
                return Score(cell) * MockBlob(seed, at) + .02f * MockNoise(scoring, x, y, z + 1000);
            });
        if (!options.DontSaveAngleIDVolume)
            MockWriteMrc(series.MatchAngleIDPath(options), dims, pixelSize, (x, y, z) =>
            {
                int3 cell = MockBlobCell(new float3(x, y, z) * pixelSize);
                return MathF.Round(500 * (1 + MockNoise(scoring, cell.X, cell.Y, cell.Z * 4 + 1)));
            });

        int3[] cells = MockBlobCells(seed, dims, pixelSize);
        int3[] voxels = cells.Select(c =>
        {
            float3 v = MockBlobCentre(seed, c) / pixelSize;
            return new int3((int)MathF.Round(v.X), (int)MathF.Round(v.Y), (int)MathF.Round(v.Z));
        }).ToArray();
        int[] kept = TiltSeries.SelectMatchPeaks(voxels, cells.Select(Score).ToArray(), options.BinnedPixelSizeMean, options.PeakDistance, options.NResults);

        int decoys = options.DecoyTemplatePaths.Length;
        var table = new Star(TiltSeries.MatchTableColumns(decoys));
        for (int k = 0; k < kept.Length; k++)
        {
            int3 cell = cells[kept[k]];
            float score = unscored && k % 4 == 1 ? float.NegativeInfinity : Score(cell);
            float[] decoyScores = Enumerable.Range(0, decoys).Select(d => score * (.4f + .1f * MockNoise(scoring, cell.X, cell.Y, cell.Z * 4 + 2000 + d))).ToArray();
            table.AddRow(series.MatchTableRow(new float3(voxels[kept[k]]) * pixelSize, Angles(cell), score, 20 * score,
                                              1 + .1f * MockNoise(scoring, cell.X, cell.Y, cell.Z * 4 + 3000),
                                              decoys == 0 ? null : (k, score, decoyScores.Average(), decoyScores)));
        }
        table.Save(series.MatchTablePath(options));

        Console.WriteLine($"[MOCK] Synthetic template matching for {path}: {kept.Length} peaks");
    }

    [MockCommand(WorkerCommandNames.TomoPeakAlign)]
    static void MockTomoPeakAlign(NamedSerializableObject Command)
    {
        string Path = (string)Command.Content[0];
        Console.WriteLine($"[MOCK] Skipped peak alignment for {Path}");
    }

    /// <summary>A particle-sized blob in noise, <paramref name="box"/> pixels wide.</summary>
    static float MockParticle(uint seed, int box, int x, int y, int z)
    {
        float r2 = (x - box / 2f) * (x - box / 2f) + (y - box / 2f) * (y - box / 2f);
        return -MathF.Exp(-r2 / (2 * box * box / 36f)) + .3f * MockNoise(seed, x, y, z);
    }

    [MockCommand(WorkerCommandNames.TomoExportParticleSubtomos)]
    static void MockTomoExportParticleSubtomos(NamedSerializableObject command)
    {
        MockPause();
        string path = (string)command.Content[0];
        var options = (ProcessingOptionsTomoSubReconstruction)command.Content[1];
        float3[] coordinates = (float3[])command.Content[2];

        var series = new TiltSeries(path);
        series.VolumeDimensionsPhysical = options.DimensionsPhysical;
        MockLoadTilts(series, options);
        int particles = coordinates.Length / series.NTilts, box = options.BoxSize;
        float pixelSize = (float)options.BinnedPixelSizeMean;
        uint seed = MockSeed(path);

        for (int p = 0; p < particles; p++)
        {
            uint particle = seed + (uint)p;
            MockWriteMrc(series.SubtomoPath(options, p), new int3(box), pixelSize, (x, y, z) =>
                MockParticle(particle, box, x, y, 0) * MathF.Exp(-(z - box / 2f) * (z - box / 2f) / (2 * box * box / 36f)) + .1f * MockNoise(particle, x, y, z + 1));
            // The 3D CTF, in Fourier-space half layout: a missing wedge of zeros around the beam axis.
            MockWriteMrc(series.SubtomoCTFPath(options, p), new int3(box / 2 + 1, box, box), pixelSize, (x, y, z) =>
            {
                float fy = y < box / 2 + 1 ? y : y - box, fz = z < box / 2 + 1 ? z : z - box;
                return MathF.Abs(fz) > 2 * MathF.Sqrt(x * x + fy * fy) ? 0 : 1;
            });
        }
        MockWriteMrc(series.SubtomoAveragePath(options), new int3(box), pixelSize, (x, y, z) =>
            MockParticle(seed, box, x, y, 0) * MathF.Exp(-(z - box / 2f) * (z - box / 2f) / (2 * box * box / 36f)));
        series.SaveMeta();

        Console.WriteLine($"[MOCK] Synthetic subtomograms of {particles} particles for {path}");
    }

    /// <summary>
    /// Writes the real export's table, stacks and average. Without the native projection of each particle into the
    /// tilts, the mock counts every particle as visible in every used export tilt; in a series whose path names
    /// "narrowview", a tilt shows only the central half of the volume across the tilt axis (taken as Y), so particles
    /// projected outside it are missing from that tilt. In a series whose path names "lostexport", the worker finishes
    /// without leaving the table.
    /// </summary>
    [MockCommand(WorkerCommandNames.TomoExportParticleSeries)]
    static void MockTomoExportParticleSeries(NamedSerializableObject command)
    {
        MockPause();
        string path = (string)command.Content[0];
        var options = (ProcessingOptionsTomoSubReconstruction)command.Content[1];
        float3[] coordinates = (float3[])command.Content[2];
        float3[] angles = command.Content[3] != null ? (float3[])command.Content[3] : null;
        string pathsRelativeTo = (string)command.Content[4];
        string pathTableOut = (string)command.Content[5];

        var series = new TiltSeries(path);
        Directory.CreateDirectory(series.ParticleSeriesDir);
        series.VolumeDimensionsPhysical = options.DimensionsPhysical;
        MockLoadTilts(series, options);

        int particles = coordinates.Length / series.NTilts, box = options.BoxSize;
        float pixelSize = (float)options.BinnedPixelSizeMean;
        uint seed = MockSeed(path);
        int[] exported = ParticleSeriesExportManifest.GetExportTiltIndices(series, options);
        bool[] used = Helper.IndexedSubset(series.UseTilt, exported);
        bool narrow = MockVariant(path, "narrowview");
        float3 center = series.VolumeDimensionsPhysical / 2;
        bool InView(float3 position, float degrees)
        {
            float angle = degrees * Helper.ToRad;
            return MathF.Abs((position.X - center.X) * MathF.Cos(angle) + (position.Z - center.Z) * MathF.Sin(angle)) <= center.X / 2;
        }

        var table = new Star(TiltSeries.ParticleSeriesColumns);
        for (int p = 0; p < particles; p++)
        {
            bool[] visibility = narrow ? used.Select((u, i) => u && InView(coordinates[p * series.NTilts + exported[i]], series.Angles[exported[i]])).ToArray() : used;
            int visible = visibility.Count(v => v);
            string stack = Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToParticleSeriesFilePath(series.RootName, options.BinnedPixelSizeMean, p + 1));
            table.AddRow(series.ParticleSeriesRow(options, coordinates, angles, p, stack, pathsRelativeTo, visibility));
            // As in the real export, a particle no tilt shows has no stack.
            if (visible > 0)
                MockWriteMrc(stack, new int3(box, box, visible), pixelSize, (x, y, z) => MockParticle(seed + (uint)p, box, x, y, z));
        }
        MockWriteMrc(Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToParticleSeriesAveragePath(series.RootName, options.BinnedPixelSizeMean)),
                     new int3(box, box, exported.Length), pixelSize, (x, y, z) => MockParticle(seed, box, x, y, z) * .2f);

        series.SaveMeta();
        if (MockVariant(path, "lostexport"))
        {
            Console.WriteLine($"[MOCK] Particle series table of {path} left unwritten");
            return;
        }
        if (!string.IsNullOrEmpty(pathTableOut))
            table.Save(pathTableOut);
        ParticleSeriesExportManifest.Capture(series, options, pathTableOut);

        Console.WriteLine($"[MOCK] Synthetic particle series of {particles} particles for {path}");
    }
}
