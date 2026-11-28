using System;
using System.Collections.Generic;
using System.IO;
using Warp.Headers;
using Warp.Tools;

namespace Warp;

/// <summary>
/// Frame-series enhancement for disk workers, following Noise2Mic (the denoiser behind the BoxNet picking corpus):
/// 6 Å/pixel, its Wiener deconvolution and robust normalization, its R2-U-Net and training recipe, and paired
/// inference on the mean of the normalized halves. As in Noise2Mic, deconvolution happens on the fly from the
/// exported averages and the movie's current CTF, for training and inference alike, so nothing deconvolved is
/// written and a new CTF only needs denoising again. No image or network lives in Relay.
/// </summary>
public static class MovieDenoising
{
    const int TileOverlap = 64, InferenceBatch = 16;
    const int TrainingBatch = 12, PatchesPerImage = 4, WarmupSteps = 50;
    const double LearningRateStart = 1e-4, LearningRateFinish = 1e-6;
    /// <summary>
    /// Fine-tuning an existing model takes one 512-pixel patch per step: GroupNorm needs no batch statistics, and a
    /// patch carries plenty of gradient at this rate. With bfloat16 it peaks at 9.5 GB (batch 2 needs 18.3 GB).
    /// Chosen on corpus data (100 pairs, 8 epochs, 9 held-out pairs): Noise2Noise loss fell steadily from 3e-6 to 1e-4,
    /// while outputs still matched the corpus model's at r ≥ 0.996, so they stay what BoxNet was trained on.
    /// </summary>
    public const double FineTuneLearningRate = 1e-4;
    public const int FineTuneBatch = 1;
    const float BlankThreshold = 1e-4f;

    public static float Sampling(float pixelSize) => Math.Max(Noise2MicTorch.PixelSize, pixelSize);

    /// <summary>The size an image of <paramref name="dims"/> pixels of <paramref name="inputPixel"/> Å is resampled to at <paramref name="sampling"/>: even on each side.</summary>
    public static int2 ResampledDims(int2 dims, float inputPixel, float sampling) =>
        new(Math.Max(4, (int)Math.Round(dims.X * inputPixel / sampling / 2) * 2), Math.Max(4, (int)Math.Round(dims.Y * inputPixel / sampling / 2) * 2));

    /// <summary>
    /// The per-axis pixel size of the micrograph denoised from an average of <paramref name="averageDims"/> at
    /// <paramref name="pixelSize"/>: near <see cref="Sampling"/>, not equal, since its sides are rounded to even pixels.
    /// </summary>
    public static float2 DenoisedPixelSize(int2 averageDims, float pixelSize)
    {
        int2 dims = ResampledDims(averageDims, pixelSize, Sampling(pixelSize));
        return new float2(averageDims.X * pixelSize / dims.X, averageDims.Y * pixelSize / dims.Y);
    }

    /// <summary>A normalized, deconvolved image on the canvas Noise2Mic crops to (at least one patch per side).</summary>
    public readonly record struct Prepared(float[] Data, int Width, int Height, int OriginalWidth, int OriginalHeight);

    /// <summary>
    /// The part of preparing a movie that needs only the exported averages and its junk mask, not the CTF: the average
    /// and halves resampled, and the junk erased from all of them (the originals kept, to restore the junk after
    /// deconvolution). A worker computes it while the CTF is fitted (<see cref="Erase"/>) and hands it to
    /// <see cref="Denoise(string, float, float, float, Noise2MicTorch, Erasure, bool)"/>, which checks that it was made
    /// from the same files, unchanged since, or computes it again.
    /// </summary>
    public sealed class Erasure
    {
        internal string MoviePath;
        internal float PixelSize;
        internal (string Path, long Length, DateTime Written)[] Sources;
        internal float[] Average, Odd, Even;
        /// <summary>The resampled images before erasure; null when nothing was erased.</summary>
        internal float[] OriginalAverage, OriginalOdd, OriginalEven;
        /// <summary>The soft mask junk was erased under (grown and feathered), or null when nothing was erased.</summary>
        internal float[] Objects;
        /// <summary>The soft mask junk is restored under after deconvolution (the junk itself, briefly feathered).</summary>
        internal float[] Junk;
        internal int Width, Height;
        /// <summary>Whether junk was erased at all (<see cref="Objects"/> is also null when the mask was empty).</summary>
        internal bool ObjectsErased;
        internal double ResampleSeconds, MaskSeconds, EraseSeconds, HalvesSeconds;
        internal bool Halves => Odd != null;
    }

    static (string Path, long Length, DateTime Written) Stamp(string path)
    {
        var info = new FileInfo(path);
        return (path, info.Length, info.LastWriteTimeUtc);
    }

    static bool IsCurrent(Erasure erasure, Movie movie, string moviePath, float pixelSize, bool eraseObjects)
    {
        if (erasure == null || erasure.MoviePath != moviePath || erasure.PixelSize != pixelSize || erasure.ObjectsErased != eraseObjects) return false;
        bool halves = File.Exists(movie.AverageOddPath) && File.Exists(movie.AverageEvenPath);
        if (halves != erasure.Halves) return false;
        foreach (var source in erasure.Sources)
            if (!File.Exists(source.Path) || Stamp(source.Path) != source) return false;
        return true;
    }

    /// <summary>
    /// Junk (carbon, ice, gold, as the movie's JunkNet mask marks it, <see cref="MovieJunk"/>) is erased from the average
    /// and both halves with independent noise before deconvolution, so its edges do not ring into the ice; it is restored
    /// after deconvolution (<see cref="Deconvolve(float[], float[], float[], int, int, CTF, float, float, float, PrivateFftPlans)"/>).
    /// <paramref name="plans"/>: the calling thread's own FFT plans, when it runs beside the worker's main thread.
    /// <paramref name="eraseObjects"/>: false only resamples, leaving the junk in place; true needs the mask.
    /// </summary>
    public static Erasure Erase(string moviePath, float pixelSize, PrivateFftPlans plans = null, bool eraseObjects = true)
    {
        if (!float.IsFinite(pixelSize) || pixelSize <= 0) throw new ArgumentOutOfRangeException(nameof(pixelSize));
        var movie = new Movie(moviePath);
        float sampling = Sampling(pixelSize);
        var result = new Erasure { MoviePath = moviePath, PixelSize = pixelSize, ObjectsErased = eraseObjects };
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var sources = new List<(string, long, DateTime)> { Stamp(movie.AveragePath) };
        if (eraseObjects)
        {
            if (!File.Exists(movie.MaskPath)) throw new FileNotFoundException("Erasing junk needs the movie's junk mask; segment junk first.", movie.MaskPath);
            sources.Add(Stamp(movie.MaskPath));
        }
        var (averageData, width, height) = Resample(movie.AveragePath, pixelSize, sampling, plans);
        result.Width = width; result.Height = height;
        result.ResampleSeconds = timer.Elapsed.TotalSeconds; timer.Restart();
        if (eraseObjects) (result.Objects, result.Junk) = JunkMasks(movie.MaskPath, width, height, sampling);
        result.MaskSeconds = timer.Elapsed.TotalSeconds; timer.Restart();
        result.Average = Erased(averageData, width, height, result.Objects, 1, plans);
        if (result.Objects != null) result.OriginalAverage = averageData;
        result.EraseSeconds = timer.Elapsed.TotalSeconds; timer.Restart();
        if (File.Exists(movie.AverageOddPath) && File.Exists(movie.AverageEvenPath))
        {
            sources.Add(Stamp(movie.AverageOddPath)); sources.Add(Stamp(movie.AverageEvenPath));
            (result.Odd, result.OriginalOdd) = ErasedHalf(movie.AverageOddPath, pixelSize, sampling, result.Objects, width, height, 2, plans);
            (result.Even, result.OriginalEven) = ErasedHalf(movie.AverageEvenPath, pixelSize, sampling, result.Objects, width, height, 3, plans);
            result.HalvesSeconds = timer.Elapsed.TotalSeconds;
        }
        result.Sources = sources.ToArray();
        return result;
    }

    /// <summary>
    /// Denoises a movie's average, preparing it on the fly as Noise2Mic does: resampled to 6 Å, high-contrast objects
    /// erased, Wiener-deconvolved with the movie's current CTF and normalized. A movie with half-averages is denoised
    /// from the mean of its two prepared halves, as Noise2Mic infers; others from the prepared average. Writes only the
    /// denoised micrograph. <paramref name="erased"/>: the objects already erased from the same averages
    /// (<see cref="Erase"/>), if available. <paramref name="eraseObjects"/>: false denoises the averages as they are.
    /// </summary>
    /// <remarks>
    /// Without halves, the prepared average stands in as it is: on corpus data it matches Noise2Mic's paired output to a
    /// 3% relative RMS (r = 0.9998), because the normalization scale comes from low-frequency signal, which halves and
    /// average share. Scaling it as a mean of two unit-noise halves (1/√2) was tested and is 27% off.
    /// </remarks>
    public static void Denoise(string moviePath, float pixelSize, float strength, float falloff, Noise2MicTorch network, Erasure erased = null, bool eraseObjects = true)
    {
        if (!float.IsFinite(pixelSize) || pixelSize <= 0 || !float.IsFinite(strength) || !float.IsFinite(falloff))
            throw new ArgumentOutOfRangeException(nameof(pixelSize));
        var movie = new Movie(moviePath);
        if (movie.OptionsCTF == null) throw new InvalidOperationException("CTF must be processed before denoising.");
        float sampling = Sampling(pixelSize);
        bool reused = IsCurrent(erased, movie, moviePath, pixelSize, eraseObjects);
        if (!reused) erased = Erase(moviePath, pixelSize, eraseObjects: eraseObjects);
        var timer = System.Diagnostics.Stopwatch.StartNew();
        int originalWidth = erased.Width, originalHeight = erased.Height;
        float[] input; int width, height;
        if (erased.Halves)
        {
            var odd = Deconvolve(erased.Odd, erased.OriginalOdd, erased.Objects, erased.Junk, erased.Width, erased.Height, movie.CTF, sampling, strength, falloff);
            var even = Deconvolve(erased.Even, erased.OriginalEven, erased.Objects, erased.Junk, erased.Width, erased.Height, movie.CTF, sampling, strength, falloff);
            input = new float[odd.Data.Length];
            for (int i = 0; i < input.Length; i++) input[i] = (odd.Data[i] + even.Data[i]) / 2;
            (width, height) = (odd.Width, odd.Height);
        }
        else
        {
            var average = Deconvolve(erased.Average, erased.OriginalAverage, erased.Objects, erased.Junk, erased.Width, erased.Height, movie.CTF, sampling, strength, falloff);
            float[] cropped = Noise2MicPreprocessing.Crop(average.Data, average.Width, average.Height, originalWidth, originalHeight);
            int patch = Noise2MicTorch.PatchSize;
            int padWidth = Math.Max(0, patch - originalWidth), padHeight = Math.Max(0, patch - originalHeight);
            input = Noise2MicPreprocessing.ReflectPad(cropped, originalWidth, originalHeight, padWidth / 2, padWidth - padWidth / 2, padHeight / 2, padHeight - padHeight / 2);
            (width, height) = (originalWidth + padWidth, originalHeight + padHeight);
        }
        foreach (float v in input) if (!float.IsFinite(v)) throw new InvalidDataException("Non-finite values in denoising input.");
        double deconvolveSeconds = timer.Elapsed.TotalSeconds; timer.Restart();
        float[] denoised = Denoise(network, input, width, height);
        double denoiseSeconds = timer.Elapsed.TotalSeconds; timer.Restart();
        int outputWidth = Math.Min(width, originalWidth), outputHeight = Math.Min(height, originalHeight);
        float[] output = Noise2MicPreprocessing.Crop(denoised, width, height, outputWidth, outputHeight);
        if (erased.Junk != null && erased.Objects != null)
            output = WithJunkAsPrepared(output, Noise2MicPreprocessing.Crop(input, width, height, outputWidth, outputHeight), erased.Junk, erased.Objects, outputWidth, outputHeight, sampling);
        Directory.CreateDirectory(movie.AverageDenoisedDir);
        Write(movie.AverageDenoisedPath, output, outputWidth, outputHeight, sampling);
        Console.WriteLine($"Denoising{(reused ? " (junk erased while the CTF was fitted)" : "")}: resample {erased.ResampleSeconds:F3}s, " +
                          $"junk mask {erased.MaskSeconds:F3}s ({(!erased.ObjectsErased ? "not erased" : erased.Objects == null ? "no junk" : "erased and restored")}), erase {erased.EraseSeconds + erased.HalvesSeconds:F3}s, " +
                          $"deconvolution {deconvolveSeconds:F3}s ({(erased.Halves ? "halves" : "average")}), network {denoiseSeconds:F3}s, output {timer.Elapsed.TotalSeconds:F3}s");
    }

    /// <summary>
    /// The denoised image with the junk as the network got it, not denoised, under the soft mask <paramref name="junk"/>,
    /// each region's level matched to the denoised ice at its edge. Junk is restored by heavy non-linear processing, so it
    /// keeps its noise and stays recognizable as such rather than reading as structure in the sample.
    /// </summary>
    public static float[] WithJunkAsPrepared(float[] denoised, float[] prepared, float[] junk, float[] objects, int width, int height, float sampling)
    {
        float[] matched = MatchAtBands(prepared, denoised, junk, objects, width, height, sampling, false);
        var result = (float[])denoised.Clone();
        for (int i = 0; i < result.Length; i++)
            if (junk[i] > 0) result[i] += junk[i] * (matched[i] - result[i]);
        return result;
    }

    /// <summary>
    /// The soft mask junk is erased under at <paramref name="sampling"/>: the saved JunkNet mask on this grid, grown by
    /// <see cref="EraseMarginAngstrom"/> and feathered over <see cref="EraseFeatherAngstrom"/>; null when it has no junk.
    /// </summary>
    public static float[] JunkMask(string maskPath, int width, int height, float sampling) => JunkMasks(maskPath, width, height, sampling).Erase;

    /// <summary>
    /// The soft masks for erasing junk (<see cref="JunkMask"/>) and for restoring it after deconvolution: the junk itself,
    /// feathered over <see cref="RestoreFeatherAngstrom"/>. Both null when the mask has no junk.
    /// </summary>
    public static (float[] Erase, float[] Restore) JunkMasks(string maskPath, int width, int height, float sampling)
    {
        bool[] junk = MovieJunk.ReadMask(maskPath, width, height);
        if (!Array.Exists(junk, v => v)) return (null, null);
        float[] distance = MaskErasure.DistanceTo(junk, width, height);
        float margin = EraseMarginAngstrom / sampling;
        var grown = new bool[junk.Length];
        for (int i = 0; i < grown.Length; i++) grown[i] = distance[i] <= margin;
        return (MaskErasure.Feather(grown, width, height, EraseFeatherAngstrom / sampling),
                MaskErasure.Feather(junk, width, height, RestoreFeatherAngstrom / sampling));
    }

    /// <summary>
    /// Changes whenever preparing a movie for the denoiser (resampling, deconvolution, normalization) gives different input
    /// for the same files, so denoising keyed on it (Relay's denoising fingerprint) is redone.
    /// </summary>
    public const int PreparationRevision = 1;

    /// <summary>
    /// Changes whenever erasing junk before deconvolution, restoring it after, or showing it in the denoised image changes,
    /// so denoising that erases junk is redone.
    /// </summary>
    public const int JunkRevision = 1;

    /// <summary>Junk is erased this far beyond its mask, which takes in the Fresnel fringes around it.</summary>
    public const float EraseMarginAngstrom = 36;

    /// <summary>Over this many ångströms erased junk blends into the ice around it.</summary>
    public const float EraseFeatherAngstrom = 60;

    /// <summary>Over this many ångströms restored junk blends into the deconvolved ice around it.</summary>
    public const float RestoreFeatherAngstrom = 12;

    static float[] Erased(float[] data, int width, int height, float[] objects, int seed, PrivateFftPlans plans = null) =>
        objects == null ? data : MaskErasure.Erase(data, width, height, objects, MaskErasure.MatchedNoise(data, width, height, objects, seed, plans));

    /// <summary>A half-average resampled and erased; the resampled original too when something was erased.</summary>
    static (float[] Erased, float[] Original) ErasedHalf(string source, float pixelSize, float sampling, float[] objects, int width, int height, int seed, PrivateFftPlans plans)
    {
        var (data, w, h) = Resample(source, pixelSize, sampling, plans);
        if (w != width || h != height) throw new InvalidDataException("Half-averages differ in size from the average.");
        return (Erased(data, w, h, objects, seed, plans), objects == null ? null : data);
    }

    /// <summary>MicrographPreprocessor for one image: resampled to <paramref name="sampling"/>, deconvolved, normalized.</summary>
    public static Prepared Preprocess(string source, CTF ctf, float inputPixel, float sampling, float strength, float falloff)
    {
        var (data, width, height) = Resample(source, inputPixel, sampling);
        return Deconvolve(data, width, height, ctf, sampling, strength, falloff);
    }

    /// <summary>One micrograph slice Fourier-cropped to <paramref name="sampling"/>, as Warp's export bins halves.</summary>
    public static (float[] Data, int Width, int Height) Resample(string source, float inputPixel, float sampling, PrivateFftPlans plans = null)
    {
        float[] data; int width, height;
        using (var image = Image.FromFile(source))
        {
            if (image.Dims.Z != 1) throw new InvalidDataException("Expected one micrograph slice.");
            var dims = ResampledDims(new int2(image.Dims.X, image.Dims.Y), inputPixel, sampling);
            // Normalization after deconvolution makes the scale irrelevant.
            using var fft = image.AsFFT(false, plans?.Forward(image.Dims.Slice()) ?? 0);
            using var scaledFft = fft.AsPadded(dims);
            using var scaled = scaledFft.AsIFFT(false, plans?.Inverse(new int3(dims)) ?? 0, true);
            data = (float[])scaled.GetHost(Intent.Read)[0].Clone();
            width = dims.X; height = dims.Y;
        }
        foreach (float v in data) if (!float.IsFinite(v)) throw new InvalidDataException("Non-finite values in denoising input.");
        return (data, width, height);
    }

    /// <summary>The Wiener deconvolution and robust normalization of a resampled micrograph.</summary>
    /// <param name="plans">The calling thread's own FFT plans, when it runs beside other threads using the GPU.</param>
    public static Prepared Deconvolve(float[] data, int width, int height, CTF ctf, float sampling, float strength, float falloff, PrivateFftPlans plans = null) =>
        Deconvolve(data, null, null, null, width, height, ctf, sampling, strength, falloff, plans);

    /// <summary>Width of the bands just inside the junk and just beyond the erased zone that restored junk is matched at.</summary>
    public const float BandAngstrom = 24;

    /// <summary>
    /// The Wiener deconvolution of an image whose junk was erased, robustly normalized, with the junk restored under the
    /// soft mask <paramref name="junk"/> and clipped like the deconvolved image. Junk comes back as it was before
    /// deconvolution, mapped region by region so its median and spread in a band just inside its edge match the
    /// deconvolved ice in a band just beyond the erased zone. The filter models a weak-phase specimen; carbon, ice and gold
    /// are not one, and deconvolving them only inflates their low frequencies until they saturate.
    /// <paramref name="objects"/>: the mask junk was erased under. Without masks, the deconvolution of
    /// <paramref name="data"/> alone.
    /// </summary>
    public static Prepared Deconvolve(float[] data, float[] original, float[] objects, float[] junk, int width, int height, CTF ctf, float sampling, float strength, float falloff, PrivateFftPlans plans = null)
    {
        var canvas = Noise2MicPreprocessing.DeconvolutionCanvas(width, height, Noise2MicTorch.PatchSize);
        float[] filter = Noise2MicPreprocessing.WienerFilter(canvas.Width, canvas.Height, ctf, sampling, strength, falloff, Noise2MicTorch.DeconvolutionHighpass);
        float[] deconvolved = DeconvolveOnCanvas(data, width, height, canvas, filter, plans);
        int cw = canvas.CropWidth, ch = canvas.CropHeight;
        var (median, scale) = Noise2MicPreprocessing.RobustStatistics(deconvolved, cw, ch);
        var prepared = new float[deconvolved.Length];
        for (int i = 0; i < prepared.Length; i++) prepared[i] = Math.Clamp((deconvolved[i] - median) / scale, -4, 4);
        if (original != null && objects != null && junk != null)
        {
            float[] erased = OnCanvas(objects, width, height, canvas), restore = OnCanvas(junk, width, height, canvas);
            float[] candidate = MatchAtBands(InIceUnits(OnCanvas(original, width, height, canvas), erased), prepared, restore, erased, cw, ch, sampling, true);
            for (int i = 0; i < prepared.Length; i++)
                if (restore[i] > 0)
                    prepared[i] += restore[i] * (Math.Clamp(candidate[i], -4, 4) - prepared[i]);
        }
        return new Prepared(prepared, cw, ch, width, height);
    }

    /// <summary>An image in units of its ice's noise: centred on the median of the pixels outside the erased zone, scaled by their spread.</summary>
    static float[] InIceUnits(float[] raw, float[] erased)
    {
        var ice = new List<float>(raw.Length);
        for (int i = 0; i < raw.Length; i++) if (erased[i] <= 0) ice.Add(raw[i]);
        // A micrograph that is nearly all junk has too little ice to measure; then the whole image stands in.
        var (median, scale) = Noise2MicPreprocessing.MedianAndSpread(ice.Count >= raw.Length / 100 ? ice.ToArray() : raw);
        var result = new float[raw.Length];
        for (int i = 0; i < raw.Length; i++) result[i] = (raw[i] - median) / scale;
        return result;
    }

    /// <summary>
    /// Restored junk matched to the deconvolved ice around it, region by region: each pixel belongs to its nearest junk
    /// region; the candidate's median (and spread, with <paramref name="spread"/>) in a band just inside the region's
    /// edge is mapped to the target's in a band just beyond the erased zone. Regions with too few band pixels use all
    /// regions' bands together.
    /// </summary>
    static float[] MatchAtBands(float[] candidate, float[] target, float[] restore, float[] erased, int width, int height, float sampling, bool spread)
    {
        int n = width * height;
        bool[] junk = Array.ConvertAll(restore, v => v >= 0.999f);
        int[] labels = MaskErasure.Label(junk, width, height, out int[] sizes);
        int regions = sizes.Length - 1;
        if (regions == 0) return candidate;
        // The nearest region of every pixel, and its chessboard distance to it: a flood from all junk pixels at once.
        var owner = new int[n]; var distance = new int[n]; var queue = new int[n];
        int head = 0, tail = 0;
        for (int i = 0; i < n; i++) { distance[i] = -1; if (junk[i]) { owner[i] = labels[i]; distance[i] = 0; queue[tail++] = i; } }
        while (head < tail)
        {
            int i = queue[head++], x = i % width, y = i / width;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                {
                    int xx = x + dx, yy = y + dy;
                    if ((dx == 0 && dy == 0) || xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
                    int j = yy * width + xx;
                    if (distance[j] >= 0) continue;
                    distance[j] = distance[i] + 1; owner[j] = owner[i]; queue[tail++] = j;
                }
        }
        float[] inside = MaskErasure.DistanceTo(Array.ConvertAll(junk, v => !v), width, height);
        float band = BandAngstrom / sampling, reach = (EraseMarginAngstrom + EraseFeatherAngstrom + BandAngstrom) / sampling + 1;
        var inner = new List<float>[regions + 1]; var outer = new List<float>[regions + 1];
        for (int k = 0; k <= regions; k++) { inner[k] = new List<float>(); outer[k] = new List<float>(); }
        for (int i = 0; i < n; i++)
        {
            if (junk[i] && inside[i] <= band) { inner[owner[i]].Add(candidate[i]); inner[0].Add(candidate[i]); }
            else if (!junk[i] && erased[i] <= 0 && distance[i] >= 0 && distance[i] <= reach) { outer[owner[i]].Add(target[i]); outer[0].Add(target[i]); }
        }
        if (inner[0].Count == 0 || outer[0].Count == 0) return candidate;
        var map = new (float Scale, float Offset)[regions + 1];
        for (int k = 0; k <= regions; k++)
        {
            int source = k > 0 && inner[k].Count >= 20 && outer[k].Count >= 20 ? k : 0;
            var (mi, si) = Noise2MicPreprocessing.MedianAndSpread(inner[source].ToArray());
            var (mo, so) = Noise2MicPreprocessing.MedianAndSpread(outer[source].ToArray());
            float gain = spread ? so / si : 1;
            map[k] = (gain, mo - mi * gain);
        }
        var result = (float[])candidate.Clone();
        for (int i = 0; i < n; i++)
            if (restore[i] > 0 && distance[i] >= 0) result[i] = candidate[i] * map[owner[i]].Scale + map[owner[i]].Offset;
        return result;
    }

    /// <summary>An image reflect-padded and cropped the way <see cref="DeconvolveOnCanvas"/> pads and crops its data.</summary>
    static float[] OnCanvas(float[] data, int width, int height, Noise2MicPreprocessing.Canvas canvas) =>
        Noise2MicPreprocessing.Crop(Noise2MicPreprocessing.ReflectPad(data, width, height, canvas.Left, canvas.Right, canvas.Top, canvas.Bottom),
                                    canvas.Width, canvas.Height, canvas.CropWidth, canvas.CropHeight);

    /// <summary>Reflect-padded to the canvas, Wiener-filtered, cropped back; not normalized.</summary>
    static float[] DeconvolveOnCanvas(float[] data, int width, int height, Noise2MicPreprocessing.Canvas canvas, float[] filter, PrivateFftPlans plans)
    {
        float[] padded = Noise2MicPreprocessing.ReflectPad(data, width, height, canvas.Left, canvas.Right, canvas.Top, canvas.Bottom);
        float[] deconvolved;
        var dims = new int3(canvas.Width, canvas.Height, 1);
        using (var image = new Image(padded, dims))
        using (var fft = image.AsFFT(false, plans?.Forward(dims) ?? 0))
        {
            float[] spectrum = fft.GetHost(Intent.ReadWrite)[0];
            for (int i = 0; i < filter.Length; i++) { spectrum[i * 2] *= filter[i]; spectrum[i * 2 + 1] *= filter[i]; }
            using var result = fft.AsIFFT(false, plans?.Inverse(dims) ?? 0, true);
            deconvolved = (float[])result.GetHost(Intent.Read)[0].Clone();
        }
        return Noise2MicPreprocessing.Crop(deconvolved, canvas.Width, canvas.Height, canvas.CropWidth, canvas.CropHeight);
    }

    static void Write(string path, float[] data, int width, int height, float sampling)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using var image = new Image(data, new int3(width, height, 1));
        image.WriteMRC16b(path, sampling, true);
    }

    /// <summary>
    /// Trains on movies' half-averages, prepared on the fly (<see cref="PrepareHalves"/>) as Noise2Mic trains on them.
    /// The deconvolution settings are saved with the model.
    /// </summary>
    public static void TrainMovies(string[] moviePaths, string outputModel, string previousModel, int epochs, int device,
                                   float pixelSize, float strength, float falloff, int microBatch = 4, int seed = 123, bool eraseObjects = true)
    {
        if (moviePaths == null || moviePaths.Length == 0) throw new ArgumentException("No training micrographs.");
        // A missing pretrained model fails here, before the halves are prepared.
        string start = string.IsNullOrWhiteSpace(previousModel) ? "from scratch" : previousModel == Noise2MicTorch.PretrainedModel ? $"from the pretrained model ({Noise2MicTorch.ResolvePath(previousModel)})" : $"from {previousModel}";
        var timer = System.Diagnostics.Stopwatch.StartNew();
        var pairs = PrepareHalves(moviePaths, pixelSize, strength, falloff, device, eraseObjects);
        Console.WriteLine($"Denoiser training: prepared {pairs.Length} half-average pairs in {timer.Elapsed.TotalSeconds:F1}s{(eraseObjects ? "" : ", objects not erased")}; training {start}");
        Train(pairs, outputModel, previousModel, epochs, device, strength, falloff, microBatch, seed);
    }

    /// <summary>
    /// Each movie's half-averages prepared for training as for denoising: resampled, the junk its mask marks erased with
    /// independent noise (unless <paramref name="eraseObjects"/> is false), deconvolved with the movie's current CTF, the
    /// junk restored, normalized. A few movies at a time, each thread with its own FFT plans.
    /// </summary>
    public static (Prepared Odd, Prepared Even)[] PrepareHalves(string[] moviePaths, float pixelSize, float strength, float falloff, int device, bool eraseObjects = true)
    {
        if (!float.IsFinite(pixelSize) || pixelSize <= 0 || !float.IsFinite(strength) || !float.IsFinite(falloff))
            throw new ArgumentOutOfRangeException(nameof(pixelSize));
        float sampling = Sampling(pixelSize);
        var pairs = new (Prepared Odd, Prepared Even)[moviePaths.Length];
        System.Threading.Tasks.Parallel.For(0, moviePaths.Length, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = 4 },
            () => { GPU.SetDevice(device); return new PrivateFftPlans(); },
            (i, _, plans) =>
            {
                var movie = new Movie(moviePaths[i]);
                if (movie.OptionsCTF == null) throw new InvalidOperationException($"Training movie has no CTF: {movie.RootName}");
                var erased = Erase(moviePaths[i], pixelSize, plans, eraseObjects);
                if (!erased.Halves) throw new InvalidDataException($"Training movie has no half-averages: {movie.RootName}");
                pairs[i] = (Deconvolve(erased.Odd, erased.OriginalOdd, erased.Objects, erased.Junk, erased.Width, erased.Height, movie.CTF, sampling, strength, falloff, plans),
                            Deconvolve(erased.Even, erased.OriginalEven, erased.Objects, erased.Junk, erased.Width, erased.Height, movie.CTF, sampling, strength, falloff, plans));
                return plans;
            },
            plans => plans.Dispose());
        return pairs;
    }

    /// <summary>
    /// Noise2Mic training: random 512-pixel patches of the prepared halves (4 per image per epoch), quarter-turn
    /// and mirror augmentation, either half as input, batches of 12, MSE, Adam from 1e-4 with 50 warm-up steps,
    /// then exponential decay to 1e-6 by the last epoch. A previous model (the corpus model, or the session's last
    /// one) is fine-tuned instead: one patch per step from <see cref="FineTuneLearningRate"/>, same warm-up and decay.
    /// </summary>
    public static void Train((Prepared Odd, Prepared Even)[] pairs, string outputModel, string previousModel, int epochs, int device,
                             float strength, float falloff, int microBatch = 4, int seed = 123, double? fineTuneLearningRate = null, int? fineTuneBatch = null)
    {
        if (pairs == null || pairs.Length == 0) throw new ArgumentException("No training micrographs.");
        if (epochs < 1) throw new ArgumentOutOfRangeException(nameof(epochs));
        using var network = new Noise2MicTorch(device);
        bool fineTune = !string.IsNullOrWhiteSpace(previousModel);
        if (fineTune) network.Load(previousModel);
        var random = new Random(seed);
        int patch = Noise2MicTorch.PatchSize, size = patch * patch, batch = fineTune ? fineTuneBatch ?? FineTuneBatch : TrainingBatch;
        double start = fineTune ? fineTuneLearningRate ?? FineTuneLearningRate : LearningRateStart;
        int samples = pairs.Length * PatchesPerImage, steps = (samples + batch - 1) / batch;
        double gamma = epochs > 1 ? Math.Pow(Math.Min(1, LearningRateFinish / start), 1.0 / (epochs - 1)) : 1;
        var source = new float[batch * size];
        var target = new float[batch * size];
        double learningRate = start;
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputModel))!);
        for (int epoch = 0, step = 0; epoch < epochs; epoch++)
        {
            int[] order = new int[samples];
            for (int i = 0; i < samples; i++) order[i] = i;
            random.Shuffle(order);
            for (int batchStart = 0; batchStart < samples; batchStart += batch, step++)
            {
                int count = Math.Min(batch, samples - batchStart);
                bool swap = random.Next(2) == 0;
                for (int b = 0; b < count; b++)
                {
                    var (odd, even) = SamplePatch(pairs, order[batchStart + b] / PatchesPerImage, random);
                    Array.Copy(swap ? even : odd, 0, source, b * size, size);
                    Array.Copy(swap ? odd : even, 0, target, b * size, size);
                }
                if (epoch == 0 && step < WarmupSteps) learningRate = start * (step + 1) / WarmupSteps;
                float loss = network.Train(source, target, count, learningRate, Math.Max(1, microBatch));
                if (!float.IsFinite(loss)) throw new InvalidOperationException("Denoiser loss became non-finite.");
                if (step % 25 == 0 || step == epochs * steps - 1)
                {
                    Console.WriteLine($"Denoiser training step {step + 1}/{epochs * steps}, epoch {epoch + 1}/{epochs}, loss {loss:G5}, learning rate {learningRate:G3}");
                    try { new TrainingProgress(step + 1, epochs * steps, epoch + 1, epochs, loss).Write(TrainingProgress.PathFor(outputModel)); }
                    catch (IOException) { } // Progress is advisory; training goes on without it.
                }
            }
            // ExponentialLR scales whatever rate the epoch ended on, so a warm-up longer than the first epoch carries over.
            learningRate *= gamma;
        }
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputModel))!);
        // The native save checks no write, so a file cut short (quota, or a full disk that NFS reports late) would pass for
        // a model: read it back before it takes the model's name, which also keeps a duplicate training from tearing it.
        string written = $"{outputModel}.writing.{Environment.ProcessId}.{Guid.NewGuid():N}";
        try
        {
            network.Save(written, strength, falloff);
            if (new FileInfo(written).Length == 0) throw new IOException($"The denoiser model could not be written to {outputModel}.");
            network.Load(written);
            File.Move(written, outputModel, overwrite: true);
        }
        finally { try { File.Delete(written); } catch (IOException) { } }
        File.Delete(TrainingProgress.PathFor(outputModel));
    }

    /// <summary>A random patch of one movie's prepared halves; blank patches are redrawn as Noise2Mic does.</summary>
    static (float[] Odd, float[] Even) SamplePatch((Prepared Odd, Prepared Even)[] pairs, int index, Random random)
    {
        int patch = Noise2MicTorch.PatchSize;
        for (int attempt = 0; ; attempt++)
        {
            var (oddImage, evenImage) = pairs[index];
            float[] oddData = oddImage.Data, evenData = evenImage.Data;
            int width = oddImage.Width, height = oddImage.Height;
            if (evenImage.Width != width || evenImage.Height != height || width < patch || height < patch)
                throw new InvalidDataException($"Training pair {index} has incompatible dimensions.");
            int x0 = random.Next(width - patch + 1), y0 = random.Next(height - patch + 1);
            int turns = random.Next(4);
            bool flipX = random.Next(2) == 0, flipY = random.Next(2) == 0;
            var odd = Augment(oddData, width, x0, y0, patch, turns, flipX, flipY);
            var even = Augment(evenData, width, x0, y0, patch, turns, flipX, flipY);
            if (StandardDeviation(odd) >= BlankThreshold && StandardDeviation(even) >= BlankThreshold || attempt >= 10)
                return (odd, even);
            index = random.Next(pairs.Length);
        }
    }

    static float[] Augment(float[] data, int width, int x0, int y0, int patch, int turns, bool flipX, bool flipY)
    {
        var result = new float[patch * patch];
        for (int y = 0; y < patch; y++)
            for (int x = 0; x < patch; x++)
            {
                int sx = flipX ? patch - 1 - x : x, sy = flipY ? patch - 1 - y : y;
                for (int t = 0; t < turns; t++) (sx, sy) = (sy, patch - 1 - sx);
                result[y * patch + x] = data[(y0 + sy) * width + x0 + sx];
            }
        return result;
    }

    static float StandardDeviation(float[] values)
    {
        double sum = 0, square = 0;
        foreach (float v in values) { sum += v; square += (double)v * v; }
        double mean = sum / values.Length;
        return (float)Math.Sqrt(Math.Max(0, square / values.Length - mean * mean));
    }

    /// <summary>Tiled inference with Hann-weighted blending, as Noise2Mic's inference loop does it.</summary>
    public static float[] Denoise(Noise2MicTorch network, float[] image, int width, int height)
    {
        int patch = Noise2MicTorch.PatchSize, size = patch * patch;
        if (width < patch || height < patch) throw new ArgumentException("Denoising input must be at least one patch across.");
        int[] ys = Noise2MicPreprocessing.TilePositions(height, patch, TileOverlap), xs = Noise2MicPreprocessing.TilePositions(width, patch, TileOverlap);
        float[] window1D = Noise2MicPreprocessing.HannWindow(patch);
        var tiles = new List<(int X, int Y)>();
        foreach (int y in ys) foreach (int x in xs) tiles.Add((x, y));
        var sum = new float[width * height];
        var weight = new float[width * height];
        var batch = new float[InferenceBatch * size];
        for (int start = 0; start < tiles.Count; start += InferenceBatch)
        {
            int count = Math.Min(InferenceBatch, tiles.Count - start);
            for (int b = 0; b < count; b++)
            {
                var (x0, y0) = tiles[start + b];
                for (int y = 0; y < patch; y++)
                    Array.Copy(image, (y0 + y) * width + x0, batch, b * size + y * patch, patch);
            }
            float[] result = network.Predict(batch, count);
            for (int b = 0; b < count; b++)
            {
                var (x0, y0) = tiles[start + b];
                for (int y = 0; y < patch; y++)
                    for (int x = 0; x < patch; x++)
                    {
                        float w = window1D[y] * window1D[x];
                        int i = (y0 + y) * width + x0 + x;
                        sum[i] += result[b * size + y * patch + x] * w;
                        weight[i] += w;
                    }
            }
        }
        for (int i = 0; i < sum.Length; i++) sum[i] /= Math.Max(weight[i], 1e-6f);
        return sum;
    }
}
