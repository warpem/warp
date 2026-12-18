using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Warp.Headers;
using Warp.Tools;
using Warp.Tools.Async;

namespace Warp
{
    /// <summary>The U-Net shape of a <see cref="NoiseNet3DTorch"/> tomogram denoiser; a model loads only into the shape it was trained with.</summary>
    public readonly record struct TomoDenoiserArchitecture(int Depth, bool ProgressiveDepth, int MaxWidth)
    {
        /// <summary>Noise2Map's default model.</summary>
        public static TomoDenoiserArchitecture Default => new(2, true, 99999);

        /// <summary>Noise2Map's --mini_model: shallow and slim, for little data.</summary>
        public static TomoDenoiserArchitecture Mini => new(1, false, 64);

        public NoiseNet3DTorch Create(int3 window, int[] devices, int batchSize) =>
            new(window, devices, batchSize, Depth, ProgressiveDepth, MaxWidth);

        /// <summary>The architecture stored in a worker command's content from <paramref name="offset"/> on; <see cref="Default"/> if the content ends before it.</summary>
        public static TomoDenoiserArchitecture FromContent(object[] content, int offset) =>
            content.Length > offset ? new((int)content[offset], (bool)content[offset + 1], (int)content[offset + 2]) : Default;
    }

    /// <summary>
    /// Noise2Map training on half-tomograms (reconstruction/odd and reconstruction/even): no spectral flattening,
    /// rotations only by multiples of 180°, no mask, no CTF.
    /// </summary>
    public static class TomoDenoising
    {
        /// <summary>Stands for the installed pretrained tomogram denoiser wherever a model is loaded (<see cref="ResolvePath"/>).</summary>
        public const string PretrainedModel = "pretrained";
        public const string PretrainedFileName = "noise2map_tomo_pretrained.pt";

        public const int WindowSize = 64;
        public const int BatchSize = 4;
        public const double LearningRateStart = 1e-4;
        public const double LearningRateFinish = 1e-6;
        public const int WarmupIterations = 100;

        const int MaxLoadedTomograms = 10;
        const int MinLoadedTomograms = 2;
        const int PreloadedTomograms = 2;
        /// <summary>The share of the GPU's free memory, when training starts, that the loaded and preloaded half-tomograms take.</summary>
        const double TomogramGpuShare = 0.5;
        const int PreparationThreads = 3;
        const int QueuedBatches = 6;
        const int Seed = 123;

        /// <summary>The file a model path names: the installed pretrained model (<see cref="InstalledModels"/>) for <see cref="PretrainedModel"/>, otherwise the path itself.</summary>
        public static string ResolvePath(string path) =>
            path != PretrainedModel ? path : InstalledModels.Find(PretrainedFileName, "The pretrained tomogram denoiser");

        /// <summary>
        /// Linear from <see cref="LearningRateStart"/> to <see cref="LearningRateFinish"/> over <paramref name="iterations"/>,
        /// ramped up from 0 over the first <see cref="WarmupIterations"/>.
        /// </summary>
        public static double LearningRate(int iteration, int iterations)
        {
            double rate = MathHelper.Lerp((float)LearningRateStart, (float)LearningRateFinish, Math.Min(1.0f, iteration / (float)iterations));
            if (iteration < WarmupIterations)
                rate = MathHelper.Lerp(0, (float)rate, iteration / (float)(WarmupIterations - 1));
            return rate;
        }

        /// <summary>Iterations after which training reports progress: every 10th up to 100, then every 100th, and the last.</summary>
        public static bool ReportsProgress(int iteration, int iterations) =>
            iteration == iterations || (iteration < 100 ? iteration % 10 == 0 : iteration % 100 == 0);

        /// <summary>
        /// Mean and standard deviation of the volumes' central regions taken together: the middle dimensions / 2 of
        /// each, placed as <see cref="Image.AsPadded"/> places a crop. Training and denoising normalize by them.
        /// </summary>
        public static float2 CentralMeanStd(params Image[] volumes)
        {
            var slices = new List<float[]>();
            foreach (Image volume in volumes)
            {
                int3 dims = volume.Dims, region = dims / 2;
                int3 offset = new int3(dims.X / 2 - region.X / 2, dims.Y / 2 - region.Y / 2, dims.Z / 2 - region.Z / 2);
                float[][] data = volume.GetHost(Intent.Read);
                for (int z = 0; z < region.Z; z++)
                {
                    float[] slice = new float[region.X * region.Y];
                    for (int y = 0; y < region.Y; y++)
                        Array.Copy(data[offset.Z + z], (offset.Y + y) * dims.X + offset.X, slice, y * region.X, region.X);
                    slices.Add(slice);
                }
            }
            return MathHelper.MeanAndStd(slices.ToArray());
        }

        /// <summary>Standardizes a tomogram in place by <paramref name="meanStd"/> (from <see cref="CentralMeanStd"/>), clamped to ±30.</summary>
        public static void Normalize(Image volume, float2 meanStd) =>
            volume.TransformValues(v => Math.Max(-30, Math.Min(30, (v - meanStd.X) / meanStd.Y)));

        /// <summary>Each series' odd and even half-tomogram at <paramref name="pixelSize"/>; both must exist with equal dimensions, none smaller than the training window.</summary>
        public static (string Odd, string Even)[] HalfTomograms(string[] seriesPaths, decimal pixelSize)
        {
            if (seriesPaths == null || seriesPaths.Length == 0) throw new ArgumentException("No training tilt series.");
            var pairs = new (string Odd, string Even)[seriesPaths.Length];
            for (int i = 0; i < seriesPaths.Length; i++)
            {
                var series = new TiltSeries(seriesPaths[i]);
                string odd = Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToReconstructionOddPath(series.RootName, pixelSize));
                string even = Path.Combine(series.ProcessingDirectoryName, TiltSeries.ToReconstructionEvenPath(series.RootName, pixelSize));
                foreach (string half in new[] { odd, even })
                    if (!File.Exists(half)) throw new FileNotFoundException($"Half-tomogram not found for {series.RootName}: {half}", half);
                int3 dims = MapHeader.ReadFromFile(odd).Dimensions;
                if (MapHeader.ReadFromFile(even).Dimensions != dims)
                    throw new InvalidDataException($"The half-tomograms of {series.RootName} have different dimensions.");
                if (dims.X < WindowSize || dims.Y < WindowSize || dims.Z < WindowSize)
                    throw new InvalidDataException($"The half-tomograms of {series.RootName} ({dims.X}×{dims.Y}×{dims.Z}) are smaller than the {WindowSize}³ training window.");
                pairs[i] = (odd, even);
            }
            return pairs;
        }

        /// <summary>
        /// Trains a tomogram denoiser for <paramref name="iterations"/> on the series' half-tomograms at
        /// <paramref name="pixelSize"/>, starting from <paramref name="previousModel"/> (a file, <see cref="PretrainedModel"/>,
        /// or empty for random weights), and saves it to <paramref name="outputModel"/>. Each iteration trains on
        /// <see cref="BatchSize"/> <see cref="WindowSize"/>³ windows with either half as input. Progress is written to
        /// <see cref="TrainingProgress.PathFor"/>(<paramref name="outputModel"/>) while training runs.
        /// </summary>
        public static void Train(string[] seriesPaths, decimal pixelSize, string outputModel, string previousModel, int iterations,
                                 int device, TomoDenoiserArchitecture architecture)
        {
            if (iterations < 1) throw new ArgumentOutOfRangeException(nameof(iterations));
            // A missing pretrained model fails here, before anything is loaded.
            string start = string.IsNullOrWhiteSpace(previousModel) ? null : ResolvePath(previousModel);
            var pairs = HalfTomograms(seriesPaths, pixelSize);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputModel))!);
            int3 window = new int3(WindowSize);

            GPU.SetDevice(device);
            using var model = architecture.Create(window, new[] { device }, BatchSize);
            if (start != null) model.Load(start);
            long pairBytes = pairs.Max(p => MapHeader.ReadFromFile(p.Odd).Dimensions.Elements()) * 2 * sizeof(float);
            int loaded = LoadedTomograms(pairBytes, GPU.GetFreeMemory(device) * (1L << 20));
            Console.WriteLine($"Tomogram denoiser training on {pairs.Length} series for {iterations} iterations, {architecture}, " +
                              (start == null ? "from scratch" : $"from {start}") + $", {loaded} tomograms of {pairBytes / 1e9:F1} GB loaded at once");

            var halves = new List<HalfPair>(Array.ConvertAll(pairs, p => new HalfPair(p.Odd, p.Even)));
            using var pool = new RotatingPool<LoadedHalves, HalfPair>(halves, loaded, (pair, _) => Load(pair, device), PreloadedTomograms, device);
            using var queue = new BoundedQueue<Batch>(QueuedBatches);
            using var cancellation = new CancellationTokenSource();
            Exception preparationError = null;

            // Batches are prepared on other threads while the network trains; each thread loops until training ends.
            var preparation = Helper.ArrayOfFunction(t => Task.Run(() =>
            {
                var random = new Random(Seed + t);
                try
                {
                    while (!cancellation.IsCancellationRequested)
                        PrepareBatches(pool, queue, random, device, cancellation.Token);
                }
                catch (OperationCanceledException) { }
                catch (Exception e)
                {
                    Interlocked.CompareExchange(ref preparationError, e, null);
                    cancellation.Cancel();
                }
            }), PreparationThreads);

            try
            {
                GPU.SetDevice(device);
                var random = new Random(Seed);
                var losses = new Queue<float>();
                for (int iteration = 0; iteration < iterations; )
                {
                    Batch batch;
                    try { batch = queue.Dequeue(cancellation.Token); }
                    catch (OperationCanceledException) { break; }

                    try
                    {
                        double learningRate = LearningRate(iteration, iterations);
                        bool twist = random.Next(2) == 0;
                        model.Train(twist ? batch.Odd : batch.Even, twist ? batch.Even : batch.Odd, (float)learningRate, out _, out float[] loss);
                        if (float.IsNaN(loss[0]) || float.IsInfinity(loss[0]))
                            throw new Exception("The loss function has reached an invalid value because something went wrong during training.");
                        GPU.CheckGPUExceptions();

                        losses.Enqueue(loss[0]);
                        if (losses.Count > 10) losses.Dequeue();
                        iteration++;

                        if (ReportsProgress(iteration, iterations))
                        {
                            float meanLoss = MathHelper.Mean(losses);
                            Console.WriteLine($"Tomogram denoiser training iteration {iteration}/{iterations}, log(loss) = {Math.Log(meanLoss):F4}, learning rate {learningRate:F6}");
                            try { new TrainingProgress(iteration, iterations, 1, 1, meanLoss).Write(TrainingProgress.PathFor(outputModel)); }
                            catch (IOException) { } // Progress is advisory; training goes on without it.
                        }

                        // A preloaded tomogram replaces the oldest one, so no tomogram dominates the batches.
                        pool.RotateOldest();
                    }
                    finally { batch.Dispose(); }
                }
            }
            finally
            {
                cancellation.Cancel();
                try { Task.WaitAll(preparation); } catch (AggregateException) { }
                while (queue.TryDequeue(out Batch left)) left.Dispose();
            }

            if (preparationError != null)
                throw new InvalidOperationException("Preparing training batches failed: " + preparationError.Message, preparationError);

            // A duplicate training of the same model writes its own file, so neither can tear the other's. The native save
            // checks no write, so a file cut short (quota, or a full disk that NFS reports late) would pass for a model:
            // read it back before it takes the model's name.
            string written = $"{outputModel}.writing.{Environment.ProcessId}.{Guid.NewGuid():N}";
            try
            {
                model.Save(written);
                if (new FileInfo(written).Length == 0) throw new IOException($"The tomogram denoiser could not be written to {outputModel}.");
                model.Load(written);
                File.Move(written, outputModel, overwrite: true);
            }
            finally { try { File.Delete(written); } catch (IOException) { } }
            File.Delete(TrainingProgress.PathFor(outputModel));
        }

        sealed class HalfPair(string odd, string even)
        {
            public readonly string Odd = odd, Even = even;

            /// <summary>Normalization from the first load; reloads use it unchanged.</summary>
            public float2? MeanStd;
        }

        sealed class LoadedHalves(Image odd, Image even) : IDisposable
        {
            public readonly Image Odd = odd, Even = even;
            public void Dispose() { Odd.Dispose(); Even.Dispose(); }
        }

        sealed class Batch(Image odd, Image even) : IDisposable
        {
            public readonly Image Odd = odd, Even = even;
            public void Dispose() { Odd.Dispose(); Even.Dispose(); }
        }

        /// <summary>
        /// Both halves normalized by their combined central regions (<see cref="CentralMeanStd"/>) and prefiltered for
        /// cubic interpolation.
        /// </summary>
        /// <summary>
        /// How many tomograms' half pairs of <paramref name="pairBytes"/> training keeps loaded on the GPU, besides the
        /// preloaded ones: together they take <see cref="TomogramGpuShare"/> of <paramref name="freeBytes"/>, the rest is
        /// left to the network.
        /// </summary>
        public static int LoadedTomograms(long pairBytes, long freeBytes) =>
            (int)Math.Clamp((long)(freeBytes * TomogramGpuShare) / Math.Max(1, pairBytes) - PreloadedTomograms, MinLoadedTomograms, MaxLoadedTomograms);

        /// <summary>
        /// Loads a series' half-tomograms onto the GPU, normalized and prefiltered for cubic interpolation. Batches are cut
        /// from the GPU copies, so the host copies are freed.
        /// </summary>
        static LoadedHalves Load(HalfPair pair, int device)
        {
            GPU.SetDevice(device);
            Image odd = Image.FromFile(pair.Odd);
            Image even = Image.FromFile(pair.Even);

            pair.MeanStd ??= CentralMeanStd(odd, even);
            foreach (Image half in new[] { odd, even })
            {
                Normalize(half, pair.MeanStd.Value);
                GPU.PrefilterForCubic(half.GetDevice(Intent.ReadWrite), half.Dims);
                half.FreeHost();
            }

            return new LoadedHalves(odd, even);
        }

        /// <summary>
        /// Queues one batch for each of up to <see cref="BatchSize"/> random tomograms in the pool: each tomogram gives
        /// <see cref="BatchSize"/> windows at random positions at least half a window from its edges, the same in both
        /// halves, each rotated by 0° or 180° about each axis; the windows are then shuffled across the batches.
        /// </summary>
        static void PrepareBatches(RotatingPool<LoadedHalves, HalfPair> pool, BoundedQueue<Batch> queue, Random random, int device, CancellationToken cancellation)
        {
            GPU.SetDevice(device);
            int3 dim = new int3(WindowSize);
            int samples = BatchSize;
            int nTomograms = Math.Min(BatchSize, pool.LoadedCount);
            int[] tomograms = Helper.RandomSubset(Helper.ArrayOfSequence(0, pool.LoadedCount, 1), nTomograms, random.Next(9999999));

            Image[] odd = Helper.ArrayOfFunction(i => new Image(new int3(dim.X, dim.Y, dim.Z * samples)), nTomograms);
            Image[] even = Helper.ArrayOfFunction(i => new Image(new int3(dim.X, dim.Y, dim.Z * samples)), nTomograms);
            Image[] oddShuffled = Helper.ArrayOfFunction(i => new Image(new int3(dim.X, dim.Y, dim.Z * samples)), nTomograms);
            Image[] evenShuffled = Helper.ArrayOfFunction(i => new Image(new int3(dim.X, dim.Y, dim.Z * samples)), nTomograms);
            int queued = 0;

            try
            {
                ulong[] texture = new ulong[1], textureArray = new ulong[1];
                for (int m = 0; m < nTomograms; m++)
                {
                    int index = m;
                    // The tomogram stays in the pool, undisposed, until its windows are extracted.
                    pool.WithItem(tomograms[m], halves =>
                    {
                        int3 dims = halves.Odd.Dims;
                        int3 margin = dim / 2;
                        float3[] positions = Helper.ArrayOfFunction(i => new float3((float)random.NextDouble() * (dims.X - margin.X * 2) + margin.X,
                                                                                    (float)random.NextDouble() * (dims.Y - margin.Y * 2) + margin.Y,
                                                                                    (float)random.NextDouble() * (dims.Z - margin.Z * 2) + margin.Z), samples);
                        float3[] angles = Helper.ArrayOfFunction(i => new float3(random.Next(2) * 180,
                                                                                 random.Next(2) * 180,
                                                                                 random.Next(2) * 180) * Helper.ToRad, samples);

                        foreach (var (half, extracted) in new[] { (halves.Odd, odd[index]), (halves.Even, even[index]) })
                        {
                            GPU.CreateTexture3D(half.GetDevice(Intent.Read), half.Dims, texture, textureArray, true);
                            GPU.Rotate3DExtractAt(texture[0], half.Dims, extracted.GetDevice(Intent.Write), dim,
                                                  Helper.ToInterleaved(angles), Helper.ToInterleaved(positions), (uint)samples);
                            GPU.DestroyTexture(texture[0], textureArray[0]);
                        }
                    });
                }

                for (int b = 0; b < samples; b++)
                {
                    int[] order = Helper.RandomSubset(Helper.ArrayOfSequence(0, nTomograms, 1), nTomograms, random.Next(9999999));
                    for (int i = 0; i < order.Length; i++)
                    {
                        GPU.CopyDeviceToDevice(odd[i].GetDeviceSlice(b * dim.Z, Intent.Read), oddShuffled[order[i]].GetDeviceSlice(b * dim.Z, Intent.Write), dim.Elements());
                        GPU.CopyDeviceToDevice(even[i].GetDeviceSlice(b * dim.Z, Intent.Read), evenShuffled[order[i]].GetDeviceSlice(b * dim.Z, Intent.Write), dim.Elements());
                    }
                }

                for (; queued < nTomograms; queued++)
                    queue.Enqueue(new Batch(oddShuffled[queued], evenShuffled[queued]), cancellation);
            }
            catch
            {
                for (int i = queued; i < nTomograms; i++) { oddShuffled[i].Dispose(); evenShuffled[i].Dispose(); }
                throw;
            }
            finally
            {
                foreach (var image in odd) image.Dispose();
                foreach (var image in even) image.Dispose();
            }
        }
    }
}
