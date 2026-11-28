using System;
using System.IO;
using System.Linq;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>M's frame loader (Movie.LoadFrameData) corrects frames as preprocessing (WarpWorker2's LoadStack) does.</summary>
public class MovieFrameDataCudaTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "warp-framedata-" + Guid.NewGuid().ToString("N"));
    public MovieFrameDataCudaTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    [CtfCudaFact]
    public void EerGainMultipliesAsInPreprocessing()
    {
        lock (GPU.Sync)
        {
            GPU.SetDevice(0);
            var frames = EerRenderCudaTests.RandomFrames(4, 400000, 3);
            string path = Path.Combine(root, "movie.eer");
            EerRenderCudaTests.WriteEer(path, frames, true, true);
            // The right half of the detector twice as sensitive in the gain's terms.
            using var gain = new Image(new int3(4096, 4096, 1));
            gain.TransformValues((x, y, z, v) => x < 2048 ? 1f : 2f);
            var placed = frames.SelectMany(f => f).GroupBy(e => e.Pixel % 4096 < 2048).ToDictionary(g => g.Key, g => (double)g.Count());
            double expected = 2 * placed[false] / placed[true];

            var memory = new FileInMemory();
            memory.Read(path);
            using var rendered = new Image(new int3(4096, 4096, 1));
            EerRenderer.RenderStack(path, memory, EerIndex.Read(path, memory, frames.Length), 4, 1, gain, 4096, 3, IntPtr.Zero, rendered.GetHost(Intent.Write));

            HeaderEER.SuperResolution = 1;
            new Movie(path).LoadFrameData(new ProcessingOptionsMovieExport { PixelSize = 1, EERGroupFrames = 4 }, gain, null, out Image[] loaded);
            try
            {
                Assert.Single(loaded);
                // Dividing instead gives about a quarter of this.
                Assert.InRange(HalvesRatio(rendered.GetHost(Intent.Read)[0]), expected * 0.98, expected * 1.02);
                Assert.InRange(HalvesRatio(loaded[0].GetHost(Intent.Read)[0]), expected * 0.98, expected * 1.02);
            }
            finally { foreach (var frame in loaded) frame.Dispose(); }
        }
    }

    static double HalvesRatio(float[] image)
    {
        double left = 0, right = 0;
        for (int i = 0; i < image.Length; i++)
            if (i % 4096 < 2048) left += image[i]; else right += image[i];
        return right / left;
    }

    [CtfCudaFact]
    public void DefectsAreCorrectedAsInPreprocessing()
    {
        lock (GPU.Sync)
        {
            GPU.SetDevice(0);
            const int size = 256, dead = 100 * size + 120;
            var random = new Random(7);
            var data = Helper.ArrayOfFunction(_ => 10f + (float)(random.NextDouble() + random.NextDouble() + random.NextDouble() - 1.5), size * size);
            // Low by half the signal, well within Xray's 20 standard deviations (about 10 here): only the defect map fixes it.
            data[dead] = 5;
            double mean = data.Average(), deviation = Math.Sqrt(data.Average(v => (v - mean) * (v - mean)));
            Assert.InRange(20 * deviation, 8, 12);
            string path = Path.Combine(root, "movie.mrc");
            using (var movie = new Image(data, new int3(size, size, 1)))
                movie.WriteMRC(path, 1f);
            var defects = new float[size * size];
            defects[dead] = 1;
            using var defectImage = new Image(defects, new int3(size, size, 1));
            using var defectMap = new DefectModel(defectImage, 4);

            new Movie(path).LoadFrameData(new ProcessingOptionsMovieExport { PixelSize = 1 }, null, defectMap, out Image[] loaded);
            try
            {
                Assert.InRange(loaded[0].GetHost(Intent.Read)[0][dead], 8f, 12f);
            }
            finally { foreach (var frame in loaded) frame.Dispose(); }
        }
    }
}
