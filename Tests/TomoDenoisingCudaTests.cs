using System;
using System.IO;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Xunit;

namespace Tests;

public class TomoDenoisingCudaTests
{
    [TemplateMatchCudaFact]
    public void TrainingFromScratchSavesAModelThatRemovesTheNoiseTheHalvesDontShare()
    {
        lock (GPU.Sync)
        {
            GPU.SetDevice(0);
            string root = Path.Combine(Path.GetTempPath(), "warp-tomo-denoise-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            try
            {
                string series = Path.Combine(root, "ts.tomostar");
                new Star(new[]
                {
                    new[] { "frames/a.tif", "frames/b.tif" },
                    new[] { "-3.00", "3.00" },
                    new[] { "85.000", "85.000" },
                    new[] { "3", "6" }
                }, "wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose").Save(series);

                // Both halves share the same blobs; each has its own white noise of the blobs' amplitude.
                var dims = new int3(96, 80, 72);
                var random = new Random(17);
                var blobs = new (float3 Center, float Amplitude)[40];
                for (int b = 0; b < blobs.Length; b++)
                    blobs[b] = (new float3((float)random.NextDouble() * dims.X, (float)random.NextDouble() * dims.Y, (float)random.NextDouble() * dims.Z),
                                (float)(random.NextDouble() * 2 - 1) * 1.5f);
                float[] clean = new float[dims.Elements()];
                for (int z = 0; z < dims.Z; z++)
                    for (int y = 0; y < dims.Y; y++)
                        for (int x = 0; x < dims.X; x++)
                            foreach (var (center, amplitude) in blobs)
                                clean[(z * dims.Y + y) * dims.X + x] += amplitude * MathF.Exp(-(new float3(x, y, z) - center).LengthSq() / (2 * 3f * 3f));

                float Gaussian() => (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
                string[] halves = new string[2];
                for (int h = 0; h < 2; h++)
                {
                    halves[h] = Path.Combine(root, TiltSeries.ReconstructionDirName, h == 0 ? "odd" : "even", "ts_10.00Apx.mrc");
                    Directory.CreateDirectory(Path.GetDirectoryName(halves[h])!);
                    float[] noisy = Array.ConvertAll(clean, v => v + Gaussian());
                    IOHelper.WriteMapFloat(halves[h], new HeaderMRC { Dimensions = dims, PixelSize = new float3(10) }, noisy);
                }

                string model = Path.Combine(root, "models", "denoiser.pt");
                TomoDenoising.Train(new[] { series }, 10M, model, "", 400, 0, TomoDenoiserArchitecture.Mini);

                Assert.True(new FileInfo(model).Length > 0);
                Assert.False(File.Exists(TrainingProgress.PathFor(model)));
                Assert.Empty(Directory.GetFiles(Path.GetDirectoryName(model)!, "*.writing.*"));

                using var odd = Image.FromFile(halves[0]);
                using var even = Image.FromFile(halves[1]);
                float2 meanStd = TomoDenoising.CentralMeanStd(odd, even);
                TomoDenoising.Normalize(odd, meanStd);
                float[] raw = odd.GetHostContinuousCopy();

                using var network = TomoDenoiserArchitecture.Mini.Create(new int3(TomoDenoising.WindowSize), new[] { 0 }, TomoDenoising.BatchSize);
                network.Load(model);
                NoiseNet3DTorch.Denoise(odd, new[] { network });
                float[] denoised = odd.GetHostContinuousCopy();

                double rawError = 0, denoisedError = 0;
                for (int i = 0; i < clean.Length; i++)
                {
                    double truth = (clean[i] - meanStd.X) / meanStd.Y;
                    rawError += (raw[i] - truth) * (raw[i] - truth);
                    denoisedError += (denoised[i] - truth) * (denoised[i] - truth);
                }
                Console.WriteLine($"Mean squared error to the clean signal: raw {rawError / clean.Length:F4}, denoised {denoisedError / clean.Length:F4}");
                Assert.True(double.IsFinite(denoisedError));
                Assert.True(denoisedError < .5 * rawError, $"denoised {denoisedError / clean.Length:F4} vs raw {rawError / clean.Length:F4}");
            }
            finally
            {
                Directory.Delete(root, true);
            }
        }
    }
}
