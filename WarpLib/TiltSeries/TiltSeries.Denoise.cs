using System;
using System.IO;
using Warp.Tools;
using IOPath = System.IO.Path;

namespace Warp;

public partial class TiltSeries
{
    /// <summary>Denoises the tomogram at the options' pixel size into <paramref name="outputPath"/>, or the denoised folder's usual file without one.</summary>
    public void Denoise(ProcessingOptionsTomoDenoise options, NoiseNet3DTorch model, string outputPath = null)
    {
        string denoisedPath = string.IsNullOrEmpty(outputPath)
            ? IOPath.Combine(ProcessingDirectoryName, ToReconstructionDenoisedTomogramPath(RootName, options.PixelSize))
            : outputPath;
        Directory.CreateDirectory(IOPath.GetDirectoryName(IOPath.GetFullPath(denoisedPath))!);

        // Load reconstruction
        string reconstructionPath = IOPath.Combine(ProcessingDirectoryName, 
                                                   ToReconstructionTomogramPath(RootName, 
                                                                                options.PixelSize));
        if (!File.Exists(reconstructionPath))
            throw new Exception($"Reconstruction not found at {reconstructionPath}");

        Image volume = Image.FromFile(reconstructionPath);

        // The denoiser sees the tomogram normalized as in training
        float2 meanStd = TomoDenoising.CentralMeanStd(volume);
        TomoDenoising.Normalize(volume, meanStd);

        // Denoise in-place
        NoiseNet3DTorch.Denoise(volume, [ model ]);

        // Denormalize
        volume.TransformValues(v => v * meanStd.Y + meanStd.X);

        // Set pixel size
        volume.PixelSize = (float)options.PixelSize;

        // Save denoised volume
        volume.WriteMRC(denoisedPath, (float)options.PixelSize, true);

        volume.Dispose();
    }
}

[Serializable]
public class ProcessingOptionsTomoDenoise : TomoProcessingOptionsBase
{
}