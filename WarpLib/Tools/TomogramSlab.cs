using System;
using System.Linq;
using Warp.Headers;
using ZLinq;

namespace Warp.Tools;

/// <summary>
/// Display-ready gray levels for a tomogram thumbnail: the average of a slab of XY layers around the middle in Z, box
/// binned to fit (<see cref="MicrographPreview.BoxBin"/>), then stretched between the <see cref="LowPercentile"/> and
/// <see cref="HighPercentile"/> of its central half, where trimmed edges (zeros) and the slab's periphery do not count.
/// Rows stay in MRC order; <see cref="Image.WritePNG"/> flips them.
/// </summary>
public static class TomogramSlab
{
    public const double LowPercentile = 0.01, HighPercentile = 0.99;

    /// <summary>The first layer and number of layers of a slab <paramref name="thickness"/> voxels thick, centred in a volume <paramref name="depth"/> deep.</summary>
    public static (int First, int Count) Layers(int depth, int thickness)
    {
        if (depth < 1) throw new ArgumentOutOfRangeException(nameof(depth));
        if (thickness < 1) throw new ArgumentOutOfRangeException(nameof(thickness));
        int count = Math.Min(thickness, depth);
        return ((depth - count) / 2, count);
    }

    /// <param name="layers">The slab's layers, each <paramref name="width"/> × <paramref name="height"/>.</param>
    public static (float[] Gray, int Width, int Height) Render(float[][] layers, int width, int height, int maxSize)
    {
        if (layers == null || layers.Length == 0) throw new ArgumentException("The slab has no layers.", nameof(layers));
        long elements = (long)width * height;
        if (width < 1 || height < 1 || layers.Any(l => l == null || l.Length < elements)) throw new ArgumentException("The layers do not match the dimensions.");

        var average = new float[elements];
        for (int i = 0; i < average.Length; i++)
        {
            double sum = 0; int count = 0;
            foreach (float[] layer in layers)
                if (float.IsFinite(layer[i])) { sum += layer[i]; count++; }
            average[i] = count > 0 ? (float)(sum / count) : float.NaN;
        }

        var (binned, w, h) = MicrographPreview.BoxBin(average, width, height, maxSize);
        var (low, high) = Stretch(binned, w, h);
        double scale = high > low ? 255 / (high - low) : 0;
        var gray = new float[binned.Length];
        for (int i = 0; i < gray.Length; i++)
            gray[i] = float.IsFinite(binned[i]) ? (float)Math.Clamp((binned[i] - low) * scale, 0, 255) : 0;
        return (gray, w, h);
    }

    /// <summary><see cref="Render"/> for a tomogram file, reading only the slab's layers.</summary>
    public static (float[] Gray, int Width, int Height) RenderFile(string tomogramPath, int thickness, int maxSize)
    {
        int3 dims = MapHeader.ReadFromFile(tomogramPath).Dimensions;
        var (first, count) = Layers(dims.Z, thickness);
        float[][] layers = IOHelper.ReadMapFloat(tomogramPath, Enumerable.Range(first, count).ToArray());
        return Render(layers, dims.X, dims.Y, maxSize);
    }

    /// <summary>The percentiles of the finite values in the central half of each dimension, or of the whole image when that has none.</summary>
    public static (double Low, double High) Stretch(float[] data, int width, int height)
    {
        int x0 = width / 4, x1 = width - x0, y0 = height / 4, y1 = height - y0;
        float[] values = Enumerable.Range(y0, y1 - y0).SelectMany(y => Enumerable.Range(x0, x1 - x0).Select(x => data[y * width + x]))
                                   .Where(float.IsFinite).ToArray();
        if (values.Length == 0)
            values = data.Where(float.IsFinite).ToArray();
        if (values.Length == 0)
            return (0, 0);
        Array.Sort(values);
        float At(double fraction) => values[(int)Math.Round(fraction * (values.Length - 1))];
        return (At(LowPercentile), At(HighPercentile));
    }
}
