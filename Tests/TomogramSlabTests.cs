using System;
using System.IO;
using System.Linq;
using Warp;
using Warp.Headers;
using Warp.Tools;
using Xunit;

namespace Tests;

public sealed class TomogramSlabTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "tomogram slab " + Guid.NewGuid().ToString("N"));

    public TomogramSlabTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    [Theory]
    [InlineData(10, 3, 3, 3)]
    [InlineData(9, 2, 3, 2)]
    [InlineData(4, 10, 0, 4)]
    [InlineData(1, 1, 0, 1)]
    public void TheSlabIsCentredAndNoThickerThanTheVolume(int depth, int thickness, int first, int count) =>
        Assert.Equal((first, count), TomogramSlab.Layers(depth, thickness));

    [Fact]
    public void LayersAreAveragedAndStretchedBetweenTheCentralPercentiles()
    {
        // Two layers whose average is a ramp along X from 0 to 63; the periphery holds extreme values the stretch must ignore.
        const int w = 64, h = 32;
        float[] a = new float[w * h], b = new float[w * h];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                bool periphery = x < w / 4 || x >= w - w / 4 || y < h / 4 || y >= h - h / 4;
                a[y * w + x] = periphery ? 1e6f * (x % 2 == 0 ? 1 : -1) : x + 5;
                b[y * w + x] = periphery ? 1e6f * (x % 2 == 0 ? 1 : -1) : x - 5;
            }
        a[h / 2 * w + w / 2] = float.NaN; // one layer's gap leaves the other's value

        var (gray, width, height) = TomogramSlab.Render([a, b], w, h, 64);

        Assert.Equal((64, 32), (width, height));
        // The central half spans x = 16..47: its 1st and 99th percentiles are 16 and 47.
        Assert.Equal(0, gray[h / 2 * w + 16]);
        Assert.Equal(255, gray[h / 2 * w + 47]);
        Assert.Equal((31 - 16) * 255 / 31.0, gray[h / 2 * w + 31], 3);
        Assert.Equal((32 - 5 - 16) * 255 / 31.0, gray[h / 2 * w + w / 2], 3);
    }

    [Fact]
    public void NonFiniteAndConstantImagesRenderBlackWithoutFailing()
    {
        var (gray, _, _) = TomogramSlab.Render([Enumerable.Repeat(3f, 16).ToArray()], 4, 4, 4);
        Assert.All(gray, v => Assert.Equal(0, v));

        float[] holes = Enumerable.Range(0, 16).Select(i => i % 5 == 0 ? float.NaN : i).ToArray();
        (gray, _, _) = TomogramSlab.Render([holes], 4, 4, 4);
        Assert.All(Enumerable.Range(0, 16).Where(i => i % 5 == 0), i => Assert.Equal(0, gray[i]));
        Assert.All(gray, v => Assert.InRange(v, 0, 255));
    }

    [Fact]
    public void TheFileRendersFromItsCentralLayersOnlyAndFitsTheSize()
    {
        // Odd dimensions on every axis: a 70 x 40 x 9 volume whose middle three layers hold a ramp along Y, the rest garbage.
        var dims = new int3(70, 40, 9);
        string path = Path.Combine(root, "tomogram.mrc");
        float[][] layers = Enumerable.Range(0, dims.Z).Select(z => Enumerable.Range(0, dims.X * dims.Y)
            .Select(i => z is >= 3 and <= 5 ? (float)(i / dims.X) : 1e9f * (i % 3 - 1)).ToArray()).ToArray();
        IOHelper.WriteMapFloat(path, new HeaderMRC { Dimensions = dims, PixelSize = new float3(10) }, layers.SelectMany(l => l).ToArray());

        var (gray, width, height) = TomogramSlab.RenderFile(path, 3, 35);
        var expected = TomogramSlab.Render(layers.Skip(3).Take(3).ToArray(), dims.X, dims.Y, 35);

        Assert.Equal((35, 20), (width, height));
        Assert.Equal(expected.Gray, gray);
        // Rows stay in MRC order: the ramp rises with the row index.
        Assert.True(gray[2 * width + 17] < gray[17 * width + 17]);
    }
}
