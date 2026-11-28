using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

public class DenoisedPixelSizeTests
{
    // The denoised micrograph's sides are rounded to even pixels at the nominal 6 Å, so its true sampling differs a little
    // per axis: picks converted at 6 Å land up to a pixel off at the far edge.
    [Fact]
    public void DenoisedPixelSizeFollowsTheRoundedSize()
    {
        Assert.Equal(new int2(498, 498), MovieDenoising.ResampledDims(new int2(2990, 2990), 1, MovieDenoising.Sampling(1)));
        float2 square = MovieDenoising.DenoisedPixelSize(new int2(2990, 2990), 1);
        Assert.Equal(2990f / 498, square.X, 5);
        Assert.Equal(square.X, square.Y);

        // A K3-sized average at 0.83 Å: 796 x 566 pixels, slightly different along each axis.
        float2 k3 = MovieDenoising.DenoisedPixelSize(new int2(5760, 4092), .83f);
        Assert.Equal(5760 * .83f / 796, k3.X, 5);
        Assert.Equal(4092 * .83f / 566, k3.Y, 5);
        Assert.NotEqual(k3.X, k3.Y);

        // At or above the denoiser's pixel size the average is not scaled, only rounded to even sides.
        Assert.Equal(new float2(7, 7), MovieDenoising.DenoisedPixelSize(new int2(1000, 1000), 7));
    }
}
