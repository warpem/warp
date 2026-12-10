using System;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

public class CtfCoordinatesTests
{
    // In a 64 x 32 image, frequency indices (8, 4) lie at 45 degrees; their index ratio would say 26.6.
    [Fact]
    public void RectangularCtfCoordinatesFollowThePhysicalFrequencyDirection()
    {
        int2 dims = new(64, 32);
        float radius = MathF.Sqrt(2) / 8;
        void Check(float[] data, int index, float angle)
        {
            Assert.InRange(data[index], radius - 1e-6f, radius + 1e-6f);
            Assert.InRange(data[index + 1], angle - 1e-6f, angle + 1e-6f);
        }
        int Half(int x, int y) => 2 * ((y + dims.Y) % dims.Y * (dims.X / 2 + 1) + x);
        int Full(int x, int y) => 2 * ((y + dims.Y) % dims.Y * dims.X + (x + dims.X) % dims.X);
        int Centered(int x, int y) => 2 * ((y + dims.Y / 2) * dims.X + x + dims.X / 2);

        foreach (Image coords in new[] { CTF.GetCTFCoords(dims, dims), CTF.GetCTFCoordsParallel(dims, dims) })
            using (coords)
            {
                float[] data = coords.GetHost(Intent.Read)[0];
                Check(data, Half(8, 4), MathF.PI / 4);
                Check(data, Half(8, -4), -MathF.PI / 4);
            }
        using (Image coords = CTF.GetCTFCoordsFull(dims, dims))
        {
            float[] data = coords.GetHost(Intent.Read)[0];
            Check(data, Full(8, 4), MathF.PI / 4);
            Check(data, Full(-8, 4), 3 * MathF.PI / 4);
        }
        using (Image coords = CTF.GetCTFCoordsFullCentered(dims, dims))
        {
            float[] data = coords.GetHost(Intent.Read)[0];
            Check(data, Centered(8, 4), MathF.PI / 4);
            Check(data, Centered(-8, -4), -3 * MathF.PI / 4);
        }
    }
}
