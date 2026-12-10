using System;
using System.IO;
using System.Reflection;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>Managed checks of the sampling and geometry behind the weighted backprojection.</summary>
public class WeightedBackprojectionTests
{
    [Theory]
    [InlineData(10f, 300f)]
    [InlineData(6.8f, 200f)]
    public void DefocusBinsChangeTheNyquistPhaseByAFifthOfARadian(float pixel, float kilovolts)
    {
        MethodInfo method = typeof(TiltSeries).GetMethod("GetWbpDefocusStep", BindingFlags.Static | BindingFlags.NonPublic);
        Assert.NotNull(method);
        float stepMicrometers = (float)method.Invoke(null, new object[] { pixel, kilovolts });

        // Relativistic wavelength from hc and the electron rest energy, independently of the production constant.
        double volts = kilovolts * 1e3;
        double lambda = 12398.419843 / Math.Sqrt(volts * (2 * 510998.95 + volts));
        double nyquist = 1 / (2.0 * pixel);
        double phase = Math.PI * lambda * stepMicrometers * 1e4 * nyquist * nyquist;
        Assert.InRange(phase, 0.2 - 1e-4, 0.2 + 1e-4);
    }

    // The density weights and the template transfer place each tilt's slice with these rotations, while the
    // backprojection follows GetPositionsInOneTilt; both must describe the same image frame and projection direction.
    [Fact]
    public void WbpRotationsMapSpecimenDisplacementsLikeTheBackprojection()
    {
        string directory = Path.Combine(Path.GetTempPath(), "warp_match_rotations_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string path = Path.Combine(directory, "geometry.tomostar");
            File.WriteAllText(path, "data_\n\nloop_\n_wrpMovieName #1\n_wrpAngleTilt #2\n_wrpDose #3\n" +
                "tilt0.mrc -42 10\ntilt1.mrc -14 1\ntilt2.mrc 19 22\ntilt3.mrc 47 6\n");
            var series = new TiltSeries(path)
            {
                VolumeDimensionsPhysical = new float3(900, 1300, 700),
                ImageDimensionsPhysical = new float2(2400, 2100),
                LevelAngleX = 3.5f, LevelAngleY = -4.25f,
                TiltAxisAngles = new[] { 7f, 14f, -11f, 22f },
                TiltAxisOffsetX = new[] { 3f, -5f, 7f, -2f },
                TiltAxisOffsetY = new[] { -4f, 6f, 2f, -3f }
            };
            MethodInfo method = typeof(TiltSeries).GetMethod("GetWbpRotations", BindingFlags.Instance | BindingFlags.NonPublic);
            Assert.NotNull(method);
            float3 center = series.VolumeDimensionsPhysical * .5f;
            var r = (float[])method.Invoke(series, new object[] { center });

            for (int t = 0; t < series.NTilts; t++)
            {
                int o = t * 9;
                // Column-major: rows 0 and 1 give the image displacement, row 2 is the projection direction.
                float3 normal = new(r[o + 2], r[o + 5], r[o + 8]);
                float3 origin = series.GetPositionsInOneTilt(new[] { center }, t)[0];
                foreach (float3 d in new[] { new float3(30, -20, 15), new float3(-25, 30, -30), normal * 40 })
                {
                    float3 moved = series.GetPositionsInOneTilt(new[] { center + d }, t)[0];
                    float x = r[o] * d.X + r[o + 3] * d.Y + r[o + 6] * d.Z;
                    float y = r[o + 1] * d.X + r[o + 4] * d.Y + r[o + 7] * d.Z;
                    Assert.InRange(moved.X - origin.X - x, -2e-3f, 2e-3f);
                    Assert.InRange(moved.Y - origin.Y - y, -2e-3f, 2e-3f);
                }
            }
        }
        finally { Directory.Delete(directory, true); }
    }
}
