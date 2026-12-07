using System;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

public class RelionParticleSeriesExportTests
{
    [Fact]
    public void VisibleTiltIndicesFollowSetBitOrder()
    {
        int[] result = RelionParticleSeriesExport.GetVisibleTiltIndices(
            new[] { 0, 2, 4, 7 },
            new[] { true, false, true, false });

        Assert.Equal(new[] { 0, 4 }, result);
    }

    [Fact]
    public void VisibleTiltIndicesRejectMismatchedMetadata()
    {
        Assert.Throws<ArgumentException>(() =>
            RelionParticleSeriesExport.GetVisibleTiltIndices(
                new[] { 0, 1 },
                new[] { true }));
    }

    [Fact]
    public void NoVisibleTiltsProduceEmptyStackSelection()
    {
        int[] result = RelionParticleSeriesExport.GetVisibleTiltIndices(
            new[] { 0, 2, 4 },
            new[] { false, false, false });

        Assert.Empty(result);
    }

    [Fact]
    public void VirtualTomogramUsesParticleSampling()
    {
        int3 result = RelionParticleSeriesExport.GetVirtualTomogramDimensions(
            new float3(6144, 3072, 768),
            3f);

        Assert.Equal(new int3(2048, 1024, 256), result);
    }

    [Theory]
    [InlineData(false, 1f)]
    [InlineData(true, -1f)]
    public void RelionHandTracksDefocusInversion(bool inverted, float expected)
    {
        Assert.Equal(expected, RelionParticleSeriesExport.GetRelionHand(inverted));
    }

    // EMPIAR-10164 TS_01 (Briggs and colleagues; immature HIV-1 dMACANC VLPs;
    // also the five-tomogram subset of the RELION 5 STA tutorial). The tilt
    // axis, 85.3 degrees, and the 41 stage angles are the SerialEM mdoc
    // values. Warp's default ts_import stores the negated angle to two
    // decimal places, which is what GetAngleInAllTilts and
    // GetPositionsInOneTilt then use. The particle is a toy placed 800 A from
    // the tomogram center along X, in the mid-plane; no coordinates were taken
    // from the deposition.
    //
    // At the stored -45 degree tilt the unflipped depth is -565.69 A. The two
    // hands therefore disagree by 1131 A, which for 300 kV electrons is one
    // CTF fringe by about 4.7 A.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RelionHandMatchesWarpDepthOnEmpiar10164(bool inverted)
    {
        float axis = 85.3f * Helper.ToRad;
        float3 offset = new float3(800f, 0f, 0f);
        float[] storedTiltDegrees =
        {
            -0.00f, -3.00f, 3.00f, 6.00f, -6.00f, -9.00f, 9.00f, 12.00f, -12.00f, -15.00f,
            15.00f, 18.00f, -18.00f, -21.00f, 21.00f, 24.00f, -24.00f, -27.00f, 27.00f, 30.00f,
            -30.00f, -33.00f, 33.00f, 36.00f, -36.00f, -39.00f, 39.00f, 42.00f, -42.00f, -45.00f,
            45.00f, 48.00f, -48.00f, -51.00f, 51.00f, 54.00f, -54.00f, -57.00f, 57.00f, 60.00f,
            -60.00f
        };

        float hand = RelionParticleSeriesExport.GetRelionHand(inverted);
        foreach (float tiltDegrees in storedTiltDegrees)
        {
            float beta = tiltDegrees * Helper.ToRad;
            Matrix3 unflipped = Matrix3.Euler(0, beta, -axis);
            Matrix3 flipped = Matrix3.Euler(0, -beta, -axis);
            float zUnflipped = (unflipped * offset).Z;
            float zWarp = inverted ? (flipped * new float3(offset.X, offset.Y, -offset.Z)).Z : zUnflipped;
            float zRelion = hand * zUnflipped;

            Assert.Equal(zWarp, zRelion, 2);
        }

        float zAtMinus45 = (Matrix3.Euler(0, -45f * Helper.ToRad, -axis) * offset).Z;
        Assert.Equal(-565.69f, zAtMinus45, 2);
    }

    [Fact]
    public void PhaseShiftConvertsPiUnitsToDegrees()
    {
        Assert.Equal(45M, RelionParticleSeriesExport.GetPhaseShiftDegrees(0.25M));
    }
}
