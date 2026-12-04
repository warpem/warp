using System;
using System.Collections.Generic;
using Warp.Tools;
using ZLinq;

namespace Warp;

public static class RelionParticleSeriesExport
{
    public static int[] GetVisibleTiltIndices(IReadOnlyList<int> usedTilts,
                                              IReadOnlyList<bool> visibility)
    {
        if (usedTilts.Count != visibility.Count)
            throw new ArgumentException("Used-tilt and visibility counts must match.");

        return usedTilts.Where((_, i) => visibility[i]).ToArray();
    }

    public static int3 GetVirtualTomogramDimensions(float3 dimensionsPhysical,
                                                     float particlePixelSize)
    {
        if (particlePixelSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(particlePixelSize));

        return new int3(
            Math.Max(1, (int)Math.Round(dimensionsPhysical.X / particlePixelSize)),
            Math.Max(1, (int)Math.Round(dimensionsPhysical.Y / particlePixelSize)),
            Math.Max(1, (int)Math.Round(dimensionsPhysical.Z / particlePixelSize)));
    }

    // RELION adds rlnTomoHand times the Z of the exported projection matrix
    // (Tomogram::getCtf; defocusSlope defaults to 1). That matrix comes from
    // GetAngleInAllTilts, which does not look at AreAnglesInverted.
    // GetPositionsInOneTilt uses the same Z when the flag is clear. When the
    // flag is set it recomputes Z with the tilt angle negated and the specimen
    // Z flipped, and that Z is the negation of the unflipped one. The hand
    // RELION needs is therefore -1 exactly when the flag is set.
    public static float GetRelionHand(bool areAnglesInverted)
    {
        return areAnglesInverted ? -1f : 1f;
    }

    public static decimal GetPhaseShiftDegrees(decimal phaseShiftPi)
    {
        return phaseShiftPi * 180M;
    }
}
