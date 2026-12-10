using System;
using System.Runtime.InteropServices;
using Warp.Tools;

namespace Warp;

public static partial class GPU
{
    [DllImport("NativeAcceleration")]
    public static extern int WbpDensityWeights(IntPtr weights, int2 dims, int tilts, float[] rotations, float[] used, float thickness);

    [DllImport("NativeAcceleration")]
    public static extern int WbpFilterStack(IntPtr ft, IntPtr weights, IntPtr ctfs, IntPtr output, int2 dims, int2 stackDims, int bins);

    [DllImport("NativeAcceleration")]
    public static extern int WbpBackprojectStacks(IntPtr stacks, int2 stackDims, int layers, int count, float[] firstDefoci, int[] bins,
        float defocusStep, int2 dims, IntPtr volume, int3 volumeDims, IntPtr geometry, int3 grid, int spacing);

    [DllImport("NativeAcceleration")]
    public static extern int WbpSliceTransfer(IntPtr slices, IntPtr output, int size, int tilts, float[] rotations, float thickness);
}
