using System;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>Runs where NativeAcceleration's CPU interpolation, which tilt-series geometry needs, can be loaded.</summary>
public sealed class NativeCpuFactAttribute : FactAttribute
{
    public NativeCpuFactAttribute()
    {
        try
        {
            CPU.EvalLinear4(new int4(1), new float[] { 1 }, new float4(0));
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            Skip = "NativeAcceleration is not available: " + e.Message;
        }
    }
}
