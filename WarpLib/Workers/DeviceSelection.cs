using System;

namespace Warp.Workers
{
    /// <summary>Picks the CUDA device a worker started with <c>--device</c> runs on.</summary>
    public static class DeviceSelection
    {
        /// <summary>
        /// Wraps <paramref name="requested"/> onto the devices CUDA sees, which existing launchers rely on. When there is no
        /// device to use, returns false and says why in <paramref name="problem"/>: CUDA counts none on a node whose GPU has
        /// failed or that hides them all, and cannot be asked at all when its native library does not load. Any other
        /// exception from <paramref name="deviceCount"/> is not about the device and propagates.
        /// </summary>
        public static bool TryChoose(int requested, Func<int> deviceCount, out int device, out string problem)
        {
            device = requested;
            if (requested < 0)
            {
                problem = "a device cannot be negative";
                return false;
            }

            int count;
            try { count = deviceCount(); }
            catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
            {
                problem = "CUDA could not be queried: " + e.GetType().Name + ": " + e.Message.ReplaceLineEndings(" ");
                return false;
            }
            if (count <= 0)
            {
                problem = $"CUDA sees {count} device(s)";
                return false;
            }

            device = requested % count;
            problem = null;
            return true;
        }
    }
}
