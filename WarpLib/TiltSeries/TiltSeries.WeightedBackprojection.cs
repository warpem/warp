using System;
using System.Collections.Generic;
using Warp.Tools;

namespace Warp;

public partial class TiltSeries
{
    // Real-space weighted backprojection of the tilts selected by `use` into a volume of `dims` voxels at the options'
    // binned pixel size; the tilts must be prepared for reconstruction. Each tilt is filtered by its density, dose and
    // tilt weights, flipped by the sign of its CTF at a series of defoci, divided by the cubic B-spline sampling kernel and
    // interpolated to twice its pixel density; every voxel then samples that stack at its own projected position and
    // defocus, so warps and defocus gradients are followed per voxel. The volume is returned in host memory.
    //
    // A backprojection spreads each tilt over the volume's dims.Z voxels; dividing by dims.Z gives densities, whose sum
    // along z reproduces the projections at the frequencies where all tilts overlap.
    private Image ReconstructWeightedBackprojection(ProcessingOptionsBase options, Image[] tilts, bool[] use, int3 dims,
        Func<float, string, bool> progress)
    {
        float pixel = (float)options.BinnedPixelSizeMean;
        int2 im = new(tilts[0].Dims);
        // At the tilts' own pixel density, the cubic B-spline's aliases reach the signal's amplitude at Nyquist; at twice
        // the density they stay below 1.3% of it.
        int2 stackDims = im * 2;
        float step = GetWbpDefocusStep(pixel, (float)CTF.Voltage);
        float3 center = VolumeDimensionsPhysical * .5f;
        float[] used = Helper.ArrayOfFunction(t => use[t] ? 1f : 0f, NTilts);
        List<int> order = new();
        for (int t = 0; t < NTilts; t++) if (use[t]) order.Add(t);
        if (order.Count == 0)
            throw new InvalidOperationException("No tilts are selected for the weighted backprojection.");

        // Image positions (px) and defoci (um) of a lattice every `spacing` voxels in each used tilt.
        const int spacing = 16;
        int3 grid = (dims + spacing - 1) / spacing + 1;
        float3[] positions = new float3[grid.Elements()];
        for (int z = 0; z < grid.Z; z++) for (int y = 0; y < grid.Y; y++) for (int x = 0; x < grid.X; x++)
                    positions[(z * grid.Y + y) * grid.X + x] = new float3(x, y, z) * (spacing * pixel);
        float[][] lattices = new float[order.Count][];
        for (int i = 0; i < order.Count; i++)
        {
            float3[] projected = GetPositionsInOneTilt(positions, order[i]);
            float[] lattice = lattices[i] = new float[projected.Length * 3];
            for (int j = 0; j < projected.Length; j++)
            {
                lattice[3 * j] = projected[j].X / pixel;
                lattice[3 * j + 1] = projected[j].Y / pixel;
                lattice[3 * j + 2] = projected[j].Z;
            }
        }

        using Image weights = new(IntPtr.Zero, new int3(im.X, im.Y, NTilts), true);
        CheckWbpStatus(GPU.WbpDensityWeights(weights.GetDevice(Intent.Write), im, NTilts, GetWbpRotations(center), used, dims.Z), "density weights");
        using Image coords = CTF.GetCTFCoords(im, im);
        // Dose and tilt weights do not depend on defocus, so they join the density weights once per tilt.
        using (Image envelopes = GetCTFsForOneParticle(options, center, coords, null, true, true, false))
            weights.Multiply(envelopes);
        weights.Multiply(1f / dims.Z);

        // The volume is built in slabs along z within a quarter of the free GPU memory. Batches of tilts are backprojected
        // into a slab in one pass; a batch's stacks exist twice, as filtered images and as the texture they are sampled
        // from, within another quarter.
        long free = GPU.GetFreeMemory(GPU.GetDevice()) * (1L << 20);
        long sliceBytes = (long)dims.X * dims.Y * sizeof(float);
        int depth = (int)Math.Min(dims.Z, Math.Max(spacing, free / 4 / sliceBytes / spacing * spacing));
        int slabs = (dims.Z + depth - 1) / depth;
        long layerBytes = (long)stackDims.X * stackDims.Y * sizeof(float);
        long budgetLayers = free / 4 / (2 * layerBytes);
        const int maxBatch = 128;
        int planeElements = grid.X * grid.Y * 3;
        uint sliceElements = (uint)((im.X / 2 + 1) * im.Y);

        Image volume = new(dims);
        using Image filtered = new(IntPtr.Zero, new int3(stackDims.X, stackDims.Y, 1), true, true);
        int plan = GPU.CreateIFFTPlan(new int3(stackDims), 1);
        try
        {
            float[][] output = volume.GetHost(Intent.ReadWrite);
            for (int slab = 0; slab < slabs; slab++)
            {
                int z0 = slab * depth, firstPlane = z0 / spacing;
                int3 slabDims = new(dims.X, dims.Y, Math.Min(depth, dims.Z - z0));
                int3 slabGrid = new(grid.X, grid.Y, (slabDims.Z - 1) / spacing + 2);

                // Defocus bins each tilt spans within the slab.
                float[] firsts = new float[order.Count];
                int[] bins = new int[order.Count];
                int maxBins = 1;
                for (int i = 0; i < order.Count; i++)
                {
                    float lo = float.MaxValue, hi = float.MinValue;
                    for (int j = firstPlane * planeElements + 2; j < (firstPlane + slabGrid.Z) * planeElements; j += 3)
                    {
                        lo = Math.Min(lo, lattices[i][j]);
                        hi = Math.Max(hi, lattices[i][j]);
                    }
                    firsts[i] = MathF.Floor(lo / step) * step;
                    bins[i] = (int)MathF.Ceiling((hi - firsts[i]) / step) + 1;
                    maxBins = Math.Max(maxBins, bins[i]);
                }
                long maxLayers = Math.Max(maxBins, budgetLayers);

                using Image slabVolume = new(IntPtr.Zero, slabDims);
                slabVolume.Fill(0);
                using Image ctfs = new(IntPtr.Zero, new int3(im.X, im.Y, maxBins), true);
                for (int start = 0; start < order.Count;)
                {
                    int count = 0, layers = 0;
                    while (start + count < order.Count && count < maxBatch && layers + bins[start + count] <= maxLayers)
                        layers += bins[start + count++];

                    using Image stacks = new(IntPtr.Zero, new int3(stackDims.X, stackDims.Y, layers));
                    using Image geometry = new(new int3(grid.X * 3, grid.Y, slabGrid.Z * count));
                    float[][] g = geometry.GetHost(Intent.Write);
                    for (int b = 0, layer = 0; b < count; layer += bins[start + b], b++)
                    {
                        int i = start + b, t = order[i];
                        string message = slabs > 1 ? $"Weighted backprojection: slab {slab + 1}/{slabs}, tilt {i + 1}/{order.Count}"
                                                   : $"Weighted backprojection: tilt {i + 1}/{order.Count}";
                        if (progress?.Invoke((slab + (float)i / order.Count) / slabs, message) == true)
                            throw new OperationCanceledException();
                        for (int z = 0; z < slabGrid.Z; z++)
                            Array.Copy(lattices[i], (firstPlane + z) * planeElements, g[b * slabGrid.Z + z], 0, planeElements);

                        CTF[] parameters = GetCTFParamsForOneTilt(pixel, Helper.ArrayOfFunction(k => firsts[i] + k * step, bins[i]),
                            Helper.ArrayOfConstant(center, bins[i]), t, weighted: false);
                        GPU.CreateCTF(ctfs.GetDevice(Intent.Write), coords.GetDevice(Intent.Read), IntPtr.Zero, sliceElements,
                            Helper.ArrayOfFunction(k => parameters[k].ToStruct(), bins[i]), false, (uint)bins[i]);
                        using (Image ft = tilts[t].AsFFT())
                            for (int k = 0; k < bins[i]; k++)
                            {
                                CheckWbpStatus(GPU.WbpFilterStack(ft.GetDevice(Intent.Read), weights.GetDeviceSlice(t, Intent.Read),
                                    ctfs.GetDeviceSlice(k, Intent.Read), filtered.GetDevice(Intent.Write), im, stackDims, 1), "tilt filtering");
                                GPU.IFFT(filtered.GetDevice(Intent.Read), stacks.GetDeviceSlice(layer + k, Intent.Write), new int3(stackDims), 1, plan, true);
                            }
                        tilts[t].FreeDevice();
                    }

                    CheckWbpStatus(GPU.WbpBackprojectStacks(stacks.GetDevice(Intent.Read), stackDims, layers, count,
                        firsts[start..(start + count)], bins[start..(start + count)], step, im, slabVolume.GetDevice(Intent.ReadWrite),
                        slabDims, geometry.GetDevice(Intent.Read), slabGrid, spacing), "backprojection");
                    start += count;
                }

                float[][] slabData = slabVolume.GetHost(Intent.Read);
                for (int z = 0; z < slabDims.Z; z++)
                    Array.Copy(slabData[z], output[z0 + z], slabData[z].Length);
            }
            return volume;
        }
        catch { volume.Dispose(); throw; }
        finally { GPU.DestroyFFTPlan(plan); }
    }

    // Tilt high-pass for a reconstruction dims.Z voxels thick, in fractions of Nyquist: structure larger than the
    // slab's thickness is not reconstructed meaningfully.
    private static float GetWbpHighpass(int3 dims) => 2f / dims.Z;

    // Column-major specimen-to-image rotations of all tilts at one position.
    private float[] GetWbpRotations(float3 position)
    {
        float[] rotations = new float[NTilts * 9];
        for (int t = 0; t < NTilts; t++)
            PackMatchMatrix(GetTemplateMatchGeometry(position, t).Rotation, rotations, t * 9);
        return rotations;
    }

    // Defocus bins (um) are spaced so the CTF phase at Nyquist changes by 0.2 rad between neighbors; interpolating
    // linearly between their phase flips blends the sign only within 0.2 rad of a CTF zero, where |CTF| < 0.2.
    private static float GetWbpDefocusStep(float pixel, float voltage)
    {
        double volts = voltage * 1e3;
        double lambda = 12.2643247 / Math.Sqrt(volts * (1 + volts * 0.978466e-6));
        double nyquist = 1 / (2.0 * pixel);
        return (float)(0.2 / (Math.PI * lambda * nyquist * nyquist) * 1e-4);
    }

    private static void CheckWbpStatus(int status, string step)
    {
        if (status != 0)
            throw new InvalidOperationException($"Weighted backprojection {step} failed with CUDA status {status}.");
    }
}
