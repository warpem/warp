using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ZLinq;
using Warp.Tools;

namespace Warp;

public partial class TiltSeries
{
    private double[] matchDetectorVariance;
    private double? matchDoseSlope;
    private double[] matchTiltScales;

    // Estimate the independent white level before binning; a binned Nyquist annulus may contain protein signal.
    private void PrepareMatchDetectorNoise(ProcessingOptionsTomoFullMatch options)
    {
        matchDoseSlope = null;
        matchTiltScales = null;
        decimal bin = options.BinTimes;
        try
        {
            options.BinTimes = 0;
            LoadMovieData(options, out _, out Image[] tilts, false, out _, out _);
            LoadMovieMasks(options, out Image[] masks);
            matchDetectorVariance = new double[NTilts];
            int box = Math.Min(256, tilts.Min(t => Math.Min(t.Dims.X, t.Dims.Y)) / 2 * 2);
            for (int t = 0; t < NTilts; t++)
            {
                if (!UseTilt[t]) { matchDetectorVariance[t] = 1; continue; }
                List<double> powers = new();
                for (int attempt = 0, kept = 0; attempt < 256 && kept < 16; attempt++)
                {
                    int x = (int)(((attempt + .5) * .6180339887498949 % 1) * (tilts[t].Dims.X - box + 1));
                    int y = (int)(((attempt + .5) * .4142135623730951 % 1) * (tilts[t].Dims.Y - box + 1));
                    if (!MatchPatchIsUsable(tilts[t], masks[t], x, y, box)) continue;
                    using Image patch = new(new int3(box, box, 1));
                    float[] data = patch.GetHost(Intent.Write)[0], source = tilts[t].GetHost(Intent.Read)[0];
                    for (int j = 0; j < box; j++) Array.Copy(source, (y + j) * tilts[t].Dims.X + x, data, j * box, box);
                    using Image ft = patch.AsFFT();
                    float[] f = ft.GetHost(Intent.Read)[0];
                    for (int j = 0; j < box; j++) for (int i = 1; i < box / 2; i++)
                        {
                            int ky = Math.Min(j, box - j); double r2 = (i * i + ky * ky) / (double)(box * box);
                            if (r2 < .16 || r2 > .25) continue;
                            int q = 2 * (j * (box / 2 + 1) + i);
                            powers.Add(((double)f[q] * f[q] + (double)f[q + 1] * f[q + 1]) / (box * box));
                        }
                    kept++;
                }
                if (powers.Count == 0) throw new InvalidDataException($"No unmasked patches for detector-noise estimation in tilt {t}.");
                matchDetectorVariance[t] = TemplateMatchStatistics.Quantile(powers, .5) / Math.Log(2);
                if (!(matchDetectorVariance[t] > 0)) throw new InvalidDataException($"Zero detector noise in tilt {t}.");
            }
            foreach (Image tilt in tilts) tilt.FreeDevice();
            foreach (Image mask in masks) mask?.FreeDevice();
        }
        finally { options.BinTimes = bin; }
    }

    private Image ReconstructMatchVolume(ProcessingOptionsTomoFullMatch options, int3 dims, Func<float, string, bool> progress)
    {
        LoadMovieData(options, out _, out Image[] tilts, false, out _, out _);
        LoadMovieMasks(options, out Image[] masks);
        PrepareTiltSeriesForReconstruction(new[] { tilts }, new[] { 0 }, masks, true, !options.DontInvert, GetWbpHighpass(dims));
        return ReconstructWeightedBackprojection(options, tilts, UseTilt, dims, progress);
    }

    // The template's 3D transfer through the weighted backprojection at the volume center: each slice carries its dose-
    // and tilt-weighted |CTF| and its density weight, with the slab footprint of the reconstructed volume.
    private Image GetMatchTransfer(ProcessingOptionsTomoFullMatch options, int size, int thickness)
    {
        float3 center = VolumeDimensionsPhysical * .5f;
        float[] rotations = GetWbpRotations(center);
        float[] used = Helper.ArrayOfFunction(t => UseTilt[t] ? 1f : 0f, NTilts);

        using Image coords = CTF.GetCTFCoords(size, size);
        using Image slices = GetCTFsForOneParticle(options, center, coords, null, true, false, false);
        slices.Abs();
        using (Image weights = new(IntPtr.Zero, new int3(size, size, NTilts), true))
        {
            CheckWbpStatus(GPU.WbpDensityWeights(weights.GetDevice(Intent.Write), new int2(size), NTilts, rotations, used, thickness), "density weights");
            slices.Multiply(weights);
        }
        slices.Multiply(used);

        Image transfer = new(IntPtr.Zero, new int3(size), true);
        try
        {
            CheckWbpStatus(GPU.WbpSliceTransfer(slices.GetDevice(Intent.Read), transfer.GetDevice(Intent.Write), size, NTilts, rotations, thickness), "template transfer");
            return transfer;
        }
        catch { transfer.Dispose(); throw; }
    }

    // Blackman–Tukey PSD: taper the autocorrelation, retaining the missing wedge, tilt-overlap noise anisotropy and clutter power.
    private static Image WhitenMatchVolume(ref Image volume, float pixel)
    {
        using Image ft = volume.AsFFT(true);
        using Image power = ft.AsAmplitudes();
        power.Multiply(power);
        using Image complexPower = new(volume.Dims, true, true);
        complexPower.Fill(new float2(1, 0)); complexPower.Multiply(power);
        using Image acf = complexPower.AsIFFT(true, normalize: true);
        GPU.MatchAutocorrelationWindow(acf.GetDevice(Intent.ReadWrite), acf.Dims, pixel, 130);
        using Image smoothFT = acf.AsFFT(true);
        Image rootPower = smoothFT.AsReal();
        float maximum = rootPower.GetHost(Intent.Read).Max(s => s.Max());
        rootPower.Max(Math.Max(1e-30f, maximum * 1e-8f)); rootPower.Sqrt();
        ft.Divide(rootPower);
        Image whitened = ft.AsIFFT(true, normalize: true);
        volume.Dispose(); volume = whitened;
        return rootPower;
    }
}
