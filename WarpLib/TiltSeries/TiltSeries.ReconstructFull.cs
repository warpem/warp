using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Warp.Tools;

namespace Warp;

public partial class TiltSeries
{
    public void ReconstructFull(ProcessingOptionsTomoFullReconstruction options, Func<int3, int, string, bool> progressCallback)
    {
        string NameWithRes = ToTomogramWithPixelSize(Path, options.BinnedPixelSizeMean);

        Directory.CreateDirectory(ReconstructionDir);

        if (options.DoDeconv)
            Directory.CreateDirectory(ReconstructionDeconvDir);

        if (options.PrepareDenoising)
        {
            Directory.CreateDirectory(ReconstructionOddDir);
            Directory.CreateDirectory(ReconstructionEvenDir);
        }

        if (File.Exists(System.IO.Path.Combine(ReconstructionDir, NameWithRes + ".mrc")) && !options.OverwriteFiles)
            return;

        VolumeDimensionsPhysical = options.DimensionsPhysical;
        int3 DimsVolume = options.BinnedVolumeDimensions();

        // One row per reconstruction, one cell per used tilt.
        int3 ProgressGrid = new int3(UseTilt.Count(u => u), options.PrepareDenoising ? 3 : 1, 1);
        progressCallback?.Invoke(ProgressGrid, 0, "Loading...");

        #region Load and preprocess tilt series

        // Half-tomograms for denoiser training come from all tilts' odd and even frames, or else from alternating tilts.
        bool HalvesFromFrames = options.PrepareDenoising && options.PrepareDenoisingFrames && !options.PrepareDenoisingTilts;

        LoadMovieData(options, out _, out Image[] TiltData, HalvesFromFrames, out Image[] TiltDataOdd, out Image[] TiltDataEven);
        LoadMovieMasks(options, out Image[] TiltMasks);
        float Highpass = GetWbpHighpass(DimsVolume);
        if (HalvesFromFrames)
            PrepareTiltSeriesForReconstruction(new[] { TiltData, TiltDataOdd, TiltDataEven }, new[] { 0, 1, 1 }, TiltMasks,
                options.Normalize, options.Invert, Highpass);
        else
            PrepareTiltSeriesForReconstruction(new[] { TiltData }, new[] { 0 }, TiltMasks,
                options.Normalize, options.Invert, Highpass);

        #endregion

        #region Reconstruction

        var Inputs = new List<(Image[] Tilts, bool[] Use)> { (TiltData, UseTilt) };
        if (options.PrepareDenoising)
            for (int half = 0; half < 2; half++)
            {
                int Parity = half;
                Inputs.Add(HalvesFromFrames ? (half == 0 ? TiltDataOdd : TiltDataEven, UseTilt)
                                            : (TiltData, Helper.ArrayOfFunction(t => UseTilt[t] && t % 2 == Parity, NTilts)));
            }

        var Volumes = new List<Image>();
        try
        {
            for (int i = 0; i < Inputs.Count; i++)
            {
                int Row = i;
                Volumes.Add(ReconstructWeightedBackprojection(options, Inputs[i].Tilts, Inputs[i].Use, DimsVolume,
                    (fraction, message) => progressCallback?.Invoke(ProgressGrid, Row * ProgressGrid.X + (int)(fraction * ProgressGrid.X),
                        message) == true));
            }
        }
        catch (OperationCanceledException)
        {
            foreach (var volume in Volumes)
                volume.Dispose();
            return;
        }

        Image OutputRec = Volumes[0];
        Image OutputRecOdd = options.PrepareDenoising ? Volumes[1] : null;
        Image OutputRecEven = options.PrepareDenoising ? Volumes[2] : null;

        #endregion

        Image OutputRecDeconv = null;
        if (options.DoDeconv)
        {
            progressCallback?.Invoke(ProgressGrid, (int)ProgressGrid.Elements(), "Deconvolving...");

            CTF SubtomoCTF = CTF.GetCopy();
            SubtomoCTF.Defocus = (decimal)GetTiltDefocus(NTilts / 2);
            SubtomoCTF.PixelSize = options.BinnedPixelSizeMean;

            Image Deconvolve(Image volume)
            {
                Image VolumeFT = volume.AsFFT_CPU(true);
                GPU.DeconvolveCTF(VolumeFT.GetDevice(Intent.Read),
                    VolumeFT.GetDevice(Intent.Write),
                    VolumeFT.Dims,
                    SubtomoCTF.ToStruct(),
                    (float)options.DeconvStrength,
                    (float)options.DeconvFalloff,
                    (float)(options.BinnedPixelSizeMean * 2 / options.DeconvHighpass));
                Image Deconvolved = VolumeFT.AsIFFT_CPU(true);
                VolumeFT.Dispose();
                return Deconvolved;
            }

            OutputRecDeconv = Deconvolve(OutputRec);

            // Half-tomograms are written only in their deconvolved form.
            if (options.PrepareDenoising)
            {
                Image Odd = Deconvolve(OutputRecOdd), Even = Deconvolve(OutputRecEven);
                OutputRecOdd.Dispose();
                OutputRecEven.Dispose();
                OutputRecOdd = Odd;
                OutputRecEven = Even;
            }
        }

        if (options.KeepOnlyFullVoxels)
        {
            progressCallback?.Invoke(ProgressGrid, (int)ProgressGrid.Elements(), "Trimming...");

            float BinnedAngPix = (float)options.BinnedPixelSizeMean;
            var Outputs = new List<float[][]>();
            foreach (var volume in new[] { OutputRec, OutputRecDeconv, OutputRecOdd, OutputRecEven })
                if (volume != null)
                    Outputs.Add(volume.GetHost(Intent.ReadWrite));

            Parallel.For(0, DimsVolume.Z, z =>
            {
                float3[] VolumePositions = new float3[DimsVolume.ElementsSlice()];
                for (int y = 0; y < DimsVolume.Y; y++)
                for (int x = 0; x < DimsVolume.X; x++)
                    VolumePositions[y * DimsVolume.X + x] = new float3(x * BinnedAngPix, y * BinnedAngPix, z * BinnedAngPix);

                float3[] ImagePositions = GetPositionInAllTiltsNoLocalWarp(VolumePositions);

                for (int i = 0; i < ImagePositions.Length; i++)
                {
                    int ii = i / NTilts;

                    if (ImagePositions[i].X < 0 || ImagePositions[i].Y < 0 ||
                        ImagePositions[i].X > ImageDimensionsPhysical.X - BinnedAngPix ||
                        ImagePositions[i].Y > ImageDimensionsPhysical.Y - BinnedAngPix)
                        foreach (var output in Outputs)
                            output[z][ii] = 0;
                }
            });
        }

        progressCallback?.Invoke(ProgressGrid, (int)ProgressGrid.Elements(), "Writing...");

        {
            Image OutputFlat = OutputRec.AsSliceXY(OutputRec.Dims.Z / 2);
            float2 MeanStd;
            {
                Image CentralQuarter = OutputFlat.AsPadded(new int2(OutputFlat.Dims) / 2);
                MeanStd = MathHelper.MeanAndStd(CentralQuarter.GetHost(Intent.Read)[0]);
                CentralQuarter.Dispose();
            }
            float FlatMin = MeanStd.X - MeanStd.Y * 3;
            float FlatMax = MeanStd.X + MeanStd.Y * 3;
            OutputFlat.TransformValues(v => (v - FlatMin) / (FlatMax - FlatMin) * 255);

            OutputFlat.WritePNG(System.IO.Path.Combine(ReconstructionDir, NameWithRes + ".png"));
            OutputFlat.Dispose();
        }
        OutputRec.WriteMRC16b(System.IO.Path.Combine(ReconstructionDir, NameWithRes + ".mrc"), (float)options.BinnedPixelSizeMean, true);
        OutputRec.Dispose();

        if (options.DoDeconv)
        {
            OutputRecDeconv.WriteMRC16b(System.IO.Path.Combine(ReconstructionDeconvDir, NameWithRes + ".mrc"), (float)options.BinnedPixelSizeMean, true);
            OutputRecDeconv.Dispose();
        }

        if (options.PrepareDenoising)
        {
            OutputRecOdd.WriteMRC16b(System.IO.Path.Combine(ReconstructionOddDir, NameWithRes + ".mrc"), (float)options.BinnedPixelSizeMean, true);
            OutputRecOdd.Dispose();

            OutputRecEven.WriteMRC16b(System.IO.Path.Combine(ReconstructionEvenDir, NameWithRes + ".mrc"), (float)options.BinnedPixelSizeMean, true);
            OutputRecEven.Dispose();
        }

        progressCallback?.Invoke(ProgressGrid, (int)ProgressGrid.Elements(), "Done.");
    }

    // sets[i] holds one image per tilt. A normalized set keeps the relative contrast scales of its tilts and is multiplied
    // by one factor that brings the RMS standard deviation of its used tilts to 1, the value range downstream tools and
    // their trained models expect. Sets with the same group number share the factor, so odd and even halves keep the same
    // signal scale.
    private void PrepareTiltSeriesForReconstruction(Image[][] sets, int[] groups, Image[] masks, bool normalize, bool invert,
        float highpass)
    {
        float[][] stds = Helper.ArrayOfFunction(i => new float[NTilts], sets.Length);
        for (int t = 0; t < NTilts; t++)
        {
            for (int i = 0; i < sets.Length; i++)
            {
                // Borrowed movie cache: edits are refreshed by the next LoadMovieData call.
                stds[i][t] = PrepareTiltForReconstruction(sets[i][t], masks[t], t, normalize, invert, highpass);
                sets[i][t].FreeDevice();
            }
            masks[t]?.FreeDevice();
        }

        if (!normalize)
            return;

        float[] scales = GetLegacyRangeScales(stds, groups, UseTilt);
        for (int i = 0; i < sets.Length; i++)
            foreach (Image tilt in sets[i])
            {
                tilt.Multiply(scales[i]);
                tilt.FreeDevice();
            }
    }

    // One factor per set: 1 / RMS of the standard deviations of the used tilts in all sets of its group.
    private static float[] GetLegacyRangeScales(float[][] stds, int[] groups, bool[] useTilt)
    {
        float[] scales = new float[stds.Length];
        for (int i = 0; i < stds.Length; i++)
        {
            double sum = 0;
            int count = 0;
            for (int j = 0; j < stds.Length; j++)
            {
                if (groups[j] != groups[i])
                    continue;
                for (int t = 0; t < useTilt.Length; t++)
                    if (useTilt[t])
                    {
                        sum += (double)stds[j][t] * stds[j][t];
                        count++;
                    }
            }
            scales[i] = count == 0 ? 1 : (float)(1 / Math.Sqrt(sum / count));
        }
        return scales;
    }

    // Contrast I/Ī − 1 gives every tilt the same signal scale: dose and zero-loss attenuation scale signal and
    // background together, so only the noise differs between tilts. highpass is in fractions of Nyquist.
    // Returns the standard deviation of the normalized tilt.
    private static float PrepareTiltForReconstruction(Image tilt, Image mask, int tiltID, bool normalize, bool invert, float highpass)
    {
        EraseDirt(tilt, mask, noiseScale: 1.0f);

        float std = 1;
        if (normalize)
        {
            // A contrast standard deviation above 2 is not physical, even with vacuum in view; zero-mean images fail by far.
            float intensity = GetTiltIntensity(tilt.GetHost(Intent.Read)[0], new int2(tilt.Dims), out float intensityStd);
            if (!(intensity > intensityStd / 2))
                throw new InvalidDataException($"Tilt {tiltID}: median intensity {intensity:G3} is below half its standard deviation {intensityStd:G3}. " +
                                               "Contrast normalization needs averages proportional to electron counts, without an offset or high-pass.");

            tilt.Multiply(1f / intensity);
            tilt.Add(-1f);
            tilt.SubtractMeanGrid(new int2(1));
            tilt.MaskRectangularly(new int3(new int2(tilt.Dims) - 32), 16, false);
            tilt.Bandpass(highpass, 1f, false, 0f);
            std = MathHelper.MeanAndStd(tilt.GetHost(Intent.Read)[0]).Y;
        }

        if (invert)
            tilt.Multiply(-1f);

        return std;
    }

    // Ī for contrast normalization: the median of the central 50% in each dimension, which leaves out hole edges at the
    // periphery and is robust to beads and junk. Each image needs its own Ī: full averages are dose-weighted frame sums,
    // while odd/even averages are stored at the scale of half a frame. std is the same region's standard deviation.
    private static float GetTiltIntensity(float[] data, int2 dims, out float std)
    {
        int x0 = dims.X / 4, y0 = dims.Y / 4, width = dims.X / 2, height = dims.Y / 2;
        float[] central = new float[width * height];
        for (int y = 0; y < height; y++)
            Array.Copy(data, (y0 + y) * dims.X + x0, central, y * width, width);

        std = MathHelper.MeanAndStd(central).Y;
        return MathHelper.Median(central);
    }
}

[Serializable]
public class ProcessingOptionsTomoFullReconstruction : TomoProcessingOptionsBase
{
    [WarpSerializable] public bool OverwriteFiles { get; set; }
    [WarpSerializable] public bool Invert { get; set; }
    [WarpSerializable] public bool Normalize { get; set; }
    [WarpSerializable] public bool DoDeconv { get; set; }
    [WarpSerializable] public decimal DeconvStrength { get; set; }
    [WarpSerializable] public decimal DeconvFalloff { get; set; }
    [WarpSerializable] public decimal DeconvHighpass { get; set; }
    [WarpSerializable] public bool PrepareDenoising { get; set; }
    [WarpSerializable] public bool PrepareDenoisingFrames { get; set; }
    [WarpSerializable] public bool PrepareDenoisingTilts { get; set; }
    [WarpSerializable] public bool KeepOnlyFullVoxels { get; set; }

    public override bool Equals(object obj)
    {
        if (ReferenceEquals(null, obj)) return false;
        if (ReferenceEquals(this, obj)) return true;
        if (obj.GetType() != this.GetType()) return false;
        return Equals((ProcessingOptionsTomoFullReconstruction)obj);
    }

    protected bool Equals(ProcessingOptionsTomoFullReconstruction other)
    {
        return base.Equals(other) &&
               Invert == other.Invert &&
               Normalize == other.Normalize &&
               DoDeconv == other.DoDeconv &&
               DeconvStrength == other.DeconvStrength &&
               DeconvFalloff == other.DeconvFalloff &&
               DeconvHighpass == other.DeconvHighpass &&
               PrepareDenoising == other.PrepareDenoising &&
               PrepareDenoisingFrames == other.PrepareDenoisingFrames &&
               PrepareDenoisingTilts == other.PrepareDenoisingTilts &&
               KeepOnlyFullVoxels == other.KeepOnlyFullVoxels;
    }

    public override int GetHashCode()
    {
        return base.GetHashCode();
    }

    public static bool operator ==(ProcessingOptionsTomoFullReconstruction left, ProcessingOptionsTomoFullReconstruction right)
    {
        return Equals(left, right);
    }

    public static bool operator !=(ProcessingOptionsTomoFullReconstruction left, ProcessingOptionsTomoFullReconstruction right)
    {
        return !Equals(left, right);
    }
}