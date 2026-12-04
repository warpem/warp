using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using Accord;
using MathNet.Numerics.Statistics;
using SkiaSharp;
using Warp.Tools;
using ZLinq;
using IOPath = System.IO.Path;

namespace Warp;

public partial class TiltSeries
{
    public void MatchLargeVolume(ProcessingOptionsTomoFullMatch options, Image template, Func<float, string, bool> progressCallback)
    {
        using MatchComparison comparison = options.DecoyTemplatePaths.Length > 0 ? new MatchComparison() : null;
        MatchLargeVolumeCore(options, template, progressCallback, comparison);
    }

    /// <summary>The coarse search's best score per voxel.</summary>
    public string MatchCorrelationPath(ProcessingOptionsTomoFullMatch options) =>
        IOPath.Combine(MatchingDir, ToTomogramWithPixelSize(Path, options.BinnedPixelSizeMean) + "_" + options.TemplateName + "_corr.mrc");

    /// <summary>The coarse search's orientation index per voxel.</summary>
    public string MatchAngleIDPath(ProcessingOptionsTomoFullMatch options) =>
        IOPath.Combine(MatchingDir, ToTomogramWithPixelSize(Path, options.BinnedPixelSizeMean) + "_" + options.TemplateName + "_angleid.mrc");

    /// <summary>The peak table: positions as fractions of the volume, angles in degrees, scores.</summary>
    public string MatchTablePath(ProcessingOptionsTomoFullMatch options)
    {
        string NameWithRes = ToTomogramWithPixelSize(Path, options.BinnedPixelSizeMean);
        return IOPath.Combine(MatchingDir, string.IsNullOrWhiteSpace(options.OverrideSuffix) ?
                                               $"{NameWithRes}_{options.TemplateName}.star" :
                                               $"{NameWithRes}{options.OverrideSuffix ?? ""}.star");
    }

    /// <summary>
    /// The candidate peaks the table keeps, as indices in Z, Y, X order of their voxels: greedily by descending score, each
    /// at least <paramref name="peakDistance"/> Å from those kept before it, at most <paramref name="nResults"/>.
    /// </summary>
    public static int[] SelectMatchPeaks(int3[] voxels, float[] scores, decimal pixelSize, decimal peakDistance, int nResults)
    {
        var separated = new List<int>();
        float distanceSquared = (float)(peakDistance * peakDistance);
        float3 At(int i) => new float3(voxels[i]) * (float)pixelSize;
        foreach (int candidate in Enumerable.Range(0, voxels.Length).OrderByDescending(i => scores[i]))
        {
            if (separated.Any(i => (At(i) - At(candidate)).LengthSq() < distanceSquared)) continue;
            separated.Add(candidate);
            if (separated.Count == nResults) break;
        }
        return separated.OrderBy(i => voxels[i].Z).ThenBy(i => voxels[i].Y).ThenBy(i => voxels[i].X).ToArray();
    }

    /// <summary>The peak table's columns; a comparison against <paramref name="decoys"/> decoy templates adds its scores.</summary>
    public static string[] MatchTableColumns(int decoys) =>
        new[]
        {
            "rlnCoordinateX",
            "rlnCoordinateY",
            "rlnCoordinateZ",
            "rlnAngleRot",
            "rlnAngleTilt",
            "rlnAnglePsi",
            "rlnMicrographName",
            "rlnAutopickFigureOfMerit",
            "wrpTemplateMatchProjectionZ",
            "wrpTemplateMatchAmplitude"
        }
        .Concat(decoys == 0 ? Array.Empty<string>() : new[]
        {
            "wrpTemplateMatchAnchorIndex", "wrpTemplateMatchTargetScore", "wrpTemplateMatchDecoyMeanScore"
        }.Concat(Enumerable.Range(1, decoys).Select(i => $"wrpTemplateMatchDecoyScore{i}")).ToArray()).ToArray();

    /// <summary>
    /// One peak's row: <paramref name="position"/> in Å becomes a fraction of the volume, <paramref name="angles"/> are in
    /// degrees. <paramref name="decoys"/> is null without a decoy comparison.
    /// </summary>
    public string[] MatchTableRow(float3 position, float3 angles, float score, float projectionZ, float amplitude,
                                  (int AnchorIndex, float TargetScore, float DecoyMeanScore, float[] DecoyScores)? decoys)
    {
        float3 PositionF = position / VolumeDimensionsPhysical;

        return new string[]
        {
            PositionF.X.ToString(CultureInfo.InvariantCulture),
            PositionF.Y.ToString(CultureInfo.InvariantCulture),
            PositionF.Z.ToString(CultureInfo.InvariantCulture),
            angles.X.ToString(CultureInfo.InvariantCulture),
            angles.Y.ToString(CultureInfo.InvariantCulture),
            angles.Z.ToString(CultureInfo.InvariantCulture),
            RootName + ".tomostar",
            score.ToString(CultureInfo.InvariantCulture),
            projectionZ.ToString(CultureInfo.InvariantCulture),
            amplitude.ToString(CultureInfo.InvariantCulture)
        }
        .Concat(decoys is not { } d ? Array.Empty<string>() :
            new[] { d.AnchorIndex.ToString(CultureInfo.InvariantCulture) }.Concat(
                new[] { d.TargetScore, d.DecoyMeanScore }.Concat(d.DecoyScores)
                    .Select(v => v.ToString("R", CultureInfo.InvariantCulture))).ToArray()).ToArray();
    }

    private ParticlePeak[] MatchLargeVolumeCore(ProcessingOptionsTomoFullMatch options, Image template,
        Func<float, string, bool> progressCallback, MatchComparison comparison, bool isDecoy = false)
    {
        if (options.MatchTopK < 1 || options.RefineStarts < 1 || options.RefineIterations < 1 || options.RefineNoisePatches < 2)
            throw new ArgumentOutOfRangeException(nameof(options), "Top-K, starts, iterations must be positive; at least two noise patches are required.");
        if (options.RefineMaxShift < 0 || options.BatchAngles < 1 || options.NResults < 1)
            throw new ArgumentOutOfRangeException(nameof(options));
        if (options.Lowpass <= 0 ||
            options.OptimizePosesAngPix.HasValue && (options.OptimizePosesAngPix <= 0 || options.OptimizePosesAngPix > options.BinnedPixelSizeMean))
            throw new ArgumentException("Pose refinement requires a positive low-pass cutoff, and a positive pixel size no coarser than the tomogram.");
        if (!Directory.Exists(MatchingDir))
            Directory.CreateDirectory(MatchingDir);

        string NameWithRes = TiltSeries.ToTomogramWithPixelSize(Path, options.BinnedPixelSizeMean);

        float3[] HealpixAngles = Helper.GetHealpixAngles(options.HealpixOrder, options.Symmetry).Select(a => a * Helper.ToRad).ToArray();
        if (options.TiltRange > 0)
        {
            float Limit = MathF.Sin((float)options.TiltRange * Helper.ToRad);
            HealpixAngles = HealpixAngles.Where(a => MathF.Abs(Matrix3.Euler(a).C3.Z) <= Limit).ToArray();
        }

        if (HealpixAngles.Length == 0 || HealpixAngles.Length > 16777216)
            throw new ArgumentException("The orientation grid must contain between 1 and 16777216 entries.");
        int KeepPoses = Math.Min(options.MatchTopK, HealpixAngles.Length);
        progressCallback?.Invoke(0, $"Using {HealpixAngles.Length} orientations, retaining {KeepPoses} per voxel");

        LoadMovieSizes();

        Image CorrVolume = null, AngleIDVolume = null, TomoRec = null;
        try
        {
            float[][] CorrData;
            float[][] AngleIDData;

            #region Dimensions

            int SizeParticle = (int)(options.TemplateDiameter / options.BinnedPixelSizeMean);

            int3 DimsVolumeScaled = options.BinnedVolumeDimensions();

            VolumeDimensionsPhysical = options.DimensionsPhysical;

            int3 DimsVolumePadded = new int3(MathHelper.NextFFTFriendlySize(DimsVolumeScaled.X),
                                             MathHelper.NextFFTFriendlySize(DimsVolumeScaled.Y),
                                             MathHelper.NextFFTFriendlySize(DimsVolumeScaled.Z + SizeParticle));
            int3 DimsVolumeCube = new int3(DimsVolumePadded.Z);

            // Estimate computational waste
            progressCallback?.Invoke(0, $"Using {DimsVolumePadded} volume size for matching, resulting in " +
                                        $"{((float)DimsVolumePadded.Elements() / DimsVolumeScaled.Elements() * 100 - 100):F0} % overhead");

            #endregion

            // Rank-major GPU leaderboards survive only until sparse peak-neighborhood gathering.
            // Never transfer K full volumes to host memory.
            int3 LeaderboardDims = new(DimsVolumePadded.X, DimsVolumePadded.Y, checked(DimsVolumePadded.Z * KeepPoses));
            using Image RankedScores = new Image(IntPtr.Zero, LeaderboardDims);
            using Image RankedAngles = new Image(IntPtr.Zero, LeaderboardDims);
            TemplateMatchStart[][] StartingPoses = null;

            #region Compute top-K correlations and angles

            string CorrVolumePath = MatchCorrelationPath(options);
            string AngleIDVolumePath = MatchAngleIDPath(options);

            {
                progressCallback?.Invoke(0, "Loading...");

                Image backgroundRootPower;
                if (isDecoy)
                {
                    // Reuse the identical whitened observation and detector estimate. Reconstructing
                    // here would reset the target-derived tilt/dose calibration.
                    // Fine-band loading changes image rounding. Restore the geometry that
                    // produced the cached coarse observation before CTFs and coverage trimming.
                    ImageDimensionsPhysical = comparison.CoarseImageDimensionsPhysical;
                    SizeRoundingFactors = comparison.CoarseSizeRoundingFactors;
                    TomoRec = comparison.CoarseVolume.GetCopy();
                    backgroundRootPower = comparison.BackgroundRootPower.GetCopy();
                }
                else
                {
                    TomoRec = ReconstructMatchVolume(options, DimsVolumeScaled, progressCallback);
                    TomoRec = TomoRec.AsPadded(DimsVolumePadded).AndDisposeParent();
                    TomoRec.PixelSize = (float)options.BinnedPixelSizeMean;
                    backgroundRootPower = WhitenMatchVolume(ref TomoRec, (float)options.BinnedPixelSizeMean);
                    if (comparison != null)
                    {
                        comparison.CoarseImageDimensionsPhysical = ImageDimensionsPhysical;
                        comparison.CoarseSizeRoundingFactors = SizeRoundingFactors;
                        comparison.CoarseVolume = TomoRec.GetCopy();
                        comparison.BackgroundRootPower = backgroundRootPower.GetCopy();
                    }
                }
                using Image BackgroundRootPower = backgroundRootPower;

                CorrVolume = new Image(DimsVolumePadded);
                CorrVolume.Fill(float.MinValue);
                AngleIDVolume = new Image(DimsVolumePadded);


                if (options.Lowpass < 0.999M)
                {
                    TomoRec.BandpassGauss(0, (float)options.Lowpass, true, (float)options.LowpassSigma);
                    //TomoRec.WriteMRC("d_tomorec_lowpass.mrc", true);
                }


                #region Scale and pad/crop the template to the right size, create projector

                progressCallback?.Invoke(0, "Preparing template...");

                Projector ProjectorReference;
                {
                    int SizeBinned = (int)Math.Round(template.Dims.X * (options.TemplatePixel / options.BinnedPixelSizeMean) / 2) * 2;

                    Image TemplateScaled = template.AsScaled(new int3(SizeBinned));
                    template.FreeDevice();

                    SubtractMatchTemplateBackground(TemplateScaled, (float)options.TemplateDiameter, (float)options.BinnedPixelSizeMean);
                    MaskMatchTemplate(TemplateScaled, (float)options.TemplateDiameter, (float)options.BinnedPixelSizeMean, true);

                    Image TemplatePadded = TemplateScaled.AsPadded(DimsVolumeCube).AndDisposeParent();
                    //TemplatePadded.WriteMRC("d_template.mrc", true);

                    ProjectorReference = new Projector(TemplatePadded, 2, true, 3);
                    TemplatePadded.Dispose();
                    ProjectorReference.PutTexturesOnDevice();
                }
                using var ReferenceLifetime = ProjectorReference;

                #endregion

                #region Make CTF

                Image TemplateCTF = new(DimsVolumeCube, true);
                {
                    using Image coords = CTF.GetCTFCoords(DimsVolumeCube.X, DimsVolumeCube.X);
                    using Image ctfs = GetCTFsForOneParticle(options, VolumeDimensionsPhysical * .5f, coords, null, true, false, false);
                    float[] rotations = new float[NTilts*9];
                    float[] invNoise = new float[NTilts];
                    float pixel = (float)options.BinnedPixelSizeMean;
                    for (int t=0;t<NTilts;t++)
                    {
                        PackMatchMatrix(GetTemplateMatchGeometry(VolumeDimensionsPhysical*.5f,t).Rotation,rotations,t*9);
                        invNoise[t] = UseTilt[t] ? (float)(1/(matchDetectorVariance[t]*Math.Pow((double)options.PixelSizeMean/pixel,2))) : 0;
                    }
                    GPU.MatchTransfer(ctfs.GetDevice(Intent.Read),TemplateCTF.GetDevice(Intent.Write),DimsVolumeCube.X,NTilts,rotations,invNoise);
                    using Image rootPower = new(DimsVolumeCube,true);
                    GPU.MatchSpectrumResample(BackgroundRootPower.GetDevice(Intent.Read),DimsVolumePadded,rootPower.GetDevice(Intent.Write),DimsVolumeCube.X);
                    TemplateCTF.Divide(rootPower);
                }
                using var CTFLifetime = TemplateCTF;

                #endregion

                #region Match

                progressCallback?.Invoke(0, "Coarse 3D search: 0.0%");

                float[] ProgressFraction = new float[1];
                {
                    #region Perform correlation

                    using Image TomoRecFT = TomoRec.AsFFT(true);
                    TomoRec.FreeDevice();

                    Timer ProgressTimer = new Timer((a) =>
                                                        progressCallback?.Invoke(ProgressFraction[0], $"Coarse 3D search: {ProgressFraction[0] * 100:F1}%"), null, 1000, 1000);

                    try
                    {
                        RankedScores.GetDevice(Intent.Write);
                        RankedAngles.GetDevice(Intent.Write);
                        // Reserve FFT workspace as well as explicit arrays; orientation batching is a memory budget, not a scientific setting.
                        long bytesPerAngle = 48 * DimsVolumePadded.Elements() + 24 * DimsVolumeCube.Elements();
                        long freeBytes = GPU.GetFreeMemory(GPU.GetDevice()) * (1L << 20);
                        uint angleBatch = (uint)Math.Clamp(freeBytes / 2 / Math.Max(1,bytesPerAngle),1,options.BatchAngles);
                        GPU.CorrelateLargeVolumeTopK(ProjectorReference.t_DataRe,
                            ProjectorReference.t_DataIm, ProjectorReference.Oversampling,
                            ProjectorReference.Data.Dims, TomoRecFT.GetDevice(Intent.Read),
                            TemplateCTF.GetDevice(Intent.Read), DimsVolumePadded,
                            Helper.ToInterleaved(HealpixAngles), (uint)HealpixAngles.Length,
                            angleBatch, SizeParticle / 2f, (uint)KeepPoses,
                            RankedScores.GetDevice(Intent.Write), RankedAngles.GetDevice(Intent.Write), ProgressFraction);
                        GPU.CopyDeviceToDevice(RankedScores.GetDevice(Intent.Read), CorrVolume.GetDevice(Intent.Write), DimsVolumePadded.Elements());
                        GPU.CopyDeviceToDevice(RankedAngles.GetDevice(Intent.Read), AngleIDVolume.GetDevice(Intent.Write), DimsVolumePadded.Elements());
                    }
                    finally
                    {
                        // Drain pending callbacks before later phases start logging.
                        ProgressTimer.DisposeAsync().AsTask().GetAwaiter().GetResult();
                    }

                    #endregion

                    TomoRecFT.Dispose();

                    if (options.UseTophat > 0)
                        CorrVolume = CorrVolume.AsTophatFiltered(options.UseTophat).AndDisposeParent();

                    if (progressCallback != null && progressCallback(1.0f, "Coarse 3D search: 100.0%"))
                        throw new OperationCanceledException();
                }

                #endregion

                #region Postflight

                ProjectorReference.Dispose();
                TemplateCTF.Dispose();

                #region Normalize by local standard deviation of TomoRec

                if (true)
                {
                    using Image LocalStd = new Image(IntPtr.Zero, TomoRec.Dims);
                    GPU.LocalStd(TomoRec.GetDevice(Intent.Read),
                                 TomoRec.Dims,
                                 SizeParticle / 2,
                                 LocalStd.GetDevice(Intent.Write),
                                 IntPtr.Zero,
                                 0,
                                 0);

                    Image Center = LocalStd.AsPadded(LocalStd.Dims / 2);
                    float Median = Center.GetHost(Intent.Read)[Center.Dims.Z / 2].Median();
                    Center.Dispose();

                    LocalStd.Max(MathF.Max(1e-10f, Median));

                    //LocalStd.WriteMRC("d_localstd.mrc", true);

                    CorrVolume.Divide(LocalStd);
                    GPU.DivideSlices(RankedScores.GetDevice(Intent.Read), LocalStd.GetDevice(Intent.Read),
                        RankedScores.GetDevice(Intent.Write), DimsVolumePadded.Elements(), (uint)KeepPoses);

                    LocalStd.Dispose();
                }

                #endregion

                CorrVolume = CorrVolume.AsPadded(DimsVolumeScaled).AndDisposeParent();
                CorrData = CorrVolume.GetHost(Intent.Read);
                AngleIDVolume = AngleIDVolume.AsPadded(DimsVolumeScaled).AndDisposeParent();
                AngleIDData = AngleIDVolume.GetHost(Intent.Read);

                #region Zero out correlation values not fully covered by desired number of tilts

                if (options.MaxMissingTilts >= 0)
                {
                    progressCallback?.Invoke(0, "Trimming...");

                    float BinnedAngPix = (float)options.BinnedPixelSizeMean;
                    float Margin = (float)options.TemplateDiameter;

                    int Undersample = 4;
                    int3 DimsUndersampled = (DimsVolumeScaled + Undersample - 1) / Undersample;

                    float3[] ImagePositions = new float3[DimsUndersampled.ElementsSlice() * NTilts];
                    float3[] VolumePositions = new float3[DimsUndersampled.ElementsSlice()];
                    for (int y = 0; y < DimsUndersampled.Y; y++)
                        for (int x = 0; x < DimsUndersampled.X; x++)
                            VolumePositions[y * DimsUndersampled.X + x] = new float3((x + 0.5f) * Undersample * BinnedAngPix,
                                                                                     (y + 0.5f) * Undersample * BinnedAngPix,
                                                                                     0);

                    float[][] OccupancyMask = ArrayPool<float>.RentMultiple(VolumePositions.Length, DimsUndersampled.Z);
                    foreach (var slice in OccupancyMask)
                        for (int i = 0; i < slice.Length; i++)
                            slice[i] = 1;

                    float WidthNoMargin = ImageDimensionsPhysical.X - BinnedAngPix - Margin;
                    float HeightNoMargin = ImageDimensionsPhysical.Y - BinnedAngPix - Margin;

                    for (int z = 0; z < DimsUndersampled.Z; z++)
                    {
                        float ZCoord = (z + 0.5f) * Undersample * BinnedAngPix;
                        for (int i = 0; i < VolumePositions.Length; i++)
                            VolumePositions[i].Z = ZCoord;

                        ImagePositions = GetPositionInAllTiltsNoLocalWarp(VolumePositions, ImagePositions);

                        for (int p = 0; p < VolumePositions.Length; p++)
                        {
                            int Missing = 0;

                            for (int t = 0; t < NTilts; t++)
                            {
                                int i = p * NTilts + t;

                                if (UseTilt[t] &&
                                    (ImagePositions[i].X < Margin || ImagePositions[i].Y < Margin ||
                                     ImagePositions[i].X > WidthNoMargin ||
                                     ImagePositions[i].Y > HeightNoMargin))
                                {
                                    Missing++;

                                    if (Missing > options.MaxMissingTilts)
                                    {
                                        OccupancyMask[z][p] = 0;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    CorrData = CorrVolume.GetHost(Intent.ReadWrite);
                    AngleIDData = AngleIDVolume.GetHost(Intent.ReadWrite);

                    for (int z = 0; z < DimsVolumeScaled.Z; z++)
                    {
                        int zz = z / Undersample;
                        for (int y = 0; y < DimsVolumeScaled.Y; y++)
                        {
                            int yy = y / Undersample;
                            for (int x = 0; x < DimsVolumeScaled.X; x++)
                            {
                                int xx = x / Undersample;
                                if (OccupancyMask[zz][yy * DimsUndersampled.X + xx] == 0)
                                {
                                    CorrData[z][y * DimsVolumeScaled.X + x] = float.NegativeInfinity;
                                    AngleIDData[z][y * DimsVolumeScaled.X + x] = -1;
                                }
                            }
                        }
                    }

                    ArrayPool<float>.ReturnMultiple(OccupancyMask);
                }

                #endregion

                progressCallback?.Invoke(0, "Saving global scores...");

                // Save coarse-search diagnostics
                if (!options.DontSaveCorrVolume)
                    CorrVolume.WriteMRC16b(CorrVolumePath, (float)options.BinnedPixelSizeMean, true);
                if (!options.DontSaveAngleIDVolume)
                    AngleIDVolume.WriteMRC(AngleIDVolumePath, (float)options.BinnedPixelSizeMean, true);

                #endregion
            }
            #endregion

            #region Get up to NResults spatial peaks

            progressCallback?.Invoke(0, "Extracting best peaks...");
            // Normalization can leave the device newer than the earlier host views,
            // including when score output and coverage trimming are both disabled.
            CorrData = CorrVolume.GetHost(Intent.Read);
            AngleIDData = AngleIDVolume.GetHost(Intent.Read);

            ParticlePeak[] Peaks;
            if (isDecoy)
                Peaks = comparison.Anchors.ToArray();
            else
            {
                int3[] InitialPeaks = CorrVolume.GetLocalPeaks(1, -float.MaxValue);

                List<ParticlePeak> PeakList = new(InitialPeaks.Length);

                for (int i = 0; i < InitialPeaks.Length; i++)
                {
                    int z = InitialPeaks[i].Z;
                    int xy = InitialPeaks[i].Y * DimsVolumeScaled.X + InitialPeaks[i].X;
                    float storedAngle = AngleIDData[z][xy];
                    int angleId = float.IsFinite(storedAngle) ? (int)Math.Round(storedAngle) : -1;
                    float Score = CorrData[z][xy];
                    if (!float.IsFinite(Score) || angleId < 0 || angleId >= HealpixAngles.Length)
                        continue;
                    float3 Angles = HealpixAngles[angleId] * Helper.ToDeg;

                    PeakList.Add(new(InitialPeaks[i],
                                     new float3(InitialPeaks[i]) * (float)options.BinnedPixelSizeMean,
                                     Angles,
                                     Score));
                }

                Peaks = SelectMatchPeaks(PeakList.Select(p => p.Position).ToArray(), PeakList.Select(p => p.Score).ToArray(),
                                         options.BinnedPixelSizeMean, options.PeakDistance, options.NResults)
                        .Select(i => PeakList[i]).ToArray();
            }
            if (comparison != null && !isDecoy)
                comparison.Anchors = Peaks.ToArray();
            GPU.CheckGPUExceptions();

            #endregion

            progressCallback?.Invoke(0, $"Selected {Peaks.Length} spatial peaks (limit {options.NResults} per tomogram); collecting up to {options.RefineStarts} pose hypotheses per peak");
            if (Peaks.Length > 0)
            {
                int3[] Offsets = TemplateMatching.GetNeighborhoodOffsets();
                int3 PadOffset = (DimsVolumePadded - DimsVolumeScaled) / 2;
                int3[] GatherPositions = Peaks.SelectMany(p => Offsets.Select(o => p.Position + o + PadOffset)).ToArray();
                float[] GatherScores = new float[checked(GatherPositions.Length * KeepPoses)];
                float[] GatherAngles = new float[GatherScores.Length];
                int GatherStatus = GPU.GatherTemplateMatchTopK(RankedScores.GetDevice(Intent.Read), RankedAngles.GetDevice(Intent.Read),
                    DimsVolumePadded, GatherPositions, GatherPositions.Length, KeepPoses, GatherScores, GatherAngles);
                if (GatherStatus != 0)
                    throw new InvalidOperationException($"Gathering top-K poses failed with CUDA status {GatherStatus}.");
                StartingPoses = new TemplateMatchStart[Peaks.Length][];
                for (int p = 0; p < Peaks.Length; p++)
                {
                    int3[] Voxels = Offsets.Select(o => Peaks[p].Position + o).ToArray();
                    float[] Scores = GatherScores.Skip(p * Offsets.Length * KeepPoses).Take(Offsets.Length * KeepPoses).ToArray();
                    float[] Angles = GatherAngles.Skip(p * Offsets.Length * KeepPoses).Take(Offsets.Length * KeepPoses).ToArray();
                    for (int v = 0; v < Voxels.Length; v++)
                    {
                        int3 q = Voxels[v];
                        bool Inside = q.X >= 0 && q.Y >= 0 && q.Z >= 0 && q.X < DimsVolumeScaled.X && q.Y < DimsVolumeScaled.Y && q.Z < DimsVolumeScaled.Z;
                        if (!Inside || !float.IsFinite(CorrData[q.Z][q.Y * DimsVolumeScaled.X + q.X]))
                            Array.Fill(Scores, float.NegativeInfinity, v * KeepPoses, KeepPoses);
                    }
                    StartingPoses[p] = TemplateMatching.GatherStarts(Voxels, Scores, Angles, KeepPoses,
                        (float)options.BinnedPixelSizeMean, HealpixAngles, options.RefineStarts);
                }
                // FreeDevice would first copy all K dirty volumes to host memory.
                RankedScores.Dispose();
                RankedAngles.Dispose();
                CorrVolume.FreeDevice();
                AngleIDVolume.FreeDevice();
                TomoRec.FreeDevice();
                Peaks = RefineTemplateMatches(options, template, Peaks, StartingPoses, progressCallback, comparison, isDecoy);
            }
            RankedScores.Dispose();
            RankedAngles.Dispose();

            if (isDecoy) return Peaks;
            if (comparison != null && Peaks.Length > 0)
                Peaks = CompareMatchDecoys(options, template, Peaks, comparison, progressCallback);

            #region Write out images for quickly assessing different thresholds for picking

            progressCallback?.Invoke(0, "Preparing visualizations...");
            // Coarse matching padded the reconstruction; picks use the original grid.
            if (TomoRec.Dims != DimsVolumeScaled)
                TomoRec = TomoRec.AsPadded(DimsVolumeScaled).AndDisposeParent();

            // extract projection over central slices of tomogram
            int ZThickness = Math.Clamp((int)((float)options.TemplateDiameter / TomoRec.PixelSize), 1, TomoRec.Dims.Z);
            int _ZMin = (TomoRec.Dims.Z - ZThickness) / 2;
            int _ZMax = _ZMin + ZThickness - 1;
            using Image TomogramSlice = TomoRec.AsRegion(
                origin: new int3(0, 0, _ZMin),
                dimensions: new int3(TomoRec.Dims.X, TomoRec.Dims.Y, ZThickness)
            ).AsReducedAlongZ().AndDisposeParent();

            // write images showing particle picks at different thresholds
            float[] Thresholds = Array.Empty<float>();
            if (Peaks.Length > 0)
            {
                float[] SortedScores = Peaks.Select(p => p.Score).OrderBy(s => s).ToArray();
                Thresholds = new[] { 0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99 }
                    .Select(q => SortedScores[(int)(q * (SortedScores.Length - 1))]).Distinct().ToArray();
            }
            string PickingImageDirectory = System.IO.Path.Combine(MatchingDir, NameWithRes + "_" + options.TemplateName + "_picks");
            Directory.CreateDirectory(PickingImageDirectory);

            float2 MeanStd;
            {
                Image CentralQuarter = TomogramSlice.AsPadded(new int2(TomogramSlice.Dims) / 2);
                MeanStd = MathHelper.MeanAndStd(CentralQuarter.GetHost(Intent.Read)[0]);
                CentralQuarter.Dispose();
            }
            float SliceMin = MeanStd.X - MeanStd.Y * 3;
            float SliceMax = MeanStd.X + MeanStd.Y * 3;
            TomogramSlice.TransformValues(v => (v - SliceMin) / (SliceMax - SliceMin) * 255);

            foreach (float threshold in Thresholds)
            {
                var filteredPositions = Peaks.Where(p => p.Score >= threshold && p.Position.Z >= _ZMin && p.Position.Z <= _ZMax)
                                             .Select(p => p.Position)
                                             .ToArray();

                // write PNG with image and draw particle circles
                using (SKBitmap SliceImage = new SKBitmap(TomogramSlice.Dims.X, TomogramSlice.Dims.Y, SKColorType.Bgra8888, SKAlphaType.Opaque))
                {
                    float[] SliceData = TomogramSlice.GetHost(Intent.Read)[0];

                    for (int y = 0; y < TomogramSlice.Dims.Y; y++)
                    {
                        for (int x = 0; x < TomogramSlice.Dims.X; x++)
                        {
                            int i = y * TomogramSlice.Dims.X + x;
                            byte PixelValue = (byte)Math.Max(0, Math.Min(255, SliceData[(TomogramSlice.Dims.Y - 1 - y) * TomogramSlice.Dims.X + x]));
                            var color = new SKColor(PixelValue, PixelValue, PixelValue, 255); // Alpha is set to 255 for opaque
                            SliceImage.SetPixel(x, y, color);
                        }
                    }

                    using (SKCanvas canvas = new SKCanvas(SliceImage))
                    {
                        SKPaint paint = new SKPaint
                        {
                            Color = SKColors.Yellow,
                            IsAntialias = true,
                            Style = SKPaintStyle.Stroke, // Change to Fill for filled circles
                            StrokeWidth = 1.25f
                        };

                        foreach (var position in filteredPositions)
                        {
                            float radius = (((float)options.TemplateDiameter / 2f) * 1.0f) / TomoRec.PixelSize;
                            canvas.DrawCircle(position.X, TomogramSlice.Dims.Y - position.Y, radius: radius, paint);
                        }
                    }

                    string ThresholdedPicksImagePath = Helper.PathCombine(PickingImageDirectory, $"{NameWithRes}_{options.TemplateName}_threshold_{threshold}.png");
                    using (Stream s = File.Create(ThresholdedPicksImagePath))
                    {
                        SliceImage.Encode(s, SKEncodedImageFormat.Png, 100);
                    }
                }
            }

            TomogramSlice.Dispose();

            progressCallback?.Invoke(0, "Done...");

            #endregion

            TomoRec.Dispose();

            #region Write peak positions and angles into table

            Star TableOut = new Star(MatchTableColumns(comparison == null ? 0 : options.DecoyTemplatePaths.Length));

            for (int n = 0; n < Peaks.Length; n++)
                TableOut.AddRow(MatchTableRow(Peaks[n].PositionF, Peaks[n].Angles, Peaks[n].Score, Peaks[n].ProjectionZ, Peaks[n].FittedAmplitude,
                                              comparison == null ? null : (Peaks[n].AnchorIndex, Peaks[n].TargetScore, Peaks[n].DecoyMeanScore, Peaks[n].DecoyScores)));

            CorrVolume?.Dispose();
            AngleIDVolume?.Dispose();

            TableOut.Save(MatchTablePath(options));

            progressCallback?.Invoke(0, "Done.");

            #endregion
            return Peaks;
        }
        finally
        {
            CorrVolume?.Dispose();
            AngleIDVolume?.Dispose();
            TomoRec?.Dispose();
        }
    }
}

public class ProcessingOptionsTomoFullMatch : TomoProcessingOptionsBase
{
    [WarpSerializable] public bool OverwriteFiles { get; set; }
    [WarpSerializable] public string TemplateName { get; set; }
    [WarpSerializable] public decimal TemplatePixel { get; set; }
    [WarpSerializable] public decimal TemplateDiameter { get; set; }
    [WarpSerializable] public decimal PeakDistance { get; set; }
    [WarpSerializable] public decimal TemplateFraction { get; set; }
    [WarpSerializable] public int MaxMissingTilts { get; set; } = -1;
    [WarpSerializable] public decimal Lowpass { get; set; }
    [WarpSerializable] public decimal LowpassSigma { get; set; }
    [WarpSerializable] public string Symmetry { get; set; }
    [WarpSerializable] public int HealpixOrder { get; set; }
    [WarpSerializable] public decimal TiltRange { get; set; }
    [WarpSerializable] public int BatchAngles { get; set; }
    [WarpSerializable] public int Supersample { get; set; }
    [WarpSerializable] public int NResults { get; set; }
    [WarpSerializable] public int UseTophat { get; set; }
    [WarpSerializable] public string OverrideSuffix { get; set; }
    [WarpSerializable] public int MatchTopK { get; set; } = 8;
    [WarpSerializable] public int RefineStarts { get; set; } = 32;
    [WarpSerializable] public int RefineIterations { get; set; } = 90;
    [WarpSerializable] public decimal RefineMergeFraction { get; set; } = 0.25M;
    // Angstrom; zero selects three coarse tomogram pixels.
    [WarpSerializable] public decimal RefineMaxShift { get; set; } = 0;
    [WarpSerializable] public int RefineNoisePatches { get; set; } = 256;
    [WarpSerializable] public bool RefineCalibrate { get; set; }
    [WarpSerializable] public bool RefineBoundedScore { get; set; }
    [WarpSerializable] public bool RefineFitBfactor { get; set; }
    [WarpSerializable] public decimal RefineFitHighpass { get; set; } = 30;
    [WarpSerializable] public bool RefineExportTiltSpectra { get; set; }
    [WarpSerializable] public decimal? OptimizePosesAngPix { get; set; }
    [WarpSerializable] public string[] DecoyTemplatePaths { get; set; } = Array.Empty<string>();
    [WarpSerializable] public bool DecoyFlipX { get; set; }
    [WarpSerializable] public bool DontInvert { get; set; }
    [WarpSerializable] public bool DontSaveCorrVolume { get; set; }
    [WarpSerializable] public bool DontSaveAngleIDVolume { get; set; }
}

struct ParticlePeak
{
    public int3 Position;
    public float3 PositionF;
    public float3 Angles;
    public float Score;
    public float ProjectionZ;
    public float FittedAmplitude;
    public int AnchorIndex;
    public float TargetScore, DecoyMeanScore;
    public float[] DecoyScores;

    public ParticlePeak(int3 position, float3 positionf, float3 angles, float score)
    {
        Position = position;
        PositionF = positionf;
        Angles = angles;
        Score = score;
    }
};
