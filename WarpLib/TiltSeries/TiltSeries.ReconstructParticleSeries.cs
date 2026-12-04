using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Warp.Tools;
using ZLinq;

namespace Warp;

public partial class TiltSeries
{
    public void ReconstructParticleSeries(ProcessingOptionsTomoSubReconstruction options, float3[] positions, float3[] angles, string tablePath, out Star tableOut)
    {
        bool IsCanceled = false;

        if (!Directory.Exists(ParticleSeriesDir))
            Directory.CreateDirectory(ParticleSeriesDir);

        #region Dimensions

        VolumeDimensionsPhysical = options.DimensionsPhysical;

        int SizeSub = options.BoxSize;

        #endregion

        #region Load and preprocess tilt series

        Movie[] TiltMovies;
        Image[] TiltData;
        Image[] TiltMasks;
        LoadTiltsForParticles(options, SizeSub, out TiltMovies, out TiltData, out TiltMasks);
        #endregion

        #region Memory and FFT plan allocation

        int PlanForwParticle = GPU.CreateFFTPlan(new int3(SizeSub, SizeSub, 1), (uint)NTilts);
        int PlanBackParticle = GPU.CreateIFFTPlan(new int3(SizeSub, SizeSub, 1), (uint)NTilts);

        #endregion

        #region Create STAR table

        tableOut = new Star(ParticleSeriesColumns);

        #endregion

        Random Rand = new Random(Name.GetHashCode());

        CTF[] TiltCTFs = Helper.ArrayOfFunction(t => GetTiltCTF(t), NTilts);
        float PixelSize = (float)options.BinnedPixelSizeMean;

        int NParticles = positions.Length / NTilts;
        List<int> UsedTilts = ParticleSeriesExportManifest.GetExportTiltIndices(this, options).ToList();

        Image Images = new Image(new int3(SizeSub, SizeSub, NTilts));
        Image ImagesFT = new Image(new int3(SizeSub, SizeSub, NTilts), true, true);
        Image CTFs = new Image(new int3(SizeSub, SizeSub, NTilts), true, false);
        Image CTFCoords = CTF.GetCTFCoords(SizeSub, SizeSub);

        Image AverageParticles = new Image(new int3(SizeSub, SizeSub, UsedTilts.Count));
        float[][] AverageParticlesData = AverageParticles.GetHost(Intent.Write);

        // RELION pairs its compact list of visible ExpImage records with the physical slices in each particle stack, so
        // each stack holds only the particle's visible frames. Stacks are written in the background while the next
        // particles are extracted; a few at a time, to bound the memory they hold.
        var WriteSlots = new System.Threading.SemaphoreSlim(4);
        var Writes = new List<System.Threading.Tasks.Task>();

        Image SumAllParticles = new Image(new int3(SizeSub, SizeSub, NTilts));

        // Needed as long as we can't specify per-tilt B-factors in tomograms.star
        // B-factors are strictly tied to exposure, and aren't B-factors but Niko's formula
        Image RelionWeights = new Image(new int3(SizeSub, SizeSub, NTilts), true, false);
        {
            float[][] WeightsData = RelionWeights.GetHost(Intent.Write);
            float a = 0.245f;
            float b = -1.665f;
            float c = 2.81f;

            for (int t = 0; t < NTilts; t++)
            {
                CTF TiltCTF = GetCTFParamsForOneTilt((float)options.BinnedPixelSizeMean,
                    new[] { 0f },
                    new[] { VolumeDimensionsPhysical * 0.5f },
                    t,
                    true)[0];

                Helper.ForEachElementFT(new int2(SizeSub), (x, y, xx, yy) =>
                {
                    float r = MathF.Sqrt(xx * xx + yy * yy);
                    float k = r / (SizeSub * (float)options.BinnedPixelSizeMean);
                    float d0 = a * MathF.Pow(k, b) + c;

                    WeightsData[t][y * (SizeSub / 2 + 1) + x] = MathF.Exp(-0.5f * Dose[t] / d0) * (float)TiltCTF.Scale;
                });
            }
        }

        for (int p = 0; p < NParticles; p++)
        {
            float3[] ParticlePositions = positions.Skip(p * NTilts).Take(NTilts).ToArray();

            ImagesFT = GetImagesForOneParticle(options, TiltData, SizeSub, ParticlePositions, PlanForwParticle, -1, 0, false, Images, ImagesFT);
            GetCTFsForOneParticle(options, ParticlePositions, CTFCoords, null, false, false, false, CTFs);

            if (!options.DontPremultiply)
            {
                ImagesFT.Multiply(CTFs);
                ImagesFT.Multiply(RelionWeights);
            }

            GPU.IFFT(ImagesFT.GetDevice(Intent.Read),
                Images.GetDevice(Intent.Write),
                ImagesFT.Dims.Slice(),
                (uint)ImagesFT.Dims.Z,
                PlanBackParticle,
                false);

            SumAllParticles.Add(Images);

            bool[] Visibility = GetPositionInAllTilts(positions.Skip(p * NTilts).Take(NTilts).ToArray()).Select(p =>
            {
                return p.X > options.ParticleDiameter / 2 && p.X < ImageDimensionsPhysical.X - options.ParticleDiameter / 2 &&
                       p.Y > options.ParticleDiameter / 2 && p.Y < ImageDimensionsPhysical.Y - options.ParticleDiameter / 2;
            }).ToArray();
            for (int t = 0; t < NTilts; t++)
                Visibility[t] = Visibility[t] && UseTilt[t];
            Visibility = Helper.IndexedSubset(Visibility, UsedTilts.ToArray());

            int[] VisibleTilts = RelionParticleSeriesExport.GetVisibleTiltIndices(UsedTilts, Visibility);
            int NVisible = VisibleTilts.Length;
            Image VisibleParticles = null;
            if (NVisible > 0)
            {
                WriteSlots.Wait();
                VisibleParticles = new Image(new int3(SizeSub, SizeSub, NVisible));
                float[][] VisibleParticlesData = VisibleParticles.GetHost(Intent.Write);
                for (int i = 0; i < VisibleTilts.Length; i++)
                    GPU.CopyDeviceToHost(Images.GetDeviceSlice(VisibleTilts[i], Intent.Read), VisibleParticlesData[i], Images.ElementsSliceReal);
            }


            string SeriesPath = System.IO.Path.Combine(ProcessingDirectoryName, ToParticleSeriesFilePath(RootName, options.BinnedPixelSizeMean, p + 1));
            tableOut.AddRow(ParticleSeriesRow(options, positions, angles, p, SeriesPath, tablePath, Visibility));

            // A zero-visible particle is removed from the final STAR table by
            // the manager, so it intentionally has no physical stack.
            if (NVisible > 0)
            {
                Image ToWrite = VisibleParticles;
                Writes.Add(System.Threading.Tasks.Task.Run(() =>
                {
                    try
                    {
                        ToWrite.WriteMRC16b(SeriesPath, (float)options.BinnedPixelSizeMean, true);
                    }
                    finally
                    {
                        ToWrite.Dispose();
                        WriteSlots.Release();
                    }
                }));
            }

            if (IsCanceled)
                break;
        }

        // Save the average of all particle stacks
        {
            SumAllParticles.Multiply(1f / Math.Max(1, NParticles));

            float[][] SumAllParticlesData = SumAllParticles.GetHost(Intent.Read);
            for (int i = 0; i < UsedTilts.Count; i++)
                Array.Copy(SumAllParticlesData[UsedTilts[i]], 0, AverageParticlesData[i], 0, SumAllParticlesData[0].Length);

            string SumPath = System.IO.Path.Combine(ProcessingDirectoryName, ToParticleSeriesAveragePath(RootName, options.BinnedPixelSizeMean));
            AverageParticles.WriteMRC16b(SumPath, (float)options.BinnedPixelSizeMean, true);
        }

        System.Threading.Tasks.Task.WaitAll(Writes.ToArray());
        #region Teardown

        RelionWeights.Dispose();
        SumAllParticles.Dispose();
        AverageParticles.Dispose();
        Images.Dispose();
        ImagesFT.Dispose();
        CTFs.Dispose();
        CTFCoords.Dispose();

        GPU.DestroyFFTPlan(PlanForwParticle);
        GPU.DestroyFFTPlan(PlanBackParticle);

        // The filtered tilts are not needed again; they are reloaded next time.
        foreach (var image in TiltData)
            image.DiscardDevice();
        foreach (var tiltMask in TiltMasks)
            tiltMask?.FreeDevice();

        #endregion
    }

    /// <summary>The columns of the particle-series table, as a fresh array per call.</summary>
    public static string[] ParticleSeriesColumns => new[]
    {
        "rlnTomoName",
        "rlnTomoParticleId",
        "rlnCoordinateX",
        "rlnCoordinateY",
        "rlnCoordinateZ",
        "rlnAngleRot",
        "rlnAngleTilt",
        "rlnAnglePsi",
        "rlnTomoParticleName",
        "rlnOpticsGroup",
        "rlnImageName",
        "rlnOriginXAngst",
        "rlnOriginYAngst",
        "rlnOriginZAngst",
        "rlnTomoVisibleFrames"
    };

    /// <summary>
    /// The table row of particle <paramref name="particle"/> (0-based): its position (in binned pixels) and angles at the
    /// middle tilt of its trajectory, its stack path relative to <paramref name="tablePath"/>, and which of the export
    /// tilts show it.
    /// </summary>
    public string[] ParticleSeriesRow(ProcessingOptionsTomoSubReconstruction options, float3[] positions, float3[] angles, int particle,
                                      string stackPath, string tablePath, bool[] visibility)
    {
        float3 Position0 = positions[particle * NTilts + NTilts / 2] / (float)options.BinnedPixelSizeMean;
        float3 Angle0 = angles[particle * NTilts + NTilts / 2];

        return new string[]
        {
            RootName + ".tomostar",
            (particle + 1).ToString(),
            Position0.X.ToString("F3", CultureInfo.InvariantCulture),
            Position0.Y.ToString("F3", CultureInfo.InvariantCulture),
            Position0.Z.ToString("F3", CultureInfo.InvariantCulture),
            Angle0.X.ToString("F3", CultureInfo.InvariantCulture),
            Angle0.Y.ToString("F3", CultureInfo.InvariantCulture),
            Angle0.Z.ToString("F3", CultureInfo.InvariantCulture),
            $"{RootName}/{particle + 1}",
            $"{RootName}",
            Helper.MakePathRelativeTo(stackPath, tablePath),
            "0.0",
            "0.0",
            "0.0",
            $"[{string.Join(',', visibility.Select(v => v ? "1" : "0").ToArray())}]"
        };
    }

    /// <summary>
    /// The tilt averages for particle export, scaled to the options' pixel size, with masked dirt erased and filtered:
    /// band-passed from the box size up, normalized if asked and inverted if asked. They stay on the GPU (discard
    /// them with DiscardDevice when done). Dirt erasure and plane subtraction run on several threads on the host
    /// while the GPU filters one tilt at a time.
    /// </summary>
    void LoadTiltsForParticles(ProcessingOptionsTomoSubReconstruction options, int boxSize, out Movie[] tiltMovies, out Image[] tiltData, out Image[] tiltMasks)
    {
        LoadMovieData(options, out tiltMovies, out tiltData, false, out _, out _, keepOnDevice: true);
        LoadMovieMasks(options, out tiltMasks);

        Image[] Data = tiltData, Masks = tiltMasks;
        int Device = GPU.GetDevice();
        object GPULock = new object();
        Helper.ForCPUGreedy(0, NTilts, Math.Min(NTilts, 6), threadID => GPU.SetDevice(Device), (z, threadID) =>
        {
            EraseDirt(Data[z], Masks[z]);
            Masks[z]?.FreeDevice();

            if (options.NormalizeInput)
                Data[z].SubtractMeanGrid(new int2(1));

            lock (GPULock)
            {
                Data[z].Bandpass(1f / boxSize, 1f, false, 0f);

                if (options.NormalizeInput)
                    GPU.Normalize(Data[z].GetDevice(Intent.Read),
                                  Data[z].GetDevice(Intent.Write),
                                  (uint)Data[z].ElementsReal,
                                  1);

                if (options.Invert)
                    Data[z].Multiply(-1f);
            }
        }, null);
    }
}
