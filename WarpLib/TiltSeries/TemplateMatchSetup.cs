using System;
using System.IO;
using Warp.Tools;

namespace Warp
{
    /// <summary>A template map ready for tilt-series template matching.</summary>
    public sealed class TemplateFile
    {
        /// <summary>Map to match against: the source map, or its X-mirrored copy.</summary>
        public string Path { get; init; }

        public int3 Dims { get; init; }

        /// <summary>Pixel size in Å: the given value, or the map header's when none was given.</summary>
        public double PixelSize { get; init; }

        public bool PixelSizeFromHeader { get; init; }

        /// <summary>
        /// The pixel size as <see cref="ProcessingOptionsTomoFullMatch.TemplatePixel"/> holds it. A header value is
        /// converted from its single-precision form, a given value from its double-precision form.
        /// </summary>
        public decimal MatchPixelSize { get; init; }
    }

    /// <summary>Template-matching parameters; the defaults are those of ts_template_match.</summary>
    public sealed class TemplateMatchSettings
    {
        /// <summary>Pixel size of the coarse matched-filter volume in Å.</summary>
        public double TomoPixelSize { get; set; }

        /// <summary>Template pixel size in Å, as <see cref="TemplateFile.MatchPixelSize"/>.</summary>
        public decimal TemplatePixelSize { get; set; }

        /// <summary>Template diameter in Å.</summary>
        public int TemplateDiameter { get; set; }

        /// <summary>Minimum distance between peaks in Å; null uses half the template diameter.</summary>
        public int? PeakDistance { get; set; }

        public string Symmetry { get; set; } = "C1";
        public int HealpixOrder { get; set; } = 3;
        public int BatchAngles { get; set; } = 8;
        public int NResults { get; set; } = 8000;

        /// <summary>Tophat connectivity for peak filtering; null applies none.</summary>
        public int? Tophat { get; set; }

        public int MatchTopK { get; set; } = 8;
        public int RefineStarts { get; set; } = 32;
        public int RefineIterations { get; set; } = 90;
        public double RefineMergeFraction { get; set; } = 0.25;

        /// <summary>Å; 0 uses three coarse tomogram pixels.</summary>
        public double RefineMaxShift { get; set; } = 0;

        public int RefineNoisePatches { get; set; } = 256;
        public bool RefineCalibrate { get; set; }
        public bool RefineBoundedScore { get; set; }
        public bool RefineFitBfactor { get; set; }

        /// <summary>Å; 0 uses the full refinement band.</summary>
        public double RefineFitHighpass { get; set; } = 30;

        public bool RefineExportTiltSpectra { get; set; }

        /// <summary>Minimum pixel size for pose optimization in Å; null uses <see cref="TomoPixelSize"/>.</summary>
        public double? OptimizePosesAngPix { get; set; }

        /// <summary>Limit on the angle between the template's Z axis and the tomogram's XY plane in °; null searches all.</summary>
        public double? TiltRange { get; set; }

        /// <summary>-1 leaves visibility handling to per-candidate refinement.</summary>
        public int MaxMissingTilts { get; set; } = -1;

        /// <summary>Fraction of Nyquist; 1 applies no low-pass.</summary>
        public double Lowpass { get; set; } = 1.0;

        /// <summary>Fraction of Nyquist.</summary>
        public double LowpassSigma { get; set; } = 0.1;

        public string OverrideSuffix { get; set; } = "";
        public bool DontSaveCorrVolume { get; set; }
        public bool DontSaveAngleIDVolume { get; set; }
    }

    public static class TemplateMatchSetup
    {
        /// <summary>
        /// Reads the template at <paramref name="sourcePath"/>, taking its pixel size from the header unless
        /// <paramref name="pixelSize"/> is given. With <paramref name="flipX"/>, writes the template mirrored along X,
        /// which flips its handedness, to "&lt;name&gt;_flipx.mrc" in <paramref name="outDir"/> and returns that file.
        /// </summary>
        public static TemplateFile PrepareTemplateFile(string sourcePath, double? pixelSize, bool flipX, string outDir)
        {
            using Image template = Image.FromFile(sourcePath);

            bool fromHeader = pixelSize == null;
            if (fromHeader && template.PixelSize <= 0)
                throw new Exception("Couldn't determine pixel size from template, please specify --template_angpix");

            double resolvedPixelSize = fromHeader ? template.PixelSize : pixelSize.Value;
            string path = sourcePath;

            if (flipX)
            {
                path = System.IO.Path.Combine(outDir, System.IO.Path.GetFileNameWithoutExtension(sourcePath) + "_flipx.mrc");
                using Image flipped = template.AsFlippedX();
                flipped.WriteMRC(path, (float)resolvedPixelSize, true);
            }

            return new TemplateFile
            {
                Path = path,
                Dims = template.Dims,
                PixelSize = resolvedPixelSize,
                PixelSizeFromHeader = fromHeader,
                MatchPixelSize = fromHeader ? (decimal)template.PixelSize : (decimal)pixelSize.Value
            };
        }

        /// <summary>
        /// Matching options for the data set described by <paramref name="options"/>. The template-matching task
        /// fields of <paramref name="options"/>.Tasks are set from <paramref name="settings"/> on the way.
        /// <see cref="ProcessingOptionsTomoFullMatch.TemplateName"/>, the decoys and DecoyFlipX are left to the caller.
        /// </summary>
        public static ProcessingOptionsTomoFullMatch BuildOptions(OptionsWarp options, TemplateMatchSettings settings)
        {
            options.Tasks.TomoFullReconstructPixel = (decimal)settings.TomoPixelSize;
            options.Tasks.TomoMatchTemplatePixel = settings.TemplatePixelSize;
            options.Tasks.TomoMatchTemplateDiameter = settings.TemplateDiameter;
            options.Tasks.TomoMatchPeakDistance = settings.PeakDistance.HasValue ? settings.PeakDistance.Value : settings.TemplateDiameter / 2M;
            options.Tasks.TomoMatchTemplateFraction = 1;
            options.Tasks.TomoMatchHealpixOrder = settings.HealpixOrder;
            options.Tasks.TomoMatchBatchAngles = settings.BatchAngles;
            options.Tasks.TomoMatchSymmetry = settings.Symmetry;
            options.Tasks.TomoMatchNResults = settings.NResults;

            var match = options.GetProcessingTomoFullMatch();

            match.UseTophat = settings.Tophat ?? 0;
            match.MatchTopK = settings.MatchTopK;
            match.RefineStarts = settings.RefineStarts;
            match.RefineIterations = settings.RefineIterations;
            match.RefineMergeFraction = (decimal)settings.RefineMergeFraction;
            match.RefineMaxShift = (decimal)settings.RefineMaxShift;
            match.RefineNoisePatches = settings.RefineNoisePatches;
            match.RefineCalibrate = settings.RefineCalibrate;
            match.RefineBoundedScore = settings.RefineBoundedScore;
            match.RefineFitBfactor = settings.RefineFitBfactor;
            match.RefineFitHighpass = (decimal)settings.RefineFitHighpass;
            match.RefineExportTiltSpectra = settings.RefineExportTiltSpectra;
            match.OptimizePosesAngPix = (decimal?)settings.OptimizePosesAngPix;
            match.TiltRange = settings.TiltRange != null ? (decimal)settings.TiltRange.Value : -1;
            match.Supersample = 1;
            match.MaxMissingTilts = settings.MaxMissingTilts;
            match.Lowpass = (decimal)settings.Lowpass;
            match.LowpassSigma = (decimal)settings.LowpassSigma;
            match.OverrideSuffix = settings.OverrideSuffix ?? "";
            match.DontSaveCorrVolume = settings.DontSaveCorrVolume;
            match.DontSaveAngleIDVolume = settings.DontSaveAngleIDVolume;

            return match;
        }
    }
}
