using System;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using Warp;
using Warp.Tools;
using Xunit;

namespace Tests;

/// <summary>
/// Template preparation and matching options as ts_template_match builds them. The expected values were
/// produced by the ts_template_match code path for the same inputs.
/// </summary>
public class TemplateMatchSetupTests : IDisposable
{
    readonly string root = Path.Combine(Path.GetTempPath(), "warp-tm-setup-" + Guid.NewGuid().ToString("N"));

    public TemplateMatchSetupTests() => Directory.CreateDirectory(root);
    public void Dispose() => Directory.Delete(root, true);

    static OptionsWarp Options()
    {
        var options = new OptionsWarp();
        options.Import.PixelSize = 1.5M;
        options.Tomo.DimensionsX = 4000;
        options.Tomo.DimensionsY = 3800;
        options.Tomo.DimensionsZ = 1500;
        return options;
    }

    /// <summary>A 6x5x4 map whose voxel value encodes its position: x + 0.01 y + 0.0001 z.</summary>
    string WriteTemplate(float pixelSize)
    {
        string path = Path.Combine(root, "source.mrc");
        var dims = new int3(6, 5, 4);
        using var template = new Image(dims);
        float[][] data = template.GetHost(Intent.Write);
        for (int z = 0; z < dims.Z; z++)
            for (int y = 0; y < dims.Y; y++)
                for (int x = 0; x < dims.X; x++)
                    data[z][y * dims.X + x] = x + 0.01f * y + 0.0001f * z;
        template.WriteMRC(path, pixelSize, true);
        return path;
    }

    static string Sha(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));

    [Fact]
    public void DefaultSettingsGiveTheCliDefaultsAndHalfTheDiameterAsPeakDistance()
    {
        var match = TemplateMatchSetup.BuildOptions(Options(), new TemplateMatchSettings
        {
            TomoPixelSize = 10,
            TemplatePixelSize = (decimal)7.3,
            TemplateDiameter = 140
        });
        match.TemplateName = "tmpl";

        Assert.Equal(ExpectedDefaults, JsonSerializer.Serialize(match));
    }

    [Fact]
    public void EverySettingReachesTheOptions()
    {
        string source = WriteTemplate(1.2345678f);
        var template = TemplateMatchSetup.PrepareTemplateFile(source, null, false, root);

        var match = TemplateMatchSetup.BuildOptions(Options(), new TemplateMatchSettings
        {
            TomoPixelSize = 12.5,
            TemplatePixelSize = template.MatchPixelSize,
            TemplateDiameter = 151,
            PeakDistance = 50,
            Symmetry = "D7",
            HealpixOrder = 4,
            BatchAngles = 16,
            NResults = 500,
            Tophat = 2,
            MatchTopK = 4,
            RefineStarts = 16,
            RefineIterations = 50,
            RefineMergeFraction = 0.1,
            RefineMaxShift = 12.5,
            RefineNoisePatches = 128,
            RefineCalibrate = true,
            RefineBoundedScore = true,
            RefineFitBfactor = true,
            RefineFitHighpass = 40,
            RefineExportTiltSpectra = true,
            OptimizePosesAngPix = 5.3,
            TiltRange = 30,
            MaxMissingTilts = 3,
            Lowpass = 0.8,
            LowpassSigma = 0.05,
            OverrideSuffix = "_x",
            DontSaveCorrVolume = true,
            DontSaveAngleIDVolume = true
        });
        match.TemplateName = "tmpl";

        Assert.Equal(ExpectedAllSet, JsonSerializer.Serialize(match));
    }

    [Fact]
    public void HeaderPixelSizeIsUsedWhenNoneIsGiven()
    {
        string source = WriteTemplate(1.2345678f);
        Assert.Equal("70DA9756CE51825DFE8D7A0E5009B8590522807F4E5C31256961D35AD05800AF", Sha(source));

        var template = TemplateMatchSetup.PrepareTemplateFile(source, null, false, root);

        Assert.Equal(source, template.Path);
        Assert.True(template.PixelSizeFromHeader);
        Assert.Equal(1.2345677614212036, template.PixelSize);
        Assert.Equal(1.234568M, template.MatchPixelSize);
        Assert.Equal(new int3(6, 5, 4), template.Dims);
    }

    [Fact]
    public void FlippedTemplateIsMirroredAlongXAndNamedAfterTheSource()
    {
        string source = WriteTemplate(1.2345678f);
        string outDir = Path.Combine(root, "template");
        Directory.CreateDirectory(outDir);

        var template = TemplateMatchSetup.PrepareTemplateFile(source, 1.2345677614212036, true, outDir);

        Assert.Equal(Path.Combine(outDir, "source_flipx.mrc"), template.Path);
        Assert.Equal("03CADCD014914A64AB3DE584509BE26E58D517CEB4322BC6112FFB501C576921", Sha(template.Path));

        using var flipped = Image.FromFile(template.Path);
        float[][] data = flipped.GetHost(Intent.Read);
        Assert.Equal(5 + 0.01f * 2 + 0.0001f * 3, data[3][2 * 6 + 0]);
        Assert.Equal(0 + 0.01f * 2 + 0.0001f * 3, data[3][2 * 6 + 5]);
    }

    [Fact]
    public void GivenPixelSizeOverridesTheHeaderAndIsWrittenIntoTheFlippedTemplate()
    {
        string source = WriteTemplate(1.2345678f);

        var template = TemplateMatchSetup.PrepareTemplateFile(source, 2.2, true, root);

        Assert.False(template.PixelSizeFromHeader);
        Assert.Equal(2.2M, template.MatchPixelSize);
        Assert.Equal("81644A2772D8A3D492955B687E7758ACAB6FDE93B4A5ABDD012FFA8B79E5E38B", Sha(template.Path));
        using var flipped = Image.FromFile(template.Path);
        Assert.Equal(2.2f, flipped.PixelSize);
    }

    [Fact]
    public void TemplateWithoutHeaderPixelSizeNeedsAGivenOne()
    {
        string source = WriteTemplate(0);

        Assert.Throws<Exception>(() => TemplateMatchSetup.PrepareTemplateFile(source, null, false, root));
        Assert.Equal(3M, TemplateMatchSetup.PrepareTemplateFile(source, 3, false, root).MatchPixelSize);
    }

    const string ExpectedDefaults = @"{""OverwriteFiles"":false,""TemplateName"":""tmpl"",""TemplatePixel"":7.3,""TemplateDiameter"":140,""PeakDistance"":70,""TemplateFraction"":1,""MaxMissingTilts"":-1,""Lowpass"":1,""LowpassSigma"":0.1,""Symmetry"":""C1"",""HealpixOrder"":3,""TiltRange"":-1,""BatchAngles"":8,""Supersample"":1,""NResults"":8000,""UseTophat"":0,""OverrideSuffix"":"""",""MatchTopK"":8,""RefineStarts"":32,""RefineIterations"":90,""RefineMergeFraction"":0.25,""RefineMaxShift"":0,""RefineNoisePatches"":256,""RefineCalibrate"":false,""RefineBoundedScore"":false,""RefineFitBfactor"":false,""RefineFitHighpass"":30,""RefineExportTiltSpectra"":false,""OptimizePosesAngPix"":null,""DecoyTemplatePaths"":[],""DecoyFlipX"":false,""DontInvert"":false,""DontSaveCorrVolume"":false,""DontSaveAngleIDVolume"":false,""DimensionsPhysical"":{""X"":6000,""Y"":5700,""Z"":2250},""PixelSize"":1.5,""BinTimes"":2.73696559416621,""EERGroupFrames"":0,""GainPath"":"""",""GainHash"":"""",""GainFlipX"":false,""GainFlipY"":false,""GainTranspose"":false,""DefectsPath"":"""",""DefectsHash"":"""",""Dimensions"":{""X"":4000,""Y"":3800,""Z"":1500},""PixelSizeMean"":1.5,""DownsampleFactor"":6.66666666666668,""BinnedPixelSizeMean"":10.000000000000020}";

    const string ExpectedAllSet = @"{""OverwriteFiles"":false,""TemplateName"":""tmpl"",""TemplatePixel"":1.234568,""TemplateDiameter"":151,""PeakDistance"":50,""TemplateFraction"":1,""MaxMissingTilts"":3,""Lowpass"":0.8,""LowpassSigma"":0.05,""Symmetry"":""D7"",""HealpixOrder"":4,""TiltRange"":30,""BatchAngles"":16,""Supersample"":1,""NResults"":500,""UseTophat"":2,""OverrideSuffix"":""_x"",""MatchTopK"":4,""RefineStarts"":16,""RefineIterations"":50,""RefineMergeFraction"":0.1,""RefineMaxShift"":12.5,""RefineNoisePatches"":128,""RefineCalibrate"":true,""RefineBoundedScore"":true,""RefineFitBfactor"":true,""RefineFitHighpass"":40,""RefineExportTiltSpectra"":true,""OptimizePosesAngPix"":5.3,""DecoyTemplatePaths"":[],""DecoyFlipX"":false,""DontInvert"":false,""DontSaveCorrVolume"":true,""DontSaveAngleIDVolume"":true,""DimensionsPhysical"":{""X"":6000,""Y"":5700,""Z"":2250},""PixelSize"":1.5,""BinTimes"":3.05889368905357,""EERGroupFrames"":0,""GainPath"":"""",""GainHash"":"""",""GainFlipX"":false,""GainFlipY"":false,""GainTranspose"":false,""DefectsPath"":"""",""DefectsHash"":"""",""Dimensions"":{""X"":4000,""Y"":3800,""Z"":1500},""PixelSizeMean"":1.5,""DownsampleFactor"":8.33333333333334,""BinnedPixelSizeMean"":12.500000000000010}";
}
