using CommandLine;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Warp;
using Warp.Sociology;
using Warp.Tools;
using Warp.Workers;
using Warp.Workers.Queue;

namespace WarpTools.Commands
{
    [VerbGroup("Tilt series")]
    [Verb("ts_export_particles",
          HelpText = "Export particles as 3D volumes or 2D image series.")]
    [CommandRunner(typeof(ExportParticlesTiltseries))]
    class ExportParticlesTiltseriesOptions : DistributedOptions
    {
        [OptionGroup("STAR files with particle coordinates")]
        [Option("input_star",
                HelpText = "Single STAR file containing particle poses to be exported")]
        public string InputStarFile { get; set; }

        [Option("input_directory",
                HelpText =
                    "Directory containing multiple STAR files each with particle poses to be exported")]
        public string InputDirectory { get; set; }

        [Option("input_pattern",
                HelpText = "Wildcard pattern to search for from the input directory",
                Default = "*.star")]
        public string InputPattern { get; set; }

        [OptionGroup("Coordinate scaling")]
        [Option("coords_angpix",
                HelpText = "Pixel size for particles coordinates in input star file(s)",
                Default = null)]
        public double? InputPixelSize { get; set; }

        [Option("normalized_coords",
                HelpText =
                    "Are coordinates normalised to the range [0, 1] (e.g. from Warp's template matching)")]
        public bool InputCoordinatesAreNormalized { get; set; }

        [OptionGroup("Output")]
        [Option("output_star", HelpText = "STAR file for exported particles",
                Required = true)]
        public string OutputStarFile { get; set; }

        [Option("output_angpix", HelpText = "Pixel size at which to export particles",
                Required = true)]
        public float OutputPixelSize { get; set; }

        [Option("box", HelpText = "Output has this many pixels/voxels on each side",
                Required = true)]
        public int OutputBoxSize { get; set; }

        [Option("diameter", HelpText = "Particle diameter in angstroms",
                Required = true)]
        public int ParticleDiameter { get; set; }

        [Option("relative_output_paths",
                HelpText =
                    "Make paths in output STAR file relative to the location of the STAR file. They will be relative to the working directory otherwise.")]
        public bool OutputPathsRelativeToStarFile { get; set; }

        [OptionGroup("Export type (REQUIRED, mutually exclusive)")]
        [Option("2d",
                HelpText =
                    "Output particles as 2d image series centered on the particle (particle series)")]
        public bool Output2DParticles { get; set; }

        [Option("3d", HelpText = "Output particles as 3d images (subtomograms)")]
        public bool Output3DParticles { get; set; }

        [OptionGroup("Expert options")]
        [Option("dont_normalize_input",
                HelpText =
                    "Don't normalize the entire field of view in input 2D images after high-pass filtering")]
        public bool DontNormalizeInputImages { get; set; }

        [Option("dont_normalize_3d",
                HelpText =
                    "Don't normalize output particle volumes (only works with --3d)")]
        public bool DontNormalizeSubtomos { get; set; }

        [Option("n_tilts",
                HelpText =
                    "Number of tilt images to include in the output, images with the lowest overall exposure will be included first",
                Default = null)]
        public int? OutputNTilts { get; set; }

        [Option("max_missing_tilts",
                HelpText =
                    "Particles not visible in more than this number of tilts will be excluded (only works with --2d)",
                Default = 5)]
        public int MaxMissingTilts { get; set; }

        [Option("dont_premultiply",
                HelpText =
                    "Don't premultiply 2D particle series by CTFs or RELION weights")]
        public bool DontPremultiply { get; set; }
    }

    class ExportParticlesTiltseries : BaseCommand
    {
        public override async Task Run(object options)
        {
            await base.Run(options);
            ExportParticlesTiltseriesOptions cli =
                options as ExportParticlesTiltseriesOptions;
            cli.Evaluate();

            #region Validate options

            if (cli.InputPixelSize == null &&
                cli.InputCoordinatesAreNormalized == false)
                throw new Exception(
                                    "Invalid combination of arguments, either input pixel size or coordinates are normalized must be set.");
            else if (cli.InputPixelSize != null &&
                     cli.InputCoordinatesAreNormalized == true)
                throw new Exception(
                                    "Invalid combination of arguments, only one of input pixel size and coordinates are normalized can be set.");

            if (cli.InputPixelSize != null && cli.InputPixelSize <= 0)
                throw new Exception("Input pixel size must be a positive number.");

            if (cli.OutputBoxSize % 2 != 0 || cli.OutputBoxSize < 2)
                throw new Exception(
                                    "Output box size must be an even, positive number.");

            if (cli.ParticleDiameter < 1)
                throw new Exception("Particle diameter must be a positive number.");

            if (cli.OutputNTilts != null && cli.OutputNTilts < 1)
                throw new Exception(
                                    "Output number of tilts must be a positive integer.");

            if (new bool[]
                    { cli.Output2DParticles, cli.Output3DParticles }.Count(v => v) != 1)
                throw new Exception("Choose either --2d or --3d as the export type");

            #endregion

            #region Parse input

            bool handleSingleFile =
                !string.IsNullOrEmpty(cli.InputStarFile) &&
                string.IsNullOrEmpty(cli.InputDirectory);
            bool handleMultipleFiles =
                !string.IsNullOrEmpty(cli.InputDirectory) &&
                !string.IsNullOrEmpty(cli.InputPattern);

            Star inputStar;

            if (handleSingleFile)
                inputStar = ParseRelionParticleStar(cli.InputStarFile);
            else if (handleMultipleFiles)
            {
                string[] inputStarFiles = FindInputFiles(cli.InputDirectory, cli.InputPattern);

                inputStar = new Star(inputStarFiles.Select(file => new Star(file)).ToArray());
            }
            else
            {
                throw new Exception("Either a single input file or a directory and wildcard pattern must be provided.");
            }

            ValidateInputStar(inputStar);

            var knownColumns = new HashSet<string>
            {
                "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ",
                "rlnMicrographName", "rlnTomoName",
                "rlnOriginX", "rlnOriginXAngst",
                "rlnOriginY", "rlnOriginYAngst",
                "rlnOriginZ", "rlnOriginZAngst",
                "rlnPixelSize", "rlnImagePixelSize",
                "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                "rlnOpticsGroup", "rlnOpticsGroupName"
            };

            // These columns are generated by WarpTools during export, so stale
            // input values should not be preserved as additional columns.
            if (cli.Output2DParticles)
                knownColumns.UnionWith(new string[]
                {
                    "rlnTomoParticleId", "rlnTomoParticleName",
                    "rlnImageName", "rlnTomoVisibleFrames"
                });
            else if (cli.Output3DParticles)
                knownColumns.UnionWith(new string[]
                {
                    "rlnMagnification", "rlnDetectorPixelSize",
                    "rlnCtfMaxResolution", "rlnImageName", "rlnCtfImage",
                    "rlnVoltage", "rlnSphericalAberration"
                });

            var additionalColumns = new Dictionary<string, string[]>();
            foreach (var columnName in inputStar.GetColumnNames())
            {
                if (!knownColumns.Contains(columnName))
                    additionalColumns.Add(columnName, inputStar.GetColumn(columnName));
            }

            string[] tiltSeriesIDs = inputStar.HasColumn("rlnMicrographName") ? inputStar.GetColumn("rlnMicrographName") : inputStar.GetColumn("rlnTomoName");
            Dictionary<string, List<int>> tiltSeriesIdToParticleIndices =
                GroupParticles(tiltSeriesIDs);

            if (Helper.IsDebug)
                foreach (var kvp in tiltSeriesIdToParticleIndices)
                    Console.WriteLine($"TS: {kvp.Key}   Particles: {kvp.Value.Count}");

            float3[] xyz = GetCoordinates(inputStar);

            // Check for the existence of Euler angle columns directly instead of checking for non-zero values.
            bool inputHasEulerAngles = inputStar.HasColumn("rlnAngleRot") &&
                                       inputStar.HasColumn("rlnAngleTilt") &&
                                       inputStar.HasColumn("rlnAnglePsi");

            // GetEulerAngles is already designed to return zeroed vectors if columns are missing.
            float3[] rotTiltPsi = GetEulerAngles(inputStar); // degrees

            if (Helper.IsDebug)
                Console.WriteLine($"input has euler angles?: {inputHasEulerAngles}");

            Console.WriteLine(
                              $"Found {xyz.Count()} particles in {tiltSeriesIdToParticleIndices.Count()} tilt series");

            cli.OutputStarFile = Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(),
                                                               cli.OutputStarFile));

            #endregion

            #region Prepare WarpWorker options and output-related variables

            ProcessingOptionsTomoSubReconstruction ExportOptions =
                PrepareWarpWorkerExportOptions(cli, cli.Options);
            int OutputImageDimensionality = DetermineOutputImageDimensionality(cli);

            var SubvolumeTables = new Dictionary<string, Star>();
            var ParticleSeriesTables = new Dictionary<string, ParticleSeriesTables>();
            string OutputStarPath = Path.GetFullPath(cli.OutputStarFile);
            int nextOpticsGroup = 0;
            var ExtractionSnapshots = new List<string>();

            #endregion

            #region Process tilt-series and accumulate metadata

            foreach (var item in cli.InputSeries)
                item.ProcessingStatus = ProcessingStatus.Unprocessed;

            // Constant for all 2D items: the path that exported image paths are made
            // relative to (worker side) when writing the per-series temp STAR file.
            string PathsRelativeTo = cli.OutputPathsRelativeToStarFile
                                         ? Path.GetFullPath(OutputStarPath)
                                         : Directory.GetCurrentDirectory();

            // Per-item coordinates/angles/extra-columns computed at task-build time and
            // consumed by the onSuccess hook to construct the output STAR tables. The
            // heavy export runs in the worker; the orchestrator only builds metadata.
            // DistributeItems invokes onSuccess single-threaded on the result-polling
            // thread (after LoadMeta), so neither this dictionary nor the output tables
            // needs locking — unlike the old IterateOverItems path that ran callbacks
            // concurrently across workers.
            var ExportData = new Dictionary<string,
                (float3[] Xyz, float3[] RotTiltPsi, Dictionary<string, string[]> AddCols)>();

            cli.DistributeItems<TiltSeries>(
                buildTask: (tiltSeries, i) =>
                {
                    if (!tiltSeriesIdToParticleIndices.ContainsKey(tiltSeries.Name))
                    {
                        Console.WriteLine($"no particles found in {tiltSeries.Name}, skipping...");
                        return null;
                    }

                    // Get positions and orientations for this tilt-series, rescale to Angstroms
                    List<int> tsParticleIdx = tiltSeriesIdToParticleIndices[tiltSeries.Name];
                    float3[] tsParticleXyzAngstroms = new float3[tsParticleIdx.Count];
                    float3[] tsParticleRotTiltPsi = new float3[tsParticleIdx.Count];

                    Dictionary<string, string[]> tsAdditionalColumns = new Dictionary<string, string[]>();
                    foreach (var col in additionalColumns)
                    {
                        var colData = new string[tsParticleIdx.Count];
                        for (int p = 0; p < tsParticleIdx.Count; p++)
                            colData[p] = col.Value[tsParticleIdx[p]];
                        tsAdditionalColumns.Add(col.Key, colData);
                    }

                    for (int p = 0; p < tsParticleIdx.Count; p++)
                    {
                        // get positions
                        if (cli.InputCoordinatesAreNormalized)
                        {
                            xyz[tsParticleIdx[p]].X *= (float)(cli.Options.Tomo.DimensionsX - 1);
                            xyz[tsParticleIdx[p]].Y *= (float)(cli.Options.Tomo.DimensionsY - 1);
                            xyz[tsParticleIdx[p]].Z *= (float)(cli.Options.Tomo.DimensionsZ - 1);
                            tsParticleXyzAngstroms[p] = xyz[tsParticleIdx[p]] * (float)cli.Options.Import.PixelSize;
                        }
                        else
                            tsParticleXyzAngstroms[p] = xyz[tsParticleIdx[p]] * (float)cli.InputPixelSize;

                        // get euler angles
                        tsParticleRotTiltPsi[p] = rotTiltPsi[tsParticleIdx[p]];
                    }

                    // Stash for the onSuccess hook, which builds the output tables once
                    // the worker has finished the export.
                    ExportData[tiltSeries.Name] = (tsParticleXyzAngstroms, tsParticleRotTiltPsi, tsAdditionalColumns);

                    // Replicate positions and angles NTilts times because the
                    // worker export method is parametrised for particle trajectories
                    float3[] tsParticleXYZAngstromsReplicated = Helper.Combine(tsParticleXyzAngstroms.Select(p => Helper.ArrayOfConstant(p, tiltSeries.NTilts)).ToArray());
                    float3[] TSParticleRotTiltPsiReplicated = Helper.Combine(tsParticleRotTiltPsi.Select(p => Helper.ArrayOfConstant(p, tiltSeries.NTilts)).ToArray());

                    NamedSerializableObject exportCommand;
                    if (OutputImageDimensionality == 3)
                    {
                        exportCommand = WorkerCommands.TomoExportParticleSubtomos(
                            tiltSeries.Path, ExportOptions,
                            tsParticleXYZAngstromsReplicated, TSParticleRotTiltPsiReplicated);
                    }
                    else // 2D: worker writes a per-series temp STAR file onSuccess reads back
                    {
                        string TempTiltSeriesParticleStarPath = Path.Combine(tiltSeries.ParticleSeriesDir,
                                                                             tiltSeries.RootName + "_temp.star");
                        exportCommand = WorkerCommands.TomoExportParticleSeries(
                            tiltSeries.Path, ExportOptions,
                            tsParticleXYZAngstromsReplicated, TSParticleRotTiltPsiReplicated,
                            PathsRelativeTo, TempTiltSeriesParticleStarPath);
                    }

                    var task = new TaskItem
                    {
                        TaskId = $"{i:D7}-export-{tiltSeries.RootName}",
                        Stage = "preprocess",
                        RequiresGpu = true,
                        Init = Array.Empty<NamedSerializableObject>(),
                        Main = new[] { exportCommand, WorkerCommands.GcCollect() },
                    };
                    task.ComputeInitFingerprint();
                    return task;
                },
                onSuccess: tiltSeries =>
                {
                    var (tsParticleXyzAngstroms, tsParticleRotTiltPsi, tsAdditionalColumns) = ExportData[tiltSeries.Name];

                    if (OutputImageDimensionality == 3)
                    {
                        Star TiltSeriesTable = ParticleSeriesStar.SubvolumeTable(series: tiltSeries,
                                                                                positionsAngstrom: tsParticleXyzAngstroms,
                                                                                angles: tsParticleRotTiltPsi,
                                                                                includeAngles: inputHasEulerAngles,
                                                                                outputPixelSize: cli.OutputPixelSize,
                                                                                pathsRelativeToFolder: cli.OutputPathsRelativeToStarFile ?
                                                                                                           Path.GetDirectoryName(cli.OutputStarFile) :
                                                                                                           Directory.GetCurrentDirectory(),
                                                                                additionalColumns: tsAdditionalColumns);
                        SubvolumeTables.Add(tiltSeries.Name, TiltSeriesTable);
                    }
                    else // OutputImageDimensionality == 2
                    {
                        string TempTiltSeriesParticleStarPath = Path.Combine(tiltSeries.ParticleSeriesDir,
                                                                             tiltSeries.RootName + "_temp.star");
                        int opticsGroup = ++nextOpticsGroup;
                        if (cli.DontPremultiply)
                            ExtractionSnapshots.Add(ParticleSeriesExportManifest.SidecarPath(TempTiltSeriesParticleStarPath));

                        ParticleSeriesTables.Add(tiltSeries.RootName, new ParticleSeriesTables(
                            RootName: tiltSeries.RootName,
                            Particles: ParticleSeriesStar.ParticleTable(TempTiltSeriesParticleStarPath, ExportOptions, opticsGroup, tsAdditionalColumns),
                            Optics: ParticleSeriesStar.OpticsTable(tiltSeries, ExportOptions, opticsGroup),
                            TomogramGeneral: ParticleSeriesStar.TomogramGeneralTable(tiltSeries, ExportOptions, opticsGroup),
                            TomogramTiltSeries: ParticleSeriesStar.TomogramTiltSeriesTable(tiltSeries, ExportOptions)));
                    }

                    // Add particle count so it makes it into processed_items.json
                    tiltSeries.ParticleCounts["particles"] = tsParticleXyzAngstroms.Length;
                });

            #endregion

            #region Write output metadata

            if (OutputImageDimensionality == 3)
                ParticleSeriesStar.Write3D(SubvolumeTables.Values, cli.OutputStarFile);
            else
                ParticleSeriesStar.Write2D(ParticleSeriesTables.Values,
                                           particleStarPath: cli.OutputStarFile,
                                           maxMissingTilts: cli.MaxMissingTilts,
                                           pathsRelativeTo: PathsRelativeTo);

            if (OutputImageDimensionality == 2 && cli.DontPremultiply)
                ParticleSeriesExportManifest.WriteCombined(cli.OutputStarFile, ExtractionSnapshots, ExportOptions);

            #endregion
        }

        private Star ParseRelionParticleStar(string path)
        {
            // Modified from Star.LoadRelion3Particles
            // that method renames columns so prefer to simply parse data here

            // does it look like a 3.0+ style file? if not, just grab the table
            if (!Star.IsMultiTable(path) || !Star.ContainsTable(path, "optics"))
            {
                if (Helper.IsDebug)
                    Console.WriteLine(
                                      $"file is not a multitable or does not contain an optics table, parsing as single table...");
                return new Star(path);
            }


            // okay, join the optics data with the particle data
            Star opticsTable = new Star(path, "optics");
            int[] groupIDs = opticsTable.GetColumn("rlnOpticsGroup")
                                        .Select(s => int.Parse(s)).ToArray();
            string[][] opticsGroupData = new string[groupIDs.Max() + 1][];
            string[] opticsColumnNames = opticsTable.GetColumnNames()
                                                    .Where(n => n != "rlnOpticsGroup" && n != "rlnOpticsGroupName")
                                                    .ToArray();

            // first parse data out of the optics table
            for (int r = 0; r < opticsTable.RowCount; r++)
            {
                List<string> opticsRowData = new List<string>();
                foreach (var columnName in opticsColumnNames)
                    opticsRowData.Add(opticsTable.GetRowValue(r, columnName));
                opticsGroupData[groupIDs[r]] = opticsRowData.ToArray();
            }

            // load the particle table and remove and columns present in optics group data
            Star particlesTable = new Star(path, "particles");
            foreach (var columnName in opticsColumnNames)
                if (particlesTable.HasColumn(columnName))
                    particlesTable.RemoveColumn(columnName);

            // construct a new column with the data from the correct optics group
            // and add it to the particle table
            int[] columnOpticsGroupId = particlesTable.GetColumn("rlnOpticsGroup")
                                                      .Select(s => int.Parse(s)).ToArray();

            for (int iField = 0; iField < opticsColumnNames.Length; iField++)
            {
                string[] NewColumn = new string[particlesTable.RowCount];

                for (int r = 0; r < columnOpticsGroupId.Length; r++)
                {
                    int GroupID = columnOpticsGroupId[r];
                    NewColumn[r] = opticsGroupData[GroupID][iField];
                }

                particlesTable.AddColumn(opticsColumnNames[iField], NewColumn);
            }

            return particlesTable;
        }

        private ProcessingOptionsTomoSubReconstruction PrepareWarpWorkerExportOptions(
            ExportParticlesTiltseriesOptions cli,
            OptionsWarp options
        )
        {
            options.Tasks.TomoSubReconstructPixel = (decimal)cli.OutputPixelSize;
            options.Tasks.TomoSubReconstructDiameter = cli.ParticleDiameter;
            options.Tasks.TomoSubReconstructBox = cli.OutputBoxSize;
            options.Tasks.Export2DBoxSize = cli.OutputBoxSize;
            options.Tasks.Export2DParticleDiameter = cli.OutputBoxSize;
            options.Tasks.InputNormalize = !cli.DontNormalizeInputImages;

            options.Tasks.OutputNormalize =
                cli.Output3DParticles && !cli.DontNormalizeSubtomos;
            if (cli.OutputNTilts != null)
            {
                options.Tasks.TomoSubReconstructDoLimitDose = true;
                options.Tasks.TomoSubReconstructNTilts = (int)cli.OutputNTilts;
            }

            ProcessingOptionsTomoSubReconstruction ExportOptions =
                options.GetProcessingTomoSubReconstruction();
            ExportOptions.DontPremultiply = cli.DontPremultiply;
            return ExportOptions;
        }


        private int DetermineOutputImageDimensionality(
            ExportParticlesTiltseriesOptions cli)
        {
            if ((cli.Output2DParticles && cli.Output3DParticles) ||
                (!cli.Output2DParticles && !cli.Output3DParticles))
                throw new Exception("one of --2d or --3d must be set.");
            else if (cli.Output2DParticles)
                return 2;
            else // if (CLI.Output3DParticles)
                return 3;
        }

        private void ValidateInputStar(Star star)
        {
            if (Helper.IsDebug)
            {
                string[] columnNames = star.GetColumnNames();
                Console.WriteLine("columns in table...");
                foreach (var colName in columnNames)
                    Console.WriteLine($"{colName}");
            }

            string[] requiredColumns = new string[]
            {
                "rlnCoordinateX",
                "rlnCoordinateY",
                "rlnCoordinateZ",
            };

            foreach (var column in requiredColumns)
            {
                if (!star.HasColumn(column))
                {
                    throw new Exception($"Couldn't find {column} column in input STAR file.");
                }
            }

            string[] tsIDColumns = new string[]
            {
                "rlnMicrographName",
                "rlnTomoName",
            };
            if (!tsIDColumns.Any(columnName => star.HasColumn(columnName)))
            {
                throw new Exception($"Input STAR must have one of rlnMicrographName or rlnTomoName to identify tilt series.");
            }
        }

        /// <summary>
        /// Groups particles by tilt series ID.
        /// </summary>
        /// <returns>
        /// Returns a dictionary where each key is a tilt series ID and the value is a list of indices 
        /// corresponding to particles belonging to that tilt series
        /// .</returns>
        private static Dictionary<string, List<int>> GroupParticles(
            string[] tiltSeriesIDs)
        {
            var groups = new Dictionary<string, List<int>>();

            for (int idx = 0; idx < tiltSeriesIDs.Length; idx++)
            {
                string tiltSeriesID = tiltSeriesIDs[idx];
                if (!groups.ContainsKey(tiltSeriesID))
                    groups.Add(tiltSeriesID, new List<int>());
                groups[tiltSeriesID].Add(idx);
            }

            return groups;
        }

        private float3[] GetCoordinates(Star InputStar)
        {
            // parse positions
            float[] posX = InputStar.GetFloat("rlnCoordinateX");
            float[] posY = InputStar.GetFloat("rlnCoordinateY");
            float[] posZ = InputStar.GetFloat("rlnCoordinateZ");

            // parse shifts
            bool inputHasPixelSize = InputStar.HasColumn("rlnPixelSize") ||
                                     InputStar.HasColumn("rlnImagePixelSize");
            if (Helper.IsDebug)
                Console.WriteLine($"input has pixel size?: {inputHasPixelSize}");

            float[] pixelSizes = inputHasPixelSize ? ParsePixelSizes(InputStar) : null;
            if (Helper.IsDebug)
            {
                if (pixelSizes == null)
                    Console.WriteLine($"pixel sizes: {pixelSizes}");
                else
                    Console.WriteLine(
                                      $"pixel sizes: [{pixelSizes[0]}, {pixelSizes[1]}, ...]");
            }


            float[] shiftsX = ParseShifts(
                                          InputStar,
                                          shiftColumn: "rlnOriginX",
                                          angstromShiftColumn: "rlnOriginXAngst",
                                          pixelSizes: pixelSizes
                                         );
            float[] shiftsY = ParseShifts(
                                          InputStar,
                                          shiftColumn: "rlnOriginY",
                                          angstromShiftColumn: "rlnOriginYAngst",
                                          pixelSizes: pixelSizes
                                         );
            float[] shiftsZ = ParseShifts(
                                          InputStar,
                                          shiftColumn: "rlnOriginZ",
                                          angstromShiftColumn: "rlnOriginZAngst",
                                          pixelSizes: pixelSizes
                                         );

            // combine extraction positions and shifts into absolute positions
            float3[] XYZ = new float3[InputStar.RowCount];
            for (int r = 0; r < InputStar.RowCount; r++)
            {
                XYZ[r] = new float3(
                                    x: posX[r] - shiftsX[r],
                                    y: posY[r] - shiftsY[r],
                                    z: posZ[r] - shiftsZ[r]
                                   );
            }

            return XYZ;
        }

        private float[] ParsePixelSizes(Star star)
        {
            float[] pixelSizes = star.HasColumn("rlnPixelSize") ? star.GetFloat("rlnPixelSize") : star.GetFloat("rlnImagePixelSize");

            return pixelSizes;
        }

        private float[] ParseShifts(Star star,
                                    string shiftColumn,
                                    string angstromShiftColumn,
                                    float[] pixelSizes)
        {
            if (star.HasColumn(shiftColumn))
            {
                if (Helper.IsDebug)
                    Console.WriteLine($"got shifts from {shiftColumn}");
                return star.GetFloat(shiftColumn);
            }

            if (star.HasColumn(angstromShiftColumn))
            {
                if (pixelSizes == null)
                    throw new Exception(
                                        "shifts in angstroms found without pixel sizes...");
                if (Helper.IsDebug)
                    Console.WriteLine($"got shifts from {angstromShiftColumn}");
                return star.GetFloat(angstromShiftColumn)
                           .Zip(pixelSizes, (shift, pixelSize) => shift / pixelSize)
                           .ToArray();
            }

            if (Helper.IsDebug)
                Console.WriteLine($"no shifts found in table");
            return new float[star.RowCount]; // all zeros
        }


        private float3[] GetEulerAngles(Star star)
        {
            string[] relionEulerColumns =
                ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"];

            // set to all zeros if any column not found
            foreach (var colName in relionEulerColumns)
            {
                if (!star.HasColumn(colName))
                {
                    if (Helper.IsDebug)
                        Console.WriteLine($"no euler angles found for {star.RowCount}");
                    return new float3[star.RowCount];
                }
            }

            // otherwise get from table
            float[] rot = star.GetFloat("rlnAngleRot");
            float[] tilt = star.GetFloat("rlnAngleTilt");
            float[] psi = star.GetFloat("rlnAnglePsi");
            float3[] rotTiltPsi = new float3[star.RowCount];
            for (int r = 0; r < star.RowCount; r++)
                rotTiltPsi[r] = new float3(x: rot[r], y: tilt[r], z: psi[r]);
            return rotTiltPsi;
        }
    }
}
