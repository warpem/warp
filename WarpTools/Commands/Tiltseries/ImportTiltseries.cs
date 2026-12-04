using CommandLine;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Warp;
using Warp.Tools;

namespace WarpTools.Commands
{
    [VerbGroup("Tilt series")]
    [Verb("ts_import", HelpText = "Create .tomostar files based on a combination of MDOC files, aligned frame series, and optional tilt series alignments from IMOD or AreTomo")]
    [CommandRunner(typeof(ImportTiltseries))]
    class ImportTiltseriesOptions
    {
        [Option("mdocs", Required = true, HelpText = "Path to the folder containing MDOC files")]
        public string MdocFolder { get; set; }

        [Option("pattern", Default = "*.mdoc", HelpText = "File name pattern to search for in the MDOC folder")]
        public string MdocPattern { get; set; }

        [Option("exclude_pattern", Default = "", HelpText = "Don't import MDOC files that contain this pattern in their name, e.g. 'unsorted'")]
        public string MdocExcludePattern { get; set; }

        [Option("frameseries", Required = true, HelpText = "Path to a folder containing frame series processing results and their aligned averages")]
        public string FrameseriesPath { get; set; }

        [Option("tilt_exposure", Required = true, HelpText = "Per-tilt exposure in e-/A^2")]
        public double TiltExposure { get; set; }

        [Option("dont_invert", HelpText = "Don't invert tilt angles compared to IMOD's convention (inversion is usually needed to match IMOD's geometric handedness). This will flip the geometric handedness")]
        public bool DontInvert { get; set; }

        [Option("override_axis", HelpText = "Override the tilt axis angle with this value")]
        public double? OverrideAxis { get; set; }

        [Option("auto_zero", HelpText = "Adjust tilt angles so that the tilt with the highest average intensity becomes the 0-tilt")]
        public bool AutoZero { get; set; }

        [Option("tilt_offset", HelpText = "Subtract this value from all tilt angle values to compensate pre-tilt")]
        public double? TiltOffset { get; set; }

        [Option("max_tilt", Default = 90, HelpText = "Exclude all tilts above this (absolute) tilt angle")]
        public int MaxTilt { get; set; }

        [Option("min_intensity", Default = 0.0, HelpText = "Exclude tilts if their average intensity is below MinIntensity * cos(angle) * 0-tilt intensity; set to 0 to not exclude anything")]
        public double MinIntensity { get; set; }

        [Option("max_mask", Default = 1.0, HelpText = "Exclude tilts if more than this fraction of their pixels is masked; needs frame series with BoxNet masking results")]
        public double MaxMask { get; set; }

        [Option("min_ntilts", Default = 1, HelpText = "Only import tilt series that have at least this many tilts after all the other filters have been applied")]
        public int MinNTilts { get; set; }

        [Option('o', "output", Required = true, HelpText = "Path to a folder where the created .tomostar files will be saved")]
        public string OutputPath { get; set; }
        
        [Option("strict", HelpText = "Ensures that progress report formatting stays the same across all tools.")]
        public bool StrictFormatting { get; set; }
    }

    class ImportTiltseries : BaseCommand
    {
        public override async Task Run(object options)
        {
            await base.Run(options);
            ImportTiltseriesOptions CLI = options as ImportTiltseriesOptions;

            #region Validate options

            CLI.MdocFolder = Helper.PathCombine(Environment.CurrentDirectory, CLI.MdocFolder);
            CLI.FrameseriesPath = Helper.PathCombine(Environment.CurrentDirectory, CLI.FrameseriesPath);
            CLI.OutputPath = Helper.PathCombine(Environment.CurrentDirectory, CLI.OutputPath);

            if (!Directory.Exists(CLI.MdocFolder))
                throw new Exception($"MDOC folder does not exist: {CLI.MdocFolder}");
            if (!Directory.Exists(CLI.FrameseriesPath))
                throw new Exception($"Frame series folder does not exist: {CLI.FrameseriesPath}");

            if (CLI.TiltExposure <= 0)
                throw new Exception($"--tilt_exposure must be higher than 0");

            if (CLI.AutoZero && CLI.TiltOffset != null)
                throw new Exception("--auto_zero and --offset_zero cannot be used together");

            if (CLI.MaxTilt <= 0)
                throw new Exception($"--max_tilt must be higher than 0");
            if (CLI.MinIntensity < 0)
                throw new Exception($"--min_intensity must be positive or 0");
            if (CLI.MaxMask < 0 || CLI.MaxMask > 1)
                throw new Exception($"--max_mask must be between 0 and 1");
            if (CLI.MinNTilts < 1)
                throw new Exception("--min_ntilts must be positive");

            #endregion

            #region Find MDOCs

            List<string> MdocPaths;
            {
                string PatternDir = Path.GetFullPath(CLI.MdocFolder);
                string PatternFile = CLI.MdocPattern;
                MdocPaths = Directory.EnumerateFiles(PatternDir, PatternFile).ToList();
                
                if (!string.IsNullOrWhiteSpace(CLI.MdocExcludePattern))
                    MdocPaths.RemoveAll(p => p.Contains(CLI.MdocExcludePattern, StringComparison.OrdinalIgnoreCase));

                Console.WriteLine($"Found {MdocPaths.Count} MDOC files, searching for {PatternFile} in {PatternDir}");
            }

            #endregion

            #region Check for tilt images shared between MDOCs

            // Some acquisition software writes more than one MDOC per tilt series (e.g. PACE
            // emitting both "x.mdoc" and "x_unsorted.mdoc"). Importing those would silently
            // create several tilt series backed by the very same tilt images, which then breaks
            // anything downstream that assumes tilt images belong to exactly one series.
            {
                var Overlaps = Mdoc.FindOverlappingMdocs(MdocPaths);

                if (Overlaps.Any())
                {
                    StringBuilder Message = new();
                    Message.AppendLine($"The same tilt image is referenced by more than one MDOC file, which would import the same data as multiple tilt series. Affected MDOC groups ({Overlaps.Count}):");

                    foreach (var Overlap in Overlaps.Take(10))
                        Message.AppendLine($"  {Overlap.MdocNames}: {Overlap.SharedMovieNames.Length} shared tilt image(s), e.g. {Overlap.SharedMovieNames.First()}");

                    if (Overlaps.Count > 10)
                        Message.AppendLine($"  ... and {Overlaps.Count - 10} more");

                    Message.Append("Please remove the redundant MDOC files, or skip them using --exclude_pattern (e.g. --exclude_pattern unsorted).");

                    throw new Exception(Message.ToString());
                }
            }

            #endregion

            #region Find tilt movies

            Dictionary<string, Movie> Movies;
            {
                Console.WriteLine("Looking for frame series...");

                string[] MoviePaths = Directory.EnumerateFiles(CLI.FrameseriesPath, "*.xml").ToArray();

                if (!MoviePaths.Any())
                    throw new Exception($"No frame series metadata found at {CLI.FrameseriesPath}");

                Movie[] ParsedMovies = new Movie[MoviePaths.Length];

                Console.Write($"0/{ParsedMovies.Length}");
                int NDone = 0;
                Helper.ForCPU(0, ParsedMovies.Length, 8, null, (i, threadID) =>
                {
                    var moviePath = Path.Combine(Path.GetDirectoryName(MoviePaths[i]), Path.GetFileNameWithoutExtension(MoviePaths[i]) + ".mrc");
                    ParsedMovies[i] = new Movie(moviePath);
                    lock (ParsedMovies)
                    {
                        NDone++;
                        VirtualConsole.ClearLastLine();
                        Console.Write($"{NDone}/{ParsedMovies.Length}");
                    }
                }, null);
                Console.WriteLine();

                Movies = ParsedMovies.ToDictionary(m => m.RootName);
            }

            #endregion

            #region Parse MDOCs

            Directory.CreateDirectory(CLI.OutputPath);

            Dictionary<string, string> TomostarPaths = new();
            Dictionary<string, string> FailedTomostarPaths = new();

            Console.WriteLine("Parsing MDOCs and creating .tomostar files...");
            Console.Write($"0/{MdocPaths.Count}");
            {
                int NDone = 0;
                int NFailed = 0;
                Parallel.ForEach(MdocPaths, new ParallelOptions { MaxDegreeOfParallelism = 4 }, mdocPath =>
                {
                    string OutputPath = Path.Combine(CLI.OutputPath, TiltSeriesImport.TomostarName(mdocPath));
                    
                    try
                    {
                        List<MdocEntry> Entries = TiltSeriesImport.ParseMdoc(mdocPath, (float?)CLI.OverrideAxis, Console.WriteLine);

                        var (Rows, _) = TiltSeriesImport.Select(Entries,
                                                                name => Movies.TryGetValue(Path.GetFileNameWithoutExtension(name), out Movie M) ? TiltMovieInfo.FromMovie(M, name) : null,
                                                                new TiltSeriesImportSettings
                                                                {
                                                                    TiltExposure = (float)CLI.TiltExposure,
                                                                    MaxTilt = CLI.MaxTilt,
                                                                    MaxMask = CLI.MaxMask,
                                                                    MinIntensity = CLI.MinIntensity,
                                                                    AutoZero = CLI.AutoZero,
                                                                    TiltOffset = CLI.TiltOffset,
                                                                    MinNTilts = CLI.MinNTilts
                                                                });

                        if (Rows.Count == 0)
                        {
                            Console.Error.WriteLine($"No images left for {Path.GetFileName(mdocPath)} after removing tilts based on selection status, max tilt angle and masked fraction criteria");
                            return;
                        }

                        TiltSeriesImport.WriteTomostar(OutputPath, Rows, CLI.DontInvert);
                        
                        lock (MdocPaths)
                        {
                            TomostarPaths.Add(OutputPath, mdocPath);

                            List<string> SortedTomostarPaths = TomostarPaths.Keys.ToList();
                            SortedTomostarPaths.Sort((a, b) => MdocPaths.IndexOf(TomostarPaths[a]).CompareTo(MdocPaths.IndexOf(TomostarPaths[b])));
                            
                            WriteMiniJson(Path.Combine(CLI.OutputPath, "processed_items.json"), SortedTomostarPaths.Select(p => new TiltSeries(p)));
                        }
                    }
                    catch (Exception exc)
                    {
                        lock (MdocPaths)
                        {
                            CommandLineParserHelper.SetErrorExitCode();
                            NFailed++;
                            Console.Error.WriteLine($"Failed to parse {Path.GetFileName(mdocPath)}: {exc.Message}");
                            
                            if (File.Exists(OutputPath))
                                FailedTomostarPaths.Add(OutputPath, mdocPath);

                            List<string> SortedTomostarPaths = TomostarPaths.Keys.ToList();
                            SortedTomostarPaths.Sort((a, b) => MdocPaths.IndexOf(TomostarPaths[a]).CompareTo(MdocPaths.IndexOf(TomostarPaths[b])));

                            try
                            {
                                WriteMiniJson(Path.Combine(CLI.OutputPath, "failed_items.json"), FailedTomostarPaths.Select(kvp => new TiltSeries(kvp.Key)));
                            }
                            catch (Exception exc2)
                            {
                                Console.Error.WriteLine($"Failed to write failed_items.json: {exc2.Message}");
                            }
                        }
                    }
                    finally
                    {
                        lock (MdocPaths)
                        {
                            NDone++;
                            string failedString = NFailed > 0 ? $", {NFailed} failed" : "";
                            VirtualConsole.ClearLastLine();
                            Console.Write($"{NDone}/{MdocPaths.Count}{failedString}");
                        }
                    }
                });

                Console.WriteLine();
                Console.WriteLine($"Successfully parsed {NDone} MDOC files, {NFailed} failed");
            }

            #endregion
        }
    }
}
