using System.Collections.Generic;
using CommandLine;

namespace WarpWorker2
{
    class OptionsCLI
    {
        [Option('d', "device", Required = true, HelpText = "GPU ID used for processing")]
        public int Device { get; set; }

        [Option('q', "queue-dir", Required = true, HelpText = "Path to the shared queue directory")]
        public string QueueDir { get; set; }

        [Option("log-dir", HelpText = "Directory for per-item processing logs (<task_id>.log). Defaults to <queue-dir>/logs")]
        public string LogDir { get; set; }

        [Option("stages", HelpText = "Space-separated stages this worker may claim; empty = any")]
        public IEnumerable<string> Stages { get; set; }

        [Option("worker-id", HelpText = "Explicit worker id; if empty, derived from PID and device")]
        public string WorkerId { get; set; }

        [Option('s', "silent", HelpText = "Suppress stdout")]
        public bool Silent { get; set; }

        [Option("mock", HelpText = "Mock mode: run MockCommand handlers instead of real GPU work")]
        public bool Mock { get; set; }

        [Option("mock-delay-ms", Default = -1, HelpText = "Mock-only delay per processing command in milliseconds; 0 is fast, -1 preserves legacy CTF/motion delays")]
        public int MockDelayMs { get; set; } = -1;

        [Option("mock-fail-command", HelpText = "Mock-only deterministic failure injection: exact command name")]
        public string MockFailCommand { get; set; }

        [Option("mock-fail-path", HelpText = "Mock-only failure injection: path substring; can be combined with --mock-fail-command")]
        public string MockFailPath { get; set; }

        [Option("mock-skip-command", HelpText = "Mock-only: this command succeeds without doing anything, as a worker that leaves no output")]
        public string MockSkipCommand { get; set; }

        [Option("mock-skip-path", HelpText = "Mock-only: skips only commands naming a path with this substring; can be combined with --mock-skip-command")]
        public string MockSkipPath { get; set; }

        [Option("mock-hold-file", HelpText = "Mock-only: commands that pause (training at each progress report) wait while this file exists")]
        public string MockHoldFile { get; set; }

        [Option("debug", HelpText = "Debug output; do not exit on heartbeat stall")]
        public bool Debug { get; set; }

        [Option("persistent", HelpText = "Don't exit when the queue is empty; keep polling for new tasks. " +
                                         "For online processing or externally managed worker pools (e.g. Relay), where " +
                                         "the queue is transiently empty but more work will arrive. The worker still " +
                                         "exits on SIGTERM or when the manager's heartbeat goes stale.")]
        public bool Persistent { get; set; }

        [Option("debug_attach", HelpText = "Attach a debugger to this worker")]
        public bool DebugAttach { get; set; }
    }
}
