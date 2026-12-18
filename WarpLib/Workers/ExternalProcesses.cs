using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;

namespace Warp.Workers;

/// <summary>
/// The external tools a worker runs, so that none outlives it. <see cref="EndAll"/> kills each tool's process tree
/// before a worker that ends itself records anything, and lets no new tool start. On Linux, each tool is also started
/// through <c>setpriv --pdeathsig KILL</c> where that works, so the kernel kills it if the worker is killed outright.
/// The kernel sends that signal when the thread that started the tool ends, so tools are started from a thread that
/// lives as long as the worker, such as its main thread.
/// </summary>
public sealed class ExternalProcesses
{
    readonly object sync = new();
    readonly HashSet<Process> running = new();
    bool ending;

    /// <summary>
    /// Starts <paramref name="info"/>, forwards each line of its standard output and error to <paramref name="output"/>,
    /// and waits for it to exit. A nonzero exit code throws an <see cref="ExternalToolException"/> naming the tool as
    /// <paramref name="name"/>, with the tool's last output line that reports an error (or its last line).
    /// </summary>
    public void Run(ProcessStartInfo info, string name, Action<string> output)
    {
        name ??= info.FileName;
        info.RedirectStandardOutput = true;
        info.RedirectStandardError = true;
        WithParentDeathSignal(info);

        using var process = new Process { StartInfo = info };
        var tail = new Queue<string>();
        void Received(string line)
        {
            if (line == null) return;
            output(line);
            lock (tail)
            {
                if (line.Trim().Length > 0) tail.Enqueue(line.Trim());
                if (tail.Count > TailLines) tail.Dequeue();
            }
        }
        process.OutputDataReceived += (_, args) => Received(args.Data);
        process.ErrorDataReceived += (_, args) => Received(args.Data);

        lock (sync)
        {
            if (ending)
                throw new InvalidOperationException($"{name} was not started: the worker is ending.");
            process.Start();
            running.Add(process);
        }
        try
        {
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            process.WaitForExit();
        }
        finally
        {
            lock (sync) running.Remove(process);
        }

        if (process.ExitCode != 0)
        {
            string[] lines;
            lock (tail) lines = tail.ToArray();
            throw new ExternalToolException(name, process.ExitCode, ReportedError(lines));
        }
    }

    const int TailLines = 50;

    /// <summary>The last of <paramref name="lines"/> that reports an error, else the last one; null for none.</summary>
    static string ReportedError(IReadOnlyList<string> lines) =>
        lines.LastOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase) || l.Contains("fatal", StringComparison.OrdinalIgnoreCase)
                                 || l.Contains("abort", StringComparison.OrdinalIgnoreCase))
        ?? lines.LastOrDefault();

    /// <summary>Kills every running tool with its descendants, waits up to <paramref name="timeout"/> for them to exit, and refuses new ones.</summary>
    public void EndAll(TimeSpan timeout)
    {
        Process[] processes;
        lock (sync)
        {
            ending = true;
            processes = running.ToArray();
        }
        foreach (Process process in processes)
            try { process.Kill(entireProcessTree: true); }
            catch (Exception e) when (e is InvalidOperationException or Win32Exception or NotSupportedException or AggregateException) { }

        var clock = Stopwatch.StartNew();
        foreach (Process process in processes)
            try { process.WaitForExit((int)Math.Max(0, (timeout - clock.Elapsed).TotalMilliseconds)); }
            catch (SystemException) { }
    }

    static readonly Lazy<bool> SetprivWorks = new(() =>
    {
        try
        {
            using var probe = Process.Start(new ProcessStartInfo("setpriv") { ArgumentList = { "--pdeathsig", "KILL", "--", "true" }, RedirectStandardError = true });
            probe!.StandardError.ReadToEnd();
            probe.WaitForExit();
            return probe.ExitCode == 0;
        }
        catch (Exception e) when (e is Win32Exception or InvalidOperationException) { return false; }
    });

    /// <summary>
    /// Runs the tool through setpriv, which sets the signal and executes it in place. The tool is resolved first as .NET
    /// would resolve it, because setpriv would otherwise look relative to the tool's working directory.
    /// </summary>
    static void WithParentDeathSignal(ProcessStartInfo info)
    {
        if (!OperatingSystem.IsLinux() || info.UseShellExecute || !SetprivWorks.Value)
            return;
        string executable = Resolve(info.FileName);
        if (info.ArgumentList.Count > 0 || string.IsNullOrEmpty(info.Arguments))
        {
            info.ArgumentList.Insert(0, executable);
            foreach (string argument in new[] { "--", "KILL", "--pdeathsig" })
                info.ArgumentList.Insert(0, argument);
        }
        else
        {
            if (executable.Contains('"'))
                return;
            info.Arguments = $"--pdeathsig KILL -- \"{executable}\" {info.Arguments}";
        }
        info.FileName = "setpriv";
    }

    static string Resolve(string fileName)
    {
        if (Path.IsPathRooted(fileName))
            return fileName;
        var directories = new List<string> { Path.GetDirectoryName(Environment.ProcessPath), Directory.GetCurrentDirectory() };
        directories.AddRange((Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries));
        foreach (string directory in directories)
        {
            if (string.IsNullOrEmpty(directory))
                continue;
            string candidate = Path.GetFullPath(Path.Combine(directory, fileName));
            if (File.Exists(candidate))
                return candidate;
        }
        return fileName;
    }
}

/// <summary>An external tool ran and exited with a nonzero code.</summary>
/// <summary>A tool that exited with a nonzero code; the message adds the error line it printed, when there is one.</summary>
public sealed class ExternalToolException(string name, int exitCode, string reported = null)
    : Exception($"{name} exited with code {exitCode}" + (string.IsNullOrEmpty(reported) ? "" : $": {reported}"))
{
    public int ExitCode { get; } = exitCode;
}
