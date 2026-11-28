using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;

namespace Warp.Workers.Queue
{
    /// <summary>
    /// A marker in the queue directory saying one worker process holds a host's GPU for an exclusive task.
    /// Other workers on that GPU check it before claiming and wait, releasing the memory they hold (see
    /// <see cref="MarkBusy"/>, which the holder waits on); a marker whose process has exited is cleared, so a crashed
    /// worker cannot block its GPU.
    /// </summary>
    public sealed class DeviceLock : IDisposable
    {
        readonly string _path;

        DeviceLock(string path) { _path = path; }

        static string PathFor(QueueLayout layout, string host, string gpu) => Path.Combine(layout.Exclusive, $"{host}-gpu{gpu}");

        /// <summary>
        /// Names this process's CUDA device <paramref name="device"/> as every process on the host does. Each Slurm job numbers
        /// its GPUs from 0, so device 0 of two jobs on one node can be two GPUs; Slurm lists the node's own indices, and outside
        /// Slurm CUDA_VISIBLE_DEVICES holds each visible device's index on the host or its UUID.
        /// </summary>
        /// <param name="environment">Reads the variables that name the GPU; the process's own by default.</param>
        public static string HostGpu(int device, Func<string, string> environment = null)
        {
            environment ??= Environment.GetEnvironmentVariable;
            string[] Entries(string variable) =>
                environment(variable)?.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries) ?? [];

            // sbatch can pass the submitter's SLURM_* variables on to the job, so a step list that is not among the job's own
            // GPUs came from wherever the job was submitted and names none of this job's devices.
            string[] job = Entries("SLURM_JOB_GPUS"), step = Entries("SLURM_STEP_GPUS");
            string[] slurm = step.Length > 0 && (job.Length == 0 || step.All(job.Contains)) ? step : job;

            foreach (string[] entries in new[] { slurm, Entries("CUDA_VISIBLE_DEVICES") })
                if (device >= 0 && device < entries.Length)
                    return Regex.Replace(entries[device], "[^A-Za-z0-9._-]", "_");
            return device.ToString();
        }

        /// <param name="gpu">The GPU's name on <paramref name="host"/>, from <see cref="HostGpu"/>.</param>
        public static DeviceLock Acquire(QueueLayout layout, string host, string gpu, int processId)
        {
            Directory.CreateDirectory(layout.Exclusive);
            string path = PathFor(layout, host, gpu);
            File.WriteAllText(path + ".writing", processId.ToString());
            File.Move(path + ".writing", path, true);
            return new DeviceLock(path);
        }

        /// <summary>True while another live process on this host holds the GPU.</summary>
        public static bool IsHeldByOther(QueueLayout layout, string host, string gpu, int processId)
        {
            string path = PathFor(layout, host, gpu);
            int holder;
            try { holder = int.Parse(File.ReadAllText(path).Trim()); }
            catch (Exception e) when (e is IOException or FormatException or UnauthorizedAccessException) { return false; }
            if (holder == processId) return false;
            if (host == Environment.MachineName && !IsAlive(holder))
            {
                try { File.Delete(path); } catch (IOException) { }
                return false;
            }
            return true;
        }

        // A process that may hold memory on the GPU (models, a stack, libtorch's cache) has a marker beside the lock.
        static string BusyPrefix(string host, string gpu) => $"{host}-gpu{gpu}.busy.";

        /// <summary>Marks the process as holding memory on the GPU until <see cref="ClearBusy"/>, for an exclusive task to wait on.</summary>
        public static void MarkBusy(QueueLayout layout, string host, string gpu, int processId)
        {
            Directory.CreateDirectory(layout.Exclusive);
            File.WriteAllText(Path.Combine(layout.Exclusive, BusyPrefix(host, gpu) + processId), "");
        }

        public static void ClearBusy(QueueLayout layout, string host, string gpu, int processId)
        {
            try { File.Delete(Path.Combine(layout.Exclusive, BusyPrefix(host, gpu) + processId)); }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        }

        /// <summary>
        /// Waits until no other live process on the host's GPU is marked busy: they finish their task, see the lock and
        /// release their memory. False after <paramref name="timeout"/>, so a stuck neighbour delays the task but does not
        /// block it. Markers of exited processes are cleared.
        /// </summary>
        public static bool WaitForOthers(QueueLayout layout, string host, string gpu, int processId, TimeSpan timeout)
        {
            string prefix = BusyPrefix(host, gpu);
            var timer = Stopwatch.StartNew();
            while (true)
            {
                bool busy = false;
                try
                {
                    foreach (string marker in Directory.GetFiles(layout.Exclusive, prefix + "*"))
                    {
                        if (!int.TryParse(Path.GetFileName(marker).AsSpan(prefix.Length), out int holder) || holder == processId) continue;
                        if (host == Environment.MachineName && !IsAlive(holder)) { try { File.Delete(marker); } catch (IOException) { } }
                        else busy = true;
                    }
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException) { busy = true; } // unreadable for now
                if (!busy) return true;
                if (timer.Elapsed >= timeout) return false;
                System.Threading.Thread.Sleep(500);
            }
        }

        static bool IsAlive(int processId)
        {
            try { using var process = Process.GetProcessById(processId); return !process.HasExited; }
            catch (ArgumentException) { return false; }
            catch (InvalidOperationException) { return false; }
        }

        public void Dispose()
        {
            try { File.Delete(_path); } catch (IOException) { }
        }
    }
}
