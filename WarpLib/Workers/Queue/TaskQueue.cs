using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace Warp.Workers.Queue
{
    public readonly struct QueueSummary
    {
        public int Pending { get; init; }
        public int Running { get; init; }
        public int Done { get; init; }
        public int Failed { get; init; }
        public int Poisoned { get; init; }
    }

    /// <summary>What recording a task's outcome came to.</summary>
    public enum Settlement
    {
        /// <summary>The outcome is published and the running/ copy removed.</summary>
        Recorded,
        /// <summary>The outcome is published, but the running/ copy could not be removed: <see cref="TaskQueue.ReturnLeftovers"/>
        /// removes it later.</summary>
        CopyLeft,
        /// <summary>Nothing was published: the claim is gone, because the queue was staged anew for another run or a sweep took
        /// the task back. The worker must stop, its results belong to nobody.</summary>
        Revoked,
    }

    /// <summary>
    /// Filesystem work queue. State transitions are atomic os.rename / File.Move
    /// within one filesystem (spec §11.1). Safe on local disk and well-configured
    /// Lustre/GPFS/NFSv4.
    /// </summary>
    public class TaskQueue
    {
        private readonly QueueLayout _layout;

        public TaskQueue(QueueLayout layout) { _layout = layout; }

        /// <summary>Task ids starting with this are claimed before all others.</summary>
        public const string PriorityPrefix = "0priority-";

        public void Enqueue(TaskItem task)
        {
            if (task.Priority && !task.TaskId.StartsWith(PriorityPrefix, StringComparison.Ordinal))
                task.TaskId = PriorityPrefix + task.TaskId;
            if (string.IsNullOrEmpty(task.CreatedAt))
                task.CreatedAt = DateTime.UtcNow.ToString("o");
            AtomicWrite(Path.Combine(_layout.Pending, task.TaskId + ".json"), task.ToJson());
        }

        /// <summary>
        /// Atomically claim one pending task. Honors allowedStages: tasks whose
        /// stage is not in the set are skipped (left in pending). Returns null if
        /// nothing claimable. Lost races (FileNotFoundException on Move) are
        /// retried on the next candidate.
        /// </summary>
        /// <param name="preferredTaskId">Tried first if it is still pending and no priority task waits: a task this worker
        /// has already started preparing for (see <see cref="PeekOne"/>). Otherwise the order below applies.</param>
        /// <param name="createWorkerFolder">False for a worker, whose folder exists while its claims are valid: once it is
        /// gone (a sweep, or the queue staged anew) nothing is claimed.</param>
        public TaskItem ClaimOne(string workerId, IEnumerable<string> allowedStages = null, string preferredTaskId = null, bool createWorkerFolder = true)
        {
            string wdir = _layout.RunningFor(workerId);
            HashSet<string> allowed = allowedStages == null ? null : new HashSet<string>(allowedStages);

            // A queue folder that cannot be read just now (NFS "Stale file handle") has nothing to claim this time.
            string[] candidates;
            try
            {
                // Checked first: a queue moved away to stage a new run must not get this worker's folder back.
                if (!Directory.Exists(_layout.Pending)) return null;
                if (createWorkerFolder) Directory.CreateDirectory(wdir);
                candidates = Directory.GetFiles(_layout.Pending, "*.json");
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return null; }

            // Claim in random order, NOT sorted. Workers have no knowledge of each
            // other, so a deterministic order (e.g. Ordinal) makes every worker target
            // the same lexicographically-first file: all but one lose the File.Move race
            // and fall through, producing a thundering herd of failed metadata ops on the
            // same inodes — worst exactly at startup when pending/ is largest. Sampling a
            // random permutation spreads concurrent workers across the pending set with no
            // coordination, approximating load balancing. On a lost race we simply advance
            // to the next random candidate. Processing order is irrelevant here; the
            // processed/failed snapshots are re-sorted canonically before they are written.
            for (int i = candidates.Length - 1; i > 0; i--)
            {
                int j = System.Random.Shared.Next(i + 1);
                (candidates[i], candidates[j]) = (candidates[j], candidates[i]);
            }
            // Priority tasks go first; the shuffle above still spreads workers within each group.
            int priorityCount = 0;
            for (int i = 0; i < candidates.Length; i++)
                if (Path.GetFileName(candidates[i]).StartsWith(PriorityPrefix, StringComparison.Ordinal))
                    (candidates[priorityCount], candidates[i]) = (candidates[i], candidates[priorityCount++]);
            // A preferred task was itself picked at random, so preferring it keeps workers spread.
            if (!string.IsNullOrEmpty(preferredTaskId))
            {
                int preferred = Array.FindIndex(candidates, c => Path.GetFileNameWithoutExtension(c) == preferredTaskId);
                if (preferred > 0 && (priorityCount == 0 || preferred < priorityCount))
                    (candidates[0], candidates[preferred]) = (candidates[preferred], candidates[0]);
            }

            foreach (string src in candidates)
            {
                if (allowed != null)
                {
                    string stage;
                    // Raced, unreadable for the moment, or malformed: a worker that may claim any stage deals with it.
                    try { stage = TaskItem.FromJson(File.ReadAllText(src)).Stage ?? ""; }
                    catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException) { continue; }
                    if (!allowed.Contains(stage))
                        continue;
                }

                string dst = Path.Combine(wdir, Path.GetFileName(src));
                try { File.Move(src, dst); }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    // Lost the race (or the folder went away), or an error after all: an NFS rename whose reply was lost
                    // reports failure for a move that happened. Only a file now in our folder is ours.
                    if (e is FileNotFoundException or DirectoryNotFoundException || !File.Exists(dst) || File.Exists(src)) continue;
                }

                // From here the task is in this worker's folder, which no sweep recovers while the worker lives: it must
                // come back to the caller, go back to pending/, or be poisoned, never be left there.
                for (int attempt = 0; ; attempt++)
                {
                    try { return ReadTask(dst); }
                    catch (JsonException e)
                    {
                        MoveOrphan(dst, Unreadable(dst, e), poison: true);
                        break;
                    }
                    catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                    {
                        if (attempt < 3) { System.Threading.Thread.Sleep(200); continue; }
                        File.Move(dst, src); // still failing: give it back; if even that fails the worker exits and is swept
                        break;
                    }
                }
            }
            return null;
        }

        /// <summary>
        /// A pending task as ClaimOne would pick one (priority first, otherwise at random), read without claiming it,
        /// or null. Another worker may claim it at any time.
        /// </summary>
        public TaskItem PeekOne(IEnumerable<string> allowedStages = null)
        {
            if (!Directory.Exists(_layout.Pending)) return null;
            HashSet<string> allowed = allowedStages == null ? null : new HashSet<string>(allowedStages);
            string[] candidates = Directory.GetFiles(_layout.Pending, "*.json");
            System.Random.Shared.Shuffle(candidates);
            for (int i = 0, front = 0; i < candidates.Length; i++)
                if (Path.GetFileName(candidates[i]).StartsWith(PriorityPrefix, StringComparison.Ordinal))
                    (candidates[front], candidates[i]) = (candidates[i], candidates[front++]);
            foreach (string path in candidates)
            {
                TaskItem task;
                // Claimed or withdrawn meanwhile, or unreadable: a peek skips it, ClaimOne deals with bad files.
                try { task = TaskItem.FromJson(File.ReadAllText(path)); }
                catch (Exception) { continue; }
                if (task != null && (allowed == null || allowed.Contains(task.Stage ?? ""))) return task;
            }
            return null;
        }

        /// <summary>
        /// Take back a task no worker has claimed. Claiming and withdrawing both rename the pending
        /// file, so exactly one side wins; false means a worker already has the task (or it is unknown).
        /// </summary>
        public bool TryWithdraw(string taskId)
        {
            string src = Path.Combine(_layout.Pending, taskId + ".json");
            // Unique: a held file whose delete failed must not make the next withdrawal of the same id fail.
            string held = src + ".withdrawn." + Guid.NewGuid().ToString("N");
            // The held name is this call's own, so a held file proves the rename happened even when it reported an error (a
            // lost NFS reply, or a retried rename that no longer finds its source).
            try { File.Move(src, held); }
            catch (FileNotFoundException) when (!File.Exists(held)) { return false; }
            catch (DirectoryNotFoundException) { return false; }
            catch (IOException) when (File.Exists(held)) { }
            // Withdrawn once renamed: nobody can claim a .withdrawn file, and staging the next run removes it.
            try { File.Delete(held); } catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
            return true;
        }

        /// <summary>Publishes the task's done/ record if this worker still holds its claim; see <see cref="Settlement"/>. Throws when
        /// the record cannot be written.</summary>
        public Settlement MarkDone(string workerId, TaskItem task, object result)
        {
            task.Result = result;
            return Publish(workerId, task, _layout.Done);
        }

        /// <summary>As <see cref="MarkDone"/>, into failed/.</summary>
        public Settlement MarkFailed(string workerId, TaskItem task, string error, string hostname = null)
        {
            task.Error = error;
            task.FailedOnHost = hostname;
            return Publish(workerId, task, _layout.Failed);
        }

        /// <summary>
        /// Whether running/&lt;<paramref name="workerId"/>&gt;/ still holds the task: false only when the claim is missing twice,
        /// 200 ms apart. An error other than "not found" counts as still claimed, since over NFS a file that exists can briefly
        /// fail to stat.
        /// </summary>
        public bool StillClaimed(string workerId, string taskId) => Present(Path.Combine(_layout.RunningFor(workerId), taskId + ".json"));

        /// <summary>Whether running/&lt;<paramref name="workerId"/>&gt;/ is still there, judged as <see cref="StillClaimed"/>.</summary>
        public bool WorkerFolderPresent(string workerId) => Present(_layout.RunningFor(workerId));

        static bool Present(string path)
        {
            for (int attempt = 0; attempt < 2; attempt++)
            {
                if (attempt > 0) System.Threading.Thread.Sleep(200);
                try { File.GetAttributes(path); return true; }
                catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException) { }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return true; }
            }
            return false;
        }

        // The record is published from a file written beside the claim, after checking the claim is there. Staging a new run
        // moves the old queue away, folder and staged file with it, so the publish then fails instead of reaching the queue
        // that replaced it; a sweep removes the worker's folder, or at least the claim. The record is durable before the
        // claim goes, so a crash in between leaves an extra copy (dropped by the sweep, which sees the record), not a loss.
        Settlement Publish(string workerId, TaskItem task, string outcomeDir)
        {
            string claim = Path.Combine(_layout.RunningFor(workerId), task.TaskId + ".json");
            string dst = Path.Combine(outcomeDir, task.TaskId + ".json");
            string staged = claim + ".outcome." + Environment.ProcessId + "." + Guid.NewGuid().ToString("N");
            try { File.WriteAllText(staged, task.ToJson()); }
            catch (DirectoryNotFoundException) { return Settlement.Revoked; }
            // A folder that cannot be written (quota, permissions) still lets the outcome be published, as before.
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { TryDelete(staged); staged = null; }

            if (!StillClaimed(workerId, task.TaskId)) { TryDelete(staged); return Settlement.Revoked; }
            if (staged == null) AtomicWrite(dst, task.ToJson());
            else
                try { File.Move(staged, dst, overwrite: true); }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    // "Not found" with the record in place is an NFS rename whose reply was lost; with neither file, the staged
                    // one went away with the queue meanwhile.
                    bool notFound = e is FileNotFoundException or DirectoryNotFoundException;
                    if (!notFound || !File.Exists(dst))
                    {
                        if (notFound && !File.Exists(staged)) return Settlement.Revoked;
                        TryDelete(staged);
                        throw;
                    }
                }
            return TryDelete(claim) ? Settlement.Recorded : Settlement.CopyLeft;
        }

        // Once its outcome is published a task is settled, so failing to remove its running/ copy must not report it failed.
        static bool TryDelete(string path)
        {
            try { if (File.Exists(path)) File.Delete(path); return true; }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return false; }
        }

        /// <summary>Whether done/, failed/ or poisoned/ records an outcome for the task.</summary>
        public bool HasOutcome(string taskId) =>
            new[] { _layout.Done, _layout.Failed, _layout.Poisoned }.Any(dir => File.Exists(Path.Combine(dir, taskId + ".json")));

        /// <summary>
        /// Whether the task is somewhere other than running/&lt;<paramref name="workerId"/>&gt;/: it has an outcome on record, is
        /// pending, or another worker has it. A dead worker's copy of such a task is stale (its outcome was published but
        /// the copy not removed) and must not be re-pended beside the task's own.
        /// </summary>
        public bool IsAccountedFor(string taskId, string workerId)
        {
            if (HasOutcome(taskId) || File.Exists(Path.Combine(_layout.Pending, taskId + ".json"))) return true;
            return Directory.Exists(_layout.Running) && Directory.GetDirectories(_layout.Running)
                .Any(dir => Path.GetFileName(dir) != workerId && File.Exists(Path.Combine(dir, taskId + ".json")));
        }

        /// <summary>
        /// For a live worker between tasks, which holds none: drops the running/ copies of tasks that are settled (in
        /// <paramref name="settled"/>, the tasks whose copy this worker failed to remove after publishing their outcome,
        /// or with an outcome on record) and returns any other to pending/, since no sweep recovers a live worker's
        /// folder. Returns how many it handled; throws on I/O errors, for the caller to try again later.
        /// </summary>
        public int ReturnLeftovers(string workerId, ICollection<string> settled)
        {
            string wdir = _layout.RunningFor(workerId);
            if (!Directory.Exists(wdir)) return 0;
            int handled = 0;
            foreach (string f in Directory.GetFiles(wdir, "*.json"))
            {
                string id = Path.GetFileNameWithoutExtension(f), pending = Path.Combine(_layout.Pending, Path.GetFileName(f));
                // A finished task's record can be pruned by its consumer meanwhile, so the worker's own list comes first.
                if (settled.Contains(id) || HasOutcome(id)) File.Delete(f);
                else
                    try { File.Move(f, pending); }
                    catch (FileNotFoundException) { continue; }
                    catch (IOException) when (File.Exists(pending)) { File.Delete(f); } // re-pended by a sweep already
                settled.Remove(id);
                handled++;
            }
            return handled;
        }

        /// <summary>
        /// Remove every task file from running/&lt;workerId&gt;/ and return the task items
        /// with RetryCount already incremented. Does NOT re-enqueue or poison — the caller
        /// decides. Used by Clear() (which discards the return value); the Scheduler sweep uses
        /// <see cref="ReadOrphans"/>, which deletes nothing until each task is safely elsewhere.
        /// </summary>
        public List<TaskItem> RecoverOrphans(string workerId)
        {
            var recovered = new List<TaskItem>();
            foreach (var (path, t) in ReadOrphans(workerId))
            {
                try { File.Delete(path); recovered.Add(t); }
                catch (IOException) { }
            }
            return recovered;
        }

        /// <summary>
        /// The task files in a dead worker's running/&lt;workerId&gt;/, read but left in place: RetryCount counts the
        /// crashed attempt, and CompletedCommands is 0 because nothing records what that attempt finished. A file that
        /// cannot be read this time is skipped, so it stays for the next sweep; one that cannot be parsed comes back with
        /// its Error set, to be poisoned. Finish each with <see cref="MoveOrphan"/>.
        /// </summary>
        public List<(string Path, TaskItem Task)> ReadOrphans(string workerId)
        {
            string wdir = _layout.RunningFor(workerId);
            var orphans = new List<(string, TaskItem)>();
            if (!Directory.Exists(wdir)) return orphans;

            string[] files;
            // Gone, or unreadable over NFS for the moment ("Stale file handle"): the next sweep tries again.
            try { files = Directory.GetFiles(wdir, "*.json"); }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return orphans; }

            foreach (string f in files)
            {
                TaskItem t;
                try { t = ReadTask(f); }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException) { continue; } // raced away, or unreadable for now
                catch (JsonException e) { t = Unreadable(f, e); }
                t.RetryCount++;
                t.CompletedCommands = 0;
                orphans.Add((f, t));
            }
            return orphans;
        }

        /// <summary>Into pending/ or poisoned/ first, then the running copy goes: a failure on the way leaves the task where the
        /// next sweep finds it.</summary>
        public void MoveOrphan(string runningPath, TaskItem task, bool poison)
        {
            if (poison) AtomicWrite(Path.Combine(_layout.Poisoned, task.TaskId + ".json"), task.ToJson());
            else Enqueue(task);
            File.Delete(runningPath);
        }

        static TaskItem ReadTask(string path) => TaskItem.FromJson(File.ReadAllText(path)) ?? throw new JsonException("The file holds no task.");

        // A task file that cannot be parsed is poisoned under this record: re-pended, it would run no commands and pass for done.
        static TaskItem Unreadable(string path, JsonException e) =>
            new() { TaskId = Path.GetFileNameWithoutExtension(path), Error = "The task file cannot be read: " + e.Message };

        /// <summary>
        /// Delete all task files from every queue directory. Call before a new
        /// run to prevent stale done/ or poisoned/ files from matching this run's
        /// task_ids and causing WorkPool.Distribute to return false terminal results
        /// without the workers processing anything.
        /// </summary>
        public void Clear()
        {
            foreach (string dir in new[] {
                _layout.Pending, _layout.Done, _layout.Failed, _layout.Poisoned })
            {
                if (!Directory.Exists(dir)) continue;
                foreach (string f in Directory.GetFiles(dir, "*.json"))
                    try { File.Delete(f); } catch { }
            }
            // running/ subdirs are only created by live workers; any that exist here
            // are orphans from a previous crash. Recover them so they don't block the run.
            if (Directory.Exists(_layout.Running))
                foreach (string wdir in Directory.GetDirectories(_layout.Running))
                    RecoverOrphans(Path.GetFileName(wdir));
        }

        public QueueSummary Summary()
        {
            int Count(string dir) => Directory.Exists(dir) ? Directory.GetFiles(dir, "*.json").Length : 0;
            int running = 0;
            if (Directory.Exists(_layout.Running))
                foreach (string wdir in Directory.GetDirectories(_layout.Running))
                {
                    // A worker folder that cannot be read right now (NFS "Stale file handle", or gone) counts as busy, so
                    // the queue never looks drained because of a failed read; the next summary reads it afresh.
                    try { running += Directory.GetFiles(wdir, "*.json").Length; }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { running++; }
                }

            return new QueueSummary
            {
                Pending = Count(_layout.Pending),
                Running = running,
                Done = Count(_layout.Done),
                Failed = Count(_layout.Failed),
                Poisoned = Count(_layout.Poisoned),
            };
        }

        private static void AtomicWrite(string path, string content)
        {
            // Include a GUID so two threads in the same process writing the same
            // target path never collide on the same tmp file name.
            string tmp = path + ".tmp." + Environment.ProcessId + "." + Guid.NewGuid().ToString("N");
            File.WriteAllText(tmp, content);
            File.Move(tmp, path, overwrite: true);
        }
    }
}
