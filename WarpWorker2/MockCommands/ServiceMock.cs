using System;
using System.IO;
using System.Threading.Tasks;
using Warp.Tools;

namespace WarpWorker2;

static partial class WorkerProcess
{
    /// <summary>
    /// Mock-only, for tests: a command that leaves a failed background write behind and then fails, as particle export
    /// does when writing its list fails while the stack is still being written.
    /// </summary>
    [MockCommand("MockFailInBackground")]
    static void MockFailInBackground(NamedSerializableObject command)
    {
        GlobalTasks.Add(Task.Run(() => throw new IOException("[MOCK] The background write failed")));
        throw new InvalidOperationException("[MOCK] The command failed after starting a background write");
    }
}
