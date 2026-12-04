using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Warp.Tools.Async;
using Xunit;

namespace Tests;

public sealed class RotatingPoolTests
{
    sealed class Fake : IDisposable
    {
        public readonly int Metadata;
        int disposals;
        public Fake(int metadata) => Metadata = metadata;
        public int Disposals => Volatile.Read(ref disposals);
        public void Dispose() => Interlocked.Increment(ref disposals);
    }

    /// <summary>Loads fakes and keeps every one it made, so a test can count what was disposed.</summary>
    sealed class Loader
    {
        readonly List<Fake> made = new();
        public Func<int, CancellationToken, Fake> Load;

        public Loader(Func<int, CancellationToken, Fake> load = null) =>
            Load = load ?? ((metadata, _) => new Fake(metadata));

        public Fake Make(int metadata, CancellationToken ct)
        {
            Fake fake = Load(metadata, ct);
            lock (made) made.Add(fake);
            return fake;
        }

        public Fake[] Made { get { lock (made) return made.ToArray(); } }
    }

    static List<int> Metadata(int count)
    {
        var list = new List<int>();
        for (int i = 0; i < count; i++) list.Add(i);
        return list;
    }

    static void WaitFor(Func<bool> condition, string what)
    {
        DateTime deadline = DateTime.UtcNow.AddSeconds(10);
        while (!condition())
        {
            if (DateTime.UtcNow > deadline) throw new TimeoutException("Timed out waiting for " + what);
            Thread.Sleep(5);
        }
    }

    [Fact]
    public void RotationWaitsForAnItemInUseBeforeDisposingIt()
    {
        var loader = new Loader();
        using var pool = new RotatingPool<Fake, int>(Metadata(2), 1, loader.Make, preloadCapacity: 1);
        WaitFor(() => loader.Made.Length == 2, "the preloader to load the second item");

        using var holding = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        Fake held = null;
        Task reader = Task.Run(() => pool.WithItem(0, item =>
        {
            held = item;
            holding.Set();
            release.Wait();
            // Still in use: rotation must not have disposed it under this reader.
            Assert.Equal(0, item.Disposals);
        }));
        Assert.True(holding.Wait(TimeSpan.FromSeconds(10)));

        Task<bool> rotation = Task.Run(() => pool.RotateOldest());
        Thread.Sleep(200);
        Assert.False(rotation.IsCompleted);
        Assert.Equal(0, held.Disposals);

        release.Set();
        reader.GetAwaiter().GetResult();
        Assert.True(rotation.GetAwaiter().GetResult());
        Assert.Equal(1, held.Disposals);
        Assert.Equal(1, pool.GetMetadataIndex(0));
    }

    [Fact]
    public void DisposingDisposesLoadedQueuedAndInHandItemsOnce()
    {
        var loader = new Loader();
        var pool = new RotatingPool<Fake, int>(Metadata(4), 1, loader.Make, preloadCapacity: 1);
        // One loaded, one queued, and one loaded by the preloader that waits in hand for queue space.
        WaitFor(() => loader.Made.Length == 3, "the preloader to fill its queue and load one more");
        Thread.Sleep(50);

        pool.Dispose();
        Fake[] made = loader.Made;
        Assert.Equal(3, made.Length);
        foreach (Fake fake in made)
            Assert.Equal(1, fake.Disposals);

        Thread.Sleep(150);
        Assert.Equal(3, loader.Made.Length);
        pool.Dispose();
        foreach (Fake fake in made)
            Assert.Equal(1, fake.Disposals);
    }

    [Fact]
    public void DisposingWaitsForALoadThatIgnoresCancellationAndDisposesItsItem()
    {
        using var loading = new ManualResetEventSlim();
        var loader = new Loader();
        loader.Load = (metadata, ct) =>
        {
            if (metadata == 0) return new Fake(metadata);
            loading.Set();
            Thread.Sleep(1200);
            return new Fake(metadata);
        };
        var pool = new RotatingPool<Fake, int>(Metadata(2), 1, loader.Make, preloadCapacity: 1);
        Assert.True(loading.Wait(TimeSpan.FromSeconds(10)));

        DateTime start = DateTime.UtcNow;
        pool.Dispose();
        Assert.True(DateTime.UtcNow - start > TimeSpan.FromSeconds(0.8));

        Fake[] made = loader.Made;
        Assert.Equal(2, made.Length);
        foreach (Fake fake in made)
            Assert.Equal(1, fake.Disposals);
    }
}
