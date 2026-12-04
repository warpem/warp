using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using ZLinq;

namespace Warp.Tools.Async
{
    /// <summary>
    /// FIFO rotating pool for memory-constrained scenarios.
    /// Keeps limited number of items in memory, rotates on FIFO basis.
    /// A background preloader loads the next items, so rotation never waits for a load.
    /// Items are used only inside <see cref="WithItem"/>; rotation waits for those uses to end before disposing an item.
    ///
    /// IMPORTANT: LoadFunc must call GPU.SetDevice() if it performs GPU operations,
    /// as the preloader thread defaults to GPU 0.
    /// </summary>
    public class RotatingPool<TItem, TMetadata> : IDisposable
        where TItem : IDisposable
    {
        public delegate TItem LoadFunc(TMetadata metadata, CancellationToken ct);

        private class PoolEntry
        {
            public int MetadataIndex { get; set; }
            public TItem Item { get; set; }
        }

        private readonly List<TMetadata> allMetadata;
        private readonly int maxLoaded; // Desired maximum
        private readonly LoadFunc loadFunction;
        private readonly int gpuDevice;

        private readonly PoolEntry[] loadedPool;
        private readonly Queue<int> loadOrder; // FIFO queue of pool slot indices
        private readonly object poolLock = new object();
        // Readers hold it while they use an item; replacing or disposing items takes it for writing.
        private readonly ReaderWriterLockSlim itemLock = new ReaderWriterLockSlim();
        private bool disposed;
        private readonly Random rand = new Random(123);

        private int currentLoadedCount; // Actual current pool size (can grow to maxLoaded)

        // Background preloader
        private readonly BoundedQueue<PoolEntry> preloadedQueue;
        private readonly HashSet<int> preloadingIndices = new HashSet<int>(); // Track what's currently being preloaded
        private readonly CancellationTokenSource preloaderCancellation;
        private readonly System.Threading.Tasks.Task preloaderTask;

        /// <summary>
        /// Creates rotating pool with background preloading
        /// </summary>
        /// <param name="allMetadata">Complete list of all items' metadata</param>
        /// <param name="maxLoaded">Maximum items to keep in memory</param>
        /// <param name="loadFunction">Function to load item from metadata. Must handle GPU.SetDevice() if needed.</param>
        /// <param name="preloadCapacity">Number of items to keep preloaded (usually 2)</param>
        /// <param name="gpuDevice">GPU device ID for loader thread. -1 to not set device.</param>
        public RotatingPool(
            List<TMetadata> allMetadata,
            int maxLoaded,
            LoadFunc loadFunction,
            int preloadCapacity = 2,
            int gpuDevice = -1)
        {
            this.allMetadata = allMetadata;
            this.maxLoaded = maxLoaded; // Store desired max (don't cap)
            this.loadFunction = loadFunction;
            this.gpuDevice = gpuDevice;

            this.loadedPool = new PoolEntry[maxLoaded]; // Size array to desired max
            this.loadOrder = new Queue<int>();

            // Load initial pool (only what's available)
            this.currentLoadedCount = Math.Min(maxLoaded, allMetadata.Count);
            Console.Write($"Loading initial pool ({this.currentLoadedCount} items)");
            for (int i = 0; i < this.currentLoadedCount; i++)
            {
                loadedPool[i] = new PoolEntry
                {
                    MetadataIndex = i,
                    Item = loadFunction(allMetadata[i], CancellationToken.None)
                };
                loadOrder.Enqueue(i);

                // Show progress
                if ((i + 1) % Math.Max(1, this.currentLoadedCount / 10) == 0 || i == this.currentLoadedCount - 1)
                    Console.Write($".");
            }
            Console.WriteLine($" Done.");

            // Start background preloader
            preloadedQueue = new BoundedQueue<PoolEntry>(preloadCapacity);
            preloaderCancellation = new CancellationTokenSource();
            preloaderTask = System.Threading.Tasks.Task.Run(() => PreloaderThread());
        }

        /// <summary>
        /// Runs <paramref name="use"/> on the item at a pool index (0 to LoadedCount-1); the item is not rotated out
        /// or disposed until <paramref name="use"/> returns. Several threads may use items at once.
        /// </summary>
        public void WithItem(int poolIndex, Action<TItem> use)
        {
            itemLock.EnterReadLock();
            try
            {
                TItem item;
                lock (poolLock)
                {
                    if (poolIndex < 0 || poolIndex >= currentLoadedCount)
                        throw new ArgumentException($"Pool index {poolIndex} out of range [0, {currentLoadedCount})");

                    item = loadedPool[poolIndex].Item;
                }

                use(item);
            }
            finally
            {
                itemLock.ExitReadLock();
            }
        }

        /// <summary>
        /// Gets metadata index for a pool slot
        /// </summary>
        public int GetMetadataIndex(int poolIndex)
        {
            lock (poolLock)
            {
                if (poolIndex < 0 || poolIndex >= currentLoadedCount)
                    throw new ArgumentException($"Pool index {poolIndex} out of range [0, {currentLoadedCount})");

                return loadedPool[poolIndex].MetadataIndex;
            }
        }

        /// <summary>
        /// Rotates the oldest item out, replacing it with a preloaded item, once no <see cref="WithItem"/> use is running.
        /// If no preloaded item is ready, skips rotation to keep processing going. Returns whether it rotated.
        /// </summary>
        public bool RotateOldest()
        {
            // If pool covers all items, no need to rotate
            if (allMetadata.Count <= currentLoadedCount)
                return false;

            // Try non-blocking get of preloaded item
            if (!preloadedQueue.TryDequeue(out PoolEntry newEntry))
            {
                // No preloaded item ready, skip rotation to avoid blocking
                return false;
            }

            itemLock.EnterWriteLock();
            try
            {
                lock (poolLock)
                {
                    // Remove from preloading set now that we've dequeued it
                    preloadingIndices.Remove(newEntry.MetadataIndex);

                    // Get oldest slot
                    int oldestSlot = loadOrder.Dequeue();
                    PoolEntry oldEntry = loadedPool[oldestSlot];

                    // Dispose old item
                    oldEntry.Item?.Dispose();

                    // Instant swap with preloaded
                    loadedPool[oldestSlot] = newEntry;

                    // Re-enqueue as newest
                    loadOrder.Enqueue(oldestSlot);
                }
            }
            finally
            {
                itemLock.ExitWriteLock();
            }

            return true;
        }

        /// <summary>
        /// Gets current size of loaded pool
        /// </summary>
        public int LoadedCount => currentLoadedCount;

        /// <summary>
        /// Gets total number of items in dataset
        /// </summary>
        public int TotalCount => allMetadata.Count;

        /// <summary>
        /// Adds new metadata to the pool (for dynamic expansion during online mode).
        /// If pool is below max capacity, immediately loads and adds to pool.
        /// Thread-safe.
        /// </summary>
        public void AddMetadata(TMetadata metadata)
        {
            lock (poolLock)
            {
                allMetadata.Add(metadata);

                // Expand pool if we have room and this is a new item beyond current pool
                if (currentLoadedCount < maxLoaded && allMetadata.Count > currentLoadedCount)
                {
                    int newIndex = currentLoadedCount;
                    loadedPool[newIndex] = new PoolEntry
                    {
                        MetadataIndex = allMetadata.Count - 1, // Index of the newly added metadata
                        Item = loadFunction(metadata, CancellationToken.None)
                    };
                    loadOrder.Enqueue(newIndex);
                    currentLoadedCount++;

                    Console.WriteLine($"\nExpanded pool to {currentLoadedCount} loaded items");
                }
            }
        }

        private void PreloaderThread()
        {
            try
            {
                // Set GPU device for this thread if specified
                if (gpuDevice >= 0)
                    GPU.SetDevice(gpuDevice);

                while (!preloaderCancellation.Token.IsCancellationRequested)
                {
                    // Select random unloaded item
                    int metadataIndex = SelectRandomUnloadedItem();
                    if (metadataIndex < 0)
                    {
                        // All items are loaded, wait a bit
                        Thread.Sleep(100);
                        continue;
                    }

                    // Load item
                    TItem item = loadFunction(allMetadata[metadataIndex], preloaderCancellation.Token);

                    var entry = new PoolEntry
                    {
                        MetadataIndex = metadataIndex,
                        Item = item
                    };

                    // Add to preloading set before enqueueing
                    lock (poolLock)
                    {
                        preloadingIndices.Add(metadataIndex);
                    }

                    // This blocks if preload queue is full
                    try
                    {
                        preloadedQueue.Enqueue(entry, preloaderCancellation.Token);
                    }
                    catch
                    {
                        lock (poolLock)
                        {
                            preloadingIndices.Remove(metadataIndex);
                        }
                        entry.Item?.Dispose();
                        throw;
                    }
                }
            }
            catch (OperationCanceledException)
            {
                // Expected during shutdown
            }
            finally
            {
                preloadedQueue.CompleteAdding();
            }
        }

        private int SelectRandomUnloadedItem()
        {
            lock (poolLock)
            {
                // Get set of currently loaded indices (only from active pool slots)
                var loadedIndices = new HashSet<int>();
                for (int i = 0; i < currentLoadedCount; i++)
                {
                    loadedIndices.Add(loadedPool[i].MetadataIndex);
                }

                // Find available indices (not loaded and not currently being preloaded)
                var availableIndices = new List<int>();
                for (int i = 0; i < allMetadata.Count; i++)
                {
                    if (!loadedIndices.Contains(i) && !preloadingIndices.Contains(i))
                        availableIndices.Add(i);
                }

                if (availableIndices.Count == 0)
                    return -1;

                return availableIndices[rand.Next(availableIndices.Count)];
            }
        }

        /// <summary>Stops the preloader, waiting for a load in progress, and disposes every item: loaded, preloaded or in hand.</summary>
        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;

            preloaderCancellation.Cancel();

            try
            {
                preloaderTask.Wait();
            }
            catch (AggregateException) { }

            while (preloadedQueue.TryDequeue(out PoolEntry preloaded))
                preloaded.Item?.Dispose();

            preloaderCancellation.Dispose();
            preloadedQueue.Dispose();

            itemLock.EnterWriteLock();
            try
            {
                for (int i = 0; i < currentLoadedCount; i++)
                {
                    loadedPool[i]?.Item?.Dispose();
                }
            }
            finally
            {
                itemLock.ExitWriteLock();
            }

            itemLock.Dispose();
        }
    }
}
