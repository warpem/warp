using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Warp.Tools
{
    /// <summary>
    /// Thread-safe pool of arrays keyed by length, shared by the whole process. Rented arrays are not tracked; an array
    /// that is never returned is collected like any other. Retention is bounded so idle arrays never cause an
    /// out-of-memory error, see <see cref="ArrayStore{T}"/>.
    /// </summary>
    public static class ArrayPool<T>
    {
        static readonly ArrayStore<T> Shared = new(RetentionBudget.Shared);

        /// <summary>Rents an array of exactly <paramref name="size"/> elements, allocating one if none is pooled.</summary>
        public static T[] Rent(int size) => Shared.Rent(size);

        /// <summary>Rents <paramref name="count"/> arrays of exactly <paramref name="size"/> elements.</summary>
        public static T[][] RentMultiple(int size, int count) => Shared.RentMultiple(size, count);

        /// <summary>
        /// Returns an array to the pool. With <paramref name="clearArray"/>, arrays of primitive types are zeroed first.
        /// The array must not be used afterwards, and must not be returned twice.
        /// </summary>
        public static void Return(T[] array, bool clearArray = true) => Shared.Return(array, clearArray);

        /// <summary>Returns each of <paramref name="arrays"/> to the pool.</summary>
        public static void ReturnMultiple(T[][] arrays, bool clearArray = true)
        {
            if (arrays == null)
                return;

            foreach (var array in arrays)
                Shared.Return(array, clearArray);
        }
    }

    /// <summary>
    /// The number of bytes of idle arrays that pools may keep alive, shared by the pools of all element types.
    /// </summary>
    public sealed class RetentionBudget
    {
        /// <summary>
        /// The share of the memory available to the garbage collector (the container's limit where there is one) that
        /// idle pooled arrays may keep alive.
        /// </summary>
        const long SharedFraction = 8;

        public static readonly RetentionBudget Shared = new(GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / SharedFraction);

        public readonly long Bytes;
        long _used;

        public RetentionBudget(long bytes) => Bytes = bytes;

        public long Used => Volatile.Read(ref _used);

        public bool TryTake(long bytes)
        {
            if (Interlocked.Add(ref _used, bytes) <= Bytes)
                return true;

            Interlocked.Add(ref _used, -bytes);
            return false;
        }

        public void Release(long bytes) => Interlocked.Add(ref _used, -bytes);
    }

    /// <summary>
    /// Arrays returned while the budget allows are held strongly and reused for certain. The rest are held through weak
    /// handles: they are reused if no full garbage collection has happened since, and otherwise collected, including by
    /// the full collection the runtime makes before it gives up with an out-of-memory error. A strongly held array that
    /// stays idle across a full collection becomes weakly held, so the budget goes to the lengths in current use.
    /// </summary>
    public sealed class ArrayStore<T>
    {
        static readonly long ElementBytes = Unsafe.SizeOf<T>();

        sealed class Bucket
        {
            /// <summary>Strongly held arrays, last returned at the end, with the full-collection count when returned.</summary>
            public readonly List<(T[] Array, int Gen2)> Strong = new();

            /// <summary>Weak handles to arrays, last returned at the end.</summary>
            public readonly List<GCHandle> Weak = new();
        }

        readonly RetentionBudget _budget;
        readonly ConcurrentDictionary<int, Bucket> _buckets = new();
        int _demotedAtGen2;

        public ArrayStore(RetentionBudget budget)
        {
            _budget = budget;
            _demotedAtGen2 = GC.CollectionCount(2);
        }

        public T[] Rent(int size)
        {
            if (size < 0)
                throw new ArgumentOutOfRangeException(nameof(size), "Size cannot be negative.");
            if (size == 0)
                return [];

            DemoteAfterFullCollection();
            var bucket = _buckets.GetOrAdd(size, _ => new Bucket());
            lock (bucket)
                return Take(bucket, size) ?? new T[size];
        }

        public T[][] RentMultiple(int size, int count)
        {
            if (size < 0)
                throw new ArgumentOutOfRangeException(nameof(size), "Size cannot be negative.");
            if (count < 0)
                throw new ArgumentOutOfRangeException(nameof(count), "Count cannot be negative.");

            var results = new T[count][];
            if (size == 0)
            {
                for (int i = 0; i < count; i++)
                    results[i] = [];
                return results;
            }
            if (count == 0)
                return results;

            DemoteAfterFullCollection();
            var bucket = _buckets.GetOrAdd(size, _ => new Bucket());
            lock (bucket)
                for (int i = 0; i < count; i++)
                    results[i] = Take(bucket, size) ?? new T[size];

            return results;
        }

        public void Return(T[] array, bool clearArray)
        {
            if (array == null || array.Length == 0)
                return;

            if (clearArray && typeof(T).IsPrimitive)
                Array.Clear(array);

            DemoteAfterFullCollection();
            var bucket = _buckets.GetOrAdd(array.Length, _ => new Bucket());
            lock (bucket)
            {
                if (_budget.TryTake(array.Length * ElementBytes))
                    bucket.Strong.Add((array, GC.CollectionCount(2)));
                else
                    bucket.Weak.Add(GCHandle.Alloc(array, GCHandleType.Weak));
            }
        }

        /// <summary>The number of pooled arrays of <paramref name="size"/> elements that are held strongly.</summary>
        public int StronglyHeld(int size)
        {
            if (!_buckets.TryGetValue(size, out var bucket))
                return 0;
            lock (bucket)
                return bucket.Strong.Count;
        }

        T[] Take(Bucket bucket, int size)
        {
            if (bucket.Strong.Count > 0)
            {
                var array = bucket.Strong[^1].Array;
                bucket.Strong.RemoveAt(bucket.Strong.Count - 1);
                _budget.Release(size * ElementBytes);
                return array;
            }

            while (bucket.Weak.Count > 0)
            {
                var handle = bucket.Weak[^1];
                bucket.Weak.RemoveAt(bucket.Weak.Count - 1);
                var array = (T[])handle.Target;
                handle.Free();
                if (array != null)
                    return array;
            }

            return null;
        }

        /// <summary>
        /// Once per full collection: weakly holds the strongly held arrays that were idle through it, and frees the
        /// handles of collected arrays.
        /// </summary>
        void DemoteAfterFullCollection()
        {
            int gen2 = GC.CollectionCount(2);
            int demoted = Volatile.Read(ref _demotedAtGen2);
            if (gen2 == demoted || Interlocked.CompareExchange(ref _demotedAtGen2, gen2, demoted) != demoted)
                return;

            foreach (var (size, bucket) in _buckets)
                lock (bucket)
                {
                    bucket.Weak.RemoveAll(handle =>
                    {
                        if (handle.Target != null)
                            return false;
                        handle.Free();
                        return true;
                    });

                    int kept = 0;
                    foreach (var entry in bucket.Strong)
                        if (entry.Gen2 < gen2)
                        {
                            bucket.Weak.Add(GCHandle.Alloc(entry.Array, GCHandleType.Weak));
                            _budget.Release(size * ElementBytes);
                        }
                        else
                            bucket.Strong[kept++] = entry;
                    bucket.Strong.RemoveRange(kept, bucket.Strong.Count - kept);
                }
        }
    }
}
