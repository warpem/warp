using System;
using System.Runtime.CompilerServices;
using Warp.Tools;
using Xunit;

namespace Warp.Tests;

public class ArrayPoolTests
{
    const int Size = 1000;
    const long ArrayBytes = Size * sizeof(float);

    [Fact]
    public void AReturnedArrayIsRentedAgain()
    {
        var store = new ArrayStore<float>(new RetentionBudget(ArrayBytes));
        var array = store.Rent(Size);
        array[0] = 1;
        store.Return(array, clearArray: true);

        var again = store.Rent(Size);

        Assert.Same(array, again);
        Assert.Equal(0, again[0]);
        Assert.NotSame(array, store.Rent(Size));
    }

    [Fact]
    public void ArraysBeyondTheBudgetAreCollectedAndOnesWithinItAreNot()
    {
        var budget = new RetentionBudget(ArrayBytes);
        var store = new ArrayStore<float>(budget);
        var returned = ReturnNew(store, 3);

        GC.Collect();

        Assert.True(returned[0].TryGetTarget(out _));
        Assert.False(returned[1].TryGetTarget(out _));
        Assert.False(returned[2].TryGetTarget(out _));
        Assert.Equal(ArrayBytes, budget.Used);
    }

    [Fact]
    public void AnArrayIdleThroughAFullCollectionIsHeldWeaklyAndCollectedByTheNext()
    {
        var budget = new RetentionBudget(100 * ArrayBytes);
        var store = new ArrayStore<float>(budget);
        var returned = ReturnNew(store, 1);

        GC.Collect();
        store.Rent(Size + 1);

        Assert.Equal(0, store.StronglyHeld(Size));
        Assert.Equal(0, budget.Used);

        GC.Collect();

        Assert.False(returned[0].TryGetTarget(out _));
        Assert.NotNull(store.Rent(Size));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static WeakReference<float[]>[] ReturnNew(ArrayStore<float> store, int count)
    {
        var returned = new WeakReference<float[]>[count];
        for (int i = 0; i < count; i++)
        {
            var array = new float[Size];
            returned[i] = new WeakReference<float[]>(array);
            store.Return(array, clearArray: true);
        }
        return returned;
    }
}
