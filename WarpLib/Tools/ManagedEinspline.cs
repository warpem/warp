using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Warp.Tools
{
    /// <summary>
    /// The interpolating cubic B-spline NativeAcceleration builds for a <see cref="CubicGrid"/> (einspline with natural
    /// boundaries on a uniform grid from margin to 1 − margin per axis), evaluated in managed code where the native
    /// library cannot be loaded. It follows einspline's coefficient solve and evaluation operation by operation in single
    /// precision, including the extrapolation of the end cells beyond the outer nodes.
    /// </summary>
    public sealed class ManagedEinspline
    {
        static readonly float[] Af =
        {
            (float)(-1.0 / 6.0), (float)(3.0 / 6.0), (float)(-3.0 / 6.0), (float)(1.0 / 6.0),
            (float)(3.0 / 6.0), (float)(-6.0 / 6.0), (float)(0.0 / 6.0), (float)(4.0 / 6.0),
            (float)(-3.0 / 6.0), (float)(3.0 / 6.0), (float)(3.0 / 6.0), (float)(1.0 / 6.0),
            (float)(1.0 / 6.0), (float)(0.0 / 6.0), (float)(0.0 / 6.0), (float)(0.0 / 6.0)
        };

        readonly struct Axis
        {
            public readonly int Warp;       // 0 = X, 1 = Y, 2 = Z of the grid's coordinates
            public readonly int Num;        // nodes
            public readonly double Start, DeltaInv;

            public Axis(int warp, int num, float margin)
            {
                Warp = warp;
                Num = num;
                Start = margin;
                double end = 1 - margin;    // computed in single precision, as the native code does
                DeltaInv = 1.0 / ((end - Start) / (num - 1));
            }
        }

        // Ordered as einspline stores them: the slowest axis first, the grid's X last.
        readonly Axis[] Axes;
        readonly int[] CoefStrides;
        readonly float[] Coefs;
        // For splines over two or three axes, the coefficients of four consecutive cells along the slowest axis side by
        // side: RowLanes[4 * o + r] = Coefs[o + r * CoefStrides[0]], so one vector load holds a coefficient of all four.
        readonly float[] RowLanes;

        public ManagedEinspline(float[] values, int3 dims, DimensionSets set, float3 margins)
        {
            Axes = set switch
            {
                DimensionSets.XYZ => new[] { new Axis(2, dims.Z, margins.Z), new Axis(1, dims.Y, margins.Y), new Axis(0, dims.X, margins.X) },
                DimensionSets.XY => new[] { new Axis(1, dims.Y, margins.Y), new Axis(0, dims.X, margins.X) },
                DimensionSets.XZ => new[] { new Axis(2, dims.Z, margins.Z), new Axis(0, dims.X, margins.X) },
                DimensionSets.YZ => new[] { new Axis(2, dims.Z, margins.Z), new Axis(1, dims.Y, margins.Y) },
                DimensionSets.X => new[] { new Axis(0, dims.X, margins.X) },
                DimensionSets.Y => new[] { new Axis(1, dims.Y, margins.Y) },
                DimensionSets.Z => new[] { new Axis(2, dims.Z, margins.Z) },
                _ => throw new ArgumentException("A grid without any dimension larger than 1 has no spline.", nameof(set))
            };

            int n = Axes.Length;
            CoefStrides = new int[n];
            int[] dataStrides = new int[n];
            int coefCount = 1, dataCount = 1;
            for (int a = n - 1; a >= 0; a--)
            {
                CoefStrides[a] = coefCount;
                dataStrides[a] = dataCount;
                coefCount *= Axes[a].Num + 2;
                dataCount *= Axes[a].Num;
            }
            Coefs = new float[coefCount];

            // Solve along each axis in turn, slowest first: the first pass reads the values, later passes work in place
            // on the coefficients. Axes already solved span all their coefficients, axes still to solve only their nodes.
            int[] index = new int[n];
            for (int a = 0; a < n; a++)
            {
                int[] extent = new int[n];
                for (int b = 0; b < n; b++)
                    extent[b] = b == a ? 1 : b < a ? Axes[b].Num + 2 : Axes[b].Num;

                Array.Clear(index);
                while (true)
                {
                    int coefOffset = 0, dataOffset = 0;
                    for (int b = 0; b < n; b++)
                    {
                        coefOffset += index[b] * CoefStrides[b];
                        dataOffset += index[b] * dataStrides[b];
                    }
                    if (a == 0)
                        FindCoefs(Axes[a], values, dataOffset, dataStrides[a], Coefs, coefOffset, CoefStrides[a]);
                    else
                        FindCoefs(Axes[a], Coefs, coefOffset, CoefStrides[a], Coefs, coefOffset, CoefStrides[a]);

                    int d = n - 1;
                    while (d >= 0 && ++index[d] >= extent[d])
                        index[d--] = 0;
                    if (d < 0)
                        break;
                }
            }

            if (n >= 2)
            {
                RowLanes = new float[4 * Coefs.Length];
                for (int o = 0; o < Coefs.Length; o++)
                    for (int r = 0; r < 4 && o + r * CoefStrides[0] < Coefs.Length; r++)
                        RowLanes[4 * o + r] = Coefs[o + r * CoefStrides[0]];
            }
        }

        /// <summary>einspline's find_coefs_1d_s with natural boundaries.</summary>
        static void FindCoefs(Axis axis, float[] data, int dataOffset, int dataStride, float[] coefs, int coefOffset, int coefStride)
        {
            int M = axis.Num;
            float[] bands = new float[4 * (M + 2)];
            float[] boundary =
            {
                (float)(1.0 * axis.DeltaInv * axis.DeltaInv),
                (float)(-2.0 * axis.DeltaInv * axis.DeltaInv),
                (float)(1.0 * axis.DeltaInv * axis.DeltaInv),
                0
            };
            for (int i = 0; i < 4; i++)
            {
                bands[i] = boundary[i];
                bands[4 * (M + 1) + i] = boundary[i];
            }
            float[] basis = { (float)(1.0 / 6.0), (float)(2.0 / 3.0), (float)(1.0 / 6.0) };
            for (int i = 0; i < M; i++)
            {
                for (int j = 0; j < 3; j++)
                    bands[4 * (i + 1) + j] = basis[j];
                bands[4 * (i + 1) + 3] = data[dataOffset + i * dataStride];
            }

            // einspline's solve_deriv_interp_1d_s: the first and last rows carry the boundary conditions.
            bands[1] /= bands[0];
            bands[2] /= bands[0];
            bands[3] /= bands[0];
            bands[0] = 1;
            bands[4 + 1] -= bands[4 + 0] * bands[1];
            bands[4 + 2] -= bands[4 + 0] * bands[2];
            bands[4 + 3] -= bands[4 + 0] * bands[3];
            bands[0] = 0;
            bands[4 + 2] /= bands[4 + 1];
            bands[4 + 3] /= bands[4 + 1];
            bands[4 + 1] = 1;

            for (int row = 2; row < M + 1; row++)
            {
                bands[4 * row + 1] -= bands[4 * row + 0] * bands[4 * (row - 1) + 2];
                bands[4 * row + 3] -= bands[4 * row + 0] * bands[4 * (row - 1) + 3];
                bands[4 * row + 2] /= bands[4 * row + 1];
                bands[4 * row + 3] /= bands[4 * row + 1];
                bands[4 * row + 0] = 0;
                bands[4 * row + 1] = 1;
            }

            bands[4 * (M + 1) + 1] -= bands[4 * (M + 1) + 0] * bands[4 * (M - 1) + 2];
            bands[4 * (M + 1) + 3] -= bands[4 * (M + 1) + 0] * bands[4 * (M - 1) + 3];
            bands[4 * (M + 1) + 2] -= bands[4 * (M + 1) + 1] * bands[4 * M + 2];
            bands[4 * (M + 1) + 3] -= bands[4 * (M + 1) + 1] * bands[4 * M + 3];
            bands[4 * (M + 1) + 3] /= bands[4 * (M + 1) + 2];
            bands[4 * (M + 1) + 2] = 1;

            coefs[coefOffset + (M + 1) * coefStride] = bands[4 * (M + 1) + 3];
            for (int row = M; row > 0; row--)
                coefs[coefOffset + row * coefStride] = bands[4 * row + 3] - bands[4 * row + 2] * coefs[coefOffset + coefStride * (row + 1)];
            coefs[coefOffset] = bands[3] - bands[1] * coefs[coefOffset + coefStride] - bands[2] * coefs[coefOffset + 2 * coefStride];
        }

        /// <summary>einspline's split_fraction: the cell and the position in it, extrapolating the end cells outside.</summary>
        static void Split(Axis axis, float coordinate, out float t, out int i)
        {
            float u = (float)(((double)coordinate - axis.Start) * axis.DeltaInv);
            if (u >= 0 && u < axis.Num - 2)
            {
                float integer = MathF.Truncate(u);
                t = u - integer;
                i = (int)integer;
            }
            else if (u < 0)
            {
                t = u;
                i = 0;
            }
            else
            {
                t = u - axis.Num + 2;
                i = axis.Num - 2;
            }
        }

        static float Coordinate(float3 position, int warpAxis) => warpAxis == 0 ? position.X : warpAxis == 1 ? position.Y : position.Z;

        // Column c of Af across its four rows: lane r of a weight vector is basis function r at t, computed as einspline
        // computes it.
        static readonly Vector128<float> A0 = Vector128.Create(Af[0], Af[4], Af[8], Af[12]), A1 = Vector128.Create(Af[1], Af[5], Af[9], Af[13]),
                                         A2 = Vector128.Create(Af[2], Af[6], Af[10], Af[14]), A3 = Vector128.Create(Af[3], Af[7], Af[11], Af[15]);

        static Vector128<float> WeightLanes(float t)
        {
            float t3 = t * t * t, t2 = t * t;
            return A0 * t3 + A1 * t2 + A2 * t + A3 * 1f;
        }

        Vector128<float> WeightsAlong(int a, float3 position, out int cell)
        {
            Split(Axes[a], Coordinate(position, Axes[a].Warp), out float t, out cell);
            return WeightLanes(t);
        }

        /// <summary>
        /// The four coefficients from <paramref name="o"/> on along the fastest spline axis, weighted and summed as einspline
        /// does; lane r does so from the cell r steps further along the slowest axis. The loads are unchecked: Split keeps
        /// every cell at most Num − 2, so all four cells' coefficients lie inside the arrays.
        /// </summary>
        Vector128<float> RunLanes(int o, Vector128<float> w)
        {
            ref float lanes = ref MemoryMarshal.GetArrayDataReference(RowLanes);
            return Vector128.LoadUnsafe(ref lanes, (nuint)(4 * o)) * w.GetElement(0) + Vector128.LoadUnsafe(ref lanes, (nuint)(4 * (o + 1))) * w.GetElement(1) +
                   Vector128.LoadUnsafe(ref lanes, (nuint)(4 * (o + 2))) * w.GetElement(2) + Vector128.LoadUnsafe(ref lanes, (nuint)(4 * (o + 3))) * w.GetElement(3);
        }

        /// <summary>
        /// The spline's value at a position in the grid's normalized coordinates. The sums follow einspline's
        /// eval_UBspline_*d_s term by term; the four cells along the slowest axis are summed side by side in one vector.
        /// </summary>
        public float Evaluate(float3 position)
        {
            Vector128<float> wx = WeightsAlong(0, position, out int c0);
            if (Axes.Length == 1)
            {
                ReadOnlySpan<float> coefs = Coefs.AsSpan(c0, 4);
                return coefs[0] * wx.GetElement(0) + coefs[1] * wx.GetElement(1) + coefs[2] * wx.GetElement(2) + coefs[3] * wx.GetElement(3);
            }

            Vector128<float> wy = WeightsAlong(1, position, out int c1), rows;
            if (Axes.Length == 2)
                rows = RunLanes(c0 * CoefStrides[0] + c1, wy);
            else
            {
                Vector128<float> wz = WeightsAlong(2, position, out int c2);
                int o = c0 * CoefStrides[0] + c1 * CoefStrides[1] + c2, ys = CoefStrides[1];
                rows = RunLanes(o, wz) * wy.GetElement(0) + RunLanes(o + ys, wz) * wy.GetElement(1) +
                       RunLanes(o + 2 * ys, wz) * wy.GetElement(2) + RunLanes(o + 3 * ys, wz) * wy.GetElement(3);
            }
            Vector128<float> terms = wx * rows;
            return terms.GetElement(0) + terms.GetElement(1) + terms.GetElement(2) + terms.GetElement(3);
        }

        /// <summary>
        /// The spline's value and its derivative in the grid's normalized coordinates, as NativeAcceleration's
        /// EvalEinsplineGradient computes them (in double precision over single-precision basis weights). Axes the
        /// spline doesn't span have zero derivative.
        /// </summary>
        public float EvaluateWithGradient(float3 position, out float3 gradient)
        {
            int n = Axes.Length;
            // Weights 1, 0, 0, 0 and zero derivatives along the axes the spline doesn't span.
            Span<float> weights = stackalloc float[12], derivatives = stackalloc float[12];
            weights.Clear();
            derivatives.Clear();
            for (int a = n; a < 3; a++)
                weights[4 * a] = 1;
            int offset = 0;
            for (int a = 0; a < n; a++)
            {
                Split(Axes[a], Coordinate(position, Axes[a].Warp), out float t, out int i);
                for (int r = 0; r < 4; r++)
                {
                    float r0 = Af[4 * r], r1 = Af[4 * r + 1], r2 = Af[4 * r + 2], r3 = Af[4 * r + 3];
                    weights[4 * a + r] = r0 * t * t * t + r1 * t * t + r2 * t + r3;
                    derivatives[4 * a + r] = (float)((3 * r0 * t * t + 2 * r1 * t + r2) * Axes[a].DeltaInv);
                }
                offset += i * CoefStrides[a];
            }

            int s0 = CoefStrides[0], s1 = n >= 2 ? CoefStrides[1] : 0, s2 = n >= 3 ? CoefStrides[2] : 0;
            double total = 0, g0 = 0, g1 = 0, g2 = 0;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < (n >= 2 ? 4 : 1); j++)
                    for (int k = 0; k < (n >= 3 ? 4 : 1); k++)
                    {
                        double c = Coefs[offset + i * s0 + j * s1 + k * s2];
                        float wx = weights[i], wy = weights[4 + j], wz = weights[8 + k];
                        total += c * wx * wy * wz;
                        g0 += c * derivatives[i] * wy * wz;
                        g1 += c * wx * derivatives[4 + j] * wz;
                        g2 += c * wx * wy * derivatives[8 + k];
                    }

            Span<float> warpGradient = stackalloc float[3];
            warpGradient.Clear();
            for (int a = 0; a < n; a++)
                warpGradient[Axes[a].Warp] = (float)(a == 0 ? g0 : a == 1 ? g1 : g2);
            gradient = new float3(warpGradient[0], warpGradient[1], warpGradient[2]);
            return (float)total;
        }
    }
}
