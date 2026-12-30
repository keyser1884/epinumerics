using System;

namespace System.Runtime.CompilerServices { internal static class IsExternalInit { } }

namespace OpenEpiStats
{
    /// <summary>An estimate with its confidence limits. NaN means undefined; infinity means infinite.</summary>
    public sealed record Estimate(double Value, double Lower, double Upper);

    /// <summary>A test statistic, its degrees of freedom and its p-value.</summary>
    public sealed record TestResult(double Statistic, double DegreesOfFreedom, double PValue);

    internal static class Check
    {
        /// <summary>Epi Info's rounded value for 95% limits, kept so results match older reports.</summary>
        internal const double Z95 = 1.96;

        internal static void Count(double x, string name)
        {
            if (!(x >= 0) || x > 9e15 || x != Math.Floor(x)) throw new ArgumentOutOfRangeException(name, "Counts must be whole numbers, 0 or more.");
        }
        internal static void Proportion(double p, string name)
        {
            if (!(p >= 0 && p <= 1)) throw new ArgumentOutOfRangeException(name, "Must be between 0 and 1.");
        }
        internal static void Inside(double p, string name)
        {
            if (!(p > 0 && p < 1)) throw new ArgumentOutOfRangeException(name, "Must be above 0 and below 1.");
        }
        internal static void Positive(double x, string name)
        {
            if (!(x > 0) || double.IsInfinity(x)) throw new ArgumentOutOfRangeException(name, "Must be above 0.");
        }
        internal static void Finite(double[] v, string name)
        {
            if (v is null) throw new ArgumentNullException(name);
            foreach (var x in v) if (double.IsNaN(x) || double.IsInfinity(x)) throw new ArgumentException("Values must be numbers. Remove missing values first.", name);
        }
        internal static Estimate LogLimits(double value, double se) =>
            value > 0 && !double.IsInfinity(value) ? new Estimate(value, value * Math.Exp(-Z95 * se), value * Math.Exp(Z95 * se)) : new Estimate(value, double.NaN, double.NaN);
    }
}
