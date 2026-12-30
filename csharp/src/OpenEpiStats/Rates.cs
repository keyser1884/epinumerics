using System;

namespace OpenEpiStats
{
    /// <summary>Tail probabilities around an observed count. TwoTail is twice the smaller of AtMost and AtLeast.</summary>
    public sealed record CountProbabilities(double Below, double AtMost, double Exactly, double AtLeast, double Above, double TwoTail);

    /// <summary>Binomial and Poisson probabilities, and confidence limits for proportions.</summary>
    public static class Rates
    {
        private static CountProbabilities Tails(double below, double atMost, double point, double atLeast, double above) =>
            new CountProbabilities(below, atMost, point, atLeast, above, Math.Min(1, 2 * Math.Min(atMost, atLeast)));

        /// <summary>Chance of the observed count out of n when the expected proportion is p.</summary>
        public static CountProbabilities Binomial(double observed, double n, double p)
        {
            Check.Count(observed, nameof(observed)); Check.Count(n, nameof(n)); Check.Proportion(p, nameof(p));
            if (observed > n) throw new ArgumentOutOfRangeException(nameof(observed), "Can't be more than the total.");
            return Tails(Distributions.BinomialLower(observed - 1, n, p), Distributions.BinomialLower(observed, n, p), Distributions.BinomialPoint(observed, n, p),
                Distributions.BinomialUpper(observed, n, p), Distributions.BinomialUpper(observed + 1, n, p));
        }

        /// <summary>Chance of the observed count when the expected count is known.</summary>
        public static CountProbabilities Poisson(double observed, double expected)
        {
            Check.Count(observed, nameof(observed));
            if (!(expected >= 0) || double.IsInfinity(expected)) throw new ArgumentOutOfRangeException(nameof(expected), "Must be 0 or more.");
            return Tails(Distributions.PoissonLower(observed - 1, expected), Distributions.PoissonLower(observed, expected), Distributions.PoissonPoint(observed, expected),
                Distributions.PoissonUpper(observed, expected), Distributions.PoissonUpper(observed + 1, expected));
        }

        private static double Share(double count, double n)
        {
            Check.Count(count, nameof(count)); Check.Count(n, nameof(n)); Check.Positive(n, nameof(n));
            if (count > n) throw new ArgumentOutOfRangeException(nameof(count), "Can't be more than the total.");
            return count / n;
        }

        /// <summary>Exact (Clopper-Pearson) limits.</summary>
        public static Estimate ExactProportion(double count, double n, double confidence = 0.95)
        {
            double p = Share(count, n), tail = (1 - confidence) / 2; Check.Inside(confidence, nameof(confidence));
            return new Estimate(p, count == 0 ? 0 : Distributions.BetaQuantile(tail, count, n - count + 1), count == n ? 1 : Distributions.BetaQuantile(1 - tail, count + 1, n - count));
        }

        /// <summary>Wilson limits, with z = 1.96 as Epi Info uses.</summary>
        public static Estimate WilsonProportion(double count, double n)
        {
            double p = Share(count, n), z2 = Check.Z95 * Check.Z95, half = Check.Z95 * Math.Sqrt((p * (1 - p) + z2 / (4 * n)) / n), scale = 1 + z2 / n;
            return new Estimate(p, Math.Max(0, (p + z2 / (2 * n) - half) / scale), Math.Min(1, (p + z2 / (2 * n) + half) / scale));
        }

        /// <summary>Fleiss quadratic limits, which are Wilson limits with a continuity correction (z = 1.96).</summary>
        public static Estimate FleissProportion(double count, double n)
        {
            double p = Share(count, n), q = 1 - p, z = Check.Z95, z2 = z * z, mid = 2 * n * p + z2, scale = 2 * (n + z2);
            return new Estimate(p, count == 0 ? 0 : Math.Max(0, (mid - 1 - z * Math.Sqrt(z2 - (2 + 1 / n) + 4 * p * (n * q + 1))) / scale),
                count == n ? 1 : Math.Min(1, (mid + 1 + z * Math.Sqrt(z2 + (2 - 1 / n) + 4 * p * (n * q - 1))) / scale));
        }

        /// <summary>The limits Epi Info shows for frequencies: exact below a total of 300, Wilson from there up.</summary>
        public static Estimate FrequencyLimits(double count, double n) => n < 300 || count == n ? ExactProportion(count, n) : WilsonProportion(count, n);
    }
}
