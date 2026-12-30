using System;
using System.Collections.Generic;

namespace OpenEpiStats
{
    /// <summary>
    /// Growth z-scores by the LMS method. No reference tables are included: supply L, M and S from the publisher of the reference you use.
    /// </summary>
    public static class Growth
    {
        public static double ZScore(double measurement, double l, double m, double s)
        {
            Check.Positive(measurement, nameof(measurement)); Check.Positive(m, nameof(m)); Check.Positive(s, nameof(s));
            double g = Math.Log(measurement / m);
            return Math.Abs(l * g) < 1e-5 ? (g + l * g * g / 2) / s : (Math.Exp(l * g) - 1) / (l * s);
        }

        /// <summary>The measurement at a given z-score.</summary>
        public static double Measurement(double z, double l, double m, double s) => Math.Abs(l) < 1e-9 ? m * Math.Exp(s * z) : m * Math.Pow(1 + l * s * z, 1 / l);

        /// <summary>WHO's version, which spaces scores beyond +/-3 by the gap between 2 and 3. WHO uses it for weight-based measures, and Epi Info for all.</summary>
        public static double ZScoreWho(double measurement, double l, double m, double s)
        {
            double z = ZScore(measurement, l, m, s); if (Math.Abs(z) <= 3) return z;
            double sign = z > 0 ? 1 : -1, three = Measurement(3 * sign, l, m, s), two = Measurement(2 * sign, l, m, s);
            return sign * (3 + (measurement - three) / (three - two));
        }

        /// <summary>Percentile (0 to 100) for a z-score.</summary>
        public static double Percentile(double z) => 100 * Distributions.NormalUpper(-z);
    }

    /// <summary>One sex's L, M and S values by age, length or height, joined by straight lines.</summary>
    public sealed class GrowthReference
    {
        private readonly double[] x; private readonly (double L, double M, double S)[] lms;
        public GrowthReference(IReadOnlyList<(double X, double L, double M, double S)> rows)
        {
            if (rows is null || rows.Count == 0) throw new ArgumentException("There are no reference rows.", nameof(rows));
            x = new double[rows.Count]; lms = new (double, double, double)[rows.Count];
            for (int i = 0; i < x.Length; i++) { x[i] = rows[i].X; lms[i] = (rows[i].L, rows[i].M, rows[i].S); if (i > 0 && !(x[i] > x[i - 1])) throw new ArgumentException("Rows must be in increasing order, with no repeats.", nameof(rows)); }
        }
        /// <summary>Throws ArgumentOutOfRangeException outside the reference, rather than guessing.</summary>
        public (double L, double M, double S) At(double at)
        {
            if (!(at >= x[0] && at <= x[x.Length - 1])) throw new ArgumentOutOfRangeException(nameof(at), $"The reference covers {x[0]} to {x[x.Length - 1]}.");
            int i = Array.BinarySearch(x, at); if (i >= 0) return lms[i];
            i = ~i; double f = (at - x[i - 1]) / (x[i] - x[i - 1]); var p = lms[i - 1]; var q = lms[i];
            return (p.L + f * (q.L - p.L), p.M + f * (q.M - p.M), p.S + f * (q.S - p.S));
        }
    }
}
