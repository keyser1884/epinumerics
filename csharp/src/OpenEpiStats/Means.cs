using System;
using System.Collections.Generic;
using System.Linq;

namespace OpenEpiStats
{
    /// <summary>Quartiles average the two neighbouring values when a cut falls between them, as Epi Info does. Mode is the smallest of any ties.</summary>
    public sealed record Summary(double Count, double Sum, double Mean, double Variance, double StandardDeviation, double Minimum, double Q1, double Median, double Q3, double Maximum, double Mode);

    /// <summary>Difference between two means (first minus second).</summary>
    public sealed record MeanDifference(Estimate Difference, TestResult T);

    public sealed record Anova(double BetweenSquares, double BetweenDf, double WithinSquares, double WithinDf, double F, double PValue);

    /// <summary>The two t-tests are null unless there are exactly two groups.</summary>
    public sealed record GroupComparison(Summary[] Groups, Anova Anova, TestResult Bartlett, TestResult KruskalWallis, MeanDifference? EqualVariance, MeanDifference? UnequalVariance);

    /// <summary>Describing and comparing measurements.</summary>
    public static class Means
    {
        public static Summary Describe(double[] values)
        {
            Check.Finite(values, nameof(values));
            if (values.Length == 0) throw new ArgumentException("There is no data.", nameof(values));
            var v = (double[])values.Clone(); Array.Sort(v);
            int n = v.Length; double sum = v.Sum(), mean = sum / n, fix = v.Sum(x => x - mean) / n; mean += fix;
            double variance = n > 1 ? v.Sum(x => (x - mean) * (x - mean)) / (n - 1) : double.NaN, mode = v[0];
            for (int i = 0, best = 0; i < n;) { int j = i; while (j < n && v[j] == v[i]) j++; if (j - i > best) { best = j - i; mode = v[i]; } i = j; }
            double Cut(int quarter) { int k = n * quarter; return k % 4 != 0 ? v[k / 4] : (v[k / 4 - 1] + v[k / 4]) / 2; }
            return new Summary(n, sum, mean, variance, Math.Sqrt(variance), v[0], Cut(1), Cut(2), Cut(3), v[n - 1], mode);
        }

        /// <summary>Is the mean different from zero?</summary>
        public static TestResult OneSampleT(double[] values)
        {
            var s = Describe(values); double t = s.Mean / Math.Sqrt(s.Variance / s.Count);
            return new TestResult(t, s.Count - 1, Distributions.TTwoSided(t, s.Count - 1));
        }

        /// <summary>
        /// ANOVA, Bartlett's test for equal variances and Kruskal-Wallis, with t-tests when there are two groups.
        /// The unequal-variance t-test uses the fractional Satterthwaite degrees of freedom directly. Epi Info interpolates between whole ones.
        /// </summary>
        public static GroupComparison Compare(IReadOnlyList<double[]> groups)
        {
            if (groups is null || groups.Count < 2) throw new ArgumentException("Needs at least two groups.", nameof(groups));
            var g = groups.Select(Describe).ToArray(); int k = g.Length; double n = g.Sum(s => s.Count);
            if (n <= k) throw new ArgumentException("At least one group needs two or more values.", nameof(groups));
            double grand = g.Sum(s => s.Sum) / n, between = g.Sum(s => s.Count * (s.Mean - grand) * (s.Mean - grand));
            double within = g.Sum(s => s.Count > 1 ? (s.Count - 1) * s.Variance : 0), dfB = k - 1, dfW = n - k, pooled = within / dfW, f = between / dfB / pooled;
            double bart = double.NaN;
            if (g.All(s => s.Variance > 0))
                bart = (dfW * Math.Log(pooled) - g.Sum(s => (s.Count - 1) * Math.Log(s.Variance))) / (1 + (g.Sum(s => 1 / (s.Count - 1)) - 1 / dfW) / (3 * (k - 1)));
            MeanDifference? equal = null, unequal = null;
            if (k == 2)
            {
                double v0 = g[0].Variance / g[0].Count, v1 = g[1].Variance / g[1].Count, d = g[0].Mean - g[1].Mean;
                equal = Difference(d, Math.Sqrt(pooled * (1 / g[0].Count + 1 / g[1].Count)), dfW);
                unequal = Difference(d, Math.Sqrt(v0 + v1), (v0 + v1) * (v0 + v1) / (v0 * v0 / (g[0].Count - 1) + v1 * v1 / (g[1].Count - 1)));
            }
            return new GroupComparison(g, new Anova(between, dfB, within, dfW, f, Distributions.FUpper(f, dfB, dfW)),
                new TestResult(bart, dfB, Distributions.ChiSquareUpper(bart, dfB)), KruskalWallis(groups), equal, unequal);
        }

        private static MeanDifference Difference(double d, double se, double df)
        {
            if (!(df > 0) || !(se > 0)) return new MeanDifference(new Estimate(d, double.NaN, double.NaN), new TestResult(double.NaN, df, double.NaN));
            double half = Distributions.TTwoSidedQuantile(0.05, df) * se;
            return new MeanDifference(new Estimate(d, d - half, d + half), new TestResult(d / se, df, Distributions.TTwoSided(d / se, df)));
        }

        /// <summary>Kruskal-Wallis rank test, corrected for ties. With two groups this is the Mann-Whitney/Wilcoxon test.</summary>
        public static TestResult KruskalWallis(IReadOnlyList<double[]> groups)
        {
            var all = groups.SelectMany((g, i) => g.Select(x => (Value: x, Group: i))).OrderBy(x => x.Value).ToArray();
            double n = all.Length, ties = 0, h = 0; var ranks = new double[groups.Count];
            for (int i = 0; i < all.Length;)
            {
                int j = i; while (j < all.Length && all[j].Value == all[i].Value) j++;
                double t = j - i, rank = (i + 1 + j) / 2.0 - (n + 1) / 2; for (int m = i; m < j; m++) ranks[all[m].Group] += rank;
                ties += t * t * t - t; i = j;
            }
            for (int i = 0; i < ranks.Length; i++) h += ranks[i] * ranks[i] / groups[i].Length;
            h = 12 * h / (n * (n + 1)) / (1 - ties / (n * n * n - n));
            return new TestResult(h, groups.Count - 1, Distributions.ChiSquareUpper(h, groups.Count - 1));
        }
    }
}
