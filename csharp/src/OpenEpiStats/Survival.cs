using System;
using System.Collections.Generic;
using System.Linq;

namespace OpenEpiStats
{
    /// <summary>Survival just after a time at which something happened, with Greenwood's standard error. The error is NaN once survival reaches 0.</summary>
    public sealed record SurvivalPoint(double Time, double AtRisk, double Events, double Censored, double Survival, double StandardError);

    /// <summary>Median is the first time survival is one half or less, or NaN if it never gets there.</summary>
    public sealed record SurvivalCurve(string Group, SurvivalPoint[] Points, double Median);

    /// <summary>Wilcoxon is the Gehan-Breslow version, which gives early events more weight.</summary>
    public sealed record SurvivalComparison(SurvivalCurve[] Curves, TestResult LogRank, TestResult Wilcoxon);

    public enum Ties { Breslow, Efron }

    /// <summary>Survival curves and Cox regression. Someone censored at the same time as an event still counts as at risk for it.</summary>
    public static class Survival
    {
        public static SurvivalCurve[] KaplanMeier(double[] time, bool[] happened, string[]? groups = null, double[]? weights = null)
        {
            groups ??= Enumerable.Repeat("", time.Length).ToArray(); var w = Checked(time, happened, groups, weights);
            return groups.Distinct().OrderBy(g => g, StringComparer.Ordinal).Select(g =>
            {
                var rows = Enumerable.Range(0, time.Length).Where(i => groups[i] == g).ToArray(); double risk = rows.Sum(i => w[i]), s = 1, sum = 0, median = double.NaN; var points = new List<SurvivalPoint>();
                foreach (var t in rows.GroupBy(i => time[i]).OrderBy(t => t.Key))
                {
                    double all = t.Sum(i => w[i]), d = t.Where(i => happened[i]).Sum(i => w[i]); bool last = risk - all <= 1e-12 * risk && d == all; s = last ? 0 : s * (1 - d / risk); if (d > 0 && !last) sum += d / (risk * (risk - d));
                    if (double.IsNaN(median) && s <= 0.5 + 1e-12) median = t.Key;
                    points.Add(new SurvivalPoint(t.Key, risk, d, all - d, s, last ? double.NaN : s * Math.Sqrt(sum))); risk -= all;
                }
                return new SurvivalCurve(g, points.ToArray(), median);
            }).ToArray();
        }

        private static double[] Checked(double[] time, bool[] happened, string[] groups, double[]? weights)
        {
            Check.Finite(time, nameof(time)); if (time.Length == 0 || happened.Length != time.Length || groups.Length != time.Length) throw new ArgumentException("Every list needs one entry per record.");
            if (time.Any(t => t < 0)) throw new ArgumentException("Times can't be negative.", nameof(time)); return Regression.Weights(weights, time.Length);
        }

        /// <summary>Do the groups' survival curves differ? Weights are frequencies.</summary>
        public static SurvivalComparison Compare(double[] time, bool[] happened, string[] groups, double[]? weights = null)
        {
            var w = Checked(time, happened, groups, weights); var names = groups.Distinct().OrderBy(g => g, StringComparer.Ordinal).ToArray(); int k = names.Length; if (k < 2) throw new ArgumentException("Needs at least two groups.", nameof(groups));
            var of = groups.Select(g => Array.IndexOf(names, g)).ToArray(); var risk = new double[k]; for (int i = 0; i < w.Length; i++) risk[of[i]] += w[i];
            double[] d1 = new double[k - 1], d2 = new double[k - 1]; double[][] v1 = Matrix.Square(k - 1), v2 = Matrix.Square(k - 1);
            foreach (var t in Enumerable.Range(0, w.Length).GroupBy(i => time[i]).OrderBy(t => t.Key))
            {
                double n = risk.Sum(), m = t.Where(i => happened[i]).Sum(i => w[i]);
                if (m > 0)
                {
                    foreach (int i in t) if (happened[i] && of[i] < k - 1) { d1[of[i]] += w[i]; d2[of[i]] += n * w[i]; }
                    for (int a = 0; a < k - 1; a++)
                    {
                        d1[a] -= m * risk[a] / n; d2[a] -= m * risk[a];
                        if (n > 1) for (int b = 0; b < k - 1; b++) { double v = risk[a] * ((a == b ? n : 0) - risk[b]) * m * (n - m) / (n * n * (n - 1)); v1[a][b] += v; v2[a][b] += n * n * v; }
                    }
                }
                foreach (int i in t) risk[of[i]] -= w[i];
            }
            TestResult Test(double[] d, double[][] v) { double x = Matrix.Dot(d, Matrix.Times(Matrix.Inverse(v), d)); return new TestResult(x, k - 1, Distributions.ChiSquareUpper(x, k - 1)); }
            return new SurvivalComparison(KaplanMeier(time, happened, groups, weights), Test(d1, v1), Test(d2, v2));
        }

        /// <summary>
        /// Cox regression, giving hazard ratios. <paramref name="strata"/> lets groups have their own baseline.
        /// For something that changes over time, give each person one record per stretch of time, with <paramref name="start"/> saying when it began.
        /// </summary>
        public static RatioModel Cox(double[] time, bool[] happened, IReadOnlyList<Term> terms, string[]? strata = null, double[]? weights = null, double[]? start = null, Ties ties = Ties.Breslow, double confidence = 0.95)
        {
            int n = time.Length; var w = Checked(time, happened, strata ?? new string[n], weights); if (!happened.Any(h => h)) throw new ArgumentException("There are no events.", nameof(happened));
            if (start != null) { Check.Finite(start, nameof(start)); if (start.Length != n || start.Where((s, i) => !(s < time[i])).Any()) throw new ArgumentException("Every start must be before its end.", nameof(start)); }
            var x = Regression.Rows(terms, n, false, out var names); int p = names.Length;
            for (int j = 0; j < p; j++) { double mean = 0; for (int i = 0; i < n; i++) mean += x[i][j] / n; for (int i = 0; i < n; i++) x[i][j] -= mean; }
            var groups = Enumerable.Range(0, n).GroupBy(i => strata?[i] ?? "").Select(g => (Out: g.OrderByDescending(i => time[i]).ToArray(), In: start is null ? new int[0] : g.OrderByDescending(i => start[i]).ToArray())).ToArray();
            return Regression.Fit(names, new double[p], (b, u, info) =>
            {
                double log = 0; var e = x.Select(r => Matrix.Dot(r, b)).ToArray(); double top = e.Max();
                foreach (var g in groups)
                {
                    double s = 0; var s1 = new double[p]; var s2 = Matrix.Square(p); int gone = 0;
                    void Put(int i, double sign, ref double a, double[] a1, double[][] a2) { double t = sign * w[i] * Math.Exp(e[i] - top); a += t; for (int j = 0; j < p; j++) { double q = t * x[i][j]; a1[j] += q; for (int l = 0; l < p; l++) a2[j][l] += q * x[i][l]; } }
                    for (int i = 0; i < g.Out.Length;)
                    {
                        double now = time[g.Out[i]], d = 0, count = 0, ds = 0; var d1 = new double[p]; var d2 = Matrix.Square(p);
                        for (; i < g.Out.Length && time[g.Out[i]] == now; i++)
                        {
                            int r = g.Out[i]; Put(r, 1, ref s, s1, s2);
                            if (happened[r]) { Put(r, 1, ref ds, d1, d2); d += w[r]; count++; log += w[r] * (e[r] - top); for (int j = 0; j < p; j++) u[j] += w[r] * x[r][j]; }
                        }
                        while (gone < g.In.Length && start![g.In[gone]] >= now) { Put(g.In[gone++], -1, ref s, s1, s2); }
                        for (int k = 0; k < count; k++)
                        {
                            double f = ties == Ties.Efron ? k / count : 0, a = s - f * ds, share = d / count; log -= share * Math.Log(a);
                            for (int j = 0; j < p; j++) { double mj = (s1[j] - f * d1[j]) / a; u[j] -= share * mj; for (int l = 0; l < p; l++) info[j][l] += share * ((s2[j][l] - f * d2[j][l]) / a - mj * ((s1[l] - f * d1[l]) / a)); }
                        }
                    }
                }
                return log;
            }, null, confidence);
        }
    }
}
