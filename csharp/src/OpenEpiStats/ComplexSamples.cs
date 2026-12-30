using System;
using System.Collections.Generic;
using System.Linq;

namespace OpenEpiStats
{
    /// <summary>
    /// How a survey was sampled, one entry per record. Leave out strata if there was one, clusters if people were sampled singly, and weights if all were equal.
    /// </summary>
    public sealed class SurveyDesign
    {
        internal readonly int[] Stratum, Cluster; internal readonly double[] Weight; internal readonly int[] ClustersIn; internal readonly int[] StratumOf;
        public int Records => Weight.Length;
        /// <summary>Clusters minus strata.</summary>
        public int DegreesOfFreedom => StratumOf.Length - ClustersIn.Length;
        /// <summary>Strata with one cluster. They add nothing to the variance, so if this isn't 0 the standard errors are too small.</summary>
        public int SingleClusterStrata => ClustersIn.Count(n => n == 1);

        public SurveyDesign(int records, string[]? strata = null, string[]? clusters = null, double[]? weights = null)
        {
            if (records < 1) throw new ArgumentException("There is no data.");
            if ((strata ?? clusters) != null && ((strata?.Length ?? records) != records || (clusters?.Length ?? records) != records) || (weights?.Length ?? records) != records)
                throw new ArgumentException("Every list needs one entry per record.");
            Weight = weights ?? Enumerable.Repeat(1.0, records).ToArray(); Check.Finite(Weight, nameof(weights));
            if (Weight.Any(w => w < 0)) throw new ArgumentException("Weights can't be negative.", nameof(weights));
            Stratum = new int[records]; Cluster = new int[records];
            var s = new Dictionary<string, int>(); var c = new Dictionary<(int, string), int>(); var of = new List<int>();
            for (int i = 0; i < records; i++)
            {
                string sk = strata is null ? "" : strata[i], ck = clusters is null ? i.ToString() : clusters[i];
                if (sk is null || ck is null) throw new ArgumentException("Remove records with a missing stratum or cluster first.");
                if (!s.TryGetValue(sk, out Stratum[i])) s[sk] = Stratum[i] = s.Count;
                if (!c.TryGetValue((Stratum[i], ck), out Cluster[i])) { c[(Stratum[i], ck)] = Cluster[i] = c.Count; of.Add(Stratum[i]); }
            }
            StratumOf = of.ToArray(); ClustersIn = new int[s.Count]; foreach (int h in StratumOf) ClustersIn[h]++;
        }

        /// <summary>Variance of an estimate from each record's influence on it (Taylor linearisation, clusters sampled with replacement).</summary>
        internal double Variance(Func<int, double> influence)
        {
            var q = new double[StratumOf.Length]; for (int i = 0; i < Records; i++) q[Cluster[i]] += influence(i);
            var mean = new double[ClustersIn.Length]; for (int c = 0; c < q.Length; c++) mean[StratumOf[c]] += q[c] / ClustersIn[StratumOf[c]];
            double v = 0; for (int c = 0; c < q.Length; c++) { int h = StratumOf[c]; if (ClustersIn[h] > 1) v += (q[c] - mean[h]) * (q[c] - mean[h]) * ClustersIn[h] / (ClustersIn[h] - 1); }
            return v;
        }
        internal double Multiplier(double confidence) => DegreesOfFreedom > 0 ? Distributions.TTwoSidedQuantile(1 - confidence, DegreesOfFreedom) : double.NaN;
    }

    /// <summary>One cell. Percent is of its row, ColumnPercent of its column. DesignEffect compares the variance with a simple random sample.</summary>
    public sealed record SurveyCell(string Row, string Column, double Count, double WeightedCount, Estimate Percent, double StandardError, double LogitLower, double LogitUpper, double ColumnPercent, double DesignEffect);

    /// <summary>Ratios for a 2x2 survey table, first row against second, for the first column. Undefined ones are NaN.</summary>
    public sealed record SurveyRatios(Estimate OddsRatio, Estimate RiskRatio, Estimate RiskDifference, double LogOddsRatioError, double LogRiskRatioError, double RiskDifferenceError);

    public sealed record SurveyMean(string Group, double Count, double WeightedCount, Estimate Mean, double StandardError, double Minimum, double Maximum);

    /// <summary>Frequencies, tables and means for stratified, clustered and weighted surveys.</summary>
    public static class ComplexSamples
    {
        public static SurveyCell[] Frequencies(SurveyDesign design, string[] outcome, double confidence = 0.95) => Table(design, Enumerable.Repeat("", design.Records).ToArray(), outcome, confidence);

        private static string[] Levels(string[] v, int records)
        {
            if (v.Length != records) throw new ArgumentException("Every list needs one entry per record.");
            if (v.Any(x => x is null)) throw new ArgumentException("Remove records with missing values first.");
            return v.Distinct().OrderBy(x => x, StringComparer.Ordinal).ToArray();
        }

        /// <summary>Cells in order of row then column, sorted by name. Rows with no weight are left out.</summary>
        public static SurveyCell[] Table(SurveyDesign design, string[] rows, string[] columns, double confidence = 0.95)
        {
            var w = design.Weight; double t = design.Multiplier(confidence); var cells = new List<SurveyCell>(); var cols = Levels(columns, design.Records);
            var colTotal = cols.ToDictionary(c => c, c => Enumerable.Range(0, w.Length).Where(i => columns[i] == c).Sum(i => w[i]));
            foreach (var r in Levels(rows, design.Records))
            {
                double total = 0, n = 0; for (int i = 0; i < w.Length; i++) if (rows[i] == r) { total += w[i]; n++; }
                if (total == 0) continue;
                foreach (var c in cols)
                {
                    double ye = 0, count = 0; for (int i = 0; i < w.Length; i++) if (rows[i] == r && columns[i] == c) { ye += w[i]; count++; }
                    double p = ye / total, var = design.Variance(i => rows[i] != r ? 0 : w[i] / total * ((columns[i] == c ? 1 : 0) - p)), se = Math.Sqrt(var);
                    double logit = Math.Log(p / (1 - p)), half = t * se / (p * (1 - p)); double Back(double x) => 100 / (1 + Math.Exp(-x));
                    cells.Add(new SurveyCell(r, c, count, ye, new Estimate(100 * p, 100 * (p - t * se), 100 * (p + t * se)), 100 * se, Back(logit - half), Back(logit + half),
                        100 * ye / colTotal[c], var / (p * (1 - p) / (n - 1))));
                }
            }
            return cells.ToArray();
        }

        public static SurveyRatios Ratios(SurveyDesign design, string[] rows, string[] columns, double confidence = 0.95)
        {
            var R = Levels(rows, design.Records); var C = Levels(columns, design.Records); var w = design.Weight;
            if (R.Length != 2 || C.Length != 2) throw new ArgumentException("Needs exactly two rows and two columns.");
            var x = new double[4]; int Cell(int i) => (rows[i] == R[0] ? 0 : 2) + (columns[i] == C[0] ? 0 : 1);
            for (int i = 0; i < w.Length; i++) x[Cell(i)] += w[i];
            double a = x[0], b = x[1], c = x[2], d = x[3], n1 = a + b, n0 = c + d, r1 = a / n1, r0 = c / n0, t = design.Multiplier(confidence);
            double Se(params double[] u) => Math.Sqrt(design.Variance(i => w[i] == 0 ? 0 : w[i] * u[Cell(i)]));
            Estimate Limits(double v, double se) => new Estimate(v, v * Math.Exp(-t * se), v * Math.Exp(t * se));
            double lor = a * b * c * d > 0 ? Se(1 / a, -1 / b, -1 / c, 1 / d) : double.NaN, lrr = a * c > 0 ? Se(1 / a - 1 / n1, -1 / n1, 1 / n0 - 1 / c, 1 / n0) : double.NaN;
            double rd = n1 * n0 > 0 ? Se((1 - r1) / n1, -r1 / n1, -(1 - r0) / n0, r0 / n0) : double.NaN;
            return new SurveyRatios(Limits(b * c == 0 ? double.NaN : a * d / (b * c), lor), Limits(c == 0 ? double.NaN : r1 / r0, lrr),
                new Estimate(100 * (r1 - r0), 100 * (r1 - r0 - t * rd), 100 * (r1 - r0 + t * rd)), lor, lrr, 100 * rd);
        }

        public static SurveyMean Mean(SurveyDesign design, double[] values, double confidence = 0.95) => Means(design, values, Enumerable.Repeat("", design.Records).ToArray(), confidence)[0];

        public static SurveyMean[] Means(SurveyDesign design, double[] values, string[] groups, double confidence = 0.95)
        {
            Check.Finite(values, nameof(values)); if (values.Length != design.Records) throw new ArgumentException("Every list needs one entry per record.");
            var w = design.Weight; double t = design.Multiplier(confidence);
            return Levels(groups, design.Records).Select(g =>
            {
                double total = 0, sum = 0, n = 0, lo = double.PositiveInfinity, hi = double.NegativeInfinity;
                for (int i = 0; i < w.Length; i++) if (groups[i] == g) { total += w[i]; sum += w[i] * values[i]; n++; lo = Math.Min(lo, values[i]); hi = Math.Max(hi, values[i]); }
                double m = sum / total, se = Math.Sqrt(design.Variance(i => groups[i] == g ? w[i] / total * (values[i] - m) : 0));
                return new SurveyMean(g, n, total, new Estimate(m, m - t * se, m + t * se), se, lo, hi);
            }).ToArray();
        }

        /// <summary>First group's mean minus the second's, and its standard error. Allows for both groups sharing clusters.</summary>
        public static (Estimate Difference, double StandardError) MeanDifference(SurveyDesign design, double[] values, string[] groups, double confidence = 0.95)
        {
            var m = Means(design, values, groups, confidence); if (m.Length != 2) throw new ArgumentException("Needs exactly two groups.");
            var w = design.Weight; double d = m[0].Mean.Value - m[1].Mean.Value, t = design.Multiplier(confidence);
            double se = Math.Sqrt(design.Variance(i => groups[i] == m[0].Group ? w[i] / m[0].WeightedCount * (values[i] - m[0].Mean.Value) : -w[i] / m[1].WeightedCount * (values[i] - m[1].Mean.Value)));
            return (new Estimate(d, d - t * se, d + t * se), se);
        }
    }
}
