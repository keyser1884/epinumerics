using System;
using System.Collections.Generic;
using System.Linq;

namespace EpiNumerics
{
    /// <summary>A 2x2 table: rows are exposed / not exposed, columns are ill / not ill.</summary>
    public readonly struct Table2x2
    {
        public double A { get; } public double B { get; } public double C { get; } public double D { get; }
        public Table2x2(double a, double b, double c, double d)
        {
            Check.Count(a, nameof(a)); Check.Count(b, nameof(b)); Check.Count(c, nameof(c)); Check.Count(d, nameof(d));
            A = a; B = b; C = c; D = d;
        }
        public double Exposed => A + B; public double Unexposed => C + D; public double Ill => A + C; public double Well => B + D; public double Total => A + B + C + D;
    }

    /// <summary>Everything for one 2x2 table. Risk difference is in percentage points.</summary>
    public sealed record TwoByTwoResult(Estimate OddsRatio, Estimate RiskRatio, Estimate RiskDifference, TestResult Uncorrected, TestResult MantelHaenszel, TestResult Yates,
        double FisherOneTail, double FisherTwoTail, double MidP, Estimate ExactOddsRatio, Estimate MidPOddsRatio, double LowestExpected);

    /// <summary>Several 2x2 tables combined. The homogeneity tests ask whether the ratios differ between tables.</summary>
    public sealed record StratifiedResult(Estimate OddsRatio, Estimate RiskRatio, Estimate ExactOddsRatio, TestResult Uncorrected, TestResult Corrected,
        TestResult OddsRatioHomogeneity, TestResult RiskRatioHomogeneity, TestResult BreslowDayTarone);

    /// <summary>Chi-square for trend, with each level's odds ratio against the first.</summary>
    public sealed record TrendResult(TestResult Trend, double[] OddsRatios);

    public sealed record MatchedPairsResult(Estimate OddsRatio, Estimate ExactOddsRatio, TestResult McNemar, TestResult McNemarCorrected, double ExactOneTail, double ExactTwoTail);

    /// <summary>Tables of counts.</summary>
    public static class Tables
    {
        /// <summary>Largest total the exact methods accept.</summary>
        public const double MaxExactTotal = 1e6;

        public static TwoByTwoResult TwoByTwo(double a, double b, double c, double d) => TwoByTwo(new Table2x2(a, b, c, d));

        public static TwoByTwoResult TwoByTwo(Table2x2 t)
        {
            double a = t.A, b = t.B, c = t.C, d = t.D, n1 = t.Exposed, n0 = t.Unexposed, m1 = t.Ill, m0 = t.Well, n = t.Total;
            if (n1 == 0 || n0 == 0 || m1 == 0 || m0 == 0) throw new ArgumentException("Every row and column needs a total above 0.");
            if (n > MaxExactTotal) throw new ArgumentException("The total must be 1,000,000 or less.");
            double r1 = a / n1, r0 = c / n0, diff = r1 - r0, se = Math.Sqrt(r1 * (1 - r1) / n1 + r0 * (1 - r0) / n0);
            double cross = Math.Abs(a * d - b * c), yatesCross = Math.Max(0, cross - n / 2);
            double pearson = n * (cross / m1 / n1) * (cross / m0 / n0), yates = n * (yatesCross / m1 / n1) * (yatesCross / m0 / n0);
            var odds = Check.LogLimits(b * c == 0 ? (a * d == 0 ? double.NaN : double.PositiveInfinity) : a * d / (b * c), Math.Sqrt(1 / a + 1 / b + 1 / c + 1 / d));
            var risk = Check.LogLimits(c == 0 ? double.PositiveInfinity : r1 / r0, Math.Sqrt(d / (c * n0) + b / (a * n1)));
            if (se == 0) se = double.NaN;
            var exact = ConditionalOdds.Build(new[] { t });
            exact.TestAgainstOne(out double one, out double two, out double mid);
            double mle = exact.Mle();
            return new TwoByTwoResult(odds, risk, new Estimate(100 * diff, 100 * (diff - Check.Z95 * se), 100 * (diff + Check.Z95 * se)),
                Chi1(pearson), Chi1(pearson * (n - 1) / n), Chi1(yates), one, two, mid,
                new Estimate(mle, exact.Lower(1), exact.Upper(1)), new Estimate(mle, exact.Lower(0.5), exact.Upper(0.5)), Math.Min(m1, m0) * Math.Min(n1, n0) / n);
        }

        internal static TestResult Chi1(double x) => new TestResult(x, 1, Distributions.ChiSquareUpper(x, 1));

        /// <summary>Mantel-Haenszel odds and risk ratios, exact conditional odds ratio, and tests of whether the tables agree.</summary>
        public static StratifiedResult Stratified(IReadOnlyList<Table2x2> tables)
        {
            if (tables is null) throw new ArgumentNullException(nameof(tables));
            if (tables.Count < 2) throw new ArgumentException("Needs at least two tables.", nameof(tables));
            double R = 0, S = 0, p1 = 0, p2 = 0, p3 = 0, rrTop = 0, rrBottom = 0, rrVar = 0, dev = 0, v = 0;
            foreach (var t in tables)
            {
                double a = t.A, b = t.B, c = t.C, d = t.D, n = t.Total;
                if (n == 0) throw new ArgumentException("A table has no counts in it.", nameof(tables));
                double P = (a + d) / n, Q = (b + c) / n, r = a * d / n, s = b * c / n;
                R += r; S += s; p1 += P * r; p2 += P * s + Q * r; p3 += Q * s;
                rrTop += a * t.Unexposed / n; rrBottom += c * t.Exposed / n;
                rrVar += (t.Ill * t.Exposed * t.Unexposed - a * c * n) / (n * n);
                dev += (a * d - b * c) / n;
                if (n > 1) v += t.Exposed * t.Unexposed * t.Ill * t.Well / ((n - 1) * n * n);
            }
            double or = S == 0 ? (R == 0 ? double.NaN : double.PositiveInfinity) : R / S;
            double rr = rrBottom == 0 ? (rrTop == 0 ? double.NaN : double.PositiveInfinity) : rrTop / rrBottom;
            var exact = ConditionalOdds.Build(tables.Where(t => t.Ill > 0 && t.Well > 0 && t.Exposed > 0 && t.Unexposed > 0).ToArray());
            double mle = exact.Mle(), corrected = Math.Max(0, Math.Abs(dev) - 0.5);
            return new StratifiedResult(
                Check.LogLimits(or, Math.Sqrt(p1 / (2 * R * R) + p2 / (2 * R * S) + p3 / (2 * S * S))),
                Check.LogLimits(rr, Math.Sqrt(rrVar / (rrTop * rrBottom))),
                new Estimate(mle, exact.Lower(1), exact.Upper(1)), Chi1(dev * dev / v), Chi1(corrected * corrected / v),
                Homogeneity(tables, t => Math.Log(t.A * t.D / (t.B * t.C)), t => 1 / t.A + 1 / t.B + 1 / t.C + 1 / t.D),
                Homogeneity(tables, t => Math.Log(t.A / t.Exposed / (t.C / t.Unexposed)), t => t.B / (t.A * t.Exposed) + t.D / (t.C * t.Unexposed)),
                BreslowDayTarone(tables, mle));
        }

        // Weighted squared distance of each table's log ratio from the pooled one
        private static TestResult Homogeneity(IReadOnlyList<Table2x2> tables, Func<Table2x2, double> log, Func<Table2x2, double> variance)
        {
            double w = 0, wx = 0, x2 = 0;
            foreach (var t in tables) { double k = 1 / variance(t); w += k; wx += k * log(t); }
            foreach (var t in tables) { double e = log(t) - wx / w; x2 += e * e / variance(t); }
            if (double.IsInfinity(x2)) x2 = double.NaN;
            return new TestResult(x2, tables.Count - 1, Distributions.ChiSquareUpper(x2, tables.Count - 1));
        }

        // Epi Info evaluates this at the conditional maximum likelihood odds ratio
        private static TestResult BreslowDayTarone(IReadOnlyList<Table2x2> tables, double or)
        {
            double x2 = 0, sumDev = 0, sumVar = 0;
            // Tables whose margins leave only one possible answer say nothing about whether the odds ratios agree
            int df = Math.Max(0, tables.Count(t => Math.Max(0, t.Exposed - t.Well) < Math.Min(t.Exposed, t.Ill)) - 1);
            if (!(or > 0) || double.IsInfinity(or) || df == 0) return new TestResult(double.NaN, df, double.NaN);
            foreach (var t in tables)
            {
                double lo = Math.Max(0, t.Exposed - t.Well), hi = Math.Min(t.Exposed, t.Ill);
                if (lo == hi) continue;
                double a0 = lo, a1 = hi;
                for (int i = 0; i < 200; i++)
                {
                    double x = (a0 + a1) / 2; if (x <= a0 || x >= a1) break;
                    if (x * (t.Well - t.Exposed + x) < or * (t.Ill - x) * (t.Exposed - x)) a0 = x; else a1 = x;
                }
                double e = (a0 + a1) / 2, var = 1 / (1 / e + 1 / (t.Ill - e) + 1 / (t.Exposed - e) + 1 / (t.Well - t.Exposed + e));
                x2 += (t.A - e) * (t.A - e) / var; sumDev += t.A - e; sumVar += var;
            }
            x2 = Math.Max(0, x2 - sumDev * sumDev / sumVar);
            return new TestResult(x2, df, Distributions.ChiSquareUpper(x2, df));
        }

        /// <summary>Extended Mantel-Haenszel chi-square for a linear trend across exposure scores.</summary>
        public static TrendResult Trend(double[] scores, double[] cases, double[] controls)
        {
            Check.Finite(scores, nameof(scores));
            if (cases.Length != scores.Length || controls.Length != scores.Length) throw new ArgumentException("The three lists must be the same length.");
            foreach (var x in cases.Concat(controls)) Check.Count(x, "counts");
            if (scores.Length < 2) throw new ArgumentException("Needs at least two exposure levels.");
            double n1 = cases.Sum(), n = n1 + controls.Sum();
            // Measured from the mean score, so large scores (such as years) keep their accuracy
            double mean = 0; for (int i = 0; i < scores.Length; i++) mean += (cases[i] + controls[i]) * scores[i] / n;
            double dev = 0, ss = 0;
            for (int i = 0; i < scores.Length; i++) { double x = scores[i] - mean; dev += cases[i] * x; ss += (cases[i] + controls[i]) * x * x; }
            double x2 = dev * dev / (n1 * (n - n1) * ss / (n * (n - 1)));
            return new TrendResult(Chi1(x2), cases.Select((a, i) => { double top = a * controls[0], bottom = controls[i] * cases[0]; return bottom == 0 ? (top == 0 ? double.NaN : double.PositiveInfinity) : top / bottom; }).ToArray());
        }

        /// <summary>
        /// Matched pairs, from the two kinds of discordant pair: only the case exposed, and only the control exposed.
        /// As in Epi Info, the approximate results add 0.5 to both when either is 0. The exact results never do.
        /// </summary>
        public static MatchedPairsResult MatchedPairs(double caseOnly, double controlOnly)
        {
            Check.Count(caseOnly, nameof(caseOnly)); Check.Count(controlOnly, nameof(controlOnly));
            double n = caseOnly + controlOnly, x = caseOnly, y = controlOnly;
            if (n == 0) throw new ArgumentException("There are no discordant pairs.");
            if (x == 0 || y == 0) { x += 0.5; y += 0.5; }
            double one = Distributions.BinomialLower(Math.Min(caseOnly, controlOnly), n, 0.5), gap = Math.Max(0, Math.Abs(x - y) - 1);
            var p = Rates.ExactProportion(caseOnly, n);
            double Odds(double q) => q >= 1 ? double.PositiveInfinity : q / (1 - q);
            return new MatchedPairsResult(Check.LogLimits(x / y, Math.Sqrt(1 / x + 1 / y)),
                new Estimate(controlOnly == 0 ? double.PositiveInfinity : caseOnly / controlOnly, Odds(p.Lower), Odds(p.Upper)),
                Chi1((x - y) * (x - y) / (x + y)), Chi1(gap * gap / (x + y)), one, Math.Min(1, 2 * one));
        }

        /// <summary>Cochran's Q: do several yes/no measurements on the same people have the same proportion of yes?</summary>
        public static TestResult CochranQ(bool[][] rows)
        {
            if (rows is null || rows.Length == 0) throw new ArgumentException("There is no data.", nameof(rows));
            int k = rows[0].Length; if (k < 2) throw new ArgumentException("Needs at least two measurements.", nameof(rows));
            var cols = new double[k]; double total = 0, squares = 0;
            foreach (var row in rows)
            {
                if (row.Length != k) throw new ArgumentException("Every row needs the same number of measurements.", nameof(rows));
                double yes = 0; for (int j = 0; j < k; j++) if (row[j]) { yes++; cols[j]++; }
                total += yes; squares += yes * yes;
            }
            double q = (k - 1) * (k * cols.Sum(c => c * c) - total * total) / (k * total - squares);
            return new TestResult(q, k - 1, Distributions.ChiSquareUpper(q, k - 1));
        }
    }

    // Distribution of the total of cell a, given every table's margins, for any common odds ratio.
    // Weights are held as logs, so strong associations in large tables cannot overflow.
    internal sealed class ConditionalOdds
    {
        private static readonly double Same = Math.Log(1.000001); // tables this close in probability count as equally likely
        private readonly double[] w; private readonly int k;
        private ConditionalOdds(double[] logWeights, int observed) { w = logWeights; k = observed; }

        internal static ConditionalOdds Build(IReadOnlyList<Table2x2> tables)
        {
            if (tables.Count == 0) return new ConditionalOdds(new double[1], 0);
            var parts = tables.Select(Weights).ToArray();
            if (parts.Length == 1) return parts[0];
            int k = parts.Sum(p => p.k), last = parts.Sum(p => p.w.Length - 1);
            if (last > 200000) throw new ArgumentException("These tables are too large for the exact stratified odds ratio.");
            // Work at the odds ratio where the expected total equals the observed one. Everything the limits need is then near the peak.
            double target = Math.Min(Math.Max(k, 0.5), Math.Max(0.5, last - 0.5));
            double tilt = last == 0 ? 0 : Solve(t => parts.Sum(p => p.Mean(t)) - target);
            var acc = new[] { 1.0 };
            foreach (var p in parts)
            {
                var v = p.Tilt(tilt, out double s); var x = new double[v.Length];
                for (int i = 0; i < v.Length; i++) x[i] = Math.Exp(v[i] - s);
                var next = new double[acc.Length + x.Length - 1];
                for (int i = 0; i < acc.Length; i++) if (acc[i] != 0) for (int j = 0; j < x.Length; j++) next[i + j] += acc[i] * x[j];
                acc = next;
            }
            for (int i = 0; i < acc.Length; i++) acc[i] = Math.Log(acc[i]) - i * tilt;
            return new ConditionalOdds(acc, k);
        }

        private static ConditionalOdds Weights(Table2x2 t)
        {
            double n1 = t.Exposed, n0 = t.Unexposed, m1 = t.Ill, lo = Math.Max(0, m1 - n0), hi = Math.Min(m1, n1);
            var w = new double[(int)(hi - lo) + 1];
            for (int i = 1; i < w.Length; i++) { double x = lo + i; w[i] = w[i - 1] + Math.Log((n1 - x + 1) / x * ((m1 - x + 1) / (n0 - m1 + x))); }
            return new ConditionalOdds(w, (int)(t.A - lo));
        }

        private static double LogSum(double[] v, int from, int to)
        {
            double max = double.NegativeInfinity, sum = 0;
            for (int i = from; i <= to; i++) if (v[i] > max) max = v[i];
            if (double.IsNegativeInfinity(max)) return max;
            for (int i = from; i <= to; i++) sum += Math.Exp(v[i] - max);
            return max + Math.Log(sum);
        }
        private double[] Tilt(double t, out double logTotal)
        {
            var v = new double[w.Length]; for (int i = 0; i < v.Length; i++) v[i] = w[i] + i * t;
            logTotal = LogSum(v, 0, v.Length - 1); return v;
        }
        private double Mean(double t) { var v = Tilt(t, out double s); double m = 0; for (int i = 1; i < v.Length; i++) m += i * Math.Exp(v[i] - s); return m; }
        private double Tail(double t, bool up, double share)
        {
            var v = Tilt(t, out double s);
            return Math.Exp((up ? LogSum(v, k + 1, v.Length - 1) : LogSum(v, 0, k - 1)) - s) + share * Math.Exp(v[k] - s);
        }
        // Solves f(log odds ratio) = 0 for an increasing f
        private static double Solve(Func<double, double> f)
        {
            double x0 = -1, x1 = 1;
            while (f(x0) > 0) x0 *= 2;
            while (f(x1) < 0) x1 *= 2;
            for (int i = 0; i < 200 && x1 - x0 > 1e-13 * Math.Max(1, Math.Abs(x0)); i++) { double mid = (x0 + x1) / 2; if (f(mid) < 0) x0 = mid; else x1 = mid; }
            return (x0 + x1) / 2;
        }
        private int Last => w.Length - 1;
        internal double Mle() => Last == 0 ? double.NaN : k == 0 ? 0 : k == Last ? double.PositiveInfinity : Math.Exp(Solve(t => Mean(t) - k));
        /// share = 1 for Fisher limits, 0.5 for mid-P
        internal double Lower(double share) => k == 0 ? 0 : Math.Exp(Solve(t => Tail(t, true, share) - 0.025));
        internal double Upper(double share) => k == Last ? double.PositiveInfinity : Math.Exp(Solve(t => 0.025 - Tail(t, false, share)));

        internal void TestAgainstOne(out double oneTail, out double twoTail, out double midP)
        {
            double total = LogSum(w, 0, Last), smaller = Math.Exp(Math.Min(LogSum(w, 0, k), LogSum(w, k, Last)) - total), two = 0;
            for (int i = 0; i <= Last; i++) if (w[i] <= w[k] + Same) two += Math.Exp(w[i] - total);
            oneTail = Math.Min(1, smaller); twoTail = Math.Min(1, two); midP = smaller - Math.Exp(w[k] - total) / 2;
        }
    }
}
