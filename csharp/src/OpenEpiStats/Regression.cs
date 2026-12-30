using System;
using System.Collections.Generic;
using System.Linq;

namespace OpenEpiStats
{
    /// <summary>One line of a fitted model. Test is F for linear regression and z for the others.</summary>
    public sealed record Coefficient(string Name, Estimate Value, double StandardError, TestResult Test);

    public sealed record LinearModel(Coefficient[] Coefficients, double[][] Covariance, double RSquared, double ResidualDf, double ResidualSquares, double ModelSquares, TestResult F);

    public sealed record Correlation(double R, TestResult T);

    /// <summary>
    /// A model fitted by maximum likelihood. Coefficients are on the log scale; <see cref="Ratios"/> gives odds, risk or hazard ratios.
    /// Score and LikelihoodRatio test all the variables together.
    /// </summary>
    public sealed record RatioModel(Coefficient[] Coefficients, double[][] Covariance, double LogLikelihood, TestResult Score, TestResult LikelihoodRatio, int Iterations)
    {
        /// <summary>One ratio per variable, leaving out the constant.</summary>
        public (string Name, Estimate Ratio)[] Ratios => Coefficients.Where(c => c.Name != Regression.Constant)
            .Select(c => (c.Name, new Estimate(Math.Exp(c.Value.Value), Math.Exp(c.Value.Lower), Math.Exp(c.Value.Upper)))).ToArray();

        /// <summary>
        /// The ratio for a change across several coefficients at once, one weight for each. With an interaction, for example, the ratio
        /// for A when B is 10 has weight 1 on A and 10 on A * B.
        /// </summary>
        public Estimate Combine(double[] weights, double confidence = 0.95)
        {
            if (weights.Length != Coefficients.Length) throw new ArgumentException("Needs one weight per coefficient.", nameof(weights));
            double b = Matrix.Dot(weights, Coefficients.Select(c => c.Value.Value).ToArray()), half = Distributions.NormalUpperQuantile((1 - confidence) / 2) * Math.Sqrt(Matrix.Dot(weights, Matrix.Times(Covariance, weights)));
            return new Estimate(Math.Exp(b), Math.Exp(b - half), Math.Exp(b + half));
        }
    }

    /// <summary>Linear, logistic, matched logistic and log-binomial regression.</summary>
    public static class Regression
    {
        public const string Constant = "CONSTANT";

        // Rows of the model, with the constant last as in Epi Info
        internal static double[][] Rows(IReadOnlyList<Term> terms, int n, bool constant, out string[] names)
        {
            var cols = terms.SelectMany(t => t.Columns).ToArray(); names = terms.SelectMany(t => t.Names).Concat(constant ? new[] { Constant } : new string[0]).ToArray();
            if (names.Length == 0) throw new ArgumentException("The model has no variables.");
            if (cols.Any(c => c.Length != n)) throw new ArgumentException("Every variable needs one value per record.");
            return Enumerable.Range(0, n).Select(i => cols.Select(c => c[i]).Concat(constant ? new[] { 1.0 } : new double[0]).ToArray()).ToArray();
        }
        internal static double[] Weights(double[]? w, int n)
        {
            if (w is null) return Enumerable.Repeat(1.0, n).ToArray();
            Check.Finite(w, "weights"); if (w.Length != n || w.Any(x => !(x > 0))) throw new ArgumentException("Every record needs a weight above 0.", nameof(w));
            return w;
        }

        /// <summary>Least squares. Weights are frequencies: a weight of 3 is the same as three identical records.</summary>
        public static LinearModel Linear(double[] outcome, IReadOnlyList<Term> terms, double[]? weights = null, bool constant = true, double confidence = 0.95)
        {
            Check.Finite(outcome, nameof(outcome)); int n = outcome.Length; var x = Rows(terms, n, constant, out var names); var w = Weights(weights, n); int p = names.Length;
            double total = w.Sum(), df = total - p, yMean = constant ? Matrix.Dot(w, outcome) / total : 0; if (!(df > 0)) throw new ModelException("There are too few records for this many variables.");
            // Centring first keeps accuracy when values are far from 0
            var centre = new double[p]; if (constant) for (int j = 0; j < p - 1; j++) for (int i = 0; i < n; i++) centre[j] += w[i] * x[i][j] / total;
            var xx = Matrix.Square(p); var xy = new double[p]; double sst = 0;
            for (int i = 0; i < n; i++)
            {
                var r = new double[p]; for (int j = 0; j < p; j++) r[j] = x[i][j] - centre[j]; double y = outcome[i] - yMean; sst += w[i] * y * y;
                for (int j = 0; j < p; j++) { xy[j] += w[i] * r[j] * y; for (int k = 0; k < p; k++) xx[j][k] += w[i] * r[j] * r[k]; }
            }
            var inv = Matrix.Inverse(xx); var b = Matrix.Times(inv, xy); double sse = 0;
            for (int i = 0; i < n; i++) { double e = outcome[i] - yMean; for (int j = 0; j < p; j++) e -= b[j] * (x[i][j] - centre[j]); sse += w[i] * e * e; }
            if (constant)
            {   // back to the original origin
                double shift = yMean; for (int j = 0; j < p - 1; j++) shift -= b[j] * centre[j]; b[p - 1] += shift;
                var A = Matrix.Square(p); for (int j = 0; j < p; j++) { A[j][j] = 1; if (j < p - 1) A[p - 1][j] = -centre[j]; }
                inv = Product(Product(A, inv), Transpose(A));
            }
            double mse = sse / df, t = Distributions.TTwoSidedQuantile(1 - confidence, df), dfM = constant ? p - 1 : p, f = (sst - sse) / dfM / mse;
            var coef = names.Select((name, j) => { double se = Math.Sqrt(mse * inv[j][j]), z = b[j] / se; return new Coefficient(name, new Estimate(b[j], b[j] - t * se, b[j] + t * se), se, new TestResult(z * z, 1, Distributions.TTwoSided(z, df))); }).ToArray();
            return new LinearModel(coef, inv.Select(r => r.Select(v => v * mse).ToArray()).ToArray(), 1 - sse / sst, df, sse, sst - sse, new TestResult(f, dfM, Distributions.FUpper(f, dfM, df)));
        }
        private static double[][] Transpose(double[][] m) => m[0].Select((_, j) => m.Select(r => r[j]).ToArray()).ToArray();
        private static double[][] Product(double[][] a, double[][] b) { var t = Transpose(b); return a.Select(r => t.Select(c => Matrix.Dot(r, c)).ToArray()).ToArray(); }

        public static Correlation Pearson(double[] x, double[] y)
        {
            Check.Finite(x, nameof(x)); Check.Finite(y, nameof(y)); if (x.Length != y.Length || x.Length < 3) throw new ArgumentException("Needs at least three pairs.");
            double mx = x.Average(), my = y.Average(), xy = 0, xx = 0, yy = 0; for (int i = 0; i < x.Length; i++) { xy += (x[i] - mx) * (y[i] - my); xx += (x[i] - mx) * (x[i] - mx); yy += (y[i] - my) * (y[i] - my); }
            double r = xy / Math.Sqrt(xx * yy), df = x.Length - 2, t = r * Math.Sqrt(df / ((1 - r) * (1 + r))); return new Correlation(r, new TestResult(t, df, Distributions.TTwoSided(t, df)));
        }
        /// <summary>Pearson's correlation of the ranks, with ties sharing their average rank.</summary>
        public static Correlation Spearman(double[] x, double[] y) => Pearson(Ranks(x), Ranks(y));
        private static double[] Ranks(double[] v)
        {
            Check.Finite(v, nameof(v)); var order = Enumerable.Range(0, v.Length).OrderBy(i => v[i]).ToArray(); var r = new double[v.Length];
            for (int i = 0; i < order.Length;) { int j = i; while (j < order.Length && v[order[j]] == v[order[i]]) j++; for (int k = i; k < j; k++) r[order[k]] = (i + 1 + j) / 2.0; i = j; }
            return r;
        }

        internal delegate double LogLikelihood(double[] b, double[] score, double[][] information);

        // Newton's method, halving any step that doesn't improve the fit
        internal static RatioModel Fit(string[] names, double[] start, LogLikelihood f, double[]? empty, double confidence)
        {
            int p = names.Length, free = empty is null ? p : p - 1; var b = (double[])start.Clone(); TestResult score, lr; double nullLog = double.NaN, scoreStat = double.NaN;
            if (free > 0 && !names.All(n => n == Constant)) { var u0 = new double[p]; var i0 = Matrix.Square(p); nullLog = f(empty ?? new double[p], u0, i0); if (!double.IsNaN(nullLog)) scoreStat = Matrix.Dot(u0, Matrix.Times(Matrix.Inverse(i0), u0)); }
            var u = new double[p]; var info = Matrix.Square(p); double log = f(b, u, info); if (double.IsNaN(log) || double.IsInfinity(log)) throw new ModelException("The model can't be started from this data.");
            int iteration = 0; double[][] cov; double[]? first = null;
            for (; ; )
            {
                cov = Matrix.Inverse(info); first ??= cov.Select((r, j) => r[j]).ToArray(); var step = Matrix.Times(cov, u); double gain = Matrix.Dot(step, u);
                if (gain < 1e-18 * (1 + Math.Abs(log)))
                {
                    // Nothing left to gain, yet still travelling or with no information left: the best answer is infinitely far away
                    if (step.Where((v, j) => Math.Abs(v) > 1e-4 * (1 + Math.Abs(b[j])) || cov[j][j] > 1e9 * first[j]).Any()) throw new ModelException("A variable predicts the outcome perfectly, so its ratio is infinite or zero.");
                    b = b.Select((v, j) => v + step[j]).ToArray(); u = new double[p]; info = Matrix.Square(p); log = f(b, u, info); cov = Matrix.Inverse(info); // the last, tiny, step
                    break;
                }
                if (++iteration > 100) throw new ModelException("The model didn't settle on an answer. A variable may predict the outcome perfectly.");
                double size = 1; bool moved = false;
                for (int h = 0; h < 50; h++, size /= 2)
                {
                    var next = b.Select((v, j) => v + size * step[j]).ToArray(); var u1 = new double[p]; var i1 = Matrix.Square(p); double log1 = f(next, u1, i1);
                    if (log1 >= log - 1e-13 * Math.Abs(log)) { moved = !(next.SequenceEqual(b)); b = next; u = u1; info = i1; log = log1; break; }
                }
                if (!moved) break;
            }
            double Chi(double x) => Distributions.ChiSquareUpper(x, free); score = new TestResult(scoreStat, free, Chi(scoreStat)); lr = new TestResult(2 * (log - nullLog), free, Chi(Math.Max(0, 2 * (log - nullLog))));
            double z = Distributions.NormalUpperQuantile((1 - confidence) / 2);
            var coef = names.Select((name, j) => { double se = Math.Sqrt(cov[j][j]), t = b[j] / se; return new Coefficient(name, new Estimate(b[j], b[j] - z * se, b[j] + z * se), se, new TestResult(t, double.NaN, 2 * Distributions.NormalUpper(Math.Abs(t)))); }).ToArray();
            return new RatioModel(coef, cov, log, score, lr, iteration);
        }

        private static void Both(bool[] outcome) { if (outcome.All(x => x) || !outcome.Any(x => x)) throw new ArgumentException("Needs records both with and without the outcome.", nameof(outcome)); }

        /// <summary>Unmatched logistic regression, giving odds ratios.</summary>
        public static RatioModel Logistic(bool[] outcome, IReadOnlyList<Term> terms, double[]? weights = null, bool constant = true, double confidence = 0.95)
        {
            Both(outcome); int n = outcome.Length; var x = Rows(terms, n, constant, out var names); var w = Weights(weights, n); int p = names.Length;
            double cases = 0; for (int i = 0; i < n; i++) if (outcome[i]) cases += w[i]; var start = new double[p]; if (constant) start[p - 1] = Math.Log(cases / (w.Sum() - cases));
            return Fit(names, start, (b, u, info) =>
            {
                double log = 0;
                for (int i = 0; i < n; i++)
                {
                    double e = Matrix.Dot(x[i], b), q = 1 / (1 + Math.Exp(-e)), side = outcome[i] ? -e : e; log -= w[i] * (side > 0 ? side + Distributions.Log1p(Math.Exp(-side)) : Distributions.Log1p(Math.Exp(side)));
                    double r = w[i] * (outcome[i] ? 1 / (1 + Math.Exp(e)) : -q), v = w[i] * q / (1 + Math.Exp(e)); Add(x[i], r, v, u, info);
                }
                return log;
            }, constant ? start : null, confidence);
        }
        private static void Add(double[] x, double r, double v, double[] u, double[][] info) { for (int j = 0; j < x.Length; j++) { u[j] += r * x[j]; double t = v * x[j]; for (int k = 0; k < x.Length; k++) info[j][k] += t * x[k]; } }

        /// <summary>
        /// Log-binomial regression, giving risk ratios. Fitted probabilities can't go above 1. Where the best fit lies on that limit there is no usual
        /// standard error, and this throws ModelException.
        /// </summary>
        public static RatioModel LogBinomial(bool[] outcome, IReadOnlyList<Term> terms, double[]? weights = null, double confidence = 0.95)
        {
            Both(outcome); int n = outcome.Length; var x = Rows(terms, n, true, out var names); var w = Weights(weights, n); int p = names.Length;
            double cases = 0; for (int i = 0; i < n; i++) if (outcome[i]) cases += w[i]; var start = new double[p]; start[p - 1] = Math.Log(cases / w.Sum());
            var m = Fit(names, start, (b, u, info) =>
            {
                double log = 0;
                for (int i = 0; i < n; i++)
                {
                    double e = Matrix.Dot(x[i], b); if (e >= 0) return double.NaN; double q = Math.Exp(e);
                    if (outcome[i]) { log += w[i] * e; Add(x[i], w[i], 0, u, info); } else { double c = q / (1 - q); log += w[i] * Distributions.Log1p(-q); Add(x[i], -w[i] * c, w[i] * c / (1 - q), u, info); }
                }
                return log;
            }, start, confidence);
            var at = new double[p]; var b1 = m.Coefficients.Select(c => c.Value.Value).ToArray();
            for (int i = 0; i < n; i++) { double e = Matrix.Dot(x[i], b1), q = Math.Exp(e); double r = outcome[i] ? w[i] : -w[i] * q / (1 - q); for (int j = 0; j < p; j++) at[j] += r * x[i][j]; }
            if (Matrix.Dot(at, Matrix.Times(m.Covariance, at)) > 1e-8) throw new ModelException("The best fit has a risk of 100% for someone, so the risk ratios can't be estimated this way.");
            return m;
        }

        /// <summary>
        /// Logistic regression for matched sets, conditioning on the number of cases in each. Any number of cases and controls per set is handled exactly.
        /// Sets that are all cases or all controls say nothing about the odds ratios and are left out.
        /// </summary>
        public static RatioModel Matched(bool[] outcome, string[] sets, IReadOnlyList<Term> terms, double confidence = 0.95)
        {
            int n = outcome.Length; var x = Rows(terms, n, false, out var names); int p = names.Length; if (sets.Length != n) throw new ArgumentException("Every record needs a matched set.", nameof(sets));
            var groups = Enumerable.Range(0, n).GroupBy(i => sets[i]).Select(g => g.ToArray()).Where(g => g.Any(i => outcome[i]) && g.Any(i => !outcome[i])).ToArray();
            if (groups.Length == 0) throw new ArgumentException("No matched set has both a case and a control.", nameof(sets));
            return Fit(names, new double[p], (b, u, info) =>
            {
                double log = 0;
                foreach (var g in groups)
                {
                    int d = g.Count(i => outcome[i]); var e = g.Select(i => Matrix.Dot(x[i], b)).ToArray(); double top = e.Max();
                    // s[k] sums over every way of picking k people: total weight, then its first and second derivatives, all divided by that total
                    var s = new double[d + 1]; var s1 = Enumerable.Range(0, d + 1).Select(_ => new double[p]).ToArray(); var s2 = Enumerable.Range(0, d + 1).Select(_ => Matrix.Square(p)).ToArray(); double scale = 0; s[0] = 1;
                    for (int m = 0; m < g.Length; m++)
                    {
                        double t = Math.Exp(e[m] - top); var z = x[g[m]];
                        for (int k = Math.Min(d, m + 1); k >= 1; k--)
                        {
                            for (int j = 0; j < p; j++) { for (int l = 0; l < p; l++) s2[k][j][l] += t * (s2[k - 1][j][l] + s1[k - 1][j] * z[l] + z[j] * s1[k - 1][l] + s[k - 1] * z[j] * z[l]); }
                            for (int j = 0; j < p; j++) s1[k][j] += t * (s1[k - 1][j] + s[k - 1] * z[j]); s[k] += t * s[k - 1];
                        }
                        double big = s.Max(); if (big > 1e100) { for (int k = 0; k <= d; k++) { s[k] /= big; for (int j = 0; j < p; j++) { s1[k][j] /= big; for (int l = 0; l < p; l++) s2[k][j][l] /= big; } } scale += Math.Log(big); }
                    }
                    for (int m = 0; m < g.Length; m++) if (outcome[g[m]]) { log += e[m] - top; for (int j = 0; j < p; j++) u[j] += x[g[m]][j]; }
                    log -= Math.Log(s[d]) + scale; for (int j = 0; j < p; j++) { u[j] -= s1[d][j] / s[d]; for (int l = 0; l < p; l++) info[j][l] += s2[d][j][l] / s[d] - s1[d][j] / s[d] * (s1[d][l] / s[d]); }
                }
                return log;
            }, null, confidence);
        }
    }
}
