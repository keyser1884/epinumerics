using System;
using System.Collections.Generic;
using System.Linq;

namespace OpenEpiStats
{
    public sealed record RowsByColumnsResult(TestResult ChiSquare, double LowestExpected);

    /// <summary>Tables with any number of rows and columns.</summary>
    public static class RowsByColumns
    {
        public static RowsByColumnsResult ChiSquare(double[][] counts)
        {
            Margins(counts, out var rows, out var cols, out double n);
            double x2 = 0, low = double.PositiveInfinity;
            for (int i = 0; i < rows.Length; i++) for (int j = 0; j < cols.Length; j++) { double e = rows[i] * cols[j] / n, d = counts[i][j] - e; x2 += d * d / e; low = Math.Min(low, e); }
            double df = (rows.Length - 1) * (cols.Length - 1);
            return new RowsByColumnsResult(new TestResult(x2, df, Distributions.ChiSquareUpper(x2, df)), low);
        }

        private static void Margins(double[][] counts, out double[] rows, out double[] cols, out double n)
        {
            if (counts is null || counts.Length < 2 || counts[0].Length < 2) throw new ArgumentException("Needs at least two rows and two columns.", nameof(counts));
            int k = counts[0].Length;
            foreach (var r in counts) { if (r.Length != k) throw new ArgumentException("Every row needs the same number of columns.", nameof(counts)); foreach (var x in r) Check.Count(x, nameof(counts)); }
            rows = counts.Select(r => r.Sum()).ToArray(); cols = Enumerable.Range(0, k).Select(j => counts.Sum(r => r[j])).ToArray(); n = rows.Sum();
            if (rows.Contains(0) || cols.Contains(0)) throw new ArgumentException("Every row and column needs a total above 0.", nameof(counts));
        }

        /// <summary>
        /// Fisher's exact test: the chance, with these margins, of a table no more likely than the one observed.
        /// Written for this library; it is not derived from the FEXACT routine Epi Info uses.
        /// Throws InvalidOperationException when the table needs more than <paramref name="maxSteps"/> steps.
        /// </summary>
        /// <remarks>
        /// Columns are filled one at a time. Only what each row has left matters for the rest, so partial tables with the same
        /// remainders are handled together. When even the likeliest completion is unlikely enough, all completions count and their
        /// combined probability is known; when even the unlikeliest is too likely, none count.
        /// </remarks>
        public static double FisherExact(double[][] counts, long maxSteps = 50_000_000)
        {
            Margins(counts, out var r, out var c, out double n);
            if (n > 100000) throw new InvalidOperationException("This table is too large for the exact test.");
            if (r.Length > c.Length) { var t = r; r = c; c = t; }
            return new Fisher(r.Select(x => (int)x).OrderBy(x => x).ToArray(), c.Select(x => (int)x).OrderByDescending(x => x).ToArray(), counts, (int)n, maxSteps).Run();
        }

        private sealed class Fisher
        {
            private readonly int[] rows, cols; private readonly double[] lf; private readonly double constant, limit; private long steps;
            private readonly Dictionary<Key, (double Max, double Min)>[] range; private readonly double[] colFactorials;

            internal Fisher(int[] rows, int[] cols, double[][] counts, int n, long maxSteps)
            {
                this.rows = rows; this.cols = cols; steps = maxSteps;
                lf = new double[n + 1]; for (int i = 2; i <= n; i++) lf[i] = lf[i - 1] + Math.Log(i);
                constant = rows.Sum(x => lf[x]) + cols.Sum(x => lf[x]) - lf[n];
                limit = constant - counts.Sum(row => row.Sum(x => lf[(int)x])) + 1e-7; // the same allowance for rounding that R uses
                range = cols.Select(_ => new Dictionary<Key, (double, double)>()).ToArray();
                colFactorials = new double[cols.Length + 1]; for (int j = cols.Length - 1; j >= 0; j--) colFactorials[j] = colFactorials[j + 1] + lf[cols[j]];
            }

            // Every way to fill column j, as what is left in each row and the log weight of the column
            private void Fill(int[] left, int j, Action<Key, double> visit)
            {
                var rest = new int[left.Length]; var room = new int[left.Length + 1];
                for (int i = left.Length - 1; i >= 0; i--) room[i] = room[i + 1] + left[i];
                void Go(int i, int need, double weight)
                {
                    if (i == left.Length - 1)
                    {
                        if (--steps < 0) throw new InvalidOperationException("This table is too large for the exact test.");
                        rest[i] = left[i] - need; visit(new Key(rest), weight - lf[need]); return;
                    }
                    for (int x = Math.Max(0, need - room[i + 1]); x <= Math.Min(left[i], need); x++) { rest[i] = left[i] - x; Go(i + 1, need - x, weight - lf[x]); }
                }
                Go(0, cols[j], 0);
            }

            // Largest and smallest log weight of any completion from column j on
            private (double Max, double Min) Range(Key left, int j)
            {
                if (j == cols.Length - 1) { double s = -left.Rows.Sum(x => lf[x]); return (s, s); }
                if (range[j].TryGetValue(left, out var known)) return known;
                double max = double.NegativeInfinity, min = double.PositiveInfinity;
                Fill(left.Rows, j, (next, weight) => { var r = Range(next, j + 1); max = Math.Max(max, weight + r.Max); min = Math.Min(min, weight + r.Min); });
                return range[j][left] = (max, min);
            }

            internal double Run()
            {
                double p = 0;
                var now = new Dictionary<Key, Dictionary<long, (double Log, double Count)>> { [new Key(rows)] = new() { [0] = (constant, 1) } };
                for (int j = 0; j < cols.Length && now.Count > 0; j++)
                {
                    var next = new Dictionary<Key, Dictionary<long, (double, double)>>();
                    foreach (var node in now)
                    {
                        var r = Range(node.Key, j); var open = new List<(double Log, double Count)>();
                        double all = lf[node.Key.Rows.Sum()] - node.Key.Rows.Sum(x => lf[x]) - colFactorials[j];
                        foreach (var path in node.Value.Values)
                        {
                            if (path.Log + r.Max <= limit) p += path.Count * Math.Exp(path.Log + all);
                            else if (path.Log + r.Min <= limit) open.Add(path);
                        }
                        if (open.Count == 0) continue;
                        Fill(node.Key.Rows, j, (key, weight) =>
                        {
                            if (!next.TryGetValue(key, out var paths)) next[key] = paths = new();
                            steps -= open.Count;
                            foreach (var path in open)
                            {
                                double log = path.Log + weight; long id = (long)Math.Round(log * 1e10);
                                paths[id] = paths.TryGetValue(id, out var same) ? (same.Item1, same.Item2 + path.Count) : (log, path.Count);
                            }
                        });
                    }
                    now = next;
                }
                return Math.Min(1, p);
            }

            private readonly struct Key : IEquatable<Key>
            {
                internal readonly int[] Rows; private readonly int hash;
                internal Key(int[] rows) { Rows = (int[])rows.Clone(); Array.Sort(Rows); int h = 17; foreach (int x in Rows) h = unchecked(h * 1000003 + x); hash = h; }
                public bool Equals(Key o) { if (hash != o.hash) return false; for (int i = 0; i < Rows.Length; i++) if (Rows[i] != o.Rows[i]) return false; return true; }
                public override bool Equals(object? o) => o is Key k && Equals(k);
                public override int GetHashCode() => hash;
            }
        }
    }
}
