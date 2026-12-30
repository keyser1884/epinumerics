using System;
using System.Collections.Generic;
using System.Linq;

namespace OpenEpiStats
{
    /// <summary>One variable in a model, as one or more numeric columns.</summary>
    public sealed class Term
    {
        public IReadOnlyList<string> Names { get; }
        /// <summary>Columns[j][i] is column j for record i.</summary>
        public IReadOnlyList<double[]> Columns { get; }
        private Term(string[] names, double[][] columns) { Names = names; Columns = columns; }

        public static Term Numeric(string name, double[] values) { Check.Finite(values, name); return new Term(new[] { name }, new[] { values }); }

        /// <summary>A 0/1 column for each level except the reference, which is the first in order unless given.</summary>
        public static Term Categorical(string name, string[] values, string? reference = null)
        {
            if (values.Any(v => v is null)) throw new ArgumentException("Remove records with missing values first.", name);
            var levels = values.Distinct().OrderBy(v => v, StringComparer.Ordinal).ToList(); string first = reference ?? levels[0];
            if (!levels.Remove(first)) throw new ArgumentException($"There are no records with the reference level '{first}'.", name);
            if (levels.Count == 0) throw new ArgumentException("Needs at least two levels.", name);
            return new Term(levels.Select(l => $"{name} ({l}/{first})").ToArray(), levels.Select(l => values.Select(v => v == l ? 1.0 : 0.0).ToArray()).ToArray());
        }

        /// <summary>Products of every pair of columns.</summary>
        public static Term Interaction(Term a, Term b)
        {
            if (a.Columns[0].Length != b.Columns[0].Length) throw new ArgumentException("Every variable needs one value per record.");
            return new Term(a.Names.SelectMany(x => b.Names.Select(y => $"{x} * {y}")).ToArray(), a.Columns.SelectMany(x => b.Columns.Select(y => x.Zip(y, (p, q) => p * q).ToArray())).ToArray());
        }
    }

    /// <summary>Raised when a model has no usable answer: too much overlap between variables, perfect prediction, or no convergence.</summary>
    public sealed class ModelException : Exception { public ModelException(string message) : base(message) { } }

    // Symmetric positive definite matrices, scaled so units of measurement don't matter
    internal static class Matrix
    {
        internal static double[][] Square(int n) => Enumerable.Range(0, n).Select(_ => new double[n]).ToArray();

        internal static double[][] Inverse(double[][] m)
        {
            int n = m.Length; var scale = new double[n]; var L = Square(n);
            for (int i = 0; i < n; i++) { if (!(m[i][i] > 0) || double.IsInfinity(m[i][i])) throw new ModelException("The model can't be fitted. A variable may never change, or may predict the outcome perfectly."); scale[i] = 1 / Math.Sqrt(m[i][i]); }
            for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++)
            {
                double s = m[i][j] * scale[i] * scale[j]; for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
                if (i != j) L[i][j] = s / L[j][j];
                else { if (!(s > 1e-11)) throw new ModelException("The model can't be fitted because one variable can be worked out from the others."); L[i][i] = Math.Sqrt(s); }
            }
            var inv = Square(n); var y = new double[n];
            for (int c = 0; c < n; c++)
            {
                for (int i = 0; i < n; i++) { double s = i == c ? 1 : 0; for (int k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
                for (int i = n - 1; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < n; k++) s -= L[k][i] * inv[k][c]; inv[i][c] = s / L[i][i]; }
            }
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) inv[i][j] *= scale[i] * scale[j];
            return inv;
        }
        internal static double[] Times(double[][] m, double[] v) => m.Select(r => r.Zip(v, (a, b) => a * b).Sum()).ToArray();
        internal static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
    }
}
