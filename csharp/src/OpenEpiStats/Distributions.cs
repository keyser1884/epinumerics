using System;

namespace OpenEpiStats
{
    /// <summary>Probability distributions. Tails are computed directly, so very small p-values keep their accuracy.</summary>
    public static class Distributions
    {
        private const double LnSqrt2Pi = 0.918938533204672741780329736406;
        private static readonly double[] Lanczos = {
            0.99999999999999709182, 57.156235665862923517, -59.597960355475491248, 14.136097974741747174, -0.49191381609762019978,
            .33994649984811888699e-4, .46523628927048575665e-4, -.98374475304879564677e-4, .15808870322491248884e-3, -.21026444172410488319e-3,
            .21743961811521264320e-3, -.16431810653676389022e-3, .84418223983852743293e-4, -.26190838401581408670e-4, .36899182659531624087e-5 };

        /// <summary>Natural log of the gamma function, for x above 0.</summary>
        public static double LogGamma(double x)
        {
            if (!(x > 0)) return double.NaN;
            if (x >= 15) return (x - 0.5) * Math.Log(x) - x + LnSqrt2Pi + StirlingSeries(x);
            double sum = Lanczos[0], t = x + 5.24218750000000000;
            for (int i = 1; i < Lanczos.Length; i++) sum += Lanczos[i] / (x + i);
            return (x + 0.5) * Math.Log(t) - t + Math.Log(2.5066282746310005 * sum / x);
        }
        public static double LogFactorial(double n) => LogGamma(n + 1);

        private static double StirlingSeries(double x)
        {
            double r = 1 / (x * x);
            return (1.0 / 12 - r * (1.0 / 360 - r * (1.0 / 1260 - r * (1.0 / 1680 - r * (1.0 / 1188 - r * 691.0 / 360360))))) / x;
        }
        // log(n!) minus Stirling's formula
        private static double StirlingError(double n) => n >= 15 ? StirlingSeries(n) : LogGamma(n + 1) - (n + 0.5) * Math.Log(n) + n - LnSqrt2Pi;

        // x log(x/m) + m - x without cancellation when x is near m
        private static double Deviance(double x, double m)
        {
            if (Math.Abs(x - m) < 0.1 * (x + m))
            {
                double v = (x - m) / (x + m), s = (x - m) * v, e = 2 * x * v; v *= v;
                for (int j = 1; j < 1000; j++) { e *= v; double next = s + e / (2 * j + 1); if (next == s) return s; s = next; }
            }
            return x * Math.Log(x / m) + m - x;
        }

        // m^x e^-m / Gamma(x+1), x need not be whole
        private static double PoissonTerm(double x, double m)
        {
            if (m == 0) return x == 0 ? 1 : 0;
            if (x == 0) return Math.Exp(-m);
            return Math.Exp(-StirlingError(x) - Deviance(x, m)) / Math.Sqrt(2 * Math.PI * x);
        }
        // Binomial term with q = 1 - p given separately, x need not be whole
        private static double BinomialTerm(double x, double n, double p, double q)
        {
            if (p == 0) return x == 0 ? 1 : 0;
            if (q == 0) return x == n ? 1 : 0;
            if (x == 0) return Math.Exp(n * (p < 0.5 ? Log1p(-p) : Math.Log(q)));
            if (x == n) return Math.Exp(n * (q < 0.5 ? Log1p(-q) : Math.Log(p)));
            double e = StirlingError(n) - StirlingError(x) - StirlingError(n - x) - Deviance(x, n * p) - Deviance(n - x, n * q);
            return Math.Exp(e) * Math.Sqrt(n / (2 * Math.PI * x * (n - x)));
        }
        internal static double Log1p(double x)
        {
            double u = 1 + x;
            return u == 1 ? x : Math.Log(u) * x / (u - 1);
        }

        // Regularised incomplete gamma: lower (P) and upper (Q)
        private static void IncompleteGamma(double a, double x, out double lower, out double upper)
        {
            if (x <= 0) { lower = 0; upper = 1; return; }
            if (double.IsInfinity(x)) { lower = 1; upper = 0; return; }
            double front = PoissonTerm(a, x);
            if (x < a + 1)
            {
                double term = 1, sum = 1;
                for (double n = 1; n < 1e7 && term > sum * 1e-17; n++) { term *= x / (a + n); sum += term; }
                lower = Math.Min(1, front * sum); upper = 1 - lower;
            }
            else
            {
                const double tiny = 1e-300;
                double b = x + 1 - a, c = 1 / tiny, d = 1 / b, h = d;
                for (double i = 1; i < 1e7; i++)
                {
                    double an = -i * (i - a); b += 2;
                    d = an * d + b; if (Math.Abs(d) < tiny) d = tiny;
                    c = b + an / c; if (Math.Abs(c) < tiny) c = tiny;
                    d = 1 / d; double del = d * c; h *= del;
                    if (Math.Abs(del - 1) < 1e-16) break;
                }
                upper = Math.Min(1, front * a * h); lower = 1 - upper;
            }
        }

        // Regularised incomplete beta I_x(a,b), with y = 1 - x given separately, and its complement
        private static void IncompleteBeta(double a, double b, double x, double y, out double lower, out double upper)
        {
            if (x <= 0) { lower = 0; upper = 1; return; }
            if (y <= 0) { lower = 1; upper = 0; return; }
            double front = BinomialTerm(a, a + b, x, y) * a * b / (a + b);
            if (x < (a + 1) / (a + b + 2)) { lower = Math.Min(1, front * BetaFraction(a, b, x) / a); upper = 1 - lower; }
            else { upper = Math.Min(1, front * BetaFraction(b, a, y) / b); lower = 1 - upper; }
        }
        private static double BetaFraction(double a, double b, double x)
        {
            const double tiny = 1e-300;
            double c = 1, d = 1 - (a + b) * x / (a + 1); if (Math.Abs(d) < tiny) d = tiny; d = 1 / d;
            double h = d;
            for (double m = 1; m < 1e7; m++)
            {
                double m2 = 2 * m, aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2));
                d = 1 + aa * d; if (Math.Abs(d) < tiny) d = tiny; c = 1 + aa / c; if (Math.Abs(c) < tiny) c = tiny; d = 1 / d; h *= d * c;
                aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1));
                d = 1 + aa * d; if (Math.Abs(d) < tiny) d = tiny; c = 1 + aa / c; if (Math.Abs(c) < tiny) c = tiny; d = 1 / d;
                double del = d * c; h *= del;
                if (Math.Abs(del - 1) < 1e-16) break;
            }
            return h;
        }

        /// <summary>P(Z &gt; z) for the standard normal.</summary>
        public static double NormalUpper(double z)
        {
            if (double.IsNaN(z)) return z;
            IncompleteGamma(0.5, z * z / 2, out double lower, out double upper);
            return z >= 0 ? upper / 2 : 0.5 + lower / 2;
        }
        /// <summary>P(X &gt; x) for chi-square.</summary>
        public static double ChiSquareUpper(double x, double df)
        {
            if (double.IsNaN(x) || !(df > 0)) return double.NaN;
            IncompleteGamma(df / 2, x / 2, out _, out double upper);
            return upper;
        }
        /// <summary>P(T &gt; t) for Student's t.</summary>
        public static double TUpper(double t, double df)
        {
            if (double.IsNaN(t) || !(df > 0)) return double.NaN;
            if (double.IsInfinity(t)) return t > 0 ? 0 : 1;
            double s = df + t * t;
            IncompleteBeta(df / 2, 0.5, df / s, t * t / s, out double tail, out _);
            return t >= 0 ? tail / 2 : 1 - tail / 2;
        }
        /// <summary>Two-sided p-value for Student's t.</summary>
        public static double TTwoSided(double t, double df) => 2 * TUpper(Math.Abs(t), df);
        /// <summary>P(F &gt; f) for the F distribution.</summary>
        public static double FUpper(double f, double df1, double df2)
        {
            if (double.IsNaN(f) || !(df1 > 0) || !(df2 > 0)) return double.NaN;
            if (f <= 0) return 1;
            if (double.IsInfinity(f)) return 0;
            double s = df1 * f + df2;
            IncompleteBeta(df2 / 2, df1 / 2, df2 / s, df1 * f / s, out double tail, out _);
            return tail;
        }
        /// <summary>P(X = x) for the binomial.</summary>
        public static double BinomialPoint(double x, double n, double p) => x < 0 || x > n ? 0 : BinomialTerm(x, n, p, 1 - p);
        /// <summary>P(X &lt;= x) for the binomial.</summary>
        public static double BinomialLower(double x, double n, double p)
        {
            if (x < 0) return 0;
            if (x >= n) return 1;
            IncompleteBeta(x + 1, n - x, p, 1 - p, out _, out double upper);
            return upper;
        }
        /// <summary>P(X &gt;= x) for the binomial.</summary>
        public static double BinomialUpper(double x, double n, double p)
        {
            if (x <= 0) return 1;
            if (x > n) return 0;
            IncompleteBeta(x, n - x + 1, p, 1 - p, out double lower, out _);
            return lower;
        }
        /// <summary>P(X = x) for the Poisson.</summary>
        public static double PoissonPoint(double x, double mean) => x < 0 ? 0 : PoissonTerm(x, mean);
        /// <summary>P(X &lt;= x) for the Poisson.</summary>
        public static double PoissonLower(double x, double mean)
        {
            if (x < 0) return 0;
            IncompleteGamma(x + 1, mean, out _, out double upper);
            return upper;
        }
        /// <summary>P(X &gt;= x) for the Poisson.</summary>
        public static double PoissonUpper(double x, double mean)
        {
            if (x <= 0) return 1;
            IncompleteGamma(x, mean, out double lower, out _);
            return lower;
        }

        /// <summary>The z with P(Z &gt; z) = p.</summary>
        public static double NormalUpperQuantile(double p)
        {
            Check.Inside(p, nameof(p));
            return p > 0.5 ? -SolveDecreasing(NormalUpper, 1 - p) : p == 0.5 ? 0 : SolveDecreasing(NormalUpper, p);
        }
        /// <summary>The t with P(|T| &gt; t) = p.</summary>
        public static double TTwoSidedQuantile(double p, double df)
        {
            Check.Inside(p, nameof(p)); Check.Positive(df, nameof(df));
            return SolveDecreasing(t => TTwoSided(t, df), p);
        }
        /// <summary>The p with I_p(a,b) = share, where I is the beta distribution function.</summary>
        internal static double BetaQuantile(double share, double a, double b)
        {
            double lo = 0, hi = 1;
            for (int i = 0; i < 1100; i++)
            {
                double mid = (lo + hi) / 2; if (mid <= lo || mid >= hi) break;
                IncompleteBeta(a, b, mid, 1 - mid, out double lower, out _);
                if (lower < share) lo = mid; else hi = mid;
            }
            return (lo + hi) / 2;
        }
        // Solves f(x) = target for x >= 0, where f decreases
        private static double SolveDecreasing(Func<double, double> f, double target)
        {
            double lo = 0, hi = 1;
            while (f(hi) > target) { lo = hi; hi *= 2; if (double.IsInfinity(hi)) return hi; }
            for (int i = 0; i < 1100; i++)
            {
                double mid = (lo + hi) / 2; if (mid <= lo || mid >= hi) break;
                if (f(mid) > target) lo = mid; else hi = mid;
            }
            return (lo + hi) / 2;
        }
    }
}
