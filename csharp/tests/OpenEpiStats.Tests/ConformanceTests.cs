using System.Globalization;
using System.Text.Json;
using Xunit;
namespace OpenEpiStats.Tests;

/// <summary>Checks the library against conformance/, which holds inputs and independently calculated answers.</summary>
public class ConformanceTests
{
    static object[] E(Estimate e) => [e.Value, e.Lower, e.Upper];
    static object[] T(TestResult t) => [t.Statistic, t.DegreesOfFreedom, t.PValue];
    static double[] D(JsonElement e) => e.EnumerateArray().Select(x => x.GetDouble()).ToArray();
    static double[][] DD(JsonElement e) => e.EnumerateArray().Select(D).ToArray();
    static string[] S(JsonElement e) => e.EnumerateArray().Select(x => x.GetString()!).ToArray();
    static object[] C(CountProbabilities c) => [c.Below, c.AtMost, c.Exactly, c.AtLeast, c.Above, c.TwoTail];
    static object[] G(Summary s) => [s.Count, s.Sum, s.Mean, s.Variance, s.StandardDeviation, s.Minimum, s.Q1, s.Median, s.Q3, s.Maximum, s.Mode];
    static object[]? M(MeanDifference? m) => m is null ? null : E(m.Difference).Concat(T(m.T)).ToArray();

    static bool[] B(JsonElement e) => D(e).Select(v => v != 0).ToArray();
    static double[]? W(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : D(e);
    static Term[] X(JsonElement e) => DD(e).Select((c, j) => Term.Numeric($"x{j}", c)).ToArray();
    static object[] Col(Coefficient[] c, Func<Coefficient, double> f) => c.Select(v => (object)f(v)).ToArray();
    static Dictionary<string, object?> Q(RatioModel r) => new() { ["b"] = Col(r.Coefficients, c => c.Value.Value), ["se"] = Col(r.Coefficients, c => c.StandardError), ["lower"] = Col(r.Coefficients, c => c.Value.Lower), ["upper"] = Col(r.Coefficients, c => c.Value.Upper), ["p"] = Col(r.Coefficients, c => c.Test.PValue), ["ll"] = r.LogLikelihood, ["score"] = T(r.Score), ["lr"] = T(r.LikelihoodRatio) };

    static Dictionary<string, object?> Run(string method, JsonElement[] a)
    {
        double N(int i) => a[i].GetDouble();
        switch (method)
        {
            case "twoByTwo": { var r = Tables.TwoByTwo(N(0), N(1), N(2), N(3)); return new() { ["x2"] = T(r.Uncorrected), ["mh"] = T(r.MantelHaenszel), ["yates"] = T(r.Yates), ["odds"] = E(r.OddsRatio), ["risk"] = E(r.RiskRatio), ["fisherLimits"] = new object[] { r.ExactOddsRatio.Lower, r.ExactOddsRatio.Upper }, ["one"] = r.FisherOneTail, ["two"] = r.FisherTwoTail }; }
            case "chi2": return new() { ["p"] = Distributions.ChiSquareUpper(N(0), N(1)) };
            case "t": return new() { ["p"] = Distributions.TUpper(N(0), N(1)) };
            case "f": return new() { ["p"] = Distributions.FUpper(N(0), N(1), N(2)) };
            case "normal": return new() { ["p"] = Distributions.NormalUpper(N(0)) };
            case "normalQuantile": return new() { ["z"] = Distributions.NormalUpperQuantile(N(0)) };
            case "tQuantile": return new() { ["t"] = Distributions.TTwoSidedQuantile(N(0), N(1)) };
            case "binomial": return new() { ["p"] = C(Rates.Binomial(N(0), N(1), N(2))) };
            case "poisson": return new() { ["p"] = C(Rates.Poisson(N(0), N(1))) };
            case "exactProportion": return new() { ["ci"] = E(Rates.ExactProportion(N(0), N(1))) };
            case "wilson": return new() { ["ci"] = E(Rates.WilsonProportion(N(0), N(1))) };
            case "fleiss": return new() { ["ci"] = E(Rates.FleissProportion(N(0), N(1))) };
            case "frequencyLimits": return new() { ["ci"] = E(Rates.FrequencyLimits(N(0), N(1))) };
            case "stratified": { var r = Tables.Stratified(DD(a[0]).Select(t => new Table2x2(t[0], t[1], t[2], t[3])).ToArray()); return new() { ["odds"] = E(r.OddsRatio), ["risk"] = E(r.RiskRatio), ["exact"] = E(r.ExactOddsRatio), ["x2"] = T(r.Uncorrected), ["corrected"] = T(r.Corrected), ["oddsAgree"] = T(r.OddsRatioHomogeneity), ["riskAgree"] = T(r.RiskRatioHomogeneity), ["breslowDay"] = T(r.BreslowDayTarone) }; }
            case "trend": { var r = Tables.Trend(D(a[0]), D(a[1]), D(a[2])); return new() { ["x2"] = T(r.Trend), ["odds"] = r.OddsRatios.Cast<object>().ToArray() }; }
            case "matchedPairs": { var r = Tables.MatchedPairs(N(0), N(1)); return new() { ["odds"] = E(r.OddsRatio), ["exact"] = E(r.ExactOddsRatio), ["mcnemar"] = T(r.McNemar), ["corrected"] = T(r.McNemarCorrected), ["one"] = r.ExactOneTail, ["two"] = r.ExactTwoTail }; }
            case "cochranQ": return new() { ["q"] = T(Tables.CochranQ(DD(a[0]).Select(r => r.Select(x => x != 0).ToArray()).ToArray())) };
            case "rowsByColumns": { var t = DD(a[0]); var r = RowsByColumns.ChiSquare(t); return new() { ["x2"] = T(r.ChiSquare), ["lowest"] = r.LowestExpected, ["fisher"] = RowsByColumns.FisherExact(t) }; }
            case "twoGroups": { var r = SampleSize.TwoGroups(N(0), N(1), N(2), N(3), N(4)); return new() { ["sizes"] = new object[] { r.Kelsey.First, r.Kelsey.Second, r.Fleiss.First, r.Fleiss.Second, r.FleissCorrected.First, r.FleissCorrected.Second } }; }
            case "populationSurvey": return new() { ["n"] = SampleSize.PopulationSurvey(N(0), N(1), N(2), N(3), N(4), (int)N(5)) };
            case "oneSampleT": return new() { ["t"] = T(Means.OneSampleT(D(a[0]))) };
            case "compareMeans": { var r = Means.Compare(DD(a[0])); return new() { ["groups"] = r.Groups.Select(G).ToArray(), ["anova"] = new object[] { r.Anova.BetweenSquares, r.Anova.BetweenDf, r.Anova.WithinSquares, r.Anova.WithinDf, r.Anova.F, r.Anova.PValue }, ["bartlett"] = T(r.Bartlett), ["kruskal"] = T(r.KruskalWallis), ["equal"] = M(r.EqualVariance), ["unequal"] = M(r.UnequalVariance) }; }
            case "survey":
                {
                    var w = D(a[2]); var d = new SurveyDesign(w.Length, S(a[0]), S(a[1]), w); var row = S(a[3]); var col = S(a[4]); var y = D(a[5]);
                    var q = ComplexSamples.Ratios(d, row, col); var diff = ComplexSamples.MeanDifference(d, y, row); object[] Mean(SurveyMean m) => E(m.Mean).Append(m.StandardError).ToArray();
                    return new() { ["df"] = (double)d.DegreesOfFreedom, ["single"] = (double)d.SingleClusterStrata, ["cells"] = ComplexSamples.Table(d, row, col).Select(c => new object[] { c.Count, c.WeightedCount, c.Percent.Value, c.Percent.Lower, c.Percent.Upper, c.StandardError, c.LogitLower, c.LogitUpper, c.ColumnPercent, c.DesignEffect }).ToArray(),
                        ["odds"] = E(q.OddsRatio), ["risk"] = E(q.RiskRatio), ["rd"] = E(q.RiskDifference).Append(q.RiskDifferenceError).ToArray(), ["mean"] = Mean(ComplexSamples.Mean(d, y)), ["means"] = ComplexSamples.Means(d, y, row).Select(Mean).ToArray(), ["diff"] = E(diff.Difference).Append(diff.StandardError).ToArray() };
                }
            case "epiWeek": { var r = EpiWeek.Of(DateTime.Parse(a[0].GetString()!, CultureInfo.InvariantCulture)); return new() { ["week"] = new object[] { (double)r.Year, (double)r.Week } }; }
            case "growth": { double z = Growth.ZScore(N(0), N(1), N(2), N(3)); return new() { ["z"] = z, ["who"] = Growth.ZScoreWho(N(0), N(1), N(2), N(3)), ["percentile"] = Growth.Percentile(z) }; }
            case "linear": { var r = Regression.Linear(D(a[0]), X(a[1]), W(a[2]), a[3].GetBoolean()); return new() { ["b"] = Col(r.Coefficients, c => c.Value.Value), ["se"] = Col(r.Coefficients, c => c.StandardError), ["lower"] = Col(r.Coefficients, c => c.Value.Lower), ["upper"] = Col(r.Coefficients, c => c.Value.Upper), ["p"] = Col(r.Coefficients, c => c.Test.PValue), ["r2"] = r.RSquared, ["df"] = r.ResidualDf, ["sse"] = r.ResidualSquares, ["f"] = T(r.F) }; }
            case "pearson": { var r = Regression.Pearson(D(a[0]), D(a[1])); return new() { ["r"] = r.R, ["p"] = r.T.PValue }; }
            case "spearman": { var r = Regression.Spearman(D(a[0]), D(a[1])); return new() { ["r"] = r.R, ["p"] = r.T.PValue }; }
            case "logistic": return Q(Regression.Logistic(B(a[0]), X(a[1]), W(a[2])));
            case "logBinomial": return Q(Regression.LogBinomial(B(a[0]), X(a[1]), W(a[2])));
            case "matched": return Q(Regression.Matched(B(a[0]), S(a[1]), X(a[2])));
            case "cox": return Q(Survival.Cox(D(a[0]), B(a[1]), X(a[2]), S(a[3]), null, W(a[4]), a[5].GetString() == "efron" ? Ties.Efron : Ties.Breslow));
            case "survival": { var r = Survival.Compare(D(a[0]), B(a[1]), S(a[2])); return new() { ["logrank"] = T(r.LogRank), ["wilcoxon"] = T(r.Wilcoxon), ["curves"] = r.Curves.Select(c => c.Points.Where(p => p.Events > 0).Select(p => new object[] { p.Time, p.Survival, p.StandardError }).ToArray()).ToArray() }; }
            default: throw new NotSupportedException(method);
        }
    }

    static readonly string[] Fitted = ["compareMeans", "linear", "pearson", "spearman", "logistic", "logBinomial", "matched", "cox", "survival"];

    // Relative tolerance, with a little absolute slack for differences between much larger numbers; the survey answers come from numerical differentiation, so they are only good to about 7 figures
    static void Same(object? got, JsonElement want, double tol, double slack, string at, List<string> bad)
    {
        if (want.ValueKind == JsonValueKind.Array)
        {
            var g = ((System.Collections.IEnumerable)got!).Cast<object>().ToArray(); if (g.Length != want.GetArrayLength()) { bad.Add($"{at}: length"); return; }
            for (int i = 0; i < g.Length; i++) Same(g[i], want[i], tol, slack, $"{at}[{i}]", bad); return;
        }
        double x = (double)got!;
        bool ok = want.ValueKind == JsonValueKind.Null ? double.IsNaN(x) : want.ValueKind == JsonValueKind.String ? double.IsPositiveInfinity(x) : Math.Abs(x - want.GetDouble()) <= Math.Max(tol * Math.Abs(want.GetDouble()), want.GetDouble() == 0 ? 1e-9 : slack);
        if (!ok) bad.Add($"{at}: got {x:R}, expected {want}");
    }

    public static TheoryData<string> Methods() => new(Cases().Select(c => c.RootElement.GetProperty("method").GetString()!).Distinct());
    static IEnumerable<JsonDocument> Cases() => File.ReadLines(Path.Combine(AppContext.BaseDirectory, "cases.jsonl")).Select(l => JsonDocument.Parse(l));

    [Theory, MemberData(nameof(Methods))]
    public void Matches_independent_answers(string method)
    {
        var bad = new List<string>(); int n = 0;
        foreach (var c in Cases())
        {
            var r = c.RootElement; if (r.GetProperty("method").GetString() != method) continue; n++;
            var a = r.GetProperty("args"); string at = a.ToString(); at = at.Length > 120 ? at[..120] : at;
            var got = Run(method, a.EnumerateArray().ToArray());
            foreach (var p in r.GetProperty("expect").EnumerateObject()) Same(got[p.Name], p.Value, method == "survey" ? 1e-7 : 1e-8, Fitted.Contains(method) ? 1e-9 : 0, $"{at} {p.Name}", bad);
        }
        Assert.True(n > 0 && bad.Count == 0, $"{bad.Count} wrong in {n} cases\n" + string.Join("\n", bad.Take(12)));
    }

    [Fact]
    public void Two_by_two_matches_independent_answers()
    {
        var lines = File.ReadAllLines(Path.Combine(AppContext.BaseDirectory, "twobytwo.csv")); var bad = new System.Collections.Concurrent.ConcurrentBag<string>(); Assert.True(lines.Length > 7000);
        Parallel.ForEach(lines.Skip(1), line =>
        {
            var v = line.Split(','); double N(string s) => s == "" ? double.NaN : s == "inf" ? double.PositiveInfinity : double.Parse(s, CultureInfo.InvariantCulture); var r = Tables.TwoByTwo(N(v[0]), N(v[1]), N(v[2]), N(v[3]));
            double[] got = [r.FisherOneTail, r.FisherTwoTail, r.MidP, r.ExactOddsRatio.Value, r.ExactOddsRatio.Lower, r.MidPOddsRatio.Lower, r.ExactOddsRatio.Upper, r.MidPOddsRatio.Upper, r.Uncorrected.Statistic, r.MantelHaenszel.Statistic, r.Yates.Statistic, r.Uncorrected.PValue, r.MantelHaenszel.PValue, r.Yates.PValue,
                r.OddsRatio.Value, r.OddsRatio.Lower, r.OddsRatio.Upper, r.RiskRatio.Value, r.RiskRatio.Lower, r.RiskRatio.Upper, r.RiskDifference.Value, r.RiskDifference.Lower, r.RiskDifference.Upper, r.LowestExpected];
            for (int i = 0; i < got.Length; i++) { double w = N(v[i + 4]); if (!(got[i] == w || double.IsNaN(got[i]) && double.IsNaN(w) || Math.Abs(got[i] - w) <= Math.Max(1e-8 * Math.Abs(w), 1e-12))) bad.Add($"{line[..Math.Min(30, line.Length)]} #{i}: {got[i]:R} vs {w:R}"); }
        });
        Assert.True(bad.IsEmpty, $"{bad.Count} wrong\n" + string.Join("\n", bad.Take(12)));
    }

    /// <summary>The answers CDC published with Epi Info's own tests. "within" is the tolerance its tests used.</summary>
    [Theory, InlineData("twoByTwo"), InlineData("binomial"), InlineData("linear"), InlineData("logistic")]
    public void Matches_CDCs_published_answers(string method)
    {
        var bad = new List<string>(); int n = 0;
        foreach (var line in File.ReadLines(Path.Combine(AppContext.BaseDirectory, "cdc.jsonl")).Where(l => l.StartsWith($"{{\"method\": \"{method}\"")))
        {
            var r = JsonDocument.Parse(line).RootElement; var a = r.GetProperty("args"); string at = a.ToString(); n++; var got = Run(method, a.EnumerateArray().ToArray());
            foreach (var p in r.GetProperty("expect").EnumerateObject()) Same(got[p.Name], p.Value, 0, r.GetProperty("within").GetDouble(), $"{at[..Math.Min(50, at.Length)]} {p.Name}", bad);
        }
        Assert.True(n >= 99 && bad.Count == 0, $"{bad.Count} wrong in {n} cases\n" + string.Join("\n", bad.Take(12)));
    }

    [Fact]
    public void Says_so_when_a_model_has_no_answer()
    {
        bool[] y = [false, false, false, true, true, true, false, true]; Term Num(params double[] v) => Term.Numeric("x", v);
        (string, Action)[] hopeless = [
            ("perfect prediction", () => Regression.Logistic(y, [Num(1, 2, 3, 4, 5, 6, 3, 7)])),
            ("the same thing twice", () => Regression.Logistic(y, [Num(1, 2, 3, 4, 5, 6, 9, 1), Num(2, 4, 6, 8, 10, 12, 18, 2)])),
            ("never changes", () => Regression.Linear([1, 2, 3, 5], [Num(7, 7, 7, 7)])),
            ("perfect order", () => Survival.Cox([1, 2, 3, 4], [true, true, true, true], [Num(4, 3, 2, 1)])),
            ("risk of 0% and 100%", () => Regression.LogBinomial([true, true, true, false, false, false], [Num(1, 1, 1, 0, 0, 0)])),
            ("risk of 100%", () => Regression.LogBinomial([true, true, true, false, true, false], [Num(1, 1, 1, 0, 0, 0)]))];
        var missed = hopeless.Where(h => Record.Exception(h.Item2) is not ModelException).Select(h => h.Item1 + ": " + (Record.Exception(h.Item2)?.Message ?? "no complaint")).ToArray();
        Assert.True(missed.Length == 0, string.Join("\n", missed));
    }

    [Fact]
    public void Dummy_and_interaction_terms_give_the_table_odds_ratios()
    {
        // 2x2 tables for each level of z; the saturated model must reproduce their odds ratios
        int[][] t = [[12, 5, 7, 11], [4, 9, 8, 6]]; var y = new List<bool>(); var x = new List<string>(); var z = new List<string>();
        for (int k = 0; k < 2; k++) for (int c = 0; c < 4; c++) for (int i = 0; i < t[k][c]; i++) { y.Add(c % 2 == 0); x.Add(c < 2 ? "yes" : "no"); z.Add("z" + k); }
        var X = Term.Categorical("x", x.ToArray()); var Z = Term.Categorical("z", z.ToArray()); var m = Regression.Logistic(y.ToArray(), [X, Z, Term.Interaction(X, Z)]);
        Assert.Equal(["x (yes/no)", "z (z1/z0)", "x (yes/no) * z (z1/z0)", "CONSTANT"], m.Coefficients.Select(c => c.Name));
        Assert.Equal(12 * 11 / 35.0, m.Combine([1, 0, 0, 0]).Value, 9); Assert.Equal(4 * 6 / 72.0, m.Combine([1, 0, 1, 0]).Value, 9);
        Assert.Equal(Math.Exp(Math.Log(24 / 72.0) - 1.959963984540054 * Math.Sqrt(1 / 4.0 + 1 / 9.0 + 1 / 8.0 + 1 / 6.0)), m.Combine([1, 0, 1, 0]).Lower, 9);
    }

    [Fact]
    public void Splitting_a_person_into_stretches_of_time_changes_nothing()
    {
        double[] t = [5, 8, 8, 12, 3, 9, 15, 8]; bool[] e = [true, true, false, true, true, false, true, true]; double[] x = [1, 0, 1, 1, 0, 0, 0, 1];
        foreach (var ties in new[] { Ties.Breslow, Ties.Efron })
        {
            var whole = Survival.Cox(t, e, [Term.Numeric("x", x)], ties: ties);
            // Cut everyone at 8, which is also an event time: the later stretch must not count as at risk until after 8
            var rows = t.SelectMany((end, i) => end > 8 ? new (double From, double To, bool E, double X)[] { (0, 8, false, x[i]), (8, end, e[i], x[i]) } : [(0, end, e[i], x[i])]).ToArray();
            var split = Survival.Cox(rows.Select(r => r.To).ToArray(), rows.Select(r => r.E).ToArray(), [Term.Numeric("x", rows.Select(r => r.X).ToArray())], start: rows.Select(r => r.From).ToArray(), ties: ties);
            Assert.Equal(whole.Coefficients[0].Value.Value, split.Coefficients[0].Value.Value, 9); Assert.Equal(whole.LogLikelihood, split.LogLikelihood, 9);
        }
    }

    [Fact]
    public void Refuses_unusable_input()
    {
        Assert.ThrowsAny<ArgumentException>(() => Tables.TwoByTwo(-1, 2, 3, 4)); Assert.ThrowsAny<ArgumentException>(() => Tables.TwoByTwo(1.5, 2, 3, 4)); Assert.ThrowsAny<ArgumentException>(() => Tables.TwoByTwo(double.NaN, 2, 3, 4)); Assert.ThrowsAny<ArgumentException>(() => Tables.TwoByTwo(0, 0, 3, 4));
        Assert.ThrowsAny<ArgumentException>(() => Rates.Binomial(5, 4, .5)); Assert.ThrowsAny<ArgumentException>(() => Rates.Poisson(3, -1)); Assert.ThrowsAny<ArgumentException>(() => Rates.ExactProportion(0, 0)); Assert.ThrowsAny<ArgumentException>(() => SampleSize.TwoGroups(.2, .2));
        Assert.ThrowsAny<ArgumentException>(() => Means.Describe([1, double.NaN])); Assert.ThrowsAny<ArgumentException>(() => new SurveyDesign(2, weights: [1, -1])); Assert.ThrowsAny<ArgumentException>(() => new GrowthReference([(24, 1, 80, .04), (25, 1, 81, .04)]).At(26));
        Assert.Throws<InvalidOperationException>(() => RowsByColumns.FisherExact(Enumerable.Range(0, 8).Select(i => Enumerable.Range(0, 8).Select(j => 20.0 + i * j).ToArray()).ToArray(), 200_000));
    }
}
