// Times CDC's original code on growing data: Load.exe table, logistic, matched or linear. Doubles the number of records until one run takes over 12 seconds.
using System; using System.Collections.Generic; using System.Data; using System.Diagnostics; using System.Globalization; using System.Linq;
static class Load {
  static DataTable Make(int n) {
    var t = new DataTable();
    foreach (var c in new[] { "ill", "age", "ate", "y", "pair", "days", "died" }) t.Columns.Add(c, typeof(double));
    uint s = 12345; Func<double> u = () => { s = unchecked(s * 1664525u + 1013904223u); return s / 4294967296.0; };
    for (int i = 0; i < n; i++) {
      double age = Math.Floor(5 + 80 * u()), ate = u() < 0.5 ? 1 : 0, r = 1 / (1 + Math.Exp(2 - 0.015 * age - ate));
      t.Rows.Add(u() < r ? 1.0 : 0.0, age, ate, age / 10 + ate + u(), i / 4, Math.Floor(1 + 200 * u()), u() < 0.6 ? 1.0 : 0.0);
    }
    return t;
  }
  static string Run(string m, DataTable t, int n) {
    var v = new Dictionary<string, string>();
    if (m == "table") { int p = n / 10, d = (int)(4L * n / 10), g = (int)Math.Sqrt(n); var r = new StatisticsRepository.cTable().SigTable(p, d, p + g, d - g, 0.95); return "Fisher " + r.FisherExact2P; }
    if (m == "logistic" || m == "matched") {
      v.Add("ill", "dependvar"); v.Add("intercept", "true"); v.Add("includemissing", "false"); if (m == "matched") v.Add("pair", "matchvar"); v.Add("P", "0.95"); v.Add("age", "term"); v.Add("ate", "term");
      var r = new StatisticsRepository.LogisticRegression().LogisticRegression(v, t); return r.errorMessage + string.Join(" ", r.variables == null ? new string[0] : r.variables.Select(x => x.variableName + " " + x.oddsRatio.ToString("F6")));
    }
    if (m == "linear") {
      v.Add("y", "dependvar"); v.Add("intercept", "true"); v.Add("includemissing", "false"); v.Add("P", "0.95"); v.Add("age", "term"); v.Add("ate", "term");
      var r = new StatisticsRepository.LinearRegression().LinearRegression(v, t); return r.errorMessage + string.Join(" ", r.variables == null ? new string[0] : r.variables.Select(x => x.variableName + " " + x.coefficient.ToString("F6")));
    }
    throw new ArgumentException("Use table, logistic, matched or linear.");
  }
  static void Main(string[] args) {
    CultureInfo.DefaultThreadCurrentCulture = System.Threading.Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture; Debug.Listeners.Clear(); Trace.Listeners.Clear();
    for (int n = args.Length > 1 ? int.Parse(args[1]) : args[0] == "table" ? 100000 : 1000; n <= 4096000; n *= 2) {
      var t = args[0] == "table" ? null : Make(n); var w = Stopwatch.StartNew(); string r;
      try { r = Run(args[0], t, n); } catch (Exception e) { r = e.GetType().Name + ": " + e.Message + (e.StackTrace ?? "").Split('\n')[0]; }
      Console.WriteLine("{0,-9}{1,9} records {2,8:F2}s {3,5}MB  {4}", args[0], n, w.Elapsed.TotalSeconds, Process.GetCurrentProcess().PeakWorkingSet64 >> 20, r.Length > 230 ? r.Substring(0, 230) : r);
      if (w.Elapsed.TotalSeconds > 12) break;
    }
  }
}
