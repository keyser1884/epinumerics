// Runs CDC's original 2x2 calculation (StatisticsRepository.cTable.SigTable) over tables read from stdin, one "a,b,c,d" per line.
using System; using System.Globalization; using System.Linq; using System.Reflection;
static class Harness {
  static string F(object v) { return v == null ? "" : v is double ? ((double)v).ToString("R", CultureInfo.InvariantCulture) : v.ToString().Trim().Replace(",", ";").Replace("\r", " ").Replace("\n", " "); }
  static void Main() {
    CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture; System.Threading.Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
    System.Diagnostics.Debug.Listeners.Clear(); System.Diagnostics.Trace.Listeners.Clear();
    var fields = typeof(StatisticsRepository.cTable.SingleTableResults).GetFields();
    Console.WriteLine("a,b,c,d," + string.Join(",", fields.Select(f => f.Name)) + ",Exception");
    string line;
    while ((line = Console.ReadLine()) != null) {
      var v = line.Split(',').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
      string row, ex = "";
      try { object r = new StatisticsRepository.cTable().SigTable(v[0], v[1], v[2], v[3], 0.95); row = string.Join(",", fields.Select(f => F(f.GetValue(r)))); }
      catch (Exception e) { row = string.Join(",", fields.Select(f => "")); ex = e.GetType().Name; }
      Console.WriteLine(line + "," + row + "," + ex);
    }
  }
}
