using System; using System.Globalization; using System.Linq;
static class Probe {
  static string R(params double[] v) { return string.Join(",", v.Select(x => x.ToString("R", CultureInfo.InvariantCulture))); }
  static void Main() {
    System.Threading.Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture; System.Diagnostics.Debug.Listeners.Clear();
    var lib = new StatisticsRepository.statlib(); var st = new StatisticsRepository.Strat2x2(); var fr = new StatisticsRepository.cFreq(); string line;
    while ((line = Console.ReadLine()) != null) {
      var p = line.Split(','); var a = p.Skip(1).Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray(); string o;
      try { switch (p[0]) {
        case "chi2": o = R(lib.PfromX2(a[0], a[1]), Epi.Statistics.SharedResources.PValFromChiSq(a[0], a[1])); break;
        case "t": o = R(lib.PfromT(a[0], (int)a[1]), Epi.Statistics.SharedResources.PFromT(a[0], (int)a[1])); break;
        case "f": o = R(lib.PfromF(a[0], a[1], a[2])); break;
        case "binomial": { double l=0,le=0,e=0,g=0,gt=0,t=0; int lo=0,hi=0; st.binpdf((int)a[1],(int)a[0],a[2],ref l,ref le,ref e,ref g,ref gt,ref t,ref lo,ref hi); o = R(l,le,e,g,gt,t,lo,hi); break; }
        case "poisson": { double l=0,le=0,e=0,g=0,gt=0; st.poipdf((int)a[0],a[1],ref l,ref le,ref e,ref g,ref gt); o = R(l,le,e,g,gt); break; }
        case "matched": { var r = new Epi.Statistics.pmccTable().statTable(a[0], a[1]); o = R(r.OddsRatioFisherLower, r.OddsRatioFisherUpper, r.FisherExactP, r.FisherExact2P); break; }
        case "exact": { double lo=0,hi=0; fr.ExactCI(a[0], a[1], 95, ref lo, ref hi); o = R(lo, hi); break; }
        case "strat": { int k = a.Length/4; Func<int,double[]> c = j => Enumerable.Range(0,k).Select(i => a[4*i+j]).ToArray(); double m = Convert.ToDouble(st.ucestimaten(c(0),c(1),c(2),c(3))); o = R(m, Convert.ToDouble(st.exactorln(c(0),c(1),c(2),c(3))), Convert.ToDouble(st.exactorun(c(0),c(1),c(2),c(3), ref m))); break; }
        default: o = "?"; break; } } catch (Exception e) { o = e.GetType().Name; }
      Console.WriteLine(line + " => " + o);
    } } }
