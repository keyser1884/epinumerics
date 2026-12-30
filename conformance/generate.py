"""Writes cases.jsonl: inputs with independently calculated answers. Any port of the library should pass it.
Uses exact integers, scipy, statsmodels and textbook formulas. Shares no code with the library or with Epi Info."""
import json, math, random, sys, datetime
from fractions import Fraction as Fr
from itertools import product
import numpy as np
from scipy import stats, optimize
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.proportion import proportion_confint
random.seed(20261230); rng = np.random.default_rng(20261230); Z = 1.96; out = []
def clean(v):
    if isinstance(v, (list, tuple, np.ndarray)): return [clean(x) for x in v]
    if v is None: return None
    v = float(v); return None if math.isnan(v) else 'inf' if v == math.inf else v
def add(method, args, **expect): out.append(dict(method=method, args=args, expect={k: clean(v) for k, v in expect.items()}))
def test(x, df): return [x, df, stats.chi2.sf(x, df)]
def loglim(v, se): return [v, v * math.exp(-Z * se), v * math.exp(Z * se)] if v and math.isfinite(v) else [v, None, None]

# --- distributions
for x, df in product([1e-6, .5, 3.84, 30, 200, 1400], [1, 2, 7, 60, 1500]): add('chi2', [x, df], p=stats.chi2.sf(x, df))
for t, df in product([-3, 0, .1, 1.96, 12, 400], [1, 2.7, 30, 5000]): add('t', [t, df], p=stats.t.sf(t, df))
for f, a, b in product([.01, 1, 4.2, 60], [1, 3, 40], [2, 25, 20000]): add('f', [f, a, b], p=stats.f.sf(f, a, b))
for z in [-9, -1, 0, .3, 1.96, 8, 30]: add('normal', [z], p=stats.norm.sf(z))
for p in [1e-12, .001, .025, .3, .5, .9]: add('normalQuantile', [p], z=stats.norm.isf(p))
for p, df in product([1e-6, .05, .8], [1, 3.4, 60, 4000]): add('tQuantile', [p, df], t=stats.t.isf(p / 2, df))

# --- binomial, Poisson, proportions
def tails(d, x):
    lo, hi = d.cdf(x), d.sf(x - 1); return dict(p=[d.cdf(x - 1), lo, d.pmf(x), hi, d.sf(x), min(1, 2 * min(lo, hi))])
for n in [1, 5, 20, 299, 300, 1601, 50000]:
    for share in [0, .03, .5, .8, 1]:
        x = round(n * share)
        for p in [.02, .5, .77]: add('binomial', [x, n, p], **tails(stats.binom(n, p), x))
        cp = proportion_confint(x, n, method='beta'); wil = stats.binomtest(x, n).proportion_ci(method='wilson')
        q = x / n; d = 1 + Z * Z / n; c = (q + Z * Z / 2 / n) / d; h = Z / d * math.sqrt(q * (1 - q) / n + Z * Z / 4 / n / n)
        assert abs(c - h - wil[0]) < 1e-3
        cp = [0 if x == 0 else cp[0], 1 if x == n else cp[1]]
        def fleiss(s): # solves |p - q| - 1/2n = z sqrt(p(1-p)/n) directly
            g = lambda t: abs(t - q) - 1 / (2 * n) - Z * math.sqrt(t * (1 - t) / n)
            if s < 0: return 0 if x == 0 or q - 1 / (2 * n) <= 0 else optimize.brentq(g, 0, q - 1 / (2 * n), xtol=1e-15)
            return 1 if x == n or q + 1 / (2 * n) >= 1 else optimize.brentq(g, q + 1 / (2 * n), 1, xtol=1e-15)
        add('exactProportion', [x, n], ci=[q, *cp]); add('wilson', [x, n], ci=[q, max(0, c - h), min(1, c + h)]); add('fleiss', [x, n], ci=[q, fleiss(-1), fleiss(1)])
        add('frequencyLimits', [x, n], ci=[q, *(cp if n < 300 or x == n else (max(0, c - h), min(1, c + h)))])
for x, m in product([0, 1, 7, 170, 200, 900], [0, .4, 9, 180, 850]): add('poisson', [x, m], **tails(stats.poisson(m), x))

# --- stratified 2x2 tables, with whole-number weights for the exact part
def poly(t):
    a, b, c, d = t; n1, n0, m1 = a + b, c + d, a + c; lo, hi = max(0, m1 - n0), min(m1, n1)
    return lo, [math.comb(n1, x) * math.comb(n0, m1 - x) for x in range(lo, hi + 1)]
def strat(T):
    lo, w, used = 0, [1], 0
    for t in T:
        if min(t[0] + t[1], t[2] + t[3], t[0] + t[2], t[1] + t[3]) == 0: continue
        l, p = poly(t); lo += l; used += t[0]; new = [0] * (len(w) + len(p) - 1)
        for i, x in enumerate(w):
            for j, y in enumerate(p): new[i + j] += x * y
        w = new
    k = used - lo; lw = np.array([math.log(x) for x in w]); i = np.arange(len(w)); last = len(w) - 1
    def pr(t): v = lw + (i - k) * t; v = np.exp(v - v.max()); return v / v.sum()
    def root(f): return math.exp(optimize.brentq(f, -40, 40, xtol=1e-13, rtol=1e-14))
    mle = 0 if k == 0 else math.inf if k == last else root(lambda t: (pr(t) * (i - k)).sum())
    ex = [mle, 0 if k == 0 else root(lambda t: pr(t)[k:].sum() - .025), math.inf if k == last else root(lambda t: pr(t)[:k + 1].sum() - .025)]
    N = [sum(t) for t in T]; R = sum(a * d / n for (a, b, c, d), n in zip(T, N)); S = sum(b * c / n for (a, b, c, d), n in zip(T, N))
    if S and R:
        v = sum((a + d) * a * d / n**2 for (a, b, c, d), n in zip(T, N)) / (2 * R * R) + sum(((a + d) * b * c + (b + c) * a * d) / n**2 for (a, b, c, d), n in zip(T, N)) / (2 * R * S) + sum((b + c) * b * c / n**2 for (a, b, c, d), n in zip(T, N)) / (2 * S * S)
        mh = loglim(R / S, math.sqrt(v))
    else: mh = [math.inf if R else 0. if S else None, None, None]
    P = sum(a * (c + d) / n for (a, b, c, d), n in zip(T, N)); Q = sum(c * (a + b) / n for (a, b, c, d), n in zip(T, N))
    D = sum(((a + c) * (a + b) * (c + d) - a * c * n) / n**2 for (a, b, c, d), n in zip(T, N))
    rr = loglim(P / Q, math.sqrt(D / P / Q)) if P and Q else [math.inf if P else 0., None, None]
    dev = sum(Fr(a) - Fr((a + b) * (a + c), n) for (a, b, c, d), n in zip(T, N)); var = sum(Fr((a + b) * (c + d) * (a + c) * (b + d), n * n * (n - 1)) for (a, b, c, d), n in zip(T, N))
    x2 = float(dev**2 / var); xc = float(max(Fr(0), abs(dev) - Fr(1, 2))**2 / var); df = len(T) - 1
    if all(min(t) > 0 for t in T):
        def hom(L, V): L, W = np.array(L), 1 / np.array(V); return test(float((W * (L - (W * L).sum() / W.sum())**2).sum()), df)
        ho = hom([math.log(a * d / b / c) for a, b, c, d in T], [1/a + 1/b + 1/c + 1/d for a, b, c, d in T])
    else: ho = [None, df, None]
    if all(a and c for a, b, c, d in T):
        def hom(L, V): L, W = np.array(L), 1 / np.array(V); return test(float((W * (L - (W * L).sum() / W.sum())**2).sum()), df)
        hr = hom([math.log(a * (c + d) / c / (a + b)) for a, b, c, d in T], [1/a - 1/(a+b) + 1/c - 1/(c+d) for a, b, c, d in T])
    else: hr = [None, df, None]
    # Groups whose margins leave only one possible table say nothing about whether the odds ratios agree
    says = sum(max(0, a + b - b - d) < min(a + b, a + c) for a, b, c, d in T)
    if 0 < mle < math.inf and says > 1:
        bd = s1 = s2 = 0
        for a, b, c, d in T:
            n1, m1, m0 = a + b, a + c, b + d; l, h = max(0, n1 - m0), min(n1, m1)
            if l == h: continue
            e = optimize.brentq(lambda e: e * (m0 - n1 + e) - mle * (m1 - e) * (n1 - e), l, h, xtol=1e-13, rtol=1e-14); u = 1 / (1/e + 1/(m1-e) + 1/(n1-e) + 1/(m0-n1+e))
            bd += (a - e)**2 / u; s1 += a - e; s2 += u
        bt = test(max(0, bd - s1**2 / s2), says - 1)
    else: bt = [None, max(0, says - 1), None]
    add('stratified', [list(map(list, T))], odds=mh, risk=rr, exact=ex, x2=test(x2, 1), corrected=test(xc, 1), oddsAgree=ho, riskAgree=hr, breslowDay=bt)
strat([(10, 20, 30, 40), (5, 9, 3, 14)]); strat([(5, 0, 2, 9), (4, 3, 0, 8)]); strat([(3, 0, 2, 9), (4, 0, 1, 8)]); strat([(0, 5, 6, 3), (0, 7, 4, 4)]); strat([(1, 4, 0, 6), (0, 0, 3, 5), (2, 7, 1, 9)])
strat([(400, 100, 90, 410), (300, 60, 80, 320)]); strat([(900, 100, 100, 900), (450, 50, 60, 440), (10, 3, 2, 12)])
for blank in ([(0, 10, 0, 10)], [(0, 10, 0, 10)] * 5, [(6, 0, 9, 0), (0, 0, 3, 5)]): strat([(12, 8, 5, 15), (6, 14, 12, 8)] + blank)
strat([(12, 8, 5, 15), (0, 10, 0, 10)])
for _ in range(120): strat([tuple(int(v) for v in rng.integers(1, random.choice([8, 40, 150]), 4)) for _ in range(random.randint(2, 6))])

# --- trend (as n-1 times the squared correlation), matched pairs, Cochran's Q
for _ in range(40):
    k = random.randint(2, 6); base = random.choice([0, 0, 1990]); s = [base + v for v in sorted(random.sample(range(12), k))]; a = [random.randint(1, 60) for _ in s]; b = [random.randint(1, 60) for _ in s]
    x = np.repeat([v - base for v in s] * 2, a + b); y = np.repeat([1, 0], [sum(a), sum(b)]); n = len(x); x2 = (n - 1) * np.corrcoef(x, y)[0, 1]**2
    add('trend', [s, a, b], x2=test(x2, 1), odds=[a[i] * b[0] / b[i] / a[0] for i in range(k)])
for f, g in [(10, 2), (2, 10), (7, 7), (0, 5), (5, 0), (1, 0), (43, 21), (12, 13), (600, 650), (1, 900), (3000, 2500)]:
    n = f + g; h = .5 if 0 in (f, g) else 0; x, y = f + h, g + h; ci = stats.binomtest(f, n).proportion_ci(method='exact'); o = lambda p: math.inf if p >= 1 else p / (1 - p)
    add('matchedPairs', [f, g], odds=loglim(x / y, math.sqrt(1/x + 1/y)), exact=[o(f / n), o(ci[0]), o(ci[1])], mcnemar=test((x - y)**2 / (x + y), 1), corrected=test(max(0, abs(x - y) - 1)**2 / (x + y), 1),
        one=stats.binom.cdf(min(f, g), n, .5), two=stats.binomtest(f, n).pvalue)
for _ in range(15):
    m = (rng.random((random.randint(6, 80), random.randint(2, 5))) < rng.random()).astype(int)
    if len(set(m.sum(1)) - {0, m.shape[1]}): r = cochrans_q(m); add('cochranQ', [m.tolist()], q=[r.statistic, r.df, r.pvalue])

# --- r by c: Fisher by listing every table with exact whole numbers
def fisher(T):
    R = [sum(r) for r in T]; C = [sum(c) for c in zip(*T)]
    def ways(left, need):
        if len(left) == 1:
            if need <= left[0]: yield (need,)
            return
        for x in range(min(left[0], need) + 1):
            for rest in ways(left[1:], need - x): yield (x,) + rest
    # each table's chance is proportional to the product over columns of the ways to choose that column's people from the rows
    def go(left, j):
        if j == len(C) - 1: yield math.prod(math.factorial(x) for x in left); return
        for col in ways(left, C[j]):
            f = math.prod(math.factorial(x) for x in col)
            for g in go(tuple(l - x for l, x in zip(left, col)), j + 1): yield f * g
    obs = math.prod(math.factorial(x) for r in T for x in r); top = sum((Fr(1, g) for g in go(tuple(R), 0) if g * 10**7 >= obs * (10**7 - 1)), Fr(0))
    return float(top * math.prod(map(math.factorial, R)) * math.prod(map(math.factorial, C)) / math.factorial(sum(R)))
made = 0
while made < 45:
    r, c = random.choice([(2, 2), (2, 3), (3, 3), (2, 5), (4, 2), (3, 4)]); T = rng.integers(0, 6 if r * c < 9 else 4, (r, c)).tolist()
    if 0 in [sum(x) for x in T] or 0 in [sum(x) for x in zip(*T)]: continue
    e = stats.contingency.expected_freq(T); x2 = float(((np.array(T) - e)**2 / e).sum()); add('rowsByColumns', [T], x2=test(x2, (r - 1) * (c - 1)), lowest=e.min(), fisher=fisher(T)); made += 1

# --- sample size, by solving the textbook definitions
for p1, p2, ratio, power, conf in [(.4, .2, 1, .8, .95), (.05, .5581, 1, .8, .95), (.8696, .4, 1, .8, .95), (.1, .11, 2, .9, .99), (.3, .1, 3.5, .8, .9), (.5, .9, 1, .45, .999), (.02, .01, .5, .95, .8)]:
    za, zb = stats.norm.isf((1 - conf) / 2), stats.norm.isf(1 - power); pb = (p1 + ratio * p2) / (1 + ratio); d = abs(p1 - p2); s0 = lambda n: math.sqrt(pb * (1 - pb) * (1/n + 1/(n * ratio))); s1 = lambda n: math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n / ratio)
    solve = lambda f: optimize.brentq(f, 1e-2, 1e9, xtol=1e-9)
    kel = solve(lambda n: d - (za + zb) * s0(n)); fl = solve(lambda n: d - za * s0(n) - zb * s1(n)); k = (1 + 1/ratio) / 2; cc = optimize.brentq(lambda n: d - k / n - za * s0(n) - zb * s1(n), fl, 1e9, xtol=1e-9)
    add('twoGroups', [p1, p2, power, ratio, conf], sizes=[math.ceil(v * m) for v in (kel, fl, cc) for m in (1, ratio)])
for pop, f, m, conf, de, cl in [(999999, .5, .05, .95, 1, 1), (999999, .5, .05, .9999, 1, 1), (3000, .1, .02, .9, 2, 30), (150, .5, .05, .95, 1.5, 7), (5e7, .01, .005, .99, 1, 1)]:
    n = stats.norm.isf((1 - conf) / 2)**2 * f * (1 - f) / m**2; add('populationSurvey', [pop, f, m, conf, de, cl], n=math.ceil(de * round(1 / (1/n + 1/pop)) / cl))

# --- means
def summary(v): return [len(v), sum(v), np.mean(v), np.var(v, ddof=1) if len(v) > 1 else None, np.std(v, ddof=1) if len(v) > 1 else None, min(v), *np.quantile(v, [.25, .5, .75], method='averaged_inverted_cdf'), max(v), stats.mode(v).mode]
for i in range(50):
    k = random.choice([2, 2, 3, 5]); shift = random.choice([0, 0, 1e6]); g = [(np.round(rng.normal(random.uniform(0, 3), random.uniform(.5, 4), random.randint(3, 60)), random.choice([0, 1, 4])) + shift).tolist() for _ in range(k)]
    if any(len(set(x)) < 2 for x in g): continue
    N = sum(map(len, g)); f = stats.f_oneway(*[np.array(x) - shift for x in g]); b = stats.bartlett(*g); h = stats.kruskal(*g); ssw = sum(((np.array(x) - np.mean(x))**2).sum() for x in g); allv = np.concatenate(g) - shift
    e = dict(groups=[summary(x) for x in g], anova=[((allv - allv.mean())**2).sum() - ssw, k - 1, ssw, N - k, f.statistic, f.pvalue], bartlett=[b.statistic, k - 1, b.pvalue], kruskal=[h.statistic, k - 1, h.pvalue])
    if k == 2:
        for name, eq in (('equal', True), ('unequal', False)):
            r = stats.ttest_ind(*[np.array(x) - shift for x in g], equal_var=eq); ci = r.confidence_interval(.95); e[name] = [np.mean(g[0]) - np.mean(g[1]), ci[0], ci[1], r.statistic, r.df, r.pvalue]
    add('compareMeans', [g], **e); r = stats.ttest_1samp(g[0], 0); add('oneSampleT', [g[0]], t=[r.statistic, r.df, r.pvalue])

# --- surveys: variance by its textbook form, and every ratio's standard error by numerical differentiation of the estimate itself
for i in range(30):
    n = random.randint(40, 200); H = random.randint(1, 4); st = [str(random.randrange(H)) for _ in range(n)]; cl = [str(random.randrange(random.choice([2, 5, 9]))) for _ in range(n)]
    w = [round(random.uniform(.2, 5), 2) for _ in range(n)] if i % 3 else [1.] * n; row = [random.choice('AB') for _ in range(n)]; col = [random.choice('xxy') if r == 'A' else random.choice('xyy') for r in row]; y = [round(random.gauss(10 + 2 * (r == 'A'), 3), 2) for r in row]
    psu = sorted(set(zip(st, cl))); sizes = {h: sum(p[0] == h for p in psu) for h in st}; df = len(psu) - len(sizes)
    if df < 1: continue
    W = np.array(w); Y = np.array(y); A = np.array(row) == 'A'; X = np.array(col) == 'x'; t = stats.t.ppf(.975, df); idx = np.array([psu.index(p) for p in zip(st, cl)])
    def se(theta):
        def at(j, h): f = np.ones(len(psu)); f[j] += h; return theta(W * f[idx])
        q = np.array([(8 * (at(j, 1e-3) - at(j, -1e-3)) - (at(j, 2e-3) - at(j, -2e-3))) / 12e-3 for j in range(len(psu))]); v = 0
        for h, a in sizes.items():
            z = q[[p[0] == h for p in psu]]
            if a > 1: v += a / (a - 1) * ((z - z.mean())**2).sum()
        return math.sqrt(v)
    mean = lambda D: lambda u: (u * Y * D).sum() / (u * D).sum(); pr = lambda D: lambda u: (u * X * D).sum() / (u * D).sum(); a = np.ones(n, bool)
    lor = lambda u: math.log(pr(A)(u) / (1 - pr(A)(u)) / pr(~A)(u) * (1 - pr(~A)(u))); lrr = lambda u: math.log(pr(A)(u) / pr(~A)(u)); rd = lambda u: 100 * (pr(A)(u) - pr(~A)(u)); md = lambda u: mean(A)(u) - mean(~A)(u)
    ex = lambda f: (lambda v, s: [math.exp(v), math.exp(v - t * s), math.exp(v + t * s)])(f(W), se(f)); li = lambda f: (lambda v, s: [v, v - t * s, v + t * s, s])(f(W), se(f))
    cells = []
    for D in (A, ~A):
        for K in (1, 0):
            p = lambda u, D=D, K=K: 100 * (pr(D)(u) if K else 1 - pr(D)(u)); lg = lambda u, p=p: math.log(p(u) / (100 - p(u))); s = se(p); L = lg(W); sl = se(lg); ct = (W * (X == K)).sum(); q = p(W) / 100
            cells.append([(D & (X == K)).sum(), (W * D * (X == K)).sum(), q * 100, q * 100 - t * s, q * 100 + t * s, s, *[100 / (1 + math.exp(-(L + z * t * sl))) for z in (-1, 1)], 100 * (W * D * (X == K)).sum() / ct, (s / 100)**2 / (q * (1 - q) / (D.sum() - 1))])
    add('survey', [st, cl, w, row, col, y], df=df, single=sum(v == 1 for v in sizes.values()), cells=cells, odds=ex(lor), risk=ex(lrr), rd=li(rd), mean=li(mean(a)), means=[li(mean(A)), li(mean(~A))], diff=li(md))

# --- epi weeks by counting days, and growth scores
for y in range(1990, 2045):
    for md in [(1, 1), (1, 2), (1, 3), (1, 4), (6, 15), (12, 28), (12, 29), (12, 31)]:
        d = datetime.date(y, *md); s = lambda Y: min((datetime.date(Y, 1, 1) + datetime.timedelta(k) for k in range(-3, 4)), key=lambda q: q.isoweekday() % 7); Y = y + 1 if d >= s(y + 1) else y - 1 if d < s(y) else y
        add('epiWeek', [d.isoformat()], week=[Y, (d - s(Y)).days // 7 + 1])
for l, m, s in [(-1.6, 16.5, .08), (0, 50, .04), (1, 87, .035), (.2, 9.6, .11)]:
    for z in [-4.5, -3, -1, 0, 1.96, 3, 5]:
        X = m * math.exp(s * z) if l == 0 else m * (1 + l * s * z)**(1 / l); sd = lambda k: m * math.exp(s * k) if l == 0 else m * (1 + l * s * k)**(1 / l); g = 1 if z > 0 else -1
        add('growth', [X, l, m, s], z=z, who=z if abs(z) <= 3 else g * (3 + (X - sd(3 * g)) / (sd(3 * g) - sd(2 * g))), percentile=100 * stats.norm.cdf(z))
# --- regression and survival: statsmodels, plus direct enumeration for matched sets
import warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff
from itertools import combinations
z95 = stats.norm.isf(.025)
def ratio(b, V, ll, score, lr, df): se = np.sqrt(np.diag(V)); return dict(b=b, se=se, ll=ll, lower=b - z95 * se, upper=b + z95 * se, p=2 * stats.norm.sf(abs(b / se)), score=test(score, df), lr=test(lr, df))
def newton(f, b):
    for _ in range(60): ll, u, I = f(b); b = b + np.linalg.solve(I, u)
    ll, u, I = f(b); return b, np.linalg.inv(I), ll
def null(f, b): ll, u, I = f(b); return ll, u @ np.linalg.solve(I, u)
for i in range(24):
    n = random.randint(40, 250); X = np.column_stack([rng.integers(0, 2, n), np.round(rng.normal(random.choice([0, 100, 2000]), 10, n), 2), np.round(rng.normal(0, 1, n), 3)])[:, :random.randint(1, 3)]; k = X.shape[1]
    w = rng.integers(1, 5, n).astype(float) if i % 3 == 0 else np.ones(n); A = np.column_stack([X, np.ones(n)]); cols = X.T.tolist(); W = None if i % 3 else w.tolist()
    y = np.round(X @ rng.normal(0, .1, k) + rng.normal(5, 2, n), 2); c = i % 4 != 1; D = A if c else X; r = np.repeat(np.arange(n), w.astype(int)); m = sm.OLS(y[r], D[r]).fit()
    add('linear', [y.tolist(), cols, W, c], b=m.params, se=m.bse, lower=m.conf_int()[:, 0], upper=m.conf_int()[:, 1], p=m.pvalues, r2=m.rsquared, df=m.df_resid, sse=m.ssr, f=[m.fvalue, m.df_model, m.f_pvalue])
    if W is None:
        for name, f in (('pearson', stats.pearsonr), ('spearman', stats.spearmanr)): q = f(X[:, 0], y); add(name, [cols[0], y.tolist()], r=q[0], p=q[1])
    e = (X - X.mean(0)) @ (rng.normal(0, .5, k) / X.std(0)); o = (rng.random(n) < 1 / (1 + np.exp(-e))).astype(float); o[:2] = 0, 1
    m = sm.GLM(o[r], A[r], family=sm.families.Binomial()).fit(tol=1e-14, maxiter=100); p0 = o[r].mean(); u = A[r].T @ (o[r] - p0); I = p0 * (1 - p0) * A[r].T @ A[r]
    add('logistic', [o.tolist(), cols, W], **ratio(m.params, m.cov_params(), m.llf, u @ np.linalg.solve(I, u), 2 * (m.llf - m.llnull), k))
    def lb(b): q = np.exp(A @ b); h = np.where(o == 1, 0, q / (1 - q)); return (w * np.where(o == 1, A @ b, np.log1p(-np.minimum(q, .9999999)))).sum(), A.T @ (w * np.where(o == 1, 1, -h)), (A.T * (w * h / np.where(o == 1, 1, 1 - q))) @ A
    q = np.minimum(.75, np.exp(-1.6 + .5 * e)); o = (rng.random(n) < q).astype(float); o[:2] = 0, 1
    try: # Newton from the constant-only fit; kept only when it lands inside the allowed region
        s = np.r_[np.zeros(k), math.log((w * o).sum() / w.sum())]; b, V, ll = newton(lb, s)
        if (A @ b).max() < -1e-3 and np.abs(lb(b)[1] / np.abs(A).sum(0)).max() < 1e-10: l0, sc = null(lb, s); add('logBinomial', [o.tolist(), cols, W], **ratio(b, V, ll, sc, 2 * (ll - l0), k))
    except np.linalg.LinAlgError: pass
    # matched sets of 2 to 7 with 1 to 3 cases
    g = np.sort(rng.integers(0, max(12, n // 5), n)); Z = X - X.mean(0) if k > 1 else X; o = (rng.random(n) < .4).astype(float)
    sets = [np.where(g == v)[0] for v in np.unique(g)]; sets = [v for v in sets if 0 < o[v].sum() < len(v)]
    def cl(b):
        ll, u, I = 0, np.zeros(k), np.zeros((k, k))
        for v in sets:
            d = int(o[v].sum()); S = np.array([Z[list(c)].sum(0) for c in combinations(v, d)]); L = S @ b; t = np.exp(L - L.max()); t /= t.sum(); obs = Z[v][o[v] == 1].sum(0); mu = t @ S
            ll += obs @ b - L.max() - math.log(np.exp(L - L.max()).sum()); u += obs - mu; I += (S.T * t) @ S - np.outer(mu, mu)
        return ll, u, I
    b, V, ll = newton(cl, np.zeros(k)); l0, sc = null(cl, np.zeros(k)); add('matched', [o.tolist(), g.astype(str).tolist(), X.T.tolist()], **ratio(b, V, ll, sc, 2 * (ll - l0), k))
    T = np.ceil(rng.exponential(8 * np.exp(-e)) * random.choice([1, 20])) ; ev = (rng.random(n) < .7).astype(float); ev[0] = 1; st = rng.integers(0, 3, n) if i % 2 else np.zeros(n, int); en = np.floor(T * rng.random(n) * .5) if i % 4 == 0 else None; en = None if en is None else np.minimum(en, T - 1) + .5 # never level with an event, where statsmodels and R differ
    for ties in ('breslow', 'efron'):
        mod = PHReg(T, X, status=ev, strata=st, entry=en, ties=ties); f = lambda b: (mod.loglike(b), mod.score(b), -mod.hessian(b)); b, V, ll = newton(f, np.zeros(k)); l0, sc = null(f, np.zeros(k))
        add('cox', [T.tolist(), ev.tolist(), cols, st.astype(str).tolist(), None if en is None else en.tolist(), ties], **ratio(b, V, ll, sc, 2 * (ll - l0), k))
    gr = rng.integers(0, random.choice([2, 3, 4]), n); x1 = survdiff(T, ev, gr); x2 = survdiff(T, ev, gr, weight_type='gb'); df = len(set(gr)) - 1; curves = []
    for v in sorted(set(gr)): s = SurvfuncRight(T[gr == v], ev[gr == v]); curves.append([[a, b, c] for a, b, c in zip(s.surv_times, s.surv_prob, s.surv_prob_se)])
    add('survival', [T.tolist(), ev.tolist(), gr.astype(str).tolist()], logrank=[x1[0], df, x1[1]], wilcoxon=[x2[0], df, x2[1]], curves=curves)

if __name__ == '__main__':
    out.sort(key=lambda c: c['method'])
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        for c in out: f.write(json.dumps(c, allow_nan=False) + '\n')
    from collections import Counter; print(len(out), dict(Counter(c['method'] for c in out)))
