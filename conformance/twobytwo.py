"""Writes twobytwo.csv from twobytwo-inputs.csv: python twobytwo.py < twobytwo-inputs.csv > twobytwo.csv
Independent answers. Shares no code or method with Epi Info: p-values are summed with exact integers,
limits are solved from scipy's log-gamma, chi-square tails come from scipy."""
import csv, math, sys
import numpy as np
from fractions import Fraction
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2
def fisher(a, b, c, d):
    n1, n0, m1 = a + b, c + d, a + c; lo, hi = max(0, m1 - n0), min(m1, n1)
    w = [math.comb(n1, lo) * math.comb(n0, m1 - lo)]
    for x in range(lo + 1, hi + 1): w.append(w[-1] * (n1 - x + 1) * (m1 - x + 1) // (x * (n0 - m1 + x)))
    k = a - lo; T = sum(w); low, up = sum(w[:k + 1]), sum(w[k:])
    two = sum(v for v in w if v * 10**6 <= w[k] * (10**6 + 1))
    return [float(Fraction(min(low, up), T)), float(Fraction(two, T)), float(Fraction(2 * min(low, up) - w[k], 2 * T))]
def limits(a, b, c, d):
    n1, n0, m1 = a + b, c + d, a + c; lo, hi = max(0, m1 - n0), min(m1, n1); x = np.arange(lo, hi + 1.)
    w = -(gammaln(x + 1) + gammaln(n1 - x + 1) + gammaln(m1 - x + 1) + gammaln(n0 - m1 + x + 1)); k = a - lo
    def p(t): v = w + (x - a) * t; return np.exp(v - logsumexp(v))
    def root(f):
        z = 1.
        while f(-z) * f(z) > 0: z *= 2
        return math.exp(brentq(f, -z, z, xtol=1e-13, rtol=1e-14, maxiter=500))
    inf = math.inf; top = a == hi; bot = a == lo
    return [0. if bot else inf if top else root(lambda t: (p(t) * (x - a)).sum()),
        *[0. if bot else root(lambda t: p(t)[k + 1:].sum() + s * p(t)[k] - .025) for s in (1, .5)],
        *[inf if top else root(lambda t: p(t)[:k].sum() + s * p(t)[k] - .025) for s in (1, .5)]]
out = csv.writer(sys.stdout, lineterminator='\n')
out.writerow('a,b,c,d,fisher1,fisher2,midp,mle,fisherLo,midpLo,fisherHi,midpHi,x2,x2mh,x2y,p,pmh,py,or,orLo,orHi,rr,rrLo,rrHi,rd,rdLo,rdHi,expected'.split(','))
for line in sys.stdin:
    a, b, c, d = map(int, line.strip().split(',')); n1, n0, m1, m0 = a + b, c + d, a + c, b + d; n = n1 + n0
    q = lambda num, k: float(Fraction(num) ** 2 * k / (n1 * n0 * m1 * m0))
    cr = abs(a * d - b * c); chis = [q(cr, n), q(cr, n - 1), q(max(Fraction(0), cr - Fraction(n, 2)), n)]
    ci = lambda e, v: [e * math.exp(s * 1.96 * math.sqrt(v)) for s in (-1, 1)]
    o = float(Fraction(a * d, b * c)) if b * c else math.inf if a * d else None; r = float(Fraction(a * n0, c * n1)) if c else math.inf; g = float(Fraction(a, n1) - Fraction(c, n0)); s = math.sqrt(a * b / n1**3 + c * d / n0**3)
    row = [*fisher(a, b, c, d), *limits(a, b, c, d), *chis, *map(lambda v: chi2.sf(v, 1), chis), o, *(ci(o, 1/a + 1/b + 1/c + 1/d) if o and o < math.inf else [None] * 2),
        r, *(ci(r, 1/a - 1/n1 + 1/c - 1/n0) if r and r < math.inf else [None] * 2), 100 * g, *([100 * (g - 1.96 * s), 100 * (g + 1.96 * s)] if s else [None] * 2), float(Fraction(min(m1, m0) * min(n1, n0), n))]
    out.writerow([a, b, c, d] + ['' if v is None else repr(float(v)) for v in row])
