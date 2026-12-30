"""Turns the test data and expected answers in Epi Info's repository (Epi.UnitTests/Data) into cdc.jsonl.
Usage: from_cdc.py <Epi.UnitTests/Data> <cdc-tables.csv> <cdc.jsonl>"""
import csv, json, math, sys, os
D, tables, target = sys.argv[1:]; rd = lambda f: list(csv.reader(open(os.path.join(D, f), encoding='utf-8-sig'))); out = []
def add(m, args, within, **e): out.append(dict(method=m, args=args, within=within, expect=e))
T = [tuple(map(int, r[1:5])) for r in csv.reader(open(tables)) if r[0] == 'cdc']
for r in rd('TwoBy2Stats.csv'):
    v = list(map(float, r[1:17])); hit = [t for t in T if abs(t[0] * t[3] / t[1] / t[2] - v[6]) < 1e-8 and abs(sum(t) * (t[0] * t[3] - t[1] * t[2])**2 / math.prod([t[0] + t[1], t[2] + t[3], t[0] + t[2], t[1] + t[3]]) - v[0]) < 1e-8]
    def upper(t): return t[0] * (t[2] + t[3]) / t[2] / (t[0] + t[1]) * math.exp(1.96 * math.sqrt(1/t[0] - 1/(t[0] + t[1]) + 1/t[2] - 1/(t[2] + t[3]))) # tells mirror-image tables apart
    hit = [t for t in hit if abs(upper(t) - v[11]) < 1e-3]
    assert len(hit) == 1, r[0]; add('twoByTwo', hit[0], 1e-4, x2=[v[0], 1, v[1]], mh=[v[2], 1, v[3]], yates=[v[4], 1, v[5]], risk=v[9:12], fisherLimits=v[12:14], one=v[14], two=v[15]); add('twoByTwo', hit[0], 1e-3, odds=v[6:9])
for r in rd('BinomialTests.csv')[::25]: # x, n, p, then below, at most, exactly, at least, above, two-tailed. Some rows are at limits of its own rounding
    x, n, p = int(r[0]), int(r[1]), float(r[2]); v = list(map(float, r[3:9])); add('binomial', [x, n, p], 1e-6, p=v)
L = {}
for r in rd('LinearRegressionTestData.csv')[1:]: L.setdefault(r[0], []).append(list(map(float, r[2:])))
for r in rd('LinearRegressionResults.csv'):
    v = list(map(float, r[1:25])); d = list(zip(*L[r[0]])); o = [4, 8, 12, 0]
    add('linear', [d[0], d[1:4], None, True], 1e-4, b=[v[i] for i in o], lower=[v[i + 1] for i in o], upper=[v[i + 2] for i in o], se=[v[i + 3] for i in o], p=[v[19], v[21], v[23], v[17]])
G = {}
for r in rd('LogisticTestData.csv')[1:]: G.setdefault(r[0], []).append(list(map(float, r[2:])))
C = rd('LogisticCoefficientResults.csv')
for i in range(0, len(C), 3): d = list(zip(*G[C[i][0]])); o = [i + 1, i + 2, i]; add('logistic', [d[0], d[1:3], None], 1e-2, b=[float(C[j][2]) for j in o], se=[float(C[j][3]) for j in o], p=[float(C[j][5]) for j in o])
with open(target, 'w', encoding='utf-8', newline='\n') as f:
    for c in out: f.write(json.dumps(c) + '\n')
print(len(out))
