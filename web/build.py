"""Puts the calculator page together in web/dist, ready for a static web host. Needs the build package.

Python for the browser (Pyodide) is downloaded once, checked against the fingerprints below, and served with the page,
so visitors load nothing from anyone else. _headers holds the security headers in the form Netlify and Cloudflare
Pages read. Another host needs the same headers set its own way, on every file.
"""
import hashlib
import html
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from string import Template

SITE = "https://epinumerics.netlify.app"
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
FILES = {
    "pyodide.mjs": "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide.asm.mjs": "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "pyodide.asm.wasm": "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
    "python_stdlib.zip": "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl": "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
    "scipy-1.18.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl": "17ee329a957863516d1bb6a6aaa0c60576fac027e9cd3d43de27f58b5b599b50",
}

web = Path(__file__).parent
dist, cache = web / "dist", web / ".cache"


def fetch(name: str, sha256: str) -> Path:
    path = cache / name
    if not path.exists():
        print(f"Downloading {name}")
        with urllib.request.urlopen(PYODIDE + name) as r:
            path.write_bytes(r.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        path.unlink()
        sys.exit(f"{name} isn't the file expected, so nothing was built.")
    return path


HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>$title</title>
<meta name="description" content="$description" />
<link rel="canonical" href="$url" />
<meta property="og:title" content="$title" />
<meta property="og:description" content="$description" />
<meta property="og:url" content="$url" />
<meta property="og:type" content="website" />
<meta name="theme-color" content="#0b3b3a" />
<link rel="icon" href="data:," />
<link rel="stylesheet" href="/style.css" />
</head>"""
TOP = """<header><div class="wrap">
  <a class="brand" href="/">EpiNumerics</a>
  <nav aria-label="Site"><a href="/#calculators">Calculators</a><a href="/guide/">Python guide</a><a href="https://github.com/keyser1884/epinumerics">GitHub</a></nav>
</div></header>"""
LEGAL = """<p>Based on Epi Info’s source code, under the <a href="/LICENSE.txt">Apache 2.0 licence</a>. It isn’t connected to CDC, and CDC hasn’t reviewed it. It also includes <a href="/THIRD-PARTY.txt">other people’s software</a>.</p>"""


def write(template, path, title, description, **parts):
    """Text that isn't already HTML is escaped here or by the caller."""
    text = {k: html.escape(v) for k, v in dict(title=f"{title} | EpiNumerics", description=description, url=f"{SITE}/{path}").items()}
    parts = dict(head=Template(HEAD).substitute(text), top=TOP, legal=LEGAL, foot=f"  <footer>{LEGAL}</footer>", **parts)
    (dist / path).mkdir(exist_ok=True)
    (dist / path / "index.html").write_text(Template((web / template).read_text(encoding="utf-8")).substitute(parts), encoding="utf-8", newline="\n")
    return f"<url><loc>{SITE}/{path}</loc></url>"


def pages():
    """The front page, the guide and a page for each calculator, so each can be linked to and found by a search engine."""
    calculators = json.loads((web / "calculators.json").read_text(encoding="utf-8"))
    menu = options = front = ""
    for group in dict.fromkeys(c["group"] for c in calculators):
        mine = [c for c in calculators if c["group"] == group]
        links = "<ul>" + "".join(f'<li><a href="/{c["id"]}/">{c["name"]}</a></li>' for c in mine) + "</ul>"
        menu += f"<h2>{group}</h2>{links}"
        front += f"<section><h3>{group}</h3>{links}</section>"
        options += f'<optgroup label="{group}">' + "".join(f'<option value="{c["id"]}">{c["name"]}</option>' for c in mine) + "</optgroup>"
    urls = [write("home.html", "", "Epi Info and StatCalc calculators, and a Python library",
                  "The statistical methods from CDC’s Epi Info and StatCalc, as free calculators in your browser and an open-source Python library.", list=front),
            write("guide.html", "guide/", "Using the Python library: a worked outbreak example",
                  "A step-by-step outbreak analysis in Python: a 2x2 table, a line list, stratified analysis, logistic regression and sample size.")]
    for c in calculators:
        statcalc = c.get("statcalc")
        urls.append(write("calculator.html", f"{c['id']}/", c["title"], c["description"], name=html.escape(c["name"]), help=html.escape(c["help"]), menu=menu, options=options,
                          statcalc=f"In StatCalc: {html.escape(statcalc)}." if statcalc else "", hide="" if statcalc else " hidden"))
    (dist / "sitemap.xml").write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{"".join(urls)}</urlset>\n', encoding="utf-8")
    (dist / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE}/sitemap.xml\n")


cache.mkdir(exist_ok=True)
files = [fetch(*f) for f in FILES.items()]
shutil.rmtree(dist, ignore_errors=True)
subprocess.run([sys.executable, "-m", "build", "--wheel", "-o", dist, web.parent], check=True, stdout=subprocess.DEVNULL)
next(dist.glob("*.whl")).rename(dist / "epinumerics.whl")
(dist / ".gitignore").unlink(missing_ok=True)
(dist / "py").mkdir()
for path in files:
    shutil.copy(path, dist / "py")
pages()
# The google file proves to Google Search Console who owns the site. It has to stay
for name in ("google035d686e33b1f4fb.html", "style.css", "page.js", "worker.js", "app.py", "calculators.json", "font.woff2", "font-LICENSE.txt", "THIRD-PARTY.txt", "_headers"):
    shutil.copy(web / name, dist)
shutil.copy(web.parent / "LICENSE", dist / "LICENSE.txt")
shutil.copy(web.parent / "NOTICE", dist / "NOTICE.txt")
print(f"Built {dist}")
