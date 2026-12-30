"""Puts the calculator page together in web/dist, ready for a static web host. Needs the build package.

Python for the browser (Pyodide) is downloaded once, checked against the fingerprints below, and served with the page,
so visitors load nothing from anyone else. _headers holds the security headers in the form Netlify and Cloudflare
Pages read. Another host needs the same headers set its own way, on every file.
"""
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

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


cache.mkdir(exist_ok=True)
files = [fetch(*f) for f in FILES.items()]
shutil.rmtree(dist, ignore_errors=True)
subprocess.run([sys.executable, "-m", "build", "--wheel", "-o", dist, web.parent], check=True, stdout=subprocess.DEVNULL)
next(dist.glob("*.whl")).rename(dist / "epinumerics.whl")
(dist / ".gitignore").unlink(missing_ok=True)
(dist / "py").mkdir()
for path in files:
    shutil.copy(path, dist / "py")
for name in ("index.html", "style.css", "page.js", "worker.js", "app.py", "calculators.json", "font.woff2", "font-LICENSE.txt", "THIRD-PARTY.txt", "_headers"):
    shutil.copy(web / name, dist)
shutil.copy(web.parent / "LICENSE", dist / "LICENSE.txt")
shutil.copy(web.parent / "NOTICE", dist / "NOTICE.txt")
print(f"Built {dist}")
