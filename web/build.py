"""Puts the calculator page together in web/dist, ready for any static web host. Needs the build package."""
import shutil
import subprocess
import sys
from pathlib import Path

web = Path(__file__).parent
dist = web / "dist"
shutil.rmtree(dist, ignore_errors=True)
subprocess.run([sys.executable, "-m", "build", "--wheel", "-o", dist, web.parent], check=True, stdout=subprocess.DEVNULL)
next(dist.glob("*.whl")).rename(dist / "epinumerics.whl")
(dist / ".gitignore").unlink(missing_ok=True)
for name in ("index.html", "style.css", "page.js", "worker.js", "app.py", "calculators.json", "font.woff2"):
    shutil.copy(web / name, dist)
print(f"Built {dist}")
