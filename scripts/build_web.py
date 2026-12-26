"""Builds the browser version into web_dist/ (gitignored).

Copies only the files listed here, so recordings, logs, references and
manifests can never end up on the public site.

    python scripts/build_web.py
    python -m http.server 8765 --bind 127.0.0.1 --directory web_dist
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE_FILES = ["index.html", "main.js", "worker.js", "tests.json", "collector.json"]
# Copied into the browser's Python file system, at the same relative paths.
ENGINE_FILES = [
    "src/__init__.py", "src/feature_extraction.py", "src/feedback.py", "src/pipeline.py",
    "src/rules.py", "src/smoothing.py", "src/statuses.py",
    "config/angle_correction.json", "config/pose.json", "config/smoothing.json",
    "config/exercises/shoulder_abduction.json",
]


def stamp_version(out: Path) -> str:
    """Puts a hash of all the files on the script's address. main.js and worker.js pass
    it on to every file they load, so a phone can't run saved files from an older build
    (a ?v= on the page's own link refreshes only index.html)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        digest.update(path.relative_to(out).as_posix().encode() + path.read_bytes())
    version = digest.hexdigest()[:8]
    page = (out / "index.html").read_text(encoding="utf-8")
    if page.count('src="main.js"') != 1:
        raise ValueError("index.html must load main.js exactly once")
    (out / "index.html").write_text(page.replace('src="main.js"', f'src="main.js?v={version}"'), encoding="utf-8")
    return version


def build(out: Path) -> list[str]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in [*PAGE_FILES, "engine.py"]:
        shutil.copyfile(ROOT / "web" / name, out / name)
    for name in ENGINE_FILES:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, out / name)
    (out / "files.json").write_text(json.dumps(["engine.py", *ENGINE_FILES]), encoding="utf-8")
    stamp_version(out)
    # GitHub Pages' Jekyll step would drop src/__init__.py (leading underscore).
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


if __name__ == "__main__":
    print("\n".join(build(ROOT / "web_dist")))
    sys.exit(0)
