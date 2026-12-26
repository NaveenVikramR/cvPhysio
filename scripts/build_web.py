"""Builds the browser version into web_dist/ (gitignored).

Copies only the files listed here, so recordings, logs, references and
manifests can never end up on the public site.

    python scripts/build_web.py
    python -m http.server 8765 --bind 127.0.0.1 --directory web_dist
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE_FILES = ["index.html", "main.js", "worker.js"]
# Copied into the browser's Python file system, at the same relative paths.
ENGINE_FILES = [
    "src/__init__.py", "src/feature_extraction.py", "src/feedback.py", "src/pipeline.py",
    "src/rules.py", "src/smoothing.py", "src/statuses.py",
    "config/angle_correction.json", "config/pose.json", "config/smoothing.json",
    "config/exercises/shoulder_abduction.json",
]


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
    # GitHub Pages' Jekyll step would drop src/__init__.py (leading underscore).
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


if __name__ == "__main__":
    print("\n".join(build(ROOT / "web_dist")))
    sys.exit(0)
