"""Public-repo hygiene: no personal or private identifiers in tracked files."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Built from fragments so this file does not match itself.
FORBIDDEN = [
    "kr" + "aj",
    "/Users/" + "kvn",
    "@" + "gmail",
    "@" + "proton",
    "vol" + "tron",
    "ink" + "ling",
    "open" + "evidence",
    "z0" + "int",
    "Akahs" + "izrr",
]
FORBIDDEN_RE = [re.compile(r"\bP" + "LE\\b")]
SKIP_SUFFIX = {".pyc"}


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        names = [n for n in out.splitlines() if n]
    except Exception:
        names = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    return [ROOT / n for n in names if (ROOT / n).is_file() and Path(n).suffix not in SKIP_SUFFIX and "__pycache__" not in n]


def test_no_private_identifiers():
    hits = []
    for f in tracked_files():
        text = f.read_text(encoding="utf-8", errors="ignore")
        low = text.lower()
        for marker in FORBIDDEN:
            if marker.lower() in low:
                hits.append("%s: %s" % (f.relative_to(ROOT), marker))
        for rx in FORBIDDEN_RE:
            if rx.search(text):
                hits.append("%s: %s" % (f.relative_to(ROOT), rx.pattern))
    assert not hits, hits


def test_no_private_bucket_or_project_ids():
    pat = re.compile(r"gs://(?!my-bucket|<bucket>|bkt|bucket|b/|example)[a-z0-9][a-z0-9._-]{2,}", re.I)
    hits = []
    for f in tracked_files():
        if f.name == "test_hygiene.py":
            continue
        for m in pat.finditer(f.read_text(encoding="utf-8", errors="ignore")):
            hits.append("%s: %s" % (f.relative_to(ROOT), m.group(0)))
    assert not hits, hits


def test_credit_expiry_null_by_default():
    import json
    data = json.loads((ROOT / "src" / "tpu_iac" / "pricing.json").read_text(encoding="utf-8"))
    assert data["credit_expiry"] is None
