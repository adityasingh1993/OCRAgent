"""Bootstrap / refresh schema/master_schema.yaml from all templates.

The master schema is the canonical list of output keys shared by every region. Existing
entries (descriptions you curated) are preserved; new keys from templates are appended.

    python scripts/build_master_schema.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocragent.templates import TemplateRegistry  # noqa: E402


def main() -> None:
    out = ROOT / "schema" / "master_schema.yaml"
    existing = {}
    if out.exists():
        existing = (yaml.safe_load(out.read_text(encoding="utf-8")) or {}).get("keys", {})
    reg = TemplateRegistry(ROOT / "templates")
    keys = dict(existing)
    for t in sorted(reg.all(), key=lambda t: t.id):
        for f in t.fields:
            entry = keys.setdefault(f.key, {"type": f.type.value, "description": f.label, "used_by": []})
            if t.id not in entry.setdefault("used_by", []):
                entry["used_by"].append(t.id)
            if f.options and "options" not in entry:
                entry["options"] = [o.value for o in f.options]
            elif f.options:
                entry["options"] = sorted(set(entry["options"]) | {o.value for o in f.options})
    keys = dict(sorted(keys.items()))
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Canonical output keys shared by all templates. Curate descriptions; keep keys stable.\n"
                   + yaml.safe_dump({"version": 1, "keys": keys}, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")
    print(f"{len(keys)} keys -> {out}")


if __name__ == "__main__":
    main()
