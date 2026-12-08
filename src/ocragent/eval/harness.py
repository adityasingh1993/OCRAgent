"""Evaluation harness: field-level exact match after normalisation.

Ground truth: one JSON per image, `<image stem>.json`:
  {"template": "us_ne_care", "fields": {"baby.last_name": "Nickels", "baby.birth_date": "2025-03-22", ...}}
Keys absent from ground truth are not scored (lets you label incrementally).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..templates import TemplateRegistry
from ..validate import compare_key, normalize


@dataclass
class Bucket:
    n: int = 0
    correct: int = 0

    def add(self, ok: bool):
        self.n += 1
        self.correct += int(ok)

    @property
    def acc(self) -> float:
        return self.correct / self.n if self.n else float("nan")


@dataclass
class EvalReport:
    overall: Bucket = field(default_factory=Bucket)
    by_status: dict = field(default_factory=lambda: defaultdict(Bucket))
    by_type: dict = field(default_factory=lambda: defaultdict(Bucket))
    by_template: dict = field(default_factory=lambda: defaultdict(Bucket))
    template_id_correct: Bucket = field(default_factory=Bucket)
    errors: list = field(default_factory=list)

    def to_markdown(self) -> str:
        def row(name, b: Bucket):
            return f"| {name} | {b.n} | {b.correct} | {b.acc:.1%} |"

        lines = ["# OCRAgent evaluation", "",
                 f"Template identification: {self.template_id_correct.correct}/{self.template_id_correct.n}", "",
                 "| Slice | Fields | Correct | Accuracy |", "|---|---|---|---|", row("**overall**", self.overall)]
        for k, b in sorted(self.by_status.items()):
            lines.append(row(f"status={k}", b))
        lines += ["", "| Field type | Fields | Correct | Accuracy |", "|---|---|---|---|"]
        lines += [row(k, b) for k, b in sorted(self.by_type.items())]
        lines += ["", "| Template | Fields | Correct | Accuracy |", "|---|---|---|---|"]
        lines += [row(k, b) for k, b in sorted(self.by_template.items())]
        n_low = self.by_status.get("low_confidence", Bucket()).n
        lines += ["", f"Low-confidence share: {n_low / max(1, self.overall.n):.1%}",
                  "", f"Errors: {len(self.errors)} (see errors.csv)"]
        return "\n".join(lines)


def evaluate(pred_dir: Path, gt_dir: Path, registry: TemplateRegistry, only_predicted: bool = False) -> EvalReport:
    rep = EvalReport()
    preds = {}
    for p in pred_dir.glob("*.json"):
        if p.name in ("summary.json",):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "file" in d:
            stem = Path(d["file"]).stem
            if d.get("page", 1) == 1:
                preds[stem] = d
    for g in sorted(gt_dir.glob("*.json")):
        gt = json.loads(g.read_text(encoding="utf-8"))
        stem = g.stem
        pred = preds.get(stem)
        if only_predicted and pred is None:
            continue
        tid = gt["template"]
        t = registry.get(tid)
        rep.template_id_correct.add(bool(pred and pred.get("template") and pred["template"]["id"] == tid))
        for key, gval in gt["fields"].items():
            try:
                f = t.field(key)
            except KeyError:
                continue
            gnorm, _ = normalize(gval, f, t)
            pf = (pred or {}).get("fields", {}).get(key) if pred else None
            pval = pf.get("value") if pf else None
            status = pf.get("status", "missing") if pf else "missing"
            ok = compare_key(gnorm, f) == compare_key(pval, f)
            rep.overall.add(ok)
            rep.by_status[status].add(ok)
            rep.by_type[f.type.value].add(ok)
            rep.by_template[tid].add(ok)
            if not ok:
                rep.errors.append({"image": stem, "template": tid, "key": key, "type": f.type.value,
                                   "expected": gnorm, "predicted": pval, "status": status,
                                   "alternatives": (pf or {}).get("alternatives"), "raw": (pf or {}).get("raw")})
    return rep


def write_report(rep: EvalReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.md").write_text(rep.to_markdown(), encoding="utf-8")
    with open(out_dir / "errors.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "template", "key", "type", "expected", "predicted", "status",
                                           "alternatives", "raw"])
        w.writeheader()
        for e in rep.errors:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in e.items()})
