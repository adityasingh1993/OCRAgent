"""Empirical confidence calibration with Leave-One-Form-Out Cross-Validation (LOOCV).

Designed for small clinical test sets (8-10 forms per template, ~300-1600 field instances):
1. Groups fields into 3 broad categories (`choice`, `structured`, `free_text`) so
   thresholds pool statistical power across templates without overfitting individual keys.
2. Uses Leave-One-Form-Out CV to report out-of-sample `verified` precision and coverage.
3. Fits deployable per-category `verified` confidence thresholds (`category_min_confidence`)
   that can be written directly into `config/settings.local.yaml` or `settings.yaml`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..templates import FieldType, TemplateRegistry
from ..validate import compare_key, normalize

CHOICE_TYPES = {FieldType.choice, FieldType.multi_choice, FieldType.checkbox}
FREE_TEXT_TYPES = {FieldType.text, FieldType.name}
NO_VERIFICATION_THRESHOLD = 1.001  # confidence cannot exceed 1


def field_category(ftype: FieldType) -> str:
    if ftype in CHOICE_TYPES:
        return "choice"
    if ftype in FREE_TEXT_TYPES:
        return "free_text"
    return "structured"


@dataclass
class SamplePoint:
    form: str
    template: str
    key: str
    category: str
    confidence: float
    verification_eligible: bool
    is_empty: bool
    correct: bool


@dataclass
class CalibrationResult:
    target_precision: float
    thresholds: dict[str, float]
    in_sample_precision: dict[str, float]
    in_sample_coverage: dict[str, float]
    loocv_verified_n: int = 0
    loocv_verified_correct: int = 0
    loocv_total_non_empty: int = 0
    curve: list[dict] = field(default_factory=list)

    @property
    def loocv_precision(self) -> float:
        return self.loocv_verified_correct / self.loocv_verified_n if self.loocv_verified_n else float("nan")

    @property
    def loocv_coverage(self) -> float:
        return self.loocv_verified_n / self.loocv_total_non_empty if self.loocv_total_non_empty else 0.0

    def to_markdown(self) -> str:
        lines = [
            f"# Confidence Calibration Report (target precision ≥ {self.target_precision:.1%})",
            "",
            "## Leave-One-Form-Out Out-of-Sample Estimate",
            f"- **Out-of-sample `verified` precision:** {self.loocv_verified_correct}/{self.loocv_verified_n} "
            f"({self.loocv_precision:.2%})",
            f"- **Out-of-sample `verified` coverage (non-empty fields):** {self.loocv_coverage:.1%}",
            "",
            "## Fitted Per-Category Thresholds",
            "| Category | Fitted Threshold | In-Sample Precision | In-Sample Coverage |",
            "|---|---:|---:|---:|",
        ]
        for cat in ("choice", "structured", "free_text"):
            th = self.thresholds.get(cat, 0.75)
            pr = self.in_sample_precision.get(cat, float("nan"))
            cv = self.in_sample_coverage.get(cat, 0.0)
            lines.append(f"| `{cat}` | `{th:.3f}` | {pr:.2%} | {cv:.1%} |")
        lines += [
            "",
            "## Accuracy vs Coverage Curve (Eligible Non-Empty Fields)",
            "| Min Confidence | Verified Fields | Coverage | Verified Precision |",
            "|---:|---:|---:|---:|",
        ]
        for row in self.curve:
            lines.append(
                f"| `{row['threshold']:.2f}` | {row['verified_n']} | {row['coverage']:.1%} | {row['precision']:.2%} |"
            )
        return "\n".join(lines)


def collect_points(pred_dir: Path, gt_dir: Path, registry: TemplateRegistry) -> list[SamplePoint]:
    preds = {}
    for p in pred_dir.glob("*.json"):
        if p.name == "summary.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "file" in d and d.get("page", 1) == 1:
            preds[Path(d["file"]).stem] = d

    pts: list[SamplePoint] = []
    for g in sorted(gt_dir.glob("*.json")):
        gt = json.loads(g.read_text(encoding="utf-8"))
        stem = g.stem
        pred = preds.get(stem, {})
        t = registry.get(gt["template"])
        for key, gval in gt["fields"].items():
            try:
                f = t.field(key)
            except KeyError:
                continue
            pf = (pred.get("fields") or {}).get(key) or {}
            gnorm, _ = normalize(gval, f, t)
            pval = pf.get("value")
            ok = compare_key(gnorm, f) == compare_key(pval, f)
            eligible = pf.get("verification_eligible")
            if eligible is None:
                # Older outputs only record the final verification decision.
                eligible = pf.get("status") == "verified"
            is_emp = pval is None and gnorm is None
            pts.append(
                SamplePoint(
                    form=stem,
                    template=t.id,
                    key=key,
                    category=field_category(f.type),
                    confidence=float(pf.get("confidence", 0.0)),
                    verification_eligible=eligible,
                    is_empty=is_emp,
                    correct=ok,
                )
            )
    return pts


def _fit_threshold(pts: list[SamplePoint], target_precision: float) -> float:
    elig = [p for p in pts if p.verification_eligible]
    candidates = sorted({p.confidence for p in elig})
    for th in candidates:
        above = [p for p in elig if p.confidence >= th]
        if not above:
            continue
        prec = sum(p.correct for p in above) / len(above)
        if prec >= target_precision:
            return th
    return NO_VERIFICATION_THRESHOLD


def calibrate(pred_dir: Path, gt_dir: Path, registry: TemplateRegistry, target_precision: float = 0.99) -> CalibrationResult:
    pts = collect_points(pred_dir, gt_dir, registry)
    non_empty = [p for p in pts if not p.is_empty]

    # 1) Full-sample thresholds per category
    thresholds: dict[str, float] = {}
    in_prec: dict[str, float] = {}
    in_cov: dict[str, float] = {}
    for cat in ("choice", "structured", "free_text"):
        c_pts = [p for p in non_empty if p.category == cat]
        th = _fit_threshold(c_pts, target_precision)
        thresholds[cat] = th
        acc_pts = [p for p in c_pts if p.verification_eligible and p.confidence >= th]
        in_prec[cat] = (sum(p.correct for p in acc_pts) / len(acc_pts)) if acc_pts else float("nan")
        in_cov[cat] = (len(acc_pts) / len(c_pts)) if c_pts else 0.0

    # 2) Leave-One-Form-Out CV
    forms = sorted({p.form for p in non_empty})
    loocv_n, loocv_ok = 0, 0
    for held in forms:
        train = [p for p in non_empty if p.form != held]
        test = [p for p in non_empty if p.form == held]
        fold_th = {
            cat: _fit_threshold([p for p in train if p.category == cat], target_precision)
            for cat in ("choice", "structured", "free_text")
        }
        for p in test:
            if p.verification_eligible and p.confidence >= fold_th[p.category]:
                loocv_n += 1
                loocv_ok += int(p.correct)

    # 3) Global accuracy-vs-coverage curve
    curve = []
    for th in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99):
        above = [p for p in non_empty if p.verification_eligible and p.confidence >= th]
        curve.append({
            "threshold": th,
            "verified_n": len(above),
            "coverage": len(above) / max(1, len(non_empty)),
            "precision": (sum(p.correct for p in above) / len(above)) if above else float("nan"),
        })

    return CalibrationResult(
        target_precision=target_precision,
        thresholds=thresholds,
        in_sample_precision=in_prec,
        in_sample_coverage=in_cov,
        loocv_verified_n=loocv_n,
        loocv_verified_correct=loocv_ok,
        loocv_total_non_empty=len(non_empty),
        curve=curve,
    )


def save_calibration_yaml(res: CalibrationResult, out_path: Path) -> None:
    payload = {"decision": {"category_min_confidence": {k: round(v, 3) for k, v in res.thresholds.items()}}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "# Auto-generated by `ocragent calibrate`\n" + yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
