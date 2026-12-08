"""Unit tests for blank synthesis, 5-class ONNX mark CNN, and LOOCV calibration."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ocragent.config import PROJECT_ROOT, Settings
from ocragent.eval.calibrate import calibrate
from ocragent.readers.readers import Candidate
from ocragent.reconcile import reconcile
from ocragent.templates import TemplateRegistry
from ocragent.templates.model import FieldSpec, FieldType, Option, Template
from ocragent.vision.blank import synthesize_blank
from ocragent.vision.marks import DEFAULT_ONNX, read_marks


def _make_filled_pair(tmp_path: Path) -> tuple[Path, Path]:
    base = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(base)
    for i in range(12):
        d.rectangle([40 + (i % 4) * 200, 40 + (i // 4) * 160, 180 + (i % 4) * 200, 120 + (i // 4) * 160],
                    outline="black", width=2)
        d.text((45 + (i % 4) * 200, 22 + (i // 4) * 160), f"FIELD_{i}_ANCHOR", fill="black")

    im1, im2 = base.copy(), base.copy()
    ImageDraw.Draw(im1).line([(60, 70), (150, 95)], fill=(20, 20, 140), width=5)
    ImageDraw.Draw(im2).line([(260, 230), (350, 260)], fill=(20, 20, 140), width=5)
    p1, p2 = tmp_path / "f1.png", tmp_path / "f2.png"
    im1.save(p1)
    im2.save(p2)
    return p1, p2


def test_synthesize_blank_removes_non_overlapping_ink(tmp_path: Path):
    p1, p2 = _make_filled_pair(tmp_path)
    blank = synthesize_blank([p1, p2], min_inliers=15, min_ratio=0.2)
    arr = np.asarray(blank)
    s = blank.width / 900  # normalize_page upscales small inputs

    def px(x, y):
        return arr[round(y * s), round(x * s)]

    # Pen stroke on im1 (centre ~ (105, 82)) should be erased back to white
    assert px(105, 82).mean() > 230
    # Pen stroke on im2 (centre ~ (305, 245)) should be erased too
    assert px(305, 245).mean() > 230
    # Printed box border (x=40 .. y=80) must survive
    border = arr[round(70 * s):round(90 * s), round(38 * s):round(43 * s)]
    assert border.mean() < 150


def test_onnx_mark_cnn_recognizes_x_and_strikethrough():
    assert DEFAULT_ONNX.exists(), "models/mark_cnn.onnx must exist"
    page = np.full((300, 600, 3), 248, dtype=np.uint8)
    # Option A: empty box [60..140, 100..180]; Option B: box with X [260..340, 100..180]
    cv2.rectangle(page, (60, 100), (140, 180), (60, 60, 60), 2)
    cv2.rectangle(page, (260, 100), (340, 180), (60, 60, 60), 2)
    cv2.line(page, (255, 95), (345, 185), (20, 20, 20), 5, cv2.LINE_AA)
    cv2.line(page, (345, 95), (255, 185), (20, 20, 20), 5, cv2.LINE_AA)

    pil = Image.fromarray(page)
    f = FieldSpec(
        key="baby.sex",
        label="Sex",
        type=FieldType.choice,
        options=[
            Option(value="a", label="A", roi=[60 / 600, 100 / 300, 140 / 600, 180 / 300]),
            Option(value="b", label="B", roi=[260 / 600, 100 / 300, 340 / 600, 180 / 300]),
        ],
    )
    mr = read_marks(pil, f, dropout=[], mark_semantics=["x", "tick", "fill"])
    assert mr is not None and mr.method == "cnn"
    assert mr.selected == ["b"]
    assert mr.scores["b"] > 0.7 and mr.scores["a"] < 0.3


def test_calibration_and_category_threshold(tmp_path: Path):
    reg = TemplateRegistry(PROJECT_ROOT / "templates")
    gt_dir, pred_dir = tmp_path / "gt", tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()

    for i, (pred_name, conf) in enumerate([("Nickels", 0.96), ("Wrong", 0.78), ("Black", 0.95)]):
        stem = f"form_{i}"
        exp = "Nickels" if i != 2 else "Black"
        (gt_dir / f"{stem}.json").write_text(
            json.dumps({"template": "us_ne_care", "fields": {"baby.last_name": exp}}), encoding="utf-8"
        )
        (pred_dir / f"{stem}.p1.json").write_text(
            json.dumps({
                "file": f"{stem}.jpeg",
                "page": 1,
                "fields": {
                    "baby.last_name": {
                        "value": pred_name,
                        "status": "verified",
                        "confidence": conf,
                        "errors": [],
                        "flags": [],
                        "sources": [{"reader": "page:m#0"}, {"reader": "crop:m#0"}],
                    }
                },
            }),
            encoding="utf-8",
        )

    res = calibrate(pred_dir, gt_dir, reg, target_precision=0.99)
    assert res.thresholds["free_text"] >= 0.95
    assert res.loocv_precision == 1.0

    # Verify DecisionSettings.category_min_confidence blocks 0.80 confidence free_text
    s = Settings.model_validate({"decision": {"category_min_confidence": {"free_text": 0.95}}})
    t = Template(id="t", name="t", country="US", locale="en-US", fields=[FieldSpec(key="k", label="k", type=FieldType.name)])
    cands = [Candidate("page:a", "page", "Foo", 0.8), Candidate("page:b", "page", "Bar", 0.2),
             Candidate("crop:a", "crop", "Foo", 0.8), Candidate("crop:b", "crop", "Bar", 0.2)]
    r = reconcile(t.fields[0], cands, t, s)
    assert r.confidence == 0.8 and r.status == "low_confidence"
