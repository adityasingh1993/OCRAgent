"""Loader, registration/orientation and template tests (no models needed)."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocragent.config import PROJECT_ROOT
from ocragent.io import load_document
from ocragent.llm.base import parse_json_loose
from ocragent.templates import TemplateRegistry
from ocragent.vision.image_ops import rotate_k90
from ocragent.vision.register import register


def _synthetic_form(seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (1200, 800), "white")
    d = ImageDraw.Draw(img)
    for i in range(14):  # boxes + text-ish texture with distinctive layout
        x, y = int(rng.integers(20, 1000)), int(rng.integers(20, 700))
        d.rectangle([x, y, x + int(rng.integers(60, 180)), y + int(rng.integers(25, 70))], outline="black", width=2)
    font = ImageFont.load_default()
    for i in range(40):
        x, y = int(rng.integers(10, 1100)), int(rng.integers(10, 780))
        d.text((x, y), f"LABEL {i} XQ{i * 7}", fill="black", font=font)
    d.polygon([(50, 50), (150, 60), (90, 160)], outline="black", width=3)
    return img


def test_registration_recovers_rotation():
    ref = _synthetic_form()
    for rot in (0, 90, 180, 270):
        inp = rotate_k90(ref, (360 - rot) % 360)  # page arrived rotated
        r = register(inp, ref, min_inliers=20, min_ratio=0.2)
        assert r.ok, rot
        assert (r.rotation - rot) % 360 == 0, (rot, r.rotation)


def test_loader_multipage_tiff_and_pdf(tmp_path: Path):
    a, b = _synthetic_form(1), _synthetic_form(2)
    tif = tmp_path / "x.tiff"
    a.save(tif, save_all=True, append_images=[b])
    pages = load_document(tif)
    assert len(pages) == 2 and pages[0].image.mode == "RGB"
    fax = tmp_path / "fax.tif"
    a.convert("1").save(fax, compression="group4")
    p = load_document(fax)
    assert p[0].bilevel and p[0].image.mode == "RGB"
    pdf = tmp_path / "x.pdf"
    a.save(pdf, save_all=True, append_images=[b])
    pages = load_document(pdf)
    assert len(pages) == 2


def test_templates_load():
    reg = TemplateRegistry(PROJECT_ROOT / "templates")
    ids = {t.id for t in reg.all()}
    assert {"us_ne_care", "us_oh_nbs", "de_hd_nbs", "br_hmipv"} <= ids


def test_parse_json_loose():
    assert parse_json_loose('```json\n{"a": 1,}\n```') == {"a": 1}
    assert parse_json_loose('Sure! {"v": "x", "c": false} hope it helps') == {"v": "x", "c": False}
    assert parse_json_loose('<think>Let me check {"wrong": 0}</think>\n{"a": 2}') == {"a": 2}
