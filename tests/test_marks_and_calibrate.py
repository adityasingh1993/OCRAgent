"""Unit tests for blank synthesis, 5-class ONNX mark CNN, and LOOCV calibration."""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from ocragent.agents.adjudicator import retry_whole_page_field
from ocragent.config import PROJECT_ROOT, Settings
from ocragent.eval.calibrate import calibrate
from ocragent.identify import Identification
from ocragent.io import PageImage
from ocragent.llm import ModelSet, VLM
from ocragent.llm.mlx_backend import MLXVLM
from ocragent.llm.openai_compat import OpenAICompatVLM
from ocragent.output import FieldResult, SourceReading
from ocragent.pipeline import Pipeline
from ocragent.readers.readers import Candidate
from ocragent.reconcile import reconcile
from ocragent.templates import TemplateRegistry
from ocragent.templates.model import FieldSpec, FieldType, Option, Template
from ocragent.vision.blank import synthesize_blank
from ocragent.vision.marks import DEFAULT_ONNX, MarkResult, read_marks
from ocragent.vision.register import Registration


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
    assert r.verification_eligible


def test_calibration_uses_extraction_eligibility(tmp_path: Path):
    reg = TemplateRegistry(PROJECT_ROOT / "templates")
    t = reg.get("us_ne_care")
    f = t.field("baby.last_name")
    result = reconcile(f, [
        Candidate("page:a", "page", "Wrong", 4),
        Candidate("crop:a", "crop", "Smith", 1),
    ], t, Settings())
    assert not result.verification_eligible

    pred_dir, gt_dir = tmp_path / "pred", tmp_path / "gt"
    pred_dir.mkdir()
    gt_dir.mkdir()
    (pred_dir / "form.p1.json").write_text(json.dumps({
        "file": "form.png", "fields": {f.key: result.model_dump()},
    }), encoding="utf-8")
    (gt_dir / "form.json").write_text(json.dumps({
        "template": t.id, "fields": {f.key: "Smith"},
    }), encoding="utf-8")
    report = calibrate(pred_dir, gt_dir, reg)
    assert report.thresholds["free_text"] > 1
    assert report.loocv_total_non_empty == 1
    assert report.curve[0]["verified_n"] == 0


def test_category_threshold_applies_to_unanimous_checkbox():
    f = FieldSpec(key="k", label="k", type=FieldType.checkbox)
    t = Template(id="t", name="t", country="US", locale="en-US", fields=[f])
    cands = [Candidate("page:a", "page", True, 1), Candidate("page:b", "page", True, 1)]
    assert reconcile(f, cands, t, Settings()).status == "verified"
    s = Settings.model_validate({"decision": {"category_min_confidence": {"choice": 0.75}}})
    result = reconcile(f, cands, t, s)
    assert result.verification_eligible and result.status == "low_confidence"


@pytest.mark.parametrize(("confident", "method", "expected"), [
    (True, "cnn", "yes"),
    (True, "ref_diff", "yes"),
    (False, "cnn", "no"),
    (True, "heuristic", "no"),
])
def test_fast_mark_reading_disagreement(monkeypatch, tmp_path, confident, method, expected):
    f = FieldSpec(key="k", label="k", type=FieldType.choice,
                  options=[Option(value="yes", label="Yes"), Option(value="no", label="No")])
    t = Template(id="t", name="t", country="US", locale="en-US", fields=[f])
    page = Image.new("RGB", (100, 100), "white")
    registration = Registration(True, 0, 20, 0.9, page, None)
    monkeypatch.setattr("ocragent.pipeline.identify", lambda *args: Identification(t, "registration", 1, 0, registration))
    monkeypatch.setattr("ocragent.pipeline.read_page",
                        lambda *args, **kwargs: [{f.key: Candidate("page:model#0", "page", "no", 1.0)}])
    monkeypatch.setattr("ocragent.pipeline.read_marks",
                        lambda *args, **kwargs: MarkResult(["yes"], {"yes": 0.9}, confident, method=method))
    models = ModelSet(Mock(spec=VLM), None, None)
    pipe = Pipeline(Settings(mode="fast"), models, TemplateRegistry(tmp_path))
    result = pipe.process_page(PageImage(page, "form.png"))
    assert result.fields[f.key].value == expected
    assert result.fields[f.key].status == "low_confidence"


@pytest.mark.parametrize("method", ["cnn", "ref_diff"])
@pytest.mark.parametrize("mode", ["accurate", "max"])
def test_clear_registered_mark_blocks_escalation_and_retry(monkeypatch, tmp_path, mode, method):
    roi = [.1, .1, .5, .5]
    f = FieldSpec(key="k", label="K", type=FieldType.choice, roi=roi, options=[
        Option(value="yes", label="S", roi=roi), Option(value="no", label="N", roi=[.5,.1,.9,.5])])
    t = Template(id="t", name="t", country="BR", locale="pt-BR", fields=[f])
    page = Image.new("RGB", (100, 100), "white")
    reg = Registration(True, 0, 50, .9, page, None)
    monkeypatch.setattr("ocragent.pipeline.identify", lambda *args: Identification(t, "registration", 1, 0, reg))
    monkeypatch.setattr("ocragent.pipeline.read_page", Mock(return_value=[{"k": Candidate("page:x", "page", "S")}]))
    monkeypatch.setattr("ocragent.pipeline.read_crop", Mock(return_value=[Candidate("crop:x", "crop", "S")]))
    monkeypatch.setattr("ocragent.pipeline.read_marks", Mock(return_value=MarkResult(["no"], {"no": .96}, True, method=method)))
    ladder, retry = Mock(), Mock()
    monkeypatch.setattr("ocragent.pipeline.ladder", ladder)
    monkeypatch.setattr("ocragent.pipeline.retry_whole_page_field", retry)
    s = Settings.model_validate({"mode": mode, "adjudicator": {"printed_label_retry": True}})
    pipe = Pipeline(s, ModelSet(Mock(spec=VLM), None, None), TemplateRegistry(tmp_path))
    result = pipe.process_page(PageImage(page, "test.png"))
    assert result.data["k"] == "no" and result.fields["k"].status == "low_confidence"
    assert "decisive_mark" in result.fields["k"].flags
    ladder.assert_not_called()
    retry.assert_not_called()


def test_whole_page_retry_updates_only_usable_reads(monkeypatch, tmp_path):
    t = Template(id="t", name="t", country="US", locale="en-US", fields=[
        FieldSpec(key="name", label="Name", type=FieldType.name),
        FieldSpec(key="second", label="Second Name", type=FieldType.name),
        FieldSpec(key="third", label="Third Name", type=FieldType.name),
        FieldSpec(key="fourth", label="Fourth Name", type=FieldType.name),
    ])
    page = Image.new("RGB", (200, 100), "white")
    registration = Registration(True, 0, 20, 0.9, page, None)
    monkeypatch.setattr("ocragent.pipeline.identify", lambda *args: Identification(t, "registration", 1, 0, registration))
    vlm = Mock(spec=VLM)
    vlm.name = "test"
    vlm.cache_image.return_value = nullcontext()
    vlm.generate_json.side_effect = [
        {"fields": {"name": None, "second": "Keep", "third": "Review", "fourth": "Preserve"}},
        {"v": "Revised"},
        {"v": "Wrong5"},
        {"v": "Guess", "u": True},
        {"v": "Replacement"},
    ]
    settings = Settings.model_validate({"mode": "fast", "adjudicator": {"strategy": "whole_page_retry"}})
    pipe = Pipeline(settings, ModelSet(vlm, None, None), TemplateRegistry(tmp_path))
    result = pipe.process_page(PageImage(page, "form.png"))

    assert result.data == {"name": "Revised", "second": "Keep", "third": "Review", "fourth": "Preserve"}
    assert all(f.status == "low_confidence" for f in result.fields.values())
    assert result.fields["name"].alternatives == [None]
    assert result.fields["name"].sources[-1].reader == "field_retry:test#0"
    vlm.cache_image.assert_called_once_with(page)
    calls = vlm.generate_json.call_args_list
    assert len(calls) == 5
    assert all(call.args[1][0] is page for call in calls)
    assert all(call.kwargs["retries"] == 0 for call in calls[1:])


def test_accurate_mode_finishes_before_whole_page_retry(monkeypatch, tmp_path):
    roi = [0.1, 0.1, 0.8, 0.4]
    t = Template(id="t", name="t", country="US", locale="en-US", fields=[
        FieldSpec(key="confirmed", label="Confirmed", roi=roi, style="printed"),
        FieldSpec(key="unresolved", label="Unresolved", roi=roi, style="printed"),
    ])
    page = Image.new("RGB", (200, 100), "white")
    registration = Registration(True, 0, 20, 0.9, page, None)
    monkeypatch.setattr("ocragent.pipeline.identify", lambda *args: Identification(t, "registration", 1, 0, registration))
    crop = Mock(side_effect=[[Candidate("crop:test", "crop", "Match")], []])
    ladder = Mock(return_value=[])
    monkeypatch.setattr("ocragent.pipeline.read_crop", crop)
    monkeypatch.setattr("ocragent.pipeline.ladder", ladder)
    vlm = Mock(spec=VLM)
    vlm.name = "test"
    vlm.cache_image.return_value = nullcontext()

    def generate(prompt, images, *args, **kwargs):
        if kwargs.get("retries") != 0:
            return {"fields": {"confirmed": "Match", "unresolved": None}}
        assert crop.call_count == 2 and ladder.call_count == 1
        assert '"key": "unresolved"' in prompt and '"key": "confirmed"' not in prompt
        assert images[0] is page
        return {"v": "Recovered"}

    vlm.generate_json.side_effect = generate
    settings = Settings.model_validate({
        "mode": "accurate", "reading": {"page_votes": 1}, "adjudicator": {"whole_page_retry": True},
    })
    pipe = Pipeline(settings, ModelSet(vlm, None, None), TemplateRegistry(tmp_path))
    result = pipe.process_page(PageImage(page, "form.png"))

    assert result.data == {"confirmed": "Match", "unresolved": "Recovered"}
    assert result.fields["confirmed"].status == "verified"
    assert result.low_confidence_fields == ["unresolved"]
    assert vlm.generate_json.call_count == 2


@pytest.mark.parametrize(("sources", "expected"), [
    ([SourceReading(reader="marks:cnn", value="yes")], "yes"),
    ([SourceReading(reader="page:primary", value="yes")], "no"),
    ([SourceReading(reader="marks:cnn", value="yes"), SourceReading(reader="ocr:other", value="no")], "no"),
])
def test_whole_page_retry_requires_corroboration_to_replace_valid_value(sources, expected):
    f = FieldSpec(key="k", label="Choice", type=FieldType.choice,
                  options=[Option(value="yes", label="Yes"), Option(value="no", label="No")])
    t = Template(id="t", name="t", country="US", locale="en-US", fields=[f])
    vlm = Mock(spec=VLM)
    vlm.name = "test"
    vlm.generate_json.return_value = {"v": "yes"}
    previous = FieldResult(key=f.key, label=f.label, type=f.type.value, value="no", sources=sources)
    result = retry_whole_page_field(Image.new("RGB", (20, 20)), t, f, vlm, Settings(), previous)
    assert result.value == expected and result.status == "low_confidence"
    assert result.sources[-1].reader == "field_retry:test#0"


def test_disputed_date_retry_requires_existing_alternative():
    f = FieldSpec(key="baby.birth_date", label="DOB", type=FieldType.date)
    t = Template(id="t", name="t", country="BR", locale="pt-BR", fields=[f])
    s = Settings.model_validate({"adjudicator": {"printed_label_retry": True}})
    previous = reconcile(f, [Candidate("page:a", "page", "02/08/2025", .1),
                             Candidate("crop:a", "crop", "02/08/2024")], t, s)
    page = Image.new("RGB", (20, 20))
    vlm = Mock(spec=VLM)
    vlm.name = "test"
    vlm.generate_json.side_effect = [{"status": "found", "value": "02/08/2023"},
                                     {"status": "found", "value": "02/08/2025"}]
    assert retry_whole_page_field(page, t, f, vlm, s, previous) is previous
    result = retry_whole_page_field(page, t, f, vlm, s, previous)
    assert result.value == "2025-08-02" and "disputed_date" in result.flags
    assert result.status == "low_confidence" and not result.verification_eligible


@pytest.mark.parametrize("contradiction", [False, True])
def test_circle_evidence_requires_consistent_location(monkeypatch, contradiction):
    f = FieldSpec(key="k", label="K", type=FieldType.choice, options=[
        Option(value="yes", label="S", roi=[.1, .1, .4, .5]),
        Option(value="no", label="N", roi=[.5, .1, .9, .5])])
    page = Image.new("RGB", (100, 100), "white")
    monkeypatch.setattr("ocragent.vision.marks._load_net", Mock(return_value=object()))
    monkeypatch.setattr("ocragent.vision.marks.classify_patch", Mock(return_value={"circle": .99}))
    scores = [{"yes": .09, "no": .12}, {"yes": .1 if contradiction else .02, "no": .06},
              {"yes": .08, "no": .19}]
    monkeypatch.setattr("ocragent.vision.marks._ref_diff_scores", Mock(side_effect=scores))
    result = read_marks(page, f, [], mark_semantics=["circle"], reference=page)
    if contradiction:
        assert result is None
    else:
        assert result.method == "ref_diff" and result.confident and result.selected == ["no"]


def test_printed_label_retry_checks_visible_ink():
    f = FieldSpec(key="mother.name", label="MÃE", type=FieldType.name, roi=[0.1, 0.1, 0.9, 0.9])
    t = Template(id="t", name="t", country="BR", locale="pt-BR", fields=[f])
    previous = FieldResult(key=f.key, label=f.label, type="name")
    s = Settings.model_validate({"adjudicator": {"printed_label_retry": True}})
    vlm = Mock(spec=VLM)
    vlm.name = "test"
    vlm.generate_json.return_value = {"status": "found", "value": "Ana", "selected_options": []}
    page = Image.new("RGB", (100, 100), "white")
    reference = page.copy()
    blank = retry_whole_page_field(page, t, f, vlm, s, previous, aligned=page, reference=reference)
    assert blank.value is None
    vlm.generate_json.assert_not_called()
    ImageDraw.Draw(page).line((20, 50, 80, 50), fill="black", width=5)
    filled = retry_whole_page_field(page, t, f, vlm, s, previous, aligned=page, reference=reference)
    assert filled.value == "Ana"
    prompt = vlm.generate_json.call_args.args[0]
    assert f.label in prompt and f.key not in prompt
    assert retry_whole_page_field(page, t, f, vlm, s, filled) is filled
    vlm.generate_json.assert_called_once()
    vlm.generate_json.return_value = {"status": "uncertain", "value": "Guess"}
    assert retry_whole_page_field(page, t, f, vlm, s, previous, aligned=page, reference=reference).value is None


def test_http_cache_reuses_encoding_only_for_the_current_page(monkeypatch):
    first = Image.new("RGB", (10, 10), "white")
    second = Image.new("RGB", (10, 10), "black")
    encode = Mock(side_effect=["encoded-first", "encoded-second", "encoded-next-page"])
    monkeypatch.setattr("ocragent.llm.openai_compat.image_to_data_url", encode)
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
    vlm = OpenAICompatVLM("test", "http://localhost")
    with vlm.client:
        post = Mock(return_value=response)
        monkeypatch.setattr(vlm.client, "post", post)
        with vlm.cache_image(first):
            vlm.generate("one", [first])
            vlm.generate("two", [first])
            vlm.generate("other", [second])
        with vlm.cache_image(second):
            vlm.generate("next page", [second])
    assert [call.args[0] for call in encode.call_args_list] == [first, second, second]
    assert [
        call.kwargs["json"]["messages"][0]["content"][0]["image_url"]["url"] for call in post.call_args_list
    ] == ["encoded-first", "encoded-first", "encoded-second", "encoded-next-page"]


def test_mlx_cache_reuses_image_file_and_features_for_one_page(monkeypatch):
    mlx = ModuleType("mlx_vlm")
    mlx.VisionFeatureCache = Mock(side_effect=object)
    mlx.generate = Mock(return_value="{}")
    prompt_utils = ModuleType("mlx_vlm.prompt_utils")
    prompt_utils.apply_chat_template = Mock(return_value="prompt")
    monkeypatch.setitem(sys.modules, "mlx_vlm", mlx)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_utils)
    monkeypatch.setattr("ocragent.llm.mlx_backend._load", lambda _: (None, None, None))
    vlm = MLXVLM(Settings().models.primary)

    first = Image.new("RGB", (10, 10), "white")
    with vlm.cache_image(first):
        vlm.generate("one", [first])
        vlm.generate("two", [first])
        path = Path(mlx.generate.call_args.args[3][0])
        assert path.is_file()
    assert not path.exists()
    second = Image.new("RGB", (10, 10), "black")
    with vlm.cache_image(second):
        vlm.generate("three", [second])

    assert prompt_utils.apply_chat_template.call_args.kwargs["enable_thinking"] is False
    one, two, three = mlx.generate.call_args_list
    assert one.args[3] == two.args[3] != three.args[3]
    assert one.kwargs["vision_cache"] is two.kwargs["vision_cache"]
    assert two.kwargs["vision_cache"] is not three.kwargs["vision_cache"]
