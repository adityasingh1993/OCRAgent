import json
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from ocragent.config import Settings
from ocragent.identify import Identification
from ocragent.io import PageImage
from ocragent.llm import ModelSet
from ocragent.pipeline import Pipeline


def test_unknown_reader_logs_request_image_and_final_text_only_when_enabled(tmp_path):
    model = Mock()
    model.generate_json.return_value = {"pairs": [{"label": "品名", "value": "<part>"}]}
    model.generate_schema_json.return_value = {"language": "Japanese", "s0": "Product", "s1": "<part>"}
    pipeline = Pipeline(Settings(), models=ModelSet(model, None, None))
    page = PageImage(Image.new("RGB", (160, 220), "white"), "order.pdf", 2)
    with patch("ocragent.pipeline.identify", return_value=Identification(None, "none", 0)):
        plain = pipeline.process_page(page)
        assert "annotation_review" not in plain.meta
        pipeline.s.output.unknown_annotation_dir = str(tmp_path)
        logged = pipeline.process_page(page)
    assert logged.data == plain.data
    review = Path(logged.meta["annotation_review"])
    assert "&lt;part&gt;" in review.read_text(encoding="utf8")
    data = json.loads((review.parent / "annotations.json").read_bytes())
    assert data["page"] == 2 and data["annotations"][0]["label"] == "品名"
    call, translation = data["calls"]
    assert translation["images"] == []
    assert data["english_data"]["generic.000"]["label"] == "Product"
    assert data["native_data"] == {"品名": "<part>"}
    assert call["response"] == model.generate_json.return_value
    with Image.open(review.parent / call["images"][0]) as saved:
        assert saved.tobytes() == model.generate_json.call_args.args[1][0].tobytes()
