from unittest.mock import Mock

from ocragent.agents.english import translate_fields
from ocragent.output import FieldResult, FormResult


def test_translation_retains_rows_raw_text_and_unmodified_identifiers():
    result = FormResult(file="orders.pdf", page=1, status="unknown_template",
                        data={"rows": [["CL-2026-049"], ["箱 42"]]}, fields={
        key: FieldResult(key=key, label="品名", type="text", value=value, raw=value)
        for key, value in [("row.0", "CL-2026-049"), ("row.1", "箱 42")]
    })
    before = result.model_copy(deep=True)
    model = Mock()
    model.generate_schema_json.return_value = {"language": "Japanese", "s0": "Item", "s1": "43 boxes"}
    translate_fields(result, model, 512)
    assert result.data == before.data and result.fields == before.fields
    assert list(result.english_data) == list(result.fields)
    assert result.english_data["row.0"] == {"label": "Item", "value": "CL-2026-049"}
    assert result.english_data["row.1"] == {"label": "Item", "value": None}
    assert result.meta["english_translation"]["status"] == "partial"
