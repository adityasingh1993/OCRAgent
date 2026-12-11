from unittest.mock import Mock

import pytest

from ocragent.agents.unknown_form import read_populated, read_sections, read_unknown


def test_sparse_rows_map_by_heading_even_if_an_earlier_field_is_absent():
    model = Mock()
    model.generate_schema_json.return_value = {
        "header": [{"label": "Buyer / Contact", "value": "Jane"}],
        "tables": [{"headings": ["商品コード", "容量", "数量"],
                    "records": [[["商品コード", "A"], ["容量", "5 boxes"], ["数量", "2"]],
                                [["数量", "1"], ["商品コード", "B"]]]}],
    }
    _, data, _ = read_populated(model, None, "注文書", 1024)
    assert data["line_items"][0]["notes"] == "容量: 5 boxes"
    assert data["line_items"][1]["product_code"] == "B"
    assert data["line_items"][1]["quantity"] == "1"


def test_populated_totals_and_stacked_code():
    model = Mock()
    model.generate_schema_json.return_value = {
        "header": [],
        "tables": [{"headings": ["商品コード", "数量"],
                    "records": [[["商品コード", "メーカー\nABC-1"], ["数量", "1"]],
                                [["【頁合計】", "200"], ["【発注書合計】", "200"]]]}],
    }
    _, data, _ = read_populated(model, None, "注文書", 512)
    assert len(data["line_items"]) == 1
    assert data["line_items"][0]["product_code"] == "ABC-1"
    assert data["line_items"][0]["notes"] == "メーカー"
    assert len(data["header"]) == 2


def test_price_shift_requires_printed_evidence_and_exact_arithmetic():
    model = Mock()
    model.generate_schema_json.return_value = {
        "header": [], "tables": [{"headings": ["容量", "数量", "単価", "金額"],
            "records": [[["容量", "25.00"], ["数量", "4"], ["単価", "100"]],
                        [["数量", "2"], ["単価", "50"], ["金額", "100"]],
                        [["容量", "25.00"], ["数量", "4"], ["単価", "99"]]]}],
    }
    _, data, _ = read_populated(model, None, "注文書", 512)
    assert data["line_items"][0]["unit_price"] == "25.00"
    assert data["line_items"][0]["amount"] == "100"
    assert data["line_items"][2]["amount"] is None


def test_sections_keep_party_and_column_roles():
    model = Mock()
    model.generate_schema_json.return_value = {
        "sections": [{"section": party, "fields": [{"label": "Fax", "value": fax}]}
                     for party, fax in [("Buyer", "111"), ("Vendor", "222")]],
        "tables": [{"columns": [{"label": label, "role": role} for label, role in
                                [("Capacity", "other"), ("Buyer ID", "other"), ("Qty", "quantity")]],
                    "rows": [["1 box", "031", "9"]]}],
    }
    _, data, fields = read_sections(model, None, "Purchase Order", 512)
    assert fields["header.0"].label == "Buyer / Fax"
    assert fields["header.1"].label == "Vendor / Fax"
    row = data["line_items"][0]
    assert row["quantity"] == "9"
    assert row["unit_price"] is None
    assert row["notes"] == "Capacity: 1 box\nBuyer ID: 031"
    model.generate_schema_json.return_value["tables"][0]["rows"][0].pop()
    with pytest.raises(ValueError, match="column count"):
        read_sections(model, None, "Purchase Order", 512)


def test_unknown_order_preserves_row_identity_and_repeated_headers():
    model = Mock()
    line = dict(order_number=None, product_code="001", description=None, quantity="2",
                unit_price=None, amount=None, notes=None)
    model.generate_schema_json.return_value = {
        "header": [{"label": "FAX", "value": "01"}, {"label": "FAX", "value": "02"}],
        "line_items": [line, dict(line, quantity="7"),
                       dict(line, order_number=None, product_code=None, description="【発注書合計】",
                            quantity=None, amount="1,000")],
    }
    kind, data, fields = read_unknown(model, None, "注 文 書", 512)
    assert kind == "purchase_order"
    assert len(data["line_items"]) == 2
    assert data["header"][-1] == {"label": "【発注書合計】", "value": "1,000"}
    assert fields["line_items.1.quantity"].value == "7"
    assert all(f.status == "low_confidence" for f in fields.values())


def test_section_projection_joins_details_and_keeps_the_next_order_separate():
    model = Mock()
    model.generate_schema_json.return_value = {
        "sections": [{"section": "Vendor", "fields": [{"label": "Label", "value": "【納入場所】"},
                                                      {"label": "Fax", "value": "002"}]}],
        "tables": [{"columns": [{"label": label, "role": role} for label, role in
                                [("注文No", "other"), ("商品コード", "other"), ("数量", "quantity"),
                                 ("Memo", "other"), ("金額", "amount")]],
                    "rows": [["001", "メーカー", "2", None, "400"], [None, "P01", None, None, None],
                             [None, None, None, "見積番号: 123", None], [None] * 5,
                             ["002", "P02", "1", None, "200"], [None, None, None, "【頁合計】", "600"]]}],
    }
    _, data, fields = read_sections(model, None, "注文書", 512)
    assert fields["header.0"].label == "【納入場所】 / Fax"
    assert data["header"][-1] == {"label": "【頁合計】", "value": "600"}
    assert [r["order_number"] for r in data["line_items"]] == ["001", "002"]
    assert data["line_items"][0]["product_code"] == "P01"
    assert "メーカー" in data["line_items"][0]["notes"]
    assert "見積番号: 123" in data["line_items"][0]["notes"]


def test_unknown_table_checks_shape_before_assigning_cells():
    model = Mock()
    model.generate_schema_json.return_value = {
        "header": [], "tables": [{"columns": ["ID", "Amount"], "rows": [["001", None], ["002", "3"]]}]}
    _, _, fields = read_unknown(model, None, "Inventory", 512)
    assert fields["tables.0.rows.1.1"].value == "3"
    model.generate_schema_json.return_value["tables"][0]["rows"].append(["003"])
    with pytest.raises(ValueError, match="column count"):
        read_unknown(model, None, "Inventory", 512)


def test_shifted_columns_require_same_row_evidence():
    model = Mock()
    columns = [{"label": label, "role": role} for label, role in
               [("注文番号", "order_number"), ("Item", "description"),
                ("Brand", "other"), ("Lot", "other")]]
    model.generate_schema_json.side_effect = [
        {"sections": [], "tables": [{"columns": columns, "rows": [
            ["Brand X", "First", "ABC1", "001"], ["Brand Y", "Second", "DEF2", "002"]]}]},
        {"header": [], "line_items": [
            dict(description=desc, order_number=ref, product_code=code, quantity=None, unit_price=None,
                 amount=None, notes=None) for desc, ref, code in
            [("First", "001", "ABC1"), ("Second", "003", "DEF2")]]},
    ]
    _, data, _ = read_sections(model, None, "注文書", 1024)
    assert data["line_items"][0]["order_number"] == "001"
    assert data["line_items"][0]["product_code"] == "ABC1"
    assert data["line_items"][1]["order_number"] == "Brand Y"


def test_repeated_order_ids_trigger_one_row_aligned_check():
    model = Mock()
    line = dict(order_number="C", product_code="ORDER1", description="Part", quantity="1",
                unit_price=None, amount=None, notes=None)
    model.generate_schema_json.side_effect = [
        {"header": [], "line_items": [line, dict(line, product_code="ORDER2")]},
        {"rows": [{"order_number": "ORDER1", "product_code": "C"},
                  {"order_number": "OTHER", "product_code": "UNRELATED"}]},
    ]
    _, data, _ = read_unknown(model, None, "Purchase order", 512)
    assert model.generate_schema_json.call_count == 2
    assert data["line_items"][0]["order_number"] == "ORDER1"
    assert data["line_items"][1]["product_code"] == "ORDER2"
