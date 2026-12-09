import datetime as dt

import pytest

from ocragent.templates.model import FieldSpec, FieldType, Option, Template
from ocragent.validate import check_rules, cns_valid, compare_key, cpf_valid, normalize, parse_date, parse_time, validate_field

T_US = Template(id="t", name="t", country="US", locale="en-US", date_format="MM/DD/YY", fields=[FieldSpec(key="a", label="a")])
T_BR = Template(id="b", name="b", country="BR", locale="pt-BR", date_format="DD/MM/YY",
                fields=[FieldSpec(key="a", label="a")],
                rules=["specimen.collection_date >= baby.birth_date"])


def test_cpf():
    assert cpf_valid("529.982.247-25")
    assert not cpf_valid("004208700-01")      # value on sample BR form (fake)
    assert not cpf_valid("111.111.111-11")


def test_cns():
    assert cns_valid("700000000000005")
    assert not cns_valid("704952005021300")   # value on sample BR form (fake)
    assert not cns_valid("123456789101112")


@pytest.mark.parametrize("raw,fmt,iso", [
    ("3/22/25", "MM/DD/YY", "2025-03-22"),
    ("03 / 23 / 25", "MM/DD/YY", "2025-03-23"),
    ("050526", "MMDDYY", "2026-05-05"),
    ("19.05.23", "DD.MM.YY", "2023-05-19"),
    ("03/08/2026", "DD/MM/YY", "2026-08-03"),
    ("8/24/99", "MM/DD/YY", "1999-08-24"),
    ("2025-03-22", "DD/MM/YY", "2025-03-22"),
])
def test_dates(raw, fmt, iso):
    assert parse_date(raw, fmt, today=dt.date(2026, 12, 8)).isoformat() == iso


def test_bad_date():
    with pytest.raises(ValueError):
        parse_date("31/02/25", "DD/MM/YY")


@pytest.mark.parametrize("raw,out", [("06:08", "06:08"), ("1500", "15:00"), ("0457", "04:57"), ("9:30", "09:30"), ("14h23", "14:23")])
def test_times(raw, out):
    assert parse_time(raw) == out


def test_choice_and_multi():
    f = FieldSpec(key="s", label="Sexo", type=FieldType.choice,
                  options=[Option(value="female", label="F"), Option(value="male", label="M"), Option(value="undetermined", label="INDEFINIDO")])
    assert normalize("F", f, T_BR)[0] == "female"
    assert normalize("indefinido", f, T_BR)[0] == "undetermined"
    assert normalize(["M", "F"], f, T_BR)[1] is not None  # two marked -> error
    m = FieldSpec(key="r", label="race", type=FieldType.multi_choice,
                  options=[Option(value="white", label="WHITE"), Option(value="black", label="BLACK")])
    assert normalize(["BLACK", "white"], m, T_US)[0] == ["white", "black"]
    yn = FieldSpec(key="c", label="Corticóide?", type=FieldType.choice,
                   options=[Option(value="yes", label="S"), Option(value="no", label="N")])
    assert normalize(True, yn, T_BR) == ("yes", None)
    assert normalize(False, yn, T_BR) == ("no", None)
    assert normalize("Sim", yn, T_BR) == ("yes", None)
    assert normalize("Não", yn, T_BR) == ("no", None)


def test_checkbox():
    f = FieldSpec(key="c", label="c", type=FieldType.checkbox)
    assert normalize("X", f, T_US)[0] is True
    assert normalize(None, f, T_US)[0] is False


def test_compare_key_text_accents():
    f = FieldSpec(key="n", label="n", type=FieldType.name)
    assert compare_key("Düsseldorf", f) == compare_key("DUSSELDORF", f)
    assert compare_key("HAUPTSTRAßE 78", f) == compare_key("Hauptstrasse 78", f)


def test_phone_and_validators():
    f = FieldSpec(key="p", label="p", type=FieldType.phone, validators=["us_phone"])
    v, _ = normalize("(402) 955-0158", f, T_US)
    assert v == "4029550158" and validate_field(v, f) == []
    z = FieldSpec(key="z", label="z", type=FieldType.postcode, validators=["br_cep"])
    v, _ = normalize("95860-000", z, T_BR)
    assert v == "95860000" and validate_field(v, z) == []


def test_comb_box_and_state_and_name_validators():
    f_state = FieldSpec(key="st", label="STATE", type=FieldType.state, validators=["us_state"], style="comb")
    v, err = normalize("O H", f_state, T_US)
    assert v == "OH" and err is None and validate_field(v, f_state) == []

    f_comb = FieldSpec(key="co", label="COUNTY", type=FieldType.text, style="comb")
    assert normalize("F R A N K", f_comb, T_US)[0] == "FRANK"
    assert normalize("5072 REED RD", f_comb, T_US)[0] == "5072 REED RD"

    f_name = FieldSpec(key="nm", label="Physician", type=FieldType.name)
    assert validate_field("DAVIS", f_name) == []
    assert validate_field("402,330.5690", f_name) != []


def test_rules_flag_birth_after_collection():
    vals = {"specimen.collection_date": "2026-07-29", "baby.birth_date": "2026-07-31"}
    v = check_rules(vals, T_BR)
    assert v and set(v[0]["fields"]) == {"specimen.collection_date", "baby.birth_date"}
    assert check_rules({"specimen.collection_date": "2026-08-06", "baby.birth_date": "2026-08-03"}, T_BR) == []
