from ocragent.config import Settings
from ocragent.readers.readers import Candidate
from ocragent.reconcile import reconcile
from ocragent.templates.model import FieldSpec, FieldType, Option, Template

T = Template(id="t", name="t", country="US", locale="en-US", date_format="MM/DD/YY",
             fields=[FieldSpec(key="a", label="a")])
S = Settings()


def C(fam, v, w=1.0, **kw):
    return Candidate(f"{fam}", fam, v, w, **kw)


def test_two_families_agree_verified():
    f = FieldSpec(key="baby.last_name", label="Last", type=FieldType.name)
    r = reconcile(f, [C("page", "Nickels", 1 / 3), C("page", "Nickels", 1 / 3), C("page", "Nickles", 1 / 3),
                      C("crop", "NICKELS"), C("ocr", "Nickels", 0.8)], T, S)
    assert r.status == "verified" and r.value == "Nickels"
    assert r.alternatives == ["Nickles"]


def test_single_family_is_low_confidence():
    f = FieldSpec(key="x", label="x", type=FieldType.text)
    r = reconcile(f, [C("page", "abc", 0.5), C("page", "abc", 0.5)], T, S)
    assert r.status == "low_confidence"


def test_disagreement_low_confidence():
    f = FieldSpec(key="g", label="Gest", type=FieldType.integer, range=[20, 45])
    r = reconcile(f, [C("page", "29", 0.5), C("page", "33", 0.5), C("crop", "33"), C("ocr", "29", 0.8)], T, S)
    assert r.status == "low_confidence"
    assert set([r.value] + r.alternatives) == {29, 33}


def test_validator_failure_blocks_verified():
    f = FieldSpec(key="cpf", label="CPF", type=FieldType.id, validators=["cpf"])
    r = reconcile(f, [C("page", "00420870001"), C("crop", "004208700-01")], T, S)
    assert r.status == "low_confidence" and "checksum_failed" in r.flags


def test_empty_unanimous():
    f = FieldSpec(key="m", label="Middle", type=FieldType.name)
    r = reconcile(f, [C("page", None, 1 / 3), C("page", "", 1 / 3), C("page", None, 1 / 3)], T, S)
    assert r.status == "empty" and r.value is None


def test_overwrite_flag():
    f = FieldSpec(key="g", label="Gest", type=FieldType.integer)
    r = reconcile(f, [C("page", "29", corrected=True), C("crop", "29", corrected=True)], T, S)
    assert r.status == "verified" and "overwritten" in r.flags


def test_choice_dates_normalised():
    f = FieldSpec(key="d", label="Birth", type=FieldType.date)
    r = reconcile(f, [C("page", "3/22/25"), C("crop", "03/22/25")], T, S)
    assert r.value == "2025-03-22" and r.status == "verified"


def test_valid_candidate_beats_higher_weight_invalid_crop():
    f = FieldSpec(key="d", label="Birth", type=FieldType.date)
    r = reconcile(f, [C("page", "03/22/25", 1.0), C("crop", "03/22", 1.5)], T, S)
    assert r.value == "2025-03-22" and r.status == "low_confidence"
