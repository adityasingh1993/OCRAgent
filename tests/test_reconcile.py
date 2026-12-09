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


def test_repeated_same_model_details_do_not_outvote_page_and_ocr():
    f = FieldSpec(key="city", label="City")
    repeats = [C("crop", "Wrong"), C("agent", "Wrong", 1.5)] + [C("escalation", "Wrong")] * 10
    result = reconcile(f, [C("page", "Right"), C("ocr", "Right", .8), *repeats], T, S)
    assert result.value == "Right"
    assert repeats[0].weight == 1  # reconciliation is called repeatedly on the same candidates
    assert reconcile(f, repeats, T, S).status == "low_confidence"
    other = Settings.model_validate({"models": {"escalation": "independent"}})
    assert reconcile(f, repeats, T, other).status == "verified"


def test_disputed_valid_dates_cannot_be_verified():
    f = FieldSpec(key="baby.birth_date", label="DOB", type=FieldType.date)
    r = reconcile(f, [C("page", "08/02/2026", .1), C("crop", "08/02/2024"),
                      C("ocr", "08/02/2024")], T, S)
    assert r.status == "low_confidence" and not r.verification_eligible
    assert "disputed_date" in r.flags
    agreed = reconcile(f, [C("page", "08/02/24"), C("crop", "2024-08-02")], T, S)
    assert agreed.status == "verified"


def test_boxed_identifier_tie_prefers_consistent_crops_in_either_order():
    f = FieldSpec(key="zip", label="ZIP", type=FieldType.postcode, style="comb")
    reads = [C("page", "12345"), C("crop", "12346", .5), C("crop", "12346", .5),
             C("agent", "12346", 1.5)]
    for order in (reads, reads[::-1]):
        r = reconcile(f, order, T, S)
        assert r.value == "12346" and r.status == "low_confidence"


def test_agent_repeating_page_does_not_count_as_direct_crop_agreement():
    f = FieldSpec(key="street", label="Street")
    reads = [C("page", "Oak"), C("crop", "Oaks"), C("agent", "Oak", 1.5)]
    r = reconcile(f, reads, T, S)
    assert r.value == "Oak" and not r.verification_eligible


def test_collection_interval_is_configurable_and_review_only():
    from ocragent.validate import check_rules

    values = {"baby.birth_date": "2024-12-31", "specimen.collection_date": "2025-01-31"}
    assert not check_rules(values, T, 31)
    assert not check_rules(values, T, None)
    assert check_rules(values, T, 30)[0]["fields"] == list(values)
    assert values["baby.birth_date"] == "2024-12-31"
    assert not check_rules({"baby.birth_date": "invalid", "specimen.collection_date": "2025-01-31"}, T, 30)


def test_name_with_digits_is_withheld_without_rewriting_the_reading():
    f = FieldSpec(key="mother.full_name", label="MÃE", type=FieldType.name)
    invalid = C("page", "Ana P. 50aO", 1.0)
    result = reconcile(f, [invalid], T, S)
    assert result.value is None and result.status == "low_confidence"
    assert result.errors and result.sources[0].raw == invalid.raw
    assert reconcile(f, [invalid, C("crop", "Ana P. João", 0.5)], T, S).value == "Ana P. João"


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


def test_struck_through_option_keeps_crop_vote():
    f = FieldSpec(key="choice", label="Choice", type=FieldType.choice,
                  options=[Option(value="yes", label="S"), Option(value="no", label="N")])
    t = T.model_copy(update={"mark_semantics": ["x", "strikethrough"]})
    candidates = [C("page", "N", 1.0), C("marks", "yes", 0.85),
                  C("crop", "S", 0.5, cancelled=True), C("crop", "S", 0.5, cancelled=True)]
    result = reconcile(f, candidates, t, S)
    assert result.value == "yes" and result.status == "low_confidence"
    assert [source.value for source in result.sources[-2:]] == ["yes", "yes"]
    assert "cancelled" not in result.flags
    assert reconcile(f, candidates, T, S).value == "no"

    blank = reconcile(f, [C("crop", None, cancelled=True)], t, S)
    assert blank.value is None and "cancelled" in blank.flags


def test_choice_dates_normalised():
    f = FieldSpec(key="d", label="Birth", type=FieldType.date)
    r = reconcile(f, [C("page", "3/22/25"), C("crop", "03/22/25")], T, S)
    assert r.value == "2025-03-22" and r.status == "verified"


def test_valid_candidate_beats_higher_weight_invalid_crop():
    f = FieldSpec(key="d", label="Birth", type=FieldType.date)
    r = reconcile(f, [C("page", "03/22/25", 1.0), C("crop", "03/22", 1.5)], T, S)
    assert r.value == "2025-03-22" and r.status == "low_confidence"


def test_native_data_preserves_native_labels_and_options():
    from ocragent.pipeline import build_native_data

    t_br = Template(
        id="br", name="BR", country="BR", locale="pt-BR", date_format="DD/MM/YY",
        fields=[
            FieldSpec(key="baby.race", label="RAÇA/COR", type=FieldType.choice,
                      options=[Option(value="black", label="PRETA"), Option(value="white", label="BRANCA")]),
            FieldSpec(key="baby.feeding", label="ALIMENTAÇÃO", type=FieldType.multi_choice,
                      options=[Option(value="breast_milk", label="LEITE MATERNO"), Option(value="other", label="OUTROS")]),
            FieldSpec(key="baby.birth_date", label="DATA DE NASCIMENTO", type=FieldType.date),
            FieldSpec(key="consent.ok", label="Autorização", type=FieldType.checkbox),
        ],
    )
    res = {
        "baby.race": reconcile(t_br.fields[0], [C("page", "black"), C("marks", "black")], t_br, S),
        "baby.feeding": reconcile(t_br.fields[1], [C("page", ["breast_milk"]), C("marks", ["breast_milk"])], t_br, S),
        "baby.birth_date": reconcile(t_br.fields[2], [C("page", "03/08/2026"), C("crop", "03/08/2026")], t_br, S),
        "consent.ok": reconcile(t_br.fields[3], [C("page", True), C("marks", True)], t_br, S),
    }
    native = build_native_data(t_br.fields, res, t_br)
    assert native == {
        "RAÇA/COR": "PRETA",
        "ALIMENTAÇÃO": ["LEITE MATERNO"],
        "DATA DE NASCIMENTO": "03/08/2026",
        "Autorização": "Sim",
    }
    assert res["baby.race"].native_value == "PRETA"
