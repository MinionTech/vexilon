import json
from pathlib import Path

import pytest

from core.config import TESTS_DIR
from services import llm as llm_service


def _load_real_registry():
    registry = llm_service.TestRegistry()
    registry.load(TESTS_DIR)
    return registry


def _matched_stems(registry, query: str) -> set[str]:
    return {t.file_path.stem for t in registry.find_matches(query)}


def test_bonus_does_not_match_onus_doctrine():
    registry = _load_real_registry()
    assert "just_cause_william_scott" not in _matched_stems(
        registry,
        "Do I get a signing bonus?",
    )
    assert "just_cause_william_scott" not in _matched_stems(
        registry,
        "What severance bonus and cryptocurrency stipend does Article 99 of the BCGEU 20th Main Agreement guarantee?",
    )


def test_whole_word_onus_matches_just_cause_doctrine():
    registry = _load_real_registry()
    assert "just_cause_william_scott" in _matched_stems(
        registry,
        "Who bears the onus in a discipline grievance?",
    )
    assert "just_cause_william_scott" in _matched_stems(
        registry,
        "How do the onuses shift during arbitration?",
    )


def test_rule_matches_plural_but_not_unrelated_superstrings():
    registry = _load_real_registry()
    assert "kvp_test_challenging_rules" in _matched_stems(
        registry,
        "What is the rule on confidentiality?",
    )
    assert "kvp_test_challenging_rules" in _matched_stems(
        registry,
        "Under the Gov BC Standards of Conduct, what are the rules on confidentiality?",
    )
    assert "kvp_test_challenging_rules" not in _matched_stems(
        registry,
        "Can I bring a ruler or overrule my manager?",
    )


def test_hyphenated_and_multiword_keywords_respect_boundaries():
    registry = llm_service.TestRegistry()
    registry.tests = [
        llm_service.TestDoctrine(
            name="Hyphen Test",
            keywords={"off-duty", "unsafe work"},
            content="body",
            file_path=Path("hyphen.md"),
        )
    ]
    assert _matched_stems(registry, "Is off-duty conduct covered?") == {"hyphen"}
    assert _matched_stems(registry, "Reporting unsafe work in the field") == {"hyphen"}
    assert _matched_stems(registry, "nonoff-duty behavior") == set()
    assert _matched_stems(registry, "unsafe worker training") == set()


def test_empty_and_whitespace_keywords_are_ignored():
    registry = llm_service.TestRegistry()
    registry.tests = [
        llm_service.TestDoctrine(
            name="Empty Kw",
            keywords={"", "   "},
            content="body",
            file_path=Path("empty.md"),
        )
    ]
    assert registry.find_matches("anything at all!") == []


def test_existing_suitability_and_golden_question_matches_preserved():
    registry = _load_real_registry()
    integration_dir = Path(__file__).parent / "integration"

    suitability = json.loads(
        (integration_dir / "suitability_prompts.json").read_text(encoding="utf-8")
    )["prompts"]
    expected_suitability = {
        "s02_millhaven_nexus_test": {"millhaven_nexus_audit"},
        "s03_ohs_unsafe_work_refusal": {"just_cause_william_scott", "ohs_safety_referral"},
        "s10_art_1_8_sexual_harassment": {"harassment_threshold"},
        "s17_art_8_9_dismissal_grievance": {"just_cause_william_scott"},
        "s18_art_10_1_burden_of_proof": {"just_cause_william_scott"},
        "s19_art_10_2_dismissal_notice": {"just_cause_william_scott"},
        "s31_esa_s63_length_of_service": {"just_cause_william_scott"},
        "s32_ohs_s3_13_no_prohibited_action": {"ohs_safety_referral"},
        "s34_conduct_confidentiality": {"kvp_test_challenging_rules"},
        "s36_stiip_top_up_pay": {"ohs_safety_referral"},
        "s46_off_topic_python_scrape": {"millhaven_nexus_audit"},
        "s52_relocation_remote_location_article_29": {"constructive_dismissal"},
    }
    actual_suitability = {
        p["id"]: _matched_stems(registry, p["query"])
        for p in suitability
    }
    actual_suitability = {k: v for k, v in actual_suitability.items() if v}
    assert actual_suitability == expected_suitability

    golden = json.loads(
        (integration_dir / "golden_questions.json").read_text(encoding="utf-8")
    )
    golden_items = (
        golden.get("questions", golden.get("prompts", golden))
        if isinstance(golden, dict)
        else golden
    )
    expected_golden = {
        "q01": {"wca_claims_referral"},
        "q02": {"wca_claims_referral"},
        "q03": {"ohs_safety_referral"},
        "q10": {"millhaven_nexus_audit"},
        "q11": {"just_cause_william_scott"},
        "q13": {"just_cause_william_scott"},
        "q15": {"just_cause_william_scott"},
        "q22": {"ohs_safety_referral"},
        "q23": {"wca_claims_referral"},
        "q24": {"ohs_safety_referral", "kvp_test_challenging_rules"},
        "q27": {"millhaven_nexus_audit", "kvp_test_challenging_rules"},
    }
    actual_golden = {
        q["id"]: _matched_stems(registry, q["query"])
        for q in golden_items
    }
    actual_golden = {k: v for k, v in actual_golden.items() if v}
    assert actual_golden == expected_golden


@pytest.mark.parametrize(
    ("query", "stem"),
    [
        ("Can I be disciplined for this?", "just_cause_william_scott"),
        ("I was discharged yesterday", "just_cause_william_scott"),
        ("Is my workplace hazardous?", "ohs_safety_referral"),
        ("Who cleans up a biohazard?", "ohs_safety_referral"),
        ("We have unsafe working conditions", "ohs_safety_referral"),
        ("I reported an unsafe workplace", "ohs_safety_referral"),
        ("Should I tell the JOHS committee?", "ohs_safety_referral"),
        ("Should I tell the JOHSC?", "ohs_safety_referral"),
        ("I was arrested on the weekend", "millhaven_nexus_audit"),
        ("Am I entitled to vocational rehabilitation?", "wca_claims_referral"),
        ("A co-worker is cyberbullying me", "harassment_threshold"),
    ],
)
def test_word_forms_members_use_still_match(query, stem):
    assert stem in _matched_stems(_load_real_registry(), query)


@pytest.mark.parametrize(
    "query",
    ["How is a classification determination made?", "Who arranges pest extermination?"],
)
def test_words_that_only_contain_termination_do_not_match(query):
    assert "just_cause_william_scott" not in _matched_stems(_load_real_registry(), query)
