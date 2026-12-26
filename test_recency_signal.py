"""A missing recency signal must read as unknown, not as maximally stale.

The Redrob dataset carries no `last_active_date`. The loader used to fall
back to a 999-day sentinel, which every downstream consumer then read as a
real measurement: the proxy NDCG graded every candidate 0, the scorer
multiplied every score by 0.50, and the recruiter report told the reader
that each candidate was "last active 999 days ago".

Run with pytest, or directly: python test_recency_signal.py
"""
import pandas as pd

import data_loader
import output_formatter
import scorer


def _row(**over):
    row = {
        'wrong_domain': False,
        'genuine_practitioner': True,
        'ultra_rare_hit_count': 2,
        'active_days_since_last_login': None,
    }
    row.update(over)
    return row


def test_loader_returns_none_when_the_field_is_absent():
    assert data_loader.active_days_from_signals({}) is None
    assert data_loader.active_days_from_signals({'last_active_date': ''}) is None
    assert data_loader.active_days_from_signals({'last_active_date': 'nope'}) is None
    assert data_loader.active_days_from_signals(None) is None


def test_loader_still_measures_a_real_date():
    assert data_loader.active_days_from_signals(
        {'last_active_date': '2020-01-01'}) > 1000


def test_unknown_recency_does_not_zero_the_grade():
    grade = output_formatter.proxy_grade(_row())
    assert grade == 3, f"expected grade 3 for a genuine practitioner, got {grade}"


def test_genuinely_stale_candidate_is_still_graded_zero():
    assert output_formatter.proxy_grade(_row(active_days_since_last_login=400)) == 0


def test_nan_is_treated_as_unknown_too():
    assert output_formatter.proxy_grade(_row(active_days_since_last_login=float('nan'))) == 3


def test_unknown_recency_leaves_the_multiplier_neutral():
    assert scorer.recency_multiplier(None) == 1.0
    assert scorer.recency_multiplier(float('nan')) == 1.0


def test_known_recency_still_penalises():
    assert scorer.recency_multiplier(10) == 1.0
    assert scorer.recency_multiplier(45) == 0.85
    assert scorer.recency_multiplier(75) == 0.70
    assert scorer.recency_multiplier(400) == 0.50


def test_narrative_omits_the_sentinel_when_recency_is_unknown():
    row = pd.Series(_row(anonymized_name='X', current_title='IR Engineer',
                         years_of_experience=6, rank=1))
    text = output_formatter.generate_key_strengths(row)
    assert "999" not in text
    assert "last active" not in text


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
            passed += 1
    print(f"\n{passed} passed")
