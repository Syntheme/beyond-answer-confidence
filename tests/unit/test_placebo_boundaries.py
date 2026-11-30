"""Contiguous placebo boundaries on synthetic news panels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.analyses import level_merging as lm
from beyond_answer_confidence.analyses import placebo_boundaries as pb
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.recalibration import level_table, lower_bound

CUTOFF = "2024-11"
LEVELS = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
FAST = pb.Config(repeats=3)


def _months(first: str, last: str) -> list[str]:
    return [str(m) for m in pd.period_range(first, last, freq="M")]


def _panel(drop: float, seed: int = 0, per_month: int = 60) -> pd.DataFrame:
    """2022-01..2025-06: 34 months before the cutoff, 8 from it on."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in _months("2022-01", "2025-06"):
        p = rng.choice(LEVELS, per_month)
        acc = p - (drop if m >= CUTOFF else 0.0)
        rows.append(
            pd.DataFrame(
                {"month": m, "p_max": p, "correct": rng.random(per_month) < acc}
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_bounds_match_the_existing_functions() -> None:
    tf = _panel(0.2).assign(post=lambda d: d["month"] >= CUTOFF)
    _, *counts = lm.level_counts(
        tf["p_max"].to_numpy(), tf["correct"].to_numpy(bool), tf["post"].to_numpy()
    )
    got = pb.bounds(tf)
    assert got["interval_partition"] == pytest.approx(
        lm.best_interval_partition(*counts)[0] / len(tf)
    )
    assert got["valuewise"] == pytest.approx(lower_bound(level_table(tf)))
    assert got["valuewise"] >= got["interval_partition"] > 0


def test_compare_ranks_and_p_values() -> None:
    placebos = [{"interval_partition": v, "valuewise": v} for v in (0.1, 0.2, 0.3)]
    top = pb.compare({"interval_partition": 0.5, "valuewise": 0.2}, placebos)
    assert top["positions"] == 3
    assert top["interval_partition"]["rank"] == 1
    assert (
        top["interval_partition"]["p"]
        == top["interval_partition"]["smallest_p"]
        == 0.25
    )
    # ties count against the real value
    assert top["valuewise"]["rank"] == 3
    assert top["interval_partition"]["placebo"]["max"] == pytest.approx(0.3)
    empty = pb.compare({"interval_partition": 0.5, "valuewise": 0.2}, [])
    assert empty == {
        "positions": 0,
        "interval_partition": {"real": 0.5},
        "valuewise": {"real": 0.2},
    }


def test_planted_break_ranks_first_in_every_variant() -> None:
    res = pb.analyse(_panel(0.3), FAST, CUTOFF)
    assert res["informative"] is True
    assert res["window_months"] == 8
    assert res["months_before"] == 34
    for variant, k in (("fixed_before", 34 - 8 - 12 + 1), ("equal_windows", 19)):
        assert res[variant]["positions"] == k
        assert len(res[variant]["windows"]) == k
    assert res["reselected"]["positions"] == 19
    for variant in ("fixed_before", "equal_windows", "reselected"):
        ip = res[variant]["interval_partition"]
        assert ip["rank"] == 1
        assert ip["p"] == ip["smallest_p"]
        assert ip["real"] > ip["placebo"]["max"]
    assert res["reselected"]["real_selected_month"] == CUTOFF
    assert res["reselected"]["real_selected_at_cutoff"] is True
    fb = res["fixed_before"]
    assert (fb["n_before"], fb["n_after"]) == (12 * 60, 8 * 60)
    assert fb["windows"][0] == {
        "before": "2022-01..2022-12",
        "after": "2023-01..2023-08",
        **{s: fb["windows"][0][s] for s in pb.STATISTICS},
    }
    eq = res["equal_windows"]
    assert (eq["real_n_before"], eq["real_n_after"]) == (480, 480)
    assert eq["windows"][-1]["after"] == "2024-03..2024-10"


def test_stationary_panel_gives_a_middling_rank() -> None:
    res = pb.analyse(_panel(0.0, seed=3), FAST, CUTOFF)
    assert res["informative"] is True
    for variant in ("fixed_before", "equal_windows"):
        ip = res[variant]["interval_partition"]
        assert 1 < ip["rank"] < res[variant]["positions"] + 1
        assert ip["p"] > 0.1


def test_matched_subsampling_is_seeded() -> None:
    tf = _panel(0.1)
    a = pb.analyse(tf, FAST, CUTOFF)["fixed_before"]
    b = pb.analyse(tf, FAST, CUTOFF)["fixed_before"]
    c = pb.analyse(tf, pb.Config(repeats=3, seed=1), CUTOFF)["fixed_before"]
    assert a == b
    assert a["interval_partition"]["real"] != c["interval_partition"]["real"]


def test_continuous_scores_are_not_informative() -> None:
    tf = _panel(0.3)
    tf["p_max"] = np.random.default_rng(1).uniform(0.5, 1.0, len(tf))
    res = pb.analyse(tf, pb.Config(max_distinct_values=500), CUTOFF)
    assert res["informative"] is False
    assert "continuous" in res["reason"]
    assert "real_full_panel" not in res
    assert res["values_seen_in_both_periods"] == 0


def test_zero_bound_is_not_informative() -> None:
    tf = _panel(0.3)
    tf["p_max"] = np.where(tf["month"] >= CUTOFF, 0.9, 0.6)
    res = pb.analyse(tf, FAST, CUTOFF)
    assert res["informative"] is False
    assert res["real_full_panel"]["interval_partition"] == 0
    assert "fixed_before" not in res


def test_short_panels_skip_what_they_cannot_compute() -> None:
    tf = _panel(0.3)
    tf = tf[tf["month"] >= "2024-07"]
    res = pb.analyse(tf, pb.Config(repeats=2, min_before_months=2, min_side=7), CUTOFF)
    assert res["equal_windows"]["positions"] == 0
    assert res["fixed_before"]["positions"] == 0
    assert res["reselected"]["skipped"].startswith("panels of 12 months")


def test_run_writes_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tf = _panel(0.3)
    monkeypatch.setattr(pb, "news_frame", lambda settings: tf)
    settings = Settings(
        data_dir=tmp_path / "data", output_dir=tmp_path / "out", model="m"
    )
    out = pb.run(settings, FAST)
    written = json.loads((tmp_path / "out" / pb.NAME / "summary.json").read_text())
    assert written["config"]["repeats"] == 3
    assert written["results"]["informative"] is True
    assert out["results"]["equal_windows"]["positions"] == 19
    assert pb.ANALYSIS.name == pb.NAME
