"""Change point selected on one half, measured on the other, on synthetic panels."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.analyses import split_change_point as scp
from beyond_answer_confidence.analyses.forward_recalibration import make_models
from beyond_answer_confidence.settings import Settings

BREAK = "2024-11"
LEVELS = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
FAST = scp.Config(splits=20)


def _panel(drop: float, seed: int = 0, per_month: int = 80) -> pd.DataFrame:
    """2020-01..2025-12, calibrated before ``BREAK``, ``drop`` lower from it on."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.period_range("2020-01", "2025-12", freq="M"):
        month = str(m)
        p = rng.choice(LEVELS, per_month)
        acc = p - (drop if month >= BREAK else 0.0)
        rows.append(
            pd.DataFrame(
                {"month": month, "p_max": p, "correct": rng.random(per_month) < acc}
            )
        )
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def planted() -> dict[str, Any]:
    return scp.analyse(_panel(0.3), FAST)


@pytest.fixture(scope="module")
def flat() -> dict[str, Any]:
    return scp.analyse(_panel(0.0, seed=1), FAST)


def test_halves_are_balanced_per_month_and_seeded() -> None:
    tf = _panel(0.0, per_month=7)
    mask = scp.within_month_halves(tf, np.random.default_rng([0, 3]))
    assert (tf[mask].groupby("month").size() == 3).all()
    again = scp.within_month_halves(tf, np.random.default_rng([0, 3]))
    other = scp.within_month_halves(tf, np.random.default_rng([0, 4]))
    assert (mask == again).all()
    assert not (mask == other).all()


def test_held_out_quantities_by_hand() -> None:
    a = pd.DataFrame(
        {
            "month": ["2024-01", "2024-01", "2024-02", "2024-02"],
            "p_max": [0.6, 0.9, 0.6, 0.9],
            "correct": [False, True, True, True],
        }
    )
    b = pd.DataFrame(
        {
            "month": ["2024-01", "2024-02", "2024-02"],
            "p_max": [0.6, 0.6, 0.9],
            "correct": [True, False, True],
        }
    )
    recal = make_models(1.0)["isotonic_p_max"]
    got = scp.held_out(a, b, "2024-02", recal)
    # isotonic on A's January: 0.6 -> 0, 0.9 -> 1; B after: mapped 0, 1 vs 0, 1
    assert got == pytest.approx(
        {"post_gap": 0.75 - 0.5, "accuracy_drop": 0.5, "recalibrated_gap": 0.0}
    )
    empty = scp.held_out(a, b, "2024-03", recal)
    assert all(np.isnan(v) for v in empty.values())
    no_pre = scp.held_out(a, b, "2024-01", recal)
    assert np.isnan(no_pre["accuracy_drop"])
    assert np.isnan(no_pre["recalibrated_gap"])
    assert no_pre["post_gap"] == pytest.approx((2.1 - 2) / 3)


def test_describe_ignores_nans_and_handles_empty() -> None:
    d = scp.describe(np.array([1.0, 2.0, 3.0, np.nan]))
    assert d["n"] == 3
    assert d["mean"] == pytest.approx(2.0)
    assert d["median"] == pytest.approx(2.0)
    assert d["p2_5"] < d["median"] < d["p97_5"]
    assert scp.describe(np.array([np.nan])) == {"n": 0}


def test_planted_break_is_recovered_on_the_held_out_half(
    planted: dict[str, Any],
) -> None:
    res = planted
    assert res["n"] == 72 * 80
    assert res["months"] == 72
    sel = res["selectors"]
    assert set(sel) == {"accuracy_trend", "knowledge_cutoff"}
    for name in sel:
        r = sel[name]
        assert r["full_panel"]["selected"]["first_post_month"] == BREAK
        assert r["full_panel"]["post_gap"] == pytest.approx(0.3, abs=0.05)
        w = r["within_month_splits"]
        assert w["splits"] == 20
        assert w["share_selecting_full_panel_month"] >= 0.9
        assert next(iter(w["top_selected_months"])) == BREAK
        assert len(w["top_selected_months"]) <= scp.TOP_MONTHS
        assert sum(w["top_selected_months"].values()) <= 1.0
        for at in ("at_selected_month", "at_full_panel_month"):
            for q in scp.QUANTITIES:
                assert w[at][q]["n"] == 20
                assert w[at][q]["mean"] == pytest.approx(0.3, abs=0.06)
                assert w[at][q]["p2_5"] > 0.15
        for way in ("odd_to_even", "even_to_odd"):
            alt = r["alternating_months"][way]
            assert alt["selected"]["first_post_month"] in {"2024-10", BREAK, "2024-12"}
            for q in scp.QUANTITIES:
                assert alt["at_full_panel_month"][q] == pytest.approx(0.3, abs=0.08)


def test_no_break_scatters_the_month_with_no_held_out_gap(
    flat: dict[str, Any],
) -> None:
    for r in flat["selectors"].values():
        w = r["within_month_splits"]
        assert w["distinct_months"] >= 4
        assert max(w["top_selected_months"].values()) < 0.6
        for q in ("post_gap", "recalibrated_gap"):
            assert abs(w["at_selected_month"][q]["mean"]) < 0.05
        assert abs(w["at_selected_month"]["accuracy_drop"]["mean"]) < 0.08


def test_selectors_differ_in_min_side() -> None:
    # a break three months before the end is out of reach with six per side
    tf = _panel(0.0)
    late = tf["month"] >= "2025-10"
    tf.loc[late, "correct"] = False
    sel = scp.selectors(3)
    assert sel["accuracy_trend"](tf)["first_post_month"] == "2025-10"
    assert sel["knowledge_cutoff"](tf)["first_post_month"] <= "2025-07"


def test_unknown_selector_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown selectors"):
        scp.analyse(_panel(0.0), scp.Config(splits=1, selectors=("nope",)))


def test_run_writes_the_summary(tmp_path: Path) -> None:
    tf = _panel(0.3).assign(set="oracle_tf")
    other = tf.head(5).assign(set="other")
    kb = tmp_path / "out" / "knowledge_boundary"
    kb.mkdir(parents=True)
    pd.concat([tf, other]).to_json(kb / "rows.jsonl", orient="records", lines=True)
    settings = Settings(
        data_dir=tmp_path / "data", output_dir=tmp_path / "out", model="m"
    )
    cfg = scp.Config(splits=2, selectors=("accuracy_trend",))
    out = scp.run(settings, cfg)
    written = json.loads((tmp_path / "out" / scp.NAME / "summary.json").read_text())
    assert written["config"]["selectors"] == ["accuracy_trend"]
    assert written["results"]["n"] == len(tf)
    assert (
        out["results"]["selectors"]["accuracy_trend"]["within_month_splits"]["splits"]
        == 2
    )
    assert scp.ANALYSIS.name == scp.NAME
