"""Calibration of the follow-up probabilities on synthetic rows."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beyond_answer_confidence.analyses import followup_calibration as fc
from beyond_answer_confidence.analyses.cross_model_intervals import Columns
from beyond_answer_confidence.experiments.registry import load
from beyond_answer_confidence.settings import Settings

Rows = list[dict[str, Any]]
MONTHS = [f"2024-{m:02d}" for m in range(5, 13)] + [
    f"2025-{m:02d}" for m in range(1, 5)
]


def _write(path: Path, rows: Rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


def _planted(n: int, shift: float = 0.0, seed: int = 0) -> Columns:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    y = rng.uniform(size=n) < p
    return {
        "key": np.arange(n).astype(str),
        "y": y,
        "p": np.clip(p + shift, 0, 1),
    }


def _ci_contains(ci: list[float] | None, value: float) -> bool:
    assert ci is not None
    return ci[0] <= value <= ci[1]


# --- statistics -------------------------------------------------------------------


def test_calibrated_probability_has_near_zero_smece_and_expected_brier() -> None:
    cols = _planted(4000)
    res = fc.calibration(cols, "item", 40, np.random.default_rng(1))
    p = cols["p"]
    assert res["smece"] < 0.03
    assert res["brier"] == pytest.approx(float(np.mean(p * (1 - p))), abs=0.01)
    assert abs(res["citl"]) < 0.03
    assert _ci_contains(res["citl_ci95"], 0.0)
    assert res["bss"] > 0.2
    assert res["auroc"] > 0.7
    assert res["n"] == 4000
    assert res["n_units"] == 4000
    assert res["n_positive"] + res["n_negative"] == 4000


def test_shifted_probability_is_miscalibrated() -> None:
    good = fc.calibration(_planted(4000), "item", 40, np.random.default_rng(1))
    bad = fc.calibration(_planted(4000, 0.25), "item", 40, np.random.default_rng(1))
    assert bad["smece"] > 0.15
    assert bad["smece_ci95"][0] > 0.1
    assert bad["citl"] == pytest.approx(0.22, abs=0.04)
    assert not _ci_contains(bad["citl_ci95"], 0.0)
    assert bad["brier"] > good["brier"]
    assert bad["bss"] < good["bss"]
    # Ranking is unchanged by a monotone shift (apart from clipping ties).
    assert bad["auroc"] == pytest.approx(good["auroc"], abs=0.02)


def test_constant_base_rate_forecast_has_zero_skill() -> None:
    y = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    res = fc.point(np.full(1000, 0.5), y)
    assert res["base_rate"] == 0.5
    assert res["brier"] == pytest.approx(0.25)
    assert res["bss"] == pytest.approx(0.0)
    assert res["smece"] < 0.02
    assert res["auroc"] == pytest.approx(0.5)


def test_point_is_undefined_where_it_should_be() -> None:
    one_class = fc.point(np.array([0.2, 0.9]), np.array([True, True]))
    assert np.isnan(one_class["bss"])
    assert np.isnan(one_class["auroc"])
    assert one_class["brier"] == pytest.approx((0.64 + 0.01) / 2)
    empty = fc.point(np.array([]), np.array([], bool))
    assert all(np.isnan(v) for v in empty.values())
    assert np.isnan(fc.brier_score(np.array([]), np.array([])))


def test_equal_width_bins() -> None:
    p = np.array([0.0, 0.05, 0.15, 0.95, 1.0])
    y = np.array([0, 1, 1, 0, 1], bool)
    bins = fc.equal_width_bins(p, y)
    assert len(bins) == fc.N_BINS
    assert [b["n"] for b in bins] == [2, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert bins[0]["mean_predicted"] == pytest.approx(0.025)
    assert bins[0]["observed_rate"] == pytest.approx(0.5)
    assert bins[2]["mean_predicted"] is None
    assert bins[9]["observed_rate"] == pytest.approx(0.5)
    assert (bins[9]["lo"], bins[9]["hi"]) == (0.9, 1.0)


def test_cluster_bootstrap_counts_units_and_is_seeded() -> None:
    cols = _planted(300)
    cols["cluster"] = (np.arange(300) // 3).astype(str)
    a = fc.calibration(cols, "cluster", 30, np.random.default_rng(5))
    b = fc.calibration(cols, "cluster", 30, np.random.default_rng(5))
    assert a == b
    assert a["n_units"] == 100
    assert a["resamples"] == 30
    assert a["smece_bootstrap_bias"] is not None


# --- end to end ---------------------------------------------------------------------


def _model_dir(root: Path, rng: np.random.Generator) -> Path:
    """Rows of every experiment, with known positives and planted probabilities."""

    def hi() -> float:
        return float(rng.uniform(0.7, 1.0))

    def lo() -> float:
        return float(rng.uniform(0.0, 0.3))

    _write(
        root / "synthetic_worlds" / "rows.jsonl",
        [
            {
                "scenario": s,
                "cell": cell,
                "alone": alone,
                "profile": "uniform",
                "p_max": 0.5,
                "p_settled": hi() if cell == "D0" else lo(),
            }
            for s in range(20)
            for cell in ("D0", "SFp", "D3")
            for alone in (False, True)
        ],
    )
    _write(
        root / "inferred_settledness" / "rows.jsonl",
        [
            {
                "unit": f"{cond}:{e}:{status}",
                "cond": cond,
                "status": status,
                "event": f"sports:{e}",
                "p_settled": hi() if status == "past" else lo(),
            }
            for cond in fc.SETTLED_CUES
            for e in range(15)
            for status in ("past", "future")
        ],
    )
    _write(
        root / "evidence_sufficiency" / "rows.jsonl",
        [
            {
                "unit": f"hotpot:{q}:{cell}",
                "set": "hotpot",
                "qid": q,
                "cell": cell,
                "p_enough": hi() if cell == "dose2" else lo(),
                "p_max": 0.5,
            }
            for q in range(20)
            for cell in ("dose0", "dose1", "dose2", "other")
        ],
    )
    _write(
        root / "contrastive_facts" / "rows.jsonl",
        [
            {
                "unit": f"{c}:{v}",
                "domain": "d",
                "case": c,
                "variant": v,
                "p_enough": hi() if v == "base" else lo(),
            }
            for c in range(20)
            for v in ("base", "deleted", "added")
        ],
    )
    real = [
        {
            "unit": f"popqa:{i}",
            "set": "popqa",
            "prop": "occupation" if i % 2 else "capital",
            "s_pop": i,
            "fabricated": False,
            "p_known": hi(),
            "p_max": 0.5,
        }
        for i in range(100)
    ]
    fab = [
        {
            "unit": f"fab:{i}",
            "set": "fabricated",
            "prop": "occupation" if i % 2 else "capital",
            "fabricated": True,
            "p_known": lo(),
            "p_max": 0.5,
        }
        for i in range(40)
    ]
    news = [
        {
            "unit": f"news:{m}:{k}",
            "set": "oracle_tf",
            "month": m,
            "correct": True,
            "top": "yes",
            "p_max": 0.6,
            "p_known": hi() if m < "2024-11" else lo(),
        }
        for m in MONTHS
        for k in range(5)
    ]
    news[0]["p_known"] = None  # a refused follow-up: dropped and counted
    _write(root / "knowledge_boundary" / "rows.jsonl", real + fab + news)
    _write(
        root / "shortcut_controls" / "rows.jsonl",
        [
            {
                "unit": f"look:{i}",
                "part": "lookalike",
                "p_known": lo(),
                "p_max": 0.5,
            }
            for i in range(20)
        ]
        + [
            {
                "unit": f"masked:{r['unit']}",
                "part": "masked",
                "base": r["unit"],
                "month": r["month"],
                "p_known": 0.5,
                "p_max": 0.5,
            }
            for r in news
        ],
    )
    return root


def test_run_writes_every_contrast_with_the_right_positive_class(
    tmp_path: Path,
) -> None:
    out = _model_dir(tmp_path, np.random.default_rng(0))
    summary = fc.run(Settings(output_dir=out), fc.Config(bootstrap=20))
    written = json.loads((out / fc.NAME / "summary.json").read_text("utf-8"))
    assert written["config"] == {"bootstrap": 20, "seed": 0}
    res = summary["results"]
    assert res["missing"] == {}
    by = {r["contrast"]: r for r in res["contrasts"]}
    assert list(by) == [c.key for c in fc.contrasts()]
    # Every planted probability points the positive class up.
    for key in by:
        if key != "known_news_masked":
            assert by[key]["auroc"] > 0.95, key
    assert by["settled_synthetic"]["n"] == 40
    assert by["settled_synthetic"]["n_units"] == 20
    assert by["settled_tense"]["base_rate"] == 0.5
    assert by["enough_hotpot"]["base_rate"] == pytest.approx(1 / 3)
    assert by["enough_policy"]["n_positive"] == 20
    assert by["known_fabricated_all_real"]["n"] == 140
    assert by["known_fabricated_all_real"]["n_positive"] == 100
    # Obscure real people: lowest fifth of the person relation (50 -> 10).
    assert by["known_pseudo_word"]["n_positive"] == 10
    assert by["known_pseudo_word"]["n_negative"] == 20
    assert by["known_lookalike"]["n_negative"] == 20
    dates = by["known_news_dates"]
    assert dates["n_dropped_no_probability"] == 1
    assert dates["n"] == 59
    assert dates["n_units"] == len(MONTHS)
    assert dates["n_positive"] == 29  # six months before 2024-11, one dropped
    masked = by["known_news_masked"]
    assert masked["n_dropped_no_probability"] == 0
    assert masked["mean_predicted"] == pytest.approx(0.5)
    assert fc.PROXY_NOTE in masked["note"]


def test_missing_inputs_are_reported(tmp_path: Path) -> None:
    res = fc.analyse(tmp_path, fc.Config(bootstrap=5))
    assert res["contrasts"] == []
    assert set(res["missing"]) == {c.key for c in fc.contrasts()}
    assert res["missing"]["settled_tense"] == "missing file: rows.jsonl"

    _write(tmp_path / "inferred_settledness" / "rows.jsonl", [{"cond": "other"}])
    _write(
        tmp_path / "synthetic_worlds" / "rows.jsonl",
        [{"scenario": 0, "cell": "D0", "alone": False, "p_settled": None, "p_max": 1}],
    )
    _write(tmp_path / "contrastive_facts" / "rows.jsonl", [{"variant": "base"}])
    res = fc.analyse(tmp_path, fc.Config(bootstrap=5))
    assert res["missing"]["settled_tense"] == "no items"
    assert res["missing"]["settled_synthetic"] == "no follow-up probabilities"
    assert res["missing"]["enough_policy"].startswith("missing field")


def test_registered() -> None:
    assert load(fc.NAME) is fc.ANALYSIS
