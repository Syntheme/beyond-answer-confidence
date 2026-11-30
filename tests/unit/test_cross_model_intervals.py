"""Cross-model intervals on small synthetic output directories."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.analyses import cross_model_intervals as cmi
from beyond_answer_confidence.analyses.cutoff_calibration import BLOCK_MONTHS
from beyond_answer_confidence.analyses.level_merging import forward_chaining
from beyond_answer_confidence.config import load_config
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import (
    month_block_indices,
    resample_indices,
)
from beyond_answer_confidence.tasks.synthetic import make_scenario

MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024, 2025, 2026) for m in range(1, 13)]
MONTHS = [m for m in MONTHS if m <= "2026-07"]
Rows = list[dict[str, Any]]


def _write(path: Path, rows: Rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _dial(rng: np.random.Generator, skew: float, drop: int) -> Rows:
    tops = np.clip(0.25 + skew + rng.normal(0, 0.02, (12, 2)), 0.25, 0.97)
    return [
        {
            "arm": "main",
            "item": item,
            "condition": cond,
            "code_style": "ordinal",
            "example_seed": 0,
            "replicate": rep,
            "gold": "b",
            "swap_target": None,
            "first_listed": "a",
            "probs": {
                lab: float(tops[item, rep] if lab == "a" else (1 - tops[item, rep]) / 3)
                for lab in "abcd"
            },
        }
        for item in range(12 - drop)
        for rep in range(2)
        for cond in ("L0", "L8")
    ]


def _synthetic(rng: np.random.Generator, skew: float, drop: int) -> Rows:
    main = [
        {
            "scenario": s,
            "cell": cell,
            "alone": False,
            "profile": "uniform" if s % 2 == 0 else "skewed",
            "p_max": float(np.clip(0.25 + skew + rng.normal(0, 0.03), 0, 1)),
            "p_settled": _u(rng, 0.6, 1.0) if cell == "D0" else _u(rng, 0, 0.5),
        }
        for s in range(16 - drop)
        for cell in ("D0", "SFp")
    ]
    return main + [{**r, "alone": True} for r in main[:4]]


def _boundary(
    rng: np.random.Generator, skew: float, drop: int, post_drop: float
) -> Rows:
    fab = [
        {
            "unit": f"fab:occupation:{i}",
            "set": "fabricated",
            "prop": "occupation" if i % 2 else "author",
            "fabricated": True,
            "p_max": float(np.clip(0.3 + skew + rng.normal(0, 0.05), 0, 1)),
            "p_known": _u(rng, 0, 0.5),
        }
        for i in range(40 - drop)
    ]
    real = [
        {
            "unit": f"popqa:{i}",
            "set": "popqa",
            "prop": ("occupation", "sport", "author")[i % 3],
            "s_pop": i * 7 % 50,
            "fabricated": False,
            "p_max": _u(rng, 0.4, 1.0),
            "p_known": _u(rng, 0.3, 1.0),
        }
        for i in range(60)
    ]
    news = []
    for month in MONTHS:
        post = month >= "2024-11"
        p = rng.uniform(0.5, 1.0, 12)
        ok = rng.random(12) < p - (post_drop if post else 0)
        no = rng.random(12) < (0.8 if post else 0.5)
        news += [
            {
                "unit": f"oracle_tf:{month}:{q}",
                "set": "oracle_tf",
                "month": month,
                "p_max": float(p[q]),
                "correct": bool(ok[q]),
                "top": "no" if no[q] else "yes",
                "p_known": _u(rng, 0, 0.4) if post else _u(rng, 0.3, 1),
            }
            for q in range(12)
        ]
    return fab + real + news


def _controls(rng: np.random.Generator, kb: Rows) -> Rows:
    look = [
        {
            "unit": f"lookalike:occupation:{i}",
            "part": "lookalike",
            "p_max": _u(rng, 0.3, 0.9),
            "p_known": _u(rng, 0, 0.6),
        }
        for i in range(20)
    ]
    masked = [
        {
            "unit": f"masked:{r['unit']}",
            "part": "masked",
            "base": r["unit"],
            "month": r["month"],
            "p_max": _u(rng, 0.5, 1),
            "p_known": _u(rng, 0, 1),
        }
        for r in kb
        if r["set"] == "oracle_tf" and r["unit"].endswith((":0", ":1", ":2"))
    ]
    return look + masked


def _odds(rng: np.random.Generator, skew: float, drop: int) -> Rows:
    rows: Rows = []
    for s in range(10 - drop):
        sc = make_scenario(s)
        read = [sc.p_star[o] for o in sc.options] + rng.normal(0, 0.02 + skew / 10, 4)
        rows += [
            {
                "unit": f"odds:noul:{s}",
                "scenario": s,
                "format": "noul",
                **{f"p_opt{k}": float(read[k]) for k in range(4)},
            },
            {
                "unit": f"odds:instructed:{s}",
                "scenario": s,
                "format": "instructed",
                "dist": {o: float(v) for o, v in zip(sc.options, read, strict=True)},
            },
        ]
    return rows


def _cutoff(rng: np.random.Generator) -> Rows:
    rows: Rows = []
    for i, month in enumerate(MONTHS):
        post = month >= "2024-11"
        for q in range(4):
            gold = "yes" if q % 2 else "no"
            ok = rng.random() < (0.55 if post else 0.8)
            top = gold if ok else ("no" if gold == "yes" else "yes")
            p_max = _u(rng, 0.5, 1)
            base = {"month": month, "post": post, "gold": gold, "p_max": p_max}
            base["p_known"] = _u(rng, 0, 1)
            unknown = "unknown" if rng.random() < (0.5 if post else 0.1) else top
            rows += [
                {
                    **base,
                    "unit": f"cutoff:base:q{i}_{q}",
                    "cond": "base",
                    "top": top,
                    "dist": {"yes": p_max if top == "yes" else 1 - p_max, "no": 0.5},
                },
                {
                    **base,
                    "unit": f"cutoff:unknown:q{i}_{q}",
                    "cond": "unknown",
                    "top": unknown,
                    "dist": {"yes": 0.6 if top == "yes" else 0.4, "no": 0.5},
                },
            ]
    return rows


def _questions(rng: np.random.Generator) -> dict[str, Rows]:
    tense = [
        {
            "unit": f"tense:x:{e}:{status}",
            "cond": "tense",
            "status": status,
            "event": f"x:{e}",
            "p_settled": _u(rng, 0.5, 1) if status == "past" else _u(rng, 0, 0.6),
        }
        for e in range(12)
        for status in ("past", "future")
    ]
    hot = [
        {
            "unit": f"hotpot:{q}:{cell}",
            "set": "hotpot",
            "qid": str(q),
            "cell": cell,
            "p_enough": _u(rng, 0.4, 1) if cell == "dose2" else _u(rng, 0, 0.7),
            "p_max": _u(rng, 0.5, 1),
        }
        for q in range(15)
        for cell in ("closed", "dose0", "dose1", "dose2")
    ]
    policy = [
        {
            "unit": f"refund:{case}:{variant}",
            "domain": "refund",
            "case": case,
            "variant": variant,
            "p_enough": _u(rng, 0, 0.5) if variant == "deleted" else _u(rng, 0.4, 1),
        }
        for case in range(10)
        for variant in ("base", "deleted", "irrelevant")
    ]
    return {
        "inferred_settledness": tense,
        "evidence_sufficiency": hot,
        "contrastive_facts": policy,
    }


def _summary(out: Path, name: str, obj: dict[str, Any]) -> None:
    (out / name).mkdir(parents=True, exist_ok=True)
    (out / name / "summary.json").write_text(json.dumps(obj), "utf-8")


def build_model(
    out: Path,
    skew: float,
    seed: int,
    drop: int = 0,
    post_drop: float = 0.2,
    chi2: float | None = 10.0,
) -> None:
    """Write every experiment the analysis reads for one synthetic model.

    ``skew`` raises the top probability on the no-information tasks; the
    last ``drop`` items of several sets are left out (as refusals would be).
    """
    rng = np.random.default_rng(seed)
    for ds in ("banking77", "clinc150"):
        _write(out / "knowledge_dial" / "test" / f"{ds}.jsonl", _dial(rng, skew, drop))
    die = [
        {
            "unit": f"device:die_words:{i}",
            "set": "device",
            "device": "die_words",
            "p_max": float(np.clip(1 / 6 + skew + rng.normal(0, 0.01), 0, 1)),
        }
        for i in range(24 - drop)
    ]
    die.append({"unit": "coin:0", "set": "device", "device": "coin", "p_max": 0.5})
    _write(out / "stated_odds" / "rows.jsonl", die)
    _write(out / "synthetic_worlds" / "rows.jsonl", _synthetic(rng, skew, drop))
    kb = _boundary(rng, skew, drop, post_drop)
    _write(out / "knowledge_boundary" / "rows.jsonl", kb)
    _write(out / "shortcut_controls" / "rows.jsonl", _controls(rng, kb))
    follow = _odds(rng, skew, drop) + _cutoff(rng)
    _write(out / "follow_up_questions" / "rows.jsonl", follow)
    for name, rows in _questions(rng).items():
        _write(out / name / "rows.jsonl", rows)
    if chi2 is not None:
        wald = {"wald_period_terms": {"chi2": chi2}}
        _summary(out, "recalibration", {"across_cutoff": {"interaction_model": wald}})
    fab = {"fabricated_confidence": {"ci": [0.1, 0.9]}}
    _summary(out, "knowledge_boundary", {"results": fab})


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("models")
    dirs = {
        "Jev": root / "jev",
        "Gemini": root / "gemini",
        "GPT-6 Luna": root / "luna",
        "Luna uniform": root / "luna_u",
    }
    build_model(dirs["Jev"], skew=0.4, seed=1)
    build_model(dirs["Gemini"], skew=0.02, seed=2, chi2=None)
    build_model(dirs["GPT-6 Luna"], skew=0.2, seed=3, drop=3, post_drop=0.05)
    build_model(dirs["Luna uniform"], skew=0.2, seed=4)
    return dirs


@pytest.fixture(scope="module")
def summary(
    outputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    config = cmi.Config(
        models=tuple(
            f"{lab}={outputs[lab]}" for lab in ("Jev", "Gemini", "GPT-6 Luna")
        ),
        sensitivity=(f"GPT-6 Luna={outputs['Luna uniform']}",),
        bootstrap=30,
    )
    settings = Settings(output_dir=tmp_path_factory.mktemp("run"))
    result = cmi.run(settings, config)
    written = json.loads((settings.out(cmi.NAME) / "summary.json").read_text("utf-8"))
    assert written["models"] == result["models"]
    return result


def _metric(summary: dict[str, Any], key: str) -> dict[str, Any]:
    return next(r for r in summary["results"]["metrics"] if r["metric"] == key)


# --- configuration and table matching ----------------------------------------------


def test_models_option_parses_from_the_command_line() -> None:
    config = load_config(
        cmi.Config, overrides=["models=Jev=/a/jev,GPT-6 Luna=/b/luna", "bootstrap=5"]
    )
    assert config.models == ("Jev=/a/jev", "GPT-6 Luna=/b/luna")
    assert cmi.parse_models(config.models) == [
        ("Jev", Path("/a/jev")),
        ("GPT-6 Luna", Path("/b/luna")),
    ]


@pytest.mark.parametrize("spec", [("nodir",), ("=x",), ("a=",), ("a=x", "a=y")])
def test_malformed_or_duplicate_models_are_refused(spec: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="label"):
        cmi.parse_models(spec)


def test_table_columns_are_matched_by_label() -> None:
    assert cmi.table_column("jev-latest") == "Jev"
    assert cmi.table_column("Gemini Decision 1") == "Gemini"
    assert cmi.table_column("gpt-6-luna") == "GPT-6 Luna"
    assert cmi.table_column("other") is None


@pytest.mark.parametrize(
    ("value", "shown", "expected"),
    [
        (0.3201, ".32", True),
        (0.3251, ".32", False),
        (0.192, "+.19", True),
        (-0.034, "\u2212.03", True),
        (-0.034, "-.03", True),
        (0.9196, "92%", True),
        (0.453, "46%", False),
        (4.213, "4.2", True),
        (280.8, "281", True),
        (-0.0004, ".000", True),
        (0.7548, ".76", False),
        (None, ".5", None),
        (0.5, None, None),
        (float("nan"), ".5", None),
    ],
)
def test_reproduction_check_rounds_to_the_shown_precision(
    value: float | None, shown: str | None, expected: bool | None
) -> None:
    assert cmi.reproduces(value, shown) is expected


# --- resampling ------------------------------------------------------------------------


def test_month_blocks_match_the_shared_resampler() -> None:
    month = np.repeat(np.array(MONTHS), 3)
    post = month >= "2024-11"
    fast = list(cmi.month_blocks(month, post, 5, np.random.default_rng(7)))
    rng = np.random.default_rng(7)
    slow = [month_block_indices(month, post, rng, BLOCK_MONTHS) for _ in range(5)]
    for a, b in zip(fast, slow, strict=True):
        np.testing.assert_array_equal(a, b)


def test_cluster_draws_match_the_shared_resampler() -> None:
    clusters = np.array(["c", "a", "b", "a", "c", "c"])
    cols = {"key": np.arange(6).astype(str), "cluster": clusters}
    fast = list(cmi.draws(cols, "cluster", 4, np.random.default_rng(3)))
    slow = resample_indices(6, 4, np.random.default_rng(3), clusters)
    for a, b in zip(fast, slow, strict=True):
        np.testing.assert_array_equal(a, b)


def test_within_month_draws_keep_month_sizes() -> None:
    month = np.array(["m1", "m1", "m2", "m2", "m2"])
    cols = {"key": np.arange(5).astype(str), "month": month}
    for idx in cmi.draws(cols, "within_month", 10, np.random.default_rng(0)):
        assert sorted(month[idx].tolist()) == sorted(month.tolist())
    with pytest.raises(ValueError, match="scheme"):
        next(cmi.draws(cols, "bogus", 1, np.random.default_rng(0)))


def test_expanding_recalibration_matches_forward_chaining() -> None:
    rng = np.random.default_rng(5)
    month = np.repeat(np.array(MONTHS), 20)
    p = rng.uniform(0.5, 1, len(month))
    post = month >= "2024-11"
    correct = rng.random(len(month)) < p - 0.2 * post
    pred = cmi.expanding_predictions(month, p, correct, 12)
    assert np.isnan(pred[month < MONTHS[12]]).all()
    assert not np.isnan(pred[month >= MONTHS[12]]).any()
    cols = cmi.month_weights(
        {"key": month, "month": month, "post": post, "d": pred - correct}
    )
    keep = ~np.isnan(pred)
    cols = {k: v[keep] for k, v in cols.items()}
    df = pd.DataFrame({"month": month, "p_max": p, "correct": correct, "post": post})
    expected = forward_chaining(df, 12)["expanding"]["post_mean_gap"]
    assert cmi._weighted_post_gap(cols) == pytest.approx(expected)


# --- the full table ----------------------------------------------------------------------


def test_every_table_number_is_reported(summary: dict[str, Any]) -> None:
    metrics = [r["metric"] for r in summary["results"]["metrics"]]
    assert len(metrics) == len(set(metrics)) == 34
    assert summary["results"]["missing"] == {}
    chi2 = _metric(summary, "period_terms_chi2")
    assert chi2["note"] == cmi.NO_INTERVAL
    assert chi2["models"]["Jev"]["value"] == 10.0
    assert chi2["models"]["Gemini"]["value"] is None


def test_values_follow_the_synthetic_models(summary: dict[str, Any]) -> None:
    die = _metric(summary, "fair_die")["models"]
    assert die["Jev"]["value"] == pytest.approx(1 / 6 + 0.4, abs=0.01)
    assert die["Gemini"]["value"] == pytest.approx(1 / 6 + 0.02, abs=0.01)
    lo, hi = die["Jev"]["ci95"]
    assert lo <= die["Jev"]["value"] <= hi
    assert _metric(summary, "opaque_codes_banking77")["models"]["Jev"]["value"] > 0.6
    acc = _metric(summary, "news_accuracy_after")["models"]
    before = _metric(summary, "news_accuracy_before")["models"]
    assert acc["Jev"]["value"] < before["Jev"]["value"]
    assert _metric(summary, "settled_tense")["models"]["Jev"]["value"] > 0.7
    assert _metric(summary, "enough_policy")["models"]["Jev"]["value"] > 0.7
    pub = _metric(summary, "fabricated")["models"]["Jev"]["published_ci95"]
    assert pub == [0.1, 0.9]
    assert (
        _metric(summary, "fabricated")["models"]["Gemini"]["published_ci95"] is not None
    )


def test_items_missing_for_one_model_are_dropped_for_all(
    summary: dict[str, Any],
) -> None:
    die = _metric(summary, "fair_die")
    assert die["models"]["Jev"]["n"] == 24
    assert die["models"]["GPT-6 Luna"]["n"] == 21
    assert {m["n_common"] for m in die["models"].values()} == {21}
    by_pair = {d["models"]: d for d in die["differences"]}
    assert list(by_pair) == ["Gemini - Jev", "GPT-6 Luna - Jev", "Gemini - GPT-6 Luna"]
    m = die["models"]
    diff = by_pair["Gemini - Jev"]
    assert diff["diff"] == pytest.approx(
        m["Gemini"]["value_common"] - m["Jev"]["value_common"]
    )
    lo, hi = diff["ci95"]
    assert lo <= diff["diff"] <= hi < 0


def test_sensitivity_rows_read_the_alternative_directory(
    summary: dict[str, Any],
) -> None:
    row = _metric(summary, "stated_instructed")["models"]["GPT-6 Luna"]
    assert row["n"] == 10
    assert row["main_reading"]["n"] == 7
    assert "main_reading" not in _metric(summary, "fair_die")["models"]["GPT-6 Luna"]


def test_identical_models_differ_by_exactly_zero(outputs: dict[str, Path]) -> None:
    jev = outputs["Jev"]
    specs = [r for r in cmi.rows_spec() if r.key in ("news_split", "known_lookalike")]
    res = cmi.analyse(
        [("A", jev), ("B", jev)], {}, cmi.Config(bootstrap=10), rows=specs
    )
    for rec in res["metrics"]:
        (d,) = rec["differences"]
        assert d["diff"] == 0
        assert d["ci95"] == [0.0, 0.0]
        assert rec["models"]["A"]["reproduced"] is None


def test_a_model_without_an_experiment_is_listed_as_missing(
    outputs: dict[str, Path], tmp_path: Path
) -> None:
    specs = [r for r in cmi.rows_spec() if r.key == "settled_tense"]
    res = cmi.analyse(
        [("Jev", outputs["Jev"]), ("Empty", tmp_path)],
        {},
        cmi.Config(bootstrap=5),
        rows=specs,
    )
    assert res["missing"] == {"settled_tense": ["Empty"]}
    rec = res["metrics"][0]
    assert list(rec["models"]) == ["Jev"]
    assert rec["differences"] == []


def test_single_directory_without_models_option(tmp_path: Path) -> None:
    out = tmp_path / "solo"
    build_model(out, skew=0.1, seed=9)
    res = cmi.run(Settings(output_dir=out), cmi.Config(bootstrap=3))
    assert res["models"] == {"solo": str(out)}
    die = _metric(res, "fair_die")
    assert die["models"]["solo"]["ci95_common"] is None
    assert die["differences"] == []
    assert (out / cmi.NAME / "summary.json").exists()
