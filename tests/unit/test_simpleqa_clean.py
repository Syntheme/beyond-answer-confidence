"""SimpleQA with and without the answers whose range note leaks the answer."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.analyses import replicate_averaging
from beyond_answer_confidence.analyses import simpleqa_clean as sq
from beyond_answer_confidence.data import loaders
from beyond_answer_confidence.experiments import benchmarks
from beyond_answer_confidence.metrics.calibration import smece
from beyond_answer_confidence.metrics.ranking import auroc
from beyond_answer_confidence.settings import Settings


def _table(n: int = 120, flagged: int = 12) -> pd.DataFrame:
    answers = [
        f"{i} (Acceptable range: anything between {i - 1} and {i + 1})"
        if i < flagged
        else f"answer {i}"
        for i in range(n)
    ]
    return pd.DataFrame({"original_index": range(n), "answer": answers})


def _rows(n: int = 120, flagged: int = 12, seed: int = 0) -> pd.DataFrame:
    """Calibrated clean questions; flagged ones always right at low confidence."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for i in range(n):
        if i < flagged:
            p, ok = float(rng.uniform(0.3, 0.5)), True
        else:
            p = float(rng.uniform(0.3, 1.0))
            ok = bool(rng.random() < p)
        out.append(
            {
                "unit": f"simpleqa:{i}",
                "set": "simpleqa",
                "answer_type": "Number" if i < flagged else "Person",
                "perturbed": i < flagged,
                "p_max": p,
                "correct": ok,
            }
        )
    return pd.DataFrame(out)


def test_flagged_units_match_the_range_note_case_insensitively() -> None:
    t = _table(10, 3)
    t.loc[5, "answer"] = "7 (ACCEPTABLE RANGE: 6-8)"
    assert sq.flagged_units(t) == {
        "simpleqa:0",
        "simpleqa:1",
        "simpleqa:2",
        "simpleqa:5",
    }


def test_metrics_match_the_package_functions_and_handle_empty_sets() -> None:
    df = _rows()
    m = sq.metrics(df["p_max"].to_numpy(), df["correct"].to_numpy())
    assert m["n"] == len(df)
    assert m["accuracy"] == df["correct"].mean()
    assert m["smece"] == smece(df["p_max"].to_numpy(), df["correct"].to_numpy())
    assert m["error_auroc_p_max"] == auroc(
        df["p_max"].to_numpy(), df["correct"].to_numpy(bool)
    )
    empty = sq.metrics(np.array([]), np.array([]))
    assert empty["n"] == 0
    assert np.isnan(empty["smece"])


def test_bootstrap_recovers_the_leak() -> None:
    df = _rows()
    flagged = sq.flagged_units(_table())
    res = sq.bootstrap_block(df, flagged, 40, np.random.default_rng(0))
    assert (res["all"]["n"], res["flagged"]["n"], res["clean"]["n"]) == (120, 12, 108)
    assert res["flagged"]["accuracy"] == 1.0
    acc = res["all_minus_clean"]["accuracy"]
    assert acc["diff"] == pytest.approx(
        res["all"]["accuracy"] - res["clean"]["accuracy"]
    )
    # Always-right flagged questions raise accuracy in every resample.
    assert acc["ci95"][0] > 0
    for k in sq.METRICS:
        lo, hi = res["clean_ci95"][k]
        assert lo <= hi
    assert res["resamples"] == 40


def test_analyse_reports_flagged_questions_and_single_calls() -> None:
    df = _rows()
    flagged = sq.flagged_units(_table())
    single = {"single_random": df.assign(p_max=np.clip(df["p_max"] + 0.05, 0, 1))}
    res = sq.analyse(df, flagged, sq.Config(bootstrap=5), single)
    assert res["flagged_in_table"] == 12
    assert res["flagged"]["in_rows"] == 12
    assert res["flagged"]["by_answer_type"] == {"Number": 12}
    assert res["flagged"]["share_perturbed"] == 1.0
    assert res["single_call"]["single_random"]["clean"]["n"] == 108
    assert sq.analyse(df, flagged, sq.Config(bootstrap=5))["averaged_calls"][
        "all"
    ] == sq.metrics(df["p_max"].to_numpy(), df["correct"].to_numpy())


def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    rows = _rows()
    other = rows.head(3).assign(set="triviaqa", unit=lambda d: "t" + d["unit"])
    path = settings.out("benchmarks") / "rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "".join(
            json.dumps(r) + "\n" for r in pd.concat([rows, other]).to_dict("records")
        )
    )
    monkeypatch.setattr(loaders, "load_simpleqa", lambda d: _table())
    return settings


def test_run_writes_the_summary_and_checks_the_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, monkeypatch)
    cfg = sq.Config(bootstrap=5, expected_flagged=12, single_call=False)
    summary = sq.run(settings, cfg)
    saved = json.loads((settings.out(sq.NAME) / "summary.json").read_text())
    assert saved["results"]["averaged_calls"]["all"]["n"] == 120
    assert summary["results"]["flagged_in_table"] == 12
    with pytest.raises(ValueError, match="expected 88"):
        sq.run(settings, sq.Config(bootstrap=5, single_call=False))


def test_single_call_frames_read_the_cache_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, monkeypatch)
    rows: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in _rows().to_dict("records")
    ]
    trivia = {"unit": "t", "set": "triviaqa", "p_max": 0.9, "correct": True}
    seen: dict[str, Any] = {}

    def fake(
        items: Any, cache: Path, model: str, label: str, seed: int
    ) -> dict[str, list[list[dict[str, Any]]]]:
        seen.update(cache=cache, seed=seed)
        return {m: [[*rows, trivia]] for m in sq.SINGLE_MODES}

    monkeypatch.setattr(benchmarks, "build_items", lambda s, c: [])
    monkeypatch.setattr(replicate_averaging, "per_call_rows", fake)
    summary = sq.run(settings, sq.Config(bootstrap=5, expected_flagged=12, seed=3))
    single = summary["results"]["single_call"]
    assert set(single) == set(sq.SINGLE_MODES)
    assert single["single_r0"]["all"]["n"] == 120
    assert seen == {"cache": settings.cache_file("benchmarks"), "seed": 3}
