"""P(known) as a probability of correctness, on synthetic rows."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beyond_answer_confidence.analyses import known_correctness as kc
from beyond_answer_confidence.experiments.registry import load
from beyond_answer_confidence.settings import Settings

Rows = list[dict[str, Any]]
MONTHS = [f"2024-{m:02d}" for m in range(5, 13)] + [
    f"2025-{m:02d}" for m in range(1, 5)
]


def _write(path: Path, rows: Rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


def _popqa(rng: np.random.Generator, n: int = 200) -> Rows:
    """Real PopQA rows; correctness rises with popularity, P(known) tracks it."""
    rows = []
    for i in range(n):
        p = 0.1 + 0.8 * i / (n - 1)
        rows.append(
            {
                "unit": f"popqa:{i}",
                "set": "popqa",
                "prop": "occupation",
                "s_pop": float(n - i if i % 2 else i),  # popularity order != row order
                "fabricated": False,
                "correct": bool(rng.uniform() < p),
                "p_known": p,
                "p_max": 0.9,
            }
        )
    return rows


def _news(rng: np.random.Generator) -> Rows:
    return [
        {
            "unit": f"news:{m}:{k}",
            "set": "oracle_tf",
            "month": m,
            "correct": bool(rng.uniform() < 0.7),
            "top": "yes",
            "p_max": 0.7,
            "p_known": 0.4,
        }
        for m in MONTHS
        for k in range(6)
    ]


def _paraphrase(rng: np.random.Generator) -> Rows:
    rows = []
    for q in range(60):
        known = q % 3 != 0
        for w in range(kc.WORDINGS):
            if q == 59 and w == 3:
                continue  # one question misses a wording: left out
            rows.append(
                {
                    "unit": f"para:{q}:{w}",
                    "question_id": q,
                    "subject": f"s{q // 2}",
                    "wording": w,
                    "correct": known or w == 0,
                    "p_known": float(rng.uniform(0.7, 0.9) if known else 0.1),
                    "p_max": 0.8,
                }
            )
    return rows


def _context() -> Rows:
    rows: Rows = []
    for i in range(40):
        base = f"kc:real:author:{i}"
        known = i % 2 == 0
        common = {"set": "real", "base": base, "subject": f"subj{i}"}
        rows.append(
            {
                **common,
                "cell": "none",
                "correct": known,
                "p_known": 0.9 if known else 0.2,
                "p_max": 0.6,
            }
        )
        rows.append(
            {
                **common,
                "cell": "supporting",
                "correct": True,
                "p_known": 1.0,
                "p_max": 1.0,
            }
        )
        for w in range(kc.WORDINGS):
            rows.append(
                {
                    **common,
                    "cell": "closed",
                    "wording": w,
                    "correct": known or w < 3,
                    "p_known": 0.5,
                    "p_max": 0.5,
                }
            )
    # A base without a none cell and a fabricated item are ignored.
    rows += [
        {
            "set": "real",
            "base": "orphan",
            "subject": "o",
            "cell": "closed",
            "wording": w,
            "correct": True,
            "p_known": 0.5,
            "p_max": 0.5,
        }
        for w in range(kc.WORDINGS)
    ]
    rows.append(
        {
            "set": "fabricated",
            "base": "f",
            "subject": "f",
            "cell": "none",
            "correct": None,
            "p_known": 0.1,
            "p_max": 0.3,
        }
    )
    return rows


def _model_dir(root: Path) -> Path:
    rng = np.random.default_rng(0)
    news = _news(rng)
    news[0]["p_known"] = None  # a refused follow-up: dropped and counted
    fab = [
        {
            "unit": "fab:0",
            "set": "fabricated",
            "correct": None,
            "p_known": 0.1,
            "p_max": 0.5,
        }
    ]
    _write(root / "knowledge_boundary" / "rows.jsonl", _popqa(rng) + fab + news)
    masked = [
        {
            "unit": f"masked:{r['unit']}",
            "part": "masked",
            "base": r["unit"],
            "month": r["month"],
            "correct": i % 2 == 0,
            "p_known": 0.5,
            "p_max": 0.55,
        }
        for i, r in enumerate(news)
    ]
    other = [{"unit": "look:0", "part": "lookalike", "p_known": 0.1, "p_max": 0.5}]
    _write(root / "shortcut_controls" / "rows.jsonl", masked + other)
    _write(root / "paraphrase_stability" / "rows.jsonl", _paraphrase(rng))
    _write(root / "knowledge_context" / "rows.jsonl", _context())
    return root


def test_run_scores_every_block_against_correctness(tmp_path: Path) -> None:
    out = _model_dir(tmp_path)
    summary = kc.run(Settings(output_dir=out), kc.Config(bootstrap=8))
    written = json.loads((out / kc.NAME / "summary.json").read_text("utf-8"))
    assert written["config"] == {"bootstrap": 8, "seed": 0}
    assert kc.STRICTER_NOTE in summary["notes"]
    res = summary["blocks"]
    assert list(res) == [b.key for b in kc.blocks()]
    assert all(r["available"] for r in res.values())

    pq = res["popqa_all"]
    assert pq["known"]["n"] == 200
    assert pq["known"]["n_units"] == 200
    assert pq["known"]["auroc"] > 0.7
    assert pq["p_max"]["mean_predicted"] == pytest.approx(0.9)
    # Constant p_max: no ranking, no skill.
    assert pq["p_max"]["auroc"] == pytest.approx(0.5)
    assert pq["p_max"]["bss"] < 0
    assert len(pq["known"]["bins"]) == 10
    # Fifths by popularity, not row order; each holds a fifth of the items.
    fifths = [res[f"popqa_fifth_{q}"]["known"] for q in range(kc.FIFTHS)]
    assert [f["n"] for f in fifths] == [40] * 5
    assert sum(f["n_positive"] for f in fifths) == pq["known"]["n_positive"]
    assert res["popqa_fifth_0"]["note"] == "Least popular."

    dates, masked = res["news_dates"], res["news_masked"]
    assert dates["n_dropped_no_probability"] == 1
    assert dates["known"]["n"] == dates["p_max"]["n"] == 71
    assert dates["known"]["n_units"] == len(MONTHS)
    assert dates["resampling"] == "month_block"
    assert masked["n_dropped_no_probability"] == 0
    assert masked["known"]["base_rate"] == pytest.approx(0.5)
    assert masked["p_max"]["mean_predicted"] == pytest.approx(0.55)
    # P(known) 0.4 against accuracy about 0.7: under-forecast.
    assert dates["known"]["citl"] < -0.2

    para = res["paraphrase_all_correct"]["known"]
    assert para["n"] == 59
    assert para["n_units"] == 30
    assert para["n_positive"] == 40 - 1  # question 59 (known) left out
    assert para["auroc"] == pytest.approx(1.0)

    ctx = res["context_closed_book"]
    assert ctx["known"]["n"] == 40
    assert ctx["known"]["n_positive"] == 20
    assert ctx["known"]["auroc"] == pytest.approx(1.0)
    assert ctx["known"]["mean_predicted"] == pytest.approx(0.55)
    assert ctx["p_max"]["mean_predicted"] == pytest.approx(0.6)


def test_scores_share_items_and_resamples(tmp_path: Path) -> None:
    out = _model_dir(tmp_path)
    a = kc.analyse(out, kc.Config(bootstrap=5, seed=3), kc.blocks()[-3:])
    b = kc.analyse(out, kc.Config(bootstrap=5, seed=3), kc.blocks()[-3:])
    assert a == b
    cols = kc.popqa()(out)
    same = kc.score_block({**cols, "q": cols["p"]}, "item", 5, (0, 0))
    assert same["known"] == same["p_max"]


def test_score_block_without_probabilities() -> None:
    cols = {
        "key": np.array(["a", "b"]),
        "y": np.array([True, False]),
        "p": np.array([np.nan, 0.5]),
        "q": np.array([0.5, np.nan]),
    }
    res = kc.score_block(cols, "item", 5, (0, 0))
    assert res == {"n_dropped_no_probability": 2, "known": None, "p_max": None}


def test_missing_inputs_are_reported(tmp_path: Path) -> None:
    res = kc.analyse(tmp_path, kc.Config(bootstrap=5))
    assert all(
        r == {"available": False, "reason": "missing file: rows.jsonl"}
        for r in res.values()
    )

    _write(tmp_path / "knowledge_boundary" / "rows.jsonl", [{"set": "oracle_mc"}])
    _write(tmp_path / "shortcut_controls" / "rows.jsonl", [{"part": "lookalike"}])
    _write(tmp_path / "paraphrase_stability" / "rows.jsonl", [])
    res = kc.analyse(tmp_path, kc.Config(bootstrap=5))
    assert res["popqa_all"] == {"available": False, "reason": "no items"}
    assert res["popqa_fifth_2"]["reason"] == "no items"
    assert res["news_dates"]["reason"] == "no items"
    assert res["paraphrase_all_correct"]["reason"] == "no items"

    _write(
        tmp_path / "knowledge_boundary" / "rows.jsonl",
        [{"set": "oracle_tf", "unit": "n", "month": "2024-01"}],
    )
    _write(
        tmp_path / "shortcut_controls" / "rows.jsonl", [{"part": "masked", "base": "n"}]
    )
    res = kc.analyse(tmp_path, kc.Config(bootstrap=5))
    assert res["news_dates"]["reason"].startswith("missing field")


def test_numbers_only() -> None:
    assert kc._num(0.25) == 0.25
    assert np.isnan(kc._num(None))
    assert np.isnan(kc._num(True))


def test_registered() -> None:
    assert load(kc.NAME) is kc.ANALYSIS
