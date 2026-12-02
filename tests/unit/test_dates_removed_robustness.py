"""Known versus answer uncertainty on dates-removed news: robustness checks."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.analyses import dates_removed_robustness as dr
from beyond_answer_confidence.data import distractors, loaders
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.tasks import news as news_tasks
from beyond_answer_confidence.tasks.follow_up import CUTOFF_MONTH
from beyond_answer_confidence.tasks.schema import Item
from beyond_answer_confidence.tasks.shortcuts import mask_dates

MONTHS = [f"{y}-{m:02d}" for y, m in [(2023, 11), (2023, 12)]] + [
    f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)
][:22]
"""24 months: 12 before the 2024-11 cutoff and 12 after."""


def _world(per_month: int = 24, seed: int = 0) -> dr.Inputs:
    """``known`` tracks the period, ``p_max`` does not; a word cue in the text.

    Every "no" question in an odd position carries a "by <date>" deadline.
    Labels: the first item of every month is P, the second D, the third I.
    """
    rng = np.random.default_rng(seed)
    news, first, masked, labels = [], {}, [], {}
    for mth in MONTHS:
        post = mth >= CUTOFF_MONTH
        for j in range(per_month):
            unit = f"oracle_tf:{mth}:{j}"
            gold = "no" if j % 2 else "yes"
            cue = "crypto" if rng.random() < (0.8 if post else 0.2) else "harvest"
            when = "by" if gold == "no" else "in"
            q = f"Will the {cue} index rise {when} March {mth[:4]}?"
            news.append(Item(unit=unit, state={"question": q}, info={"month": mth}))
            k = float(rng.uniform(0.1, 0.6) if post else rng.uniform(0.4, 0.9))
            p = float(rng.uniform(0.5, 1.0))
            first[unit] = {"unit": unit, "month": mth, "p_known": k, "p_max": p}
            masked.append(
                {
                    "unit": f"masked:{unit}",
                    "part": "masked",
                    "base": unit,
                    "month": mth,
                    "gold": gold,
                    "p_known": k,
                    "p_max": p,
                }
            )
            if j < 3:
                labels[unit] = "PDI"[j]
    # One refused original: its masked row has no baseline and is left out.
    masked.append({**masked[0], "base": "oracle_tf:missing"})
    return dr.Inputs(first=first, masked=masked, news=news, labels=labels)


def _embed(texts: Sequence[str]) -> np.ndarray:
    return np.array([[float("crypto" in t), len(t) / 50] for t in texts])


def test_rule_detects_removed_deadlines() -> None:
    def removed(q: str) -> bool:
        return dr.deadline_removed(q, mask_dates(q))

    assert removed("Will X happen by March 2025?")
    assert removed("Will X rise by the end of June 2024?")
    assert removed("Will X be signed no later than March 15, 2025?")
    assert removed("Will Y say before May 2023 that Z?")
    assert not removed("Will X happen in March 2025?")
    assert not removed("Will X happen?")
    assert dr.removed_spans("Will X happen in May 2025?", "Will X happen?") == [
        ("will x happen", "in may 2025")
    ]


def test_rule_flags_only_no_questions() -> None:
    m = pd.DataFrame(
        {
            "gold": ["no", "yes", "no"],
            "question": ["A by May 2024?", "A by May 2024?", "A in May 2024?"],
        }
    )
    m["masked_question"] = [mask_dates(q) for q in m["question"]]
    assert dr.rule_flags(m).tolist() == [True, False, False]


def test_cohen_kappa() -> None:
    a = np.array([1, 1, 0, 0, 1, 0, 1, 0], bool)
    assert dr.cohen_kappa(a, a) == 1.0
    assert dr.cohen_kappa(a, ~a) == -1.0
    # 3/4 agreement with balanced margins: (0.75 - 0.5) / 0.5.
    b = a.copy()
    b[:2] = ~b[:2]
    assert dr.cohen_kappa(a, b) == pytest.approx(0.5)
    assert np.isnan(dr.cohen_kappa(np.ones(3, bool), np.ones(3, bool)))


def test_paired_flags_small_subsets() -> None:
    m = dr.masked_frame(_world())
    big = dr.paired(m, 30, np.random.default_rng(0))
    assert big["known_auroc"] > 0.8
    assert abs(big["uncertainty_auroc"] - 0.5) < 0.1
    assert big["known_minus_uncertainty"]["ci95"][0] > 0
    small = dr.paired(m.head(30), 30, np.random.default_rng(0))
    assert small["small"]
    assert set(small["known_minus_uncertainty"]) == {"diff"}


def test_label_block_subsets_and_rule() -> None:
    inputs = _world()
    m = dr.masked_frame(inputs)
    assert len(m) == len(MONTHS) * 24
    res = dr.label_block(m, inputs.labels, 20, np.random.default_rng(0), 5)
    sub = res["subsets"]
    n = {k: v["n_post"] + v["n_pre"] for k, v in sub.items()}
    assert n == {
        "all": 576,
        "gold_yes": 288,
        "labelled_P": 24,
        "labelled_without_I": 48,
        "least_favourable": 576 - 48,
    }
    assert sub["labelled_P"]["n_post"] == 12
    assert not sub["labelled_P"]["small"]
    for v in sub.values():
        assert v["known_minus_uncertainty"]["diff"] > 0.2
    assert res["hand_labels"]["labels"] == {"P": 24, "D": 24, "I": 24}
    assert res["hand_labels"]["by_gold"] == {"no|D": 24, "yes|I": 24, "yes|P": 24}
    assert res["hand_labels"]["by_period"]["post|P"] == 12
    rule = res["rule_based"]
    # Every "no" question has a deadline, so the rule flags exactly half.
    assert rule["share_flagged"] == 0.5
    agree = rule["agreement_with_hand_labels"]
    assert agree["confusion"] == {"deadline_no": {"D": 24}, "other": {"P": 24, "I": 24}}
    assert agree["cohen_kappa_rule_vs_D"] == 1.0
    assert rule["without_rule_flagged"]["n_post"] == 144


def test_label_block_without_labels() -> None:
    m = dr.masked_frame(_world())
    res = dr.label_block(m, None, 5, np.random.default_rng(0))
    assert set(res["subsets"]) == {"all", "gold_yes"}
    assert "hand_labels" not in res
    assert "agreement_with_hand_labels" not in res["rule_based"]


def test_text_block_strata_and_parametric() -> None:
    inputs = _world()
    m = dr.masked_frame(inputs)
    cfg = dr.Config(bootstrap=20)
    scores = dr.text_scores(inputs.news, inputs.first, cfg.text_models, _embed)
    assert set(scores) == {"word_ngram", "sentence_embedding"}
    res = dr.text_block(m, scores, inputs.first, cfg, np.random.default_rng(0))
    assert res["text_models"]["word_ngram"]["all_news"] > 0.7
    strata = res["strata"]
    assert len(strata["strata"]) == 5
    assert sum(s["n"] for s in strata["strata"]) == len(m)
    pooled = strata["pooled"]
    # The planted known signal survives within text strata; p_max has none.
    assert pooled["known_auroc"] > 0.8
    assert pooled["known_minus_uncertainty"]["ci95"][0] > 0.2
    assert pooled["share_rows_dropped"] == 0.0
    par = res["parametric"]
    assert par["gain_known"]["diff"] > 0.05
    assert abs(par["gain_p_max"]["diff"]) < 0.03
    assert par["gain_known_minus_gain_p_max"]["ci95"][0] > 0


@pytest.mark.filterwarnings("ignore:All-NaN slice")
def test_strata_drop_single_class_strata() -> None:
    m = dr.masked_frame(_world())
    score = m["post"].to_numpy(float) + np.linspace(0, 0.1, len(m))
    res = dr.strata_block(m, score, 4, 5, np.random.default_rng(0))
    assert all(s["single_class"] for s in res["strata"])
    assert res["pooled"]["share_rows_dropped"] == 1.0
    assert res["pooled"]["strata_used"] == 0


def test_text_scores_skip_embeddings_when_not_needed() -> None:
    inputs = _world()

    def fail(texts: Sequence[str]) -> np.ndarray:
        raise AssertionError("embeddings are not needed")

    scores = dr.text_scores(inputs.news, inputs.first, ("word_ngram",), fail)
    assert len(scores["word_ngram"]) == len(inputs.first)


def _write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_run_reads_rows_labels_and_writes_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _world()
    settings = Settings(data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    _write(
        settings.out("knowledge_boundary") / "rows.jsonl",
        [dict(r) for r in inputs.first.values()],
    )
    _write(
        settings.out("shortcut_controls") / "rows.jsonl",
        [dict(r) for r in inputs.masked] + [{"part": "lookalike", "unit": "x"}],
    )
    labels = tmp_path / "labels.json"
    assert inputs.labels is not None
    labels.write_text(
        json.dumps([{"unit": u, "label": v} for u, v in inputs.labels.items()])
    )
    monkeypatch.setattr(loaders, "load_daily_oracle", lambda kind, d: pd.DataFrame())
    monkeypatch.setattr(
        news_tasks, "yes_no_news_items", lambda tf, n, seed: list(inputs.news)
    )
    monkeypatch.setattr(distractors, "embed", lambda texts, d: _embed(texts))
    cfg = dr.Config(bootstrap=10, date_edit_labels=str(labels))
    summary = dr.run(settings, cfg)
    saved = json.loads((settings.out(dr.NAME) / "summary.json").read_text())
    assert saved["results"]["n"] == summary["results"]["n"] == 576
    assert "labelled_P" in saved["results"]["label_robustness"]["subsets"]
    assert saved["config"]["text_models"] == ["word_ngram", "sentence_embedding"]
