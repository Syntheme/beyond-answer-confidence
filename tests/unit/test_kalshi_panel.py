"""Tests of the Kalshi market panel (synthetic tables only; no downloads)."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from beyond_answer_confidence.backends.base import RawAnswer, Request
from beyond_answer_confidence.backends.fake import FakeBackend
from beyond_answer_confidence.data import loaders
from beyond_answer_confidence.experiments import kalshi_panel as kp
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.tasks import kalshi
from beyond_answer_confidence.tasks.news import NEWS_KNOWN_QUESTION
from beyond_answer_confidence.tasks.schema import item_tasks

MONTHS = ("2024-09", "2024-10", "2024-11", "2024-12", "2025-01", "2025-02")
CATEGORIES = ("Politics", "Sports", "Crypto")


def market_table() -> pd.DataFrame:
    """24 usable markets over six close months, plus three unusable rows."""
    rows: list[dict[str, Any]] = []
    for i in range(24):
        m = MONTHS[i % len(MONTHS)]
        rows.append(
            {
                "id": f"EV{i // 2}",
                "question": f"Will thing {i} happen?",
                "description": f"If thing {i} happens, the market resolves to Yes."
                + ("\n\nExtra rule line." if i % 5 == 0 else ""),
                "category": CATEGORIES[i % len(CATEGORIES)],
                "close_time": f"{m}-15T12:00:00Z",
                "ground_truth": ("Yes", "no", "** No.", "yes ")[i % 4],
                "market_probability": None,
                "series_ticker": f"SERIES{i // 2}",
                "source": "kalshi",
            }
        )
    rows.append(rows[3] | {"ground_truth": "maybe"})
    rows.append(rows[4] | {"question": "Other?", "description": "  "})
    rows.append(rows[5] | {"close_time": "2025-02-01T00:00:00Z"})
    return pd.DataFrame(rows)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "out",
        max_input_tokens=10**9,
        concurrency=4,
    )


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loaders, "load_kalshibench", lambda _d: market_table())


# --- items ------------------------------------------------------------------


def test_clean_table_normalises_and_drops() -> None:
    table, dropped = kalshi.clean_table(market_table())
    assert dropped == {"outcome_not_yes_no": 1, "empty_text": 1, "repeated_market": 1}
    assert len(table) == 24
    assert set(table["gold"]) == {"yes", "no"}
    assert table["gold"].tolist()[:4] == ["yes", "no", "no", "yes"]
    assert table["month"].tolist()[:2] == ["2024-09", "2024-10"]
    assert table["row"].tolist() == list(range(24))


def test_market_facts_splits_lines() -> None:
    assert kalshi.market_facts("A rule.\n\n  Another.  \n") == ["A rule.", "Another."]


def test_kalshi_items_format_and_sample() -> None:
    table, _ = kalshi.clean_table(market_table())
    items = kalshi.kalshi_items(table)
    assert len(items) == 24
    it = items[0]
    assert it.unit == "kalshi:0"
    assert it.options == ("yes", "no")
    assert it.gold == "yes"
    assert it.nouls == {"known": NEWS_KNOWN_QUESTION}
    assert it.state == {
        "question": "Will thing 0 happen?",
        "facts": [
            "If thing 0 happens, the market resolves to Yes.",
            "Extra rule line.",
        ],
    }
    assert it.info["set"] == "kalshi"
    assert it.info["month"] == "2024-09"
    assert it.info["event"] == "EV0"
    req = it.request(0)
    assert list(req.questions) == ["answer", "known"]
    some = kalshi.kalshi_items(table, max_items=5, seed=1)
    assert len(some) == 5
    rows = [int(i.unit.split(":")[1]) for i in some]
    assert rows == sorted(rows)
    assert [i.unit for i in kalshi.kalshi_items(table, 5, 1)] == [i.unit for i in some]
    assert len(kalshi.kalshi_items(table, max_items=100)) == 24


def test_fingerprint_and_token_stats() -> None:
    table, _ = kalshi.clean_table(market_table())
    items = kalshi.kalshi_items(table)
    tasks = item_tasks(items, 1)
    fp = kalshi.request_fingerprint(tasks)
    assert fp == kalshi.request_fingerprint(list(reversed(tasks)))
    assert fp != kalshi.request_fingerprint(item_tasks(items, 2))
    stats = kalshi.token_stats(tasks)
    assert stats["min"] <= stats["median"] <= stats["max"]
    assert stats["total"] >= 24 * stats["min"]
    assert kalshi.token_stats([]) == dict.fromkeys(
        ("total", "min", "median", "mean", "p95", "max"), 0
    )


# --- boundary ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("jev-1.14.0", "jev"),
        ("gemini-decision-1", "gemini"),
        ("gpt-6-luna", "luna"),
        ("perplexity/pplx-decider-v1.3:free", "pplx"),
        ("perplexity/pplx-decider-flash-v1.3", "pplx_flash"),
        ("cloudflare/clef-flash@deepinfra", "clef"),
    ],
)
def test_model_family(model: str, family: str) -> None:
    assert kp.model_family(model) == family


def test_resolve_boundary() -> None:
    cfg = kp.Config()
    assert kp.resolve_boundary(cfg, "jev-1.14.0") == ("jev", "2024-11")
    assert kp.resolve_boundary(kp.Config(boundary="luna"), "x") == ("luna", "2026-04")
    assert kp.resolve_boundary(kp.Config(boundary="2025-01"), "x") == (
        "given",
        "2025-01",
    )
    with pytest.raises(ValueError, match="unknown boundary"):
        kp.resolve_boundary(kp.Config(boundary="nope"), "x")
    with pytest.raises(ValueError, match="no boundary known"):
        kp.model_family("mystery-model")


# --- offline counts ---------------------------------------------------------


@pytest.mark.usefixtures("patched")
def test_requests_and_counts(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    assert len(kp.requests(s, kp.Config(replicates=2))) == 48
    counts = kp.request_counts(s, kp.Config(max_items=10))
    assert counts["published"] == 27
    assert counts["items"] == 10
    assert counts["requests"] == 10
    assert len(counts["fingerprint"]) == 64
    assert counts["dropped"]["repeated_market"] == 1


# --- end to end -------------------------------------------------------------

Plan = Mapping[str, tuple[str, float, float] | None]
"""Question -> (chosen option, its probability, P(known)), ``None`` to refuse."""


class PlannedBackend:
    """Answers each question as planned; a ``None`` plan is a refusal."""

    def __init__(self, plan: Plan) -> None:
        self.plan = plan

    async def __aenter__(self) -> "PlannedBackend":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def answer(self, request: Request, model: str) -> RawAnswer:
        planned = self.plan[str(request.state["question"])]
        answers: dict[str, Any]
        if planned is None:
            answers = {
                "answer": {
                    "type": "refusal",
                    "question_type": "choice",
                    "options": ["yes", "no"],
                },
                "known": {"type": "refusal", "question_type": "noul", "options": []},
            }
        else:
            top, p, known = planned
            other = "no" if top == "yes" else "yes"
            answers = {
                "answer": {
                    "type": "choice",
                    "choice": top,
                    "probabilities": {top: p, other: 1 - p},
                },
                "known": {"type": "noul", "noul": known},
            }
        return RawAnswer(
            {
                "model": model,
                "usage": {"input_tokens": 10, "output_tokens": 0},
                "answers": answers,
            }
        )


def _live(monkeypatch: pytest.MonkeyPatch, factory: Callable[[], Any]) -> None:
    monkeypatch.setattr(kp, "backend_for", lambda _s: factory)


def _news_dir(tmp_path: Path) -> Path:
    rows = [
        {
            "set": "oracle_tf",
            "month": m,
            "p_max": 0.8,
            "correct": i % 2 == 0,
            "p_known": 0.6,
        }
        for i, m in enumerate(["2024-10", "2024-11", "2024-12", "2025-01"] * 3)
    ] + [{"set": "oracle_mc", "month": "2025-01", "p_max": 0.9, "correct": True}]
    d = tmp_path / "ref"
    (d / "knowledge_boundary").mkdir(parents=True)
    (d / "knowledge_boundary" / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    return d


@pytest.mark.usefixtures("patched")
def test_run_with_fake_backend_and_news(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _live(monkeypatch, FakeBackend)
    s = _settings(tmp_path)
    cfg = kp.Config(bootstrap=20, news_reference_dir=str(_news_dir(tmp_path)))
    summary = kp.run(s, cfg)
    assert summary["boundary"] == {"key": "jev", "first_post_month": "2024-11"}
    assert summary["requests"]["n"] == 24
    assert summary["data"] == {
        "published": 27,
        "dropped": {"outcome_not_yes_no": 1, "empty_text": 1, "repeated_market": 1},
    }
    res = summary["results"]
    assert res["n"] == {"items": 24, "refused": 0, "refused_share": 0.0}
    assert res["close_month_range"] == ["2024-09", "2025-02"]
    # The fake always answers "yes" with 0.75 and P(known) 0.75.
    assert res["base_rate"]["share_answered_yes"] == 1.0
    assert res["overall"]["accuracy"] == pytest.approx(res["base_rate"]["yes_rate"])
    assert res["overall"]["mean_p_max"] == pytest.approx(0.75)
    assert res["overall"]["mean_p_known"] == pytest.approx(0.75)
    assert res["overall"]["smece"]["n"] == 24
    pre, post = res["by_period"]["pre"], res["by_period"]["post"]
    assert pre["n"] == 8
    assert post["n"] == 16
    assert pre["month_range"] == ["2024-09", "2024-10"]
    assert post["gap"]["ci95"][0] <= post["gap"]["mean"] <= post["gap"]["ci95"][1]
    assert set(res["by_period"]["post_minus_pre"]) == set(kp.METRICS)
    news = res["post_gap_vs_news"]
    assert news["n_news"] == 9
    assert news["news_months"] == 3
    assert news["news_post_gap"] == pytest.approx(0.8 - 3 / 9)
    assert news["diff"] == pytest.approx(
        news["kalshi_post_gap"] - news["news_post_gap"]
    )
    assert set(res["by_category"]) == set(CATEGORIES)
    assert len(res["by_month"]) == len(MONTHS)
    assert (s.out(kp.NAME) / "rows.jsonl").exists()
    written = json.loads((s.out(kp.NAME) / "summary.json").read_text())
    assert written["requests"]["fingerprint"] == summary["requests"]["fingerprint"]


@pytest.mark.usefixtures("patched")
def test_run_with_planned_answers_and_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _settings(tmp_path)
    cfg = kp.Config(bootstrap=20, boundary="2024-12")
    items = kp.build_items(s, cfg)
    plan: dict[str, tuple[str, float, float] | None] = {}
    for k, it in enumerate(items):
        right = k % 3 != 0
        top = it.gold if right else ("no" if it.gold == "yes" else "yes")
        plan[str(it.state["question"])] = (
            str(top),
            0.9 if right else 0.6,
            0.8 if right else 0.2,
        )
    plan[str(items[0].state["question"])] = None
    _live(monkeypatch, lambda: PlannedBackend(plan))
    summary = kp.run(s, cfg)
    assert summary["errors"] == {"RefusalError": 1}
    res = summary["results"]
    assert res["n"]["refused"] == 1
    assert res["n"]["refused_share"] == pytest.approx(1 / 24)
    assert res["error_auroc"]["1-p_max"]["auroc"] == pytest.approx(1.0)
    assert res["error_auroc"]["1-p_known"]["auroc"] == pytest.approx(1.0)
    assert res["post_gap_vs_news"] == "not available"
    assert summary["boundary"]["key"] == "given"


@pytest.mark.usefixtures("patched")
def test_offline_run_without_cache_has_no_results(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    summary = kp.run(s, kp.Config())
    assert "results" not in summary
    assert summary["complete_items"] == 0
    assert (s.out(kp.NAME) / "summary.json").exists()


# --- analysis edge cases ----------------------------------------------------


def _rows(months: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "month": m,
            "category": "Politics",
            "gold": "yes",
            "top": "yes",
            "dist": {"yes": 0.7, "no": 0.3},
            "p_max": 0.7,
            "correct": i % 2 == 0,
            "p_known": 0.5,
        }
        for i, m in enumerate(months)
    ]


def test_analyse_with_one_period_only() -> None:
    cfg = kp.Config(bootstrap=10)
    res = kp.analyse(_rows(["2025-01", "2025-02"] * 3), cfg, "2026-04", 6)
    assert res["by_period"]["post"]["n"] == 0
    assert res["by_period"]["post"]["gap"] == {"mean": None, "ci95": None}
    assert res["by_period"]["post_minus_pre"] == "not available"
    assert res["post_gap_vs_news"] == "not available"
    assert res["by_period"]["pre"]["gap"]["mean"] == pytest.approx(0.2)


def test_post_gap_vs_news_without_matching_news() -> None:
    post = pd.DataFrame({"month": ["2025-01"], "gap": [0.1]})
    news = pd.DataFrame(
        {"set": ["oracle_tf"], "month": ["2024-01"], "p_max": [0.9], "correct": [True]}
    )
    rng = kp._rng(0, "post_gap_vs_news")
    assert kp.post_gap_vs_news(post, news, "2024-11", 5, (3, 6), rng) == (
        "not available"
    )


def test_news_rows(tmp_path: Path) -> None:
    assert kp.news_rows(kp.Config()) is None
    with pytest.raises(FileNotFoundError):
        kp.news_rows(kp.Config(news_reference_dir=str(tmp_path / "missing")))
    rows = kp.news_rows(kp.Config(news_reference_dir=str(_news_dir(tmp_path))))
    assert rows is not None
    assert len(rows) == 13


def test_load_kalshibench_reads_the_pinned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "train.parquet"
    market_table().drop(columns="market_probability").to_parquet(path)
    calls: list[tuple[str, str]] = []

    def fake_file(repo: str, filename: str, _d: Path) -> Path:
        calls.append((repo, filename))
        return path

    monkeypatch.setattr(loaders, "hf_file", fake_file)
    df = loaders.load_kalshibench(tmp_path)
    assert len(df) == 27
    assert calls == [
        ("2084Collective/kalshibench-v2", "data/train-00000-of-00001.parquet")
    ]
    assert "2084Collective/kalshibench-v2" in loaders.REVISIONS


def test_post_minus_pre_events_resamples_events() -> None:
    import numpy as np
    import pandas as pd

    from beyond_answer_confidence.experiments import kalshi_panel as kp

    def frame(n_pre: int, n_post: int) -> pd.DataFrame:
        rows = [
            {
                "event": f"E{e}",
                "post": e >= n_pre,
                **dict.fromkeys(kp.METRICS.values(), 0.4 if e >= n_pre else 0.8),
            }
            for e in range(n_pre + n_post)
            for _ in range(2)
        ]
        return pd.DataFrame(rows)

    df = frame(20, 20)
    out = kp.post_minus_pre_events(df, 200, np.random.default_rng(0))
    assert isinstance(out, dict)
    assert out["n_events"] == 40
    first = next(iter(kp.METRICS))
    assert out[first]["diff"] == pytest.approx(-0.4)
    assert out[first]["ci95"][0] == pytest.approx(-0.4)
    # one pre-boundary event: some resamples miss a period and are skipped
    sparse = kp.post_minus_pre_events(frame(1, 3), 50, np.random.default_rng(1))
    assert isinstance(sparse, dict)
    assert sparse[first]["diff"] == pytest.approx(-0.4)
    only_post = df.assign(post=True)
    assert (
        kp.post_minus_pre_events(only_post, 10, np.random.default_rng(0))
        == "not available"
    )
