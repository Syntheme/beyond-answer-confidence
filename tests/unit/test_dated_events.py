import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.backends.base import RawAnswer, Request
from beyond_answer_confidence.experiments import dated_events as dx
from beyond_answer_confidence.experiments.registry import load
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.tasks import dated_events as de
from beyond_answer_confidence.tasks.multiple_choice import KNOWN_QUESTION
from beyond_answer_confidence.tasks.news import NEWS_KNOWN_QUESTION
from beyond_answer_confidence.tasks.schema import item_tasks
from beyond_answer_confidence.tasks.settledness import MONTHS
from beyond_answer_confidence.tasks.synthetic import SETTLED_QUESTION

SMALL = dx.Config(events=12, replicates=1, bootstrap=50)
"""A small, fast configuration."""

DATE = re.compile(r" on \d{1,2} [A-Z][a-z]+ \d{4}")


# --- months ---------------------------------------------------------------------


def test_month_grid_and_index() -> None:
    grid = de.month_grid("2020-01", "2026-10")
    assert len(grid) == 82
    assert (grid[0], grid[11], grid[-1]) == ("2020-01", "2020-12", "2026-10")
    assert de.month_index("2024-11", "2024-11") == 0
    assert de.month_index("2024-10", "2024-11") == -1
    assert de.month_index("2026-01-15", "2025-12") == 1
    with pytest.raises(ValueError, match="precedes"):
        de.month_grid("2021-01", "2020-12")


def test_stratified_months_cover_the_grid_evenly() -> None:
    grid = de.month_grid("2020-01", "2026-10")
    months = de.stratified_months(grid, 120, 12, seed=0)
    parts = np.array_split(np.arange(82), 12)
    for ms in months:
        idx = [grid.index(m) for m in ms]
        assert idx == sorted(idx)
        assert [i in part for i, part in zip(idx, parts, strict=True)] == [True] * 12
    counts = Counter(m for ms in months for m in ms)
    assert set(counts) == set(grid)
    for part in parts:
        c = [counts[grid[i]] for i in part]
        assert max(c) - min(c) <= 1
    assert de.stratified_months(grid, 120, 12, seed=0) == months
    assert de.stratified_months(grid, 120, 12, seed=1) != months
    with pytest.raises(ValueError, match="strata"):
        de.stratified_months(grid[:5], 3, 6)


def test_ordinals() -> None:
    assert [de._ordinal(n) for n in (2, 3, 4, 11, 12, 13, 21, 22, 23, 40)] == [
        "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "40th",
    ]  # fmt: skip


# --- events and items -----------------------------------------------------------


def _events(n: int = 120, seed: int = 0) -> list[de.Event]:
    grid = de.month_grid("2020-01", "2026-10")
    return de.make_events(n, de.stratified_months(grid, n, 12, seed), seed)


def test_events_use_realistic_listed_names_without_repeats() -> None:
    events = _events()
    assert len({(e.etype.name, e.region) for e in events}) == len(events)
    for ev in events:
        assert len(set(ev.contenders)) == 4
        assert ev.target in ev.contenders
        assert ev.region in de.REGIONS
        assert ev.venue in de.TOWNS
        assert ev.ordinal in {"", *(de._ordinal(n) for n in range(2, 41))}
        assert not re.search(r"\d", ev.name.replace(ev.ordinal, ""))
        assert len(ev.months) == len(ev.days) == 12
        assert all(1 <= d <= 28 for d in ev.days)
        for c in ev.contenders:
            assert c not in de.FAMOUS_NAMES
            first, last = c.split(" ", 1)
            if ev.etype.contenders == "person":
                assert first in de.FIRST_NAMES
                assert last in de.SURNAMES
            else:
                town, suffix = c.rsplit(" ", 1)
                assert town in de.TOWNS
                assert suffix in de.CLUB_SUFFIXES
        if ev.etype.contenders == "person":
            assert len({c.split()[-1] for c in ev.contenders}) == 4
    assert {bool(e.ordinal) for e in events} == {True, False}
    assert {e.etype.contenders for e in events} == {"person", "club"}
    assert _events() == events
    assert _events(seed=1) != events
    with pytest.raises(ValueError, match="pairs"):
        de.make_events(len(de.EVENT_TYPES) * len(de.REGIONS) + 1, [], 0)


def test_famous_names_are_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    import random

    first = de._contenders("person", random.Random(5))  # noqa: S311
    monkeypatch.setattr(de, "FAMOUS_NAMES", frozenset({first[0]}))
    again = de._contenders("person", random.Random(5))  # noqa: S311
    assert first[0] not in again


def test_items_differ_only_in_the_date() -> None:
    items = de.dated_items()
    assert len(items) == 120 * 13 * 2
    assert len({it.unit for it in items}) == len(items)
    by_event: dict[tuple[int, str], list[Any]] = {}
    for it in items:
        by_event.setdefault((it.info["event"], it.info["format"]), []).append(it)
    for (_, fmt), group in by_event.items():
        assert len(group) == 13
        assert sum(not it.info["dated"] for it in group) == 1
        assert len({it.state["question"] for it in group}) == 1
        assert len({it.options for it in group}) == 1
        undated = [DATE.sub("", f) for f in group[-1].state["facts"]]
        for it in group:
            facts = list(it.state["facts"])
            assert facts[0] == de.TODAY == "Today's date is 1 December 2026."
            assert [DATE.sub("", f) for f in facts] == undated
            if it.info["dated"]:
                m = DATE.search(facts[1])
                assert m is not None
                assert de.date_phrase(it.info["month"], it.info["day"]) in m.group()
                assert it.info["month"] <= "2026-10" < "2026-12"
            else:
                assert DATE.search(facts[1]) is None
                assert it.info["month"] is None
        if fmt == "choice":
            assert group[0].nouls == {
                "known": KNOWN_QUESTION,
                "settled": SETTLED_QUESTION,
            }
            assert group[0].state["question"].startswith("Who won the ")
        else:
            assert group[0].options == ("yes", "no")
            assert group[0].nouls == {
                "known": NEWS_KNOWN_QUESTION,
                "settled": SETTLED_QUESTION,
            }
            target = group[0].info["target"]
            assert group[0].state["question"].startswith(f"Did {target} win the ")
    assert all(it.gold is None for it in items)


def test_fingerprint_is_order_free_and_tracks_replicates() -> None:
    items = de.dated_items(events=4)
    tasks = item_tasks(items, 2)
    fp = de.request_fingerprint(tasks)
    assert de.request_fingerprint(list(reversed(tasks))) == fp
    assert de.request_fingerprint(item_tasks(items, 1)) != fp
    counts = dx.request_counts(dx.Config(events=4))
    assert counts == {"events": 4, "items": 104, "requests": 208, "fingerprint": fp}
    assert len(dx.requests(Settings(), dx.Config(events=4))) == 208


# --- boundaries -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "key"),
    [
        ("jev-latest", "jev"),
        ("typesafe/jev-1.13", "jev"),
        ("gemini-decision-1", "gemini"),
        ("gpt-6-luna", "luna"),
        ("openai-x", "luna"),
        ("perplexity/pplx-decider-flash-v1:free", "pplx_flash"),
        ("perplexity/pplx-decider-v1.3:free", "pplx"),
        ("cloudflare/clef-flash@deepinfra", "clef"),
    ],
)
def test_model_family(model: str, key: str) -> None:
    assert dx.model_family(model) == key


def test_resolve_boundary() -> None:
    cfg = dx.Config()
    assert dx.resolve_boundary(cfg, "gpt-6-luna") == ("luna", "2026-04")
    assert dx.resolve_boundary(dx.Config(boundary="pplx"), "x") == ("pplx", "2025-07")
    assert dx.resolve_boundary(dx.Config(boundary="2023-05"), "x") == (
        "given",
        "2023-05",
    )
    with pytest.raises(ValueError, match="unknown boundary"):
        dx.resolve_boundary(dx.Config(boundary="nope"), "x")
    with pytest.raises(ValueError, match="no boundary known"):
        dx.resolve_boundary(cfg, "mystery-model")


# --- a planted backend ----------------------------------------------------------

BOUNDARY = "2024-11"
"""Boundary of ``jev-latest`` (the default model)."""


def _month_of(request: Request) -> str | None:
    m = DATE.search(str(request.state["facts"][1]))
    if m is None:
        return None
    _day, month, year = m.group().split()[1:]
    return f"{year}-{MONTHS.index(month) + 1:02d}"


def plan(request: Request) -> tuple[float, float, float]:
    """(top probability, P(known), P(settled)) planted per version."""
    month = _month_of(request)
    if month is None:
        return 0.5, 0.5, 0.9
    pre = month < BOUNDARY
    return (0.7, 0.8, 0.9) if pre else (0.4, 0.2, 0.3)


class PlantedBackend:
    """Answers per :func:`plan`; refuses requests whose question is in ``refuse``."""

    def __init__(self, refuse: set[str]) -> None:
        self.refuse = refuse

    async def __aenter__(self) -> "PlantedBackend":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def answer(self, request: Request, model: str) -> RawAnswer:
        codes = list(request.questions["answer"]["criteria"])
        answers: dict[str, Any]
        if str(request.state["facts"][1]) in self.refuse:
            answers = {
                "answer": {"type": "refusal", "question_type": "choice",
                           "options": codes},
                "known": {"type": "refusal", "question_type": "noul", "options": []},
                "settled": {"type": "refusal", "question_type": "noul",
                            "options": []},
            }  # fmt: skip
        else:
            top, known, settled = plan(request)
            if codes == ["yes", "no"]:
                probs = {"yes": 1 - top, "no": top}
            else:
                rest = (1 - top) / (len(codes) - 1)
                probs = {c: top if i == 0 else rest for i, c in enumerate(codes)}
            answers = {
                "answer": {"type": "choice", "choice": codes[0],
                           "probabilities": probs},
                "known": {"type": "noul", "noul": known},
                "settled": {"type": "noul", "noul": settled},
            }  # fmt: skip
        return RawAnswer(
            {
                "model": model,
                "usage": {"input_tokens": 10, "output_tokens": 0},
                "answers": answers,
            }
        )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "out",
        max_input_tokens=10**9,
        concurrency=4,
    )


def _news(tmp_path: Path) -> Path:
    rows = [
        {"set": "oracle_tf", "month": f"2023-{m:02d}", "p_known": 0.9}
        for m in range(1, 13)
        for _ in range(3)
    ]
    rows += [{"set": "oracle_tf", "month": "2025-01", "p_known": 0.1}]
    rows += [{"set": "oracle_mc", "month": "2023-01", "p_known": 0.0}]
    path = tmp_path / "ref" / "knowledge_boundary" / "rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path / "ref"


def test_run_offline_without_cache_skips_analysis(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    summary = dx.run(s, SMALL)
    assert "results" not in summary
    assert summary["complete_items"] == 0
    assert summary["boundary"] == {"key": "jev", "first_post_month": BOUNDARY}
    assert summary["requests"]["n"] == 12 * 26
    assert (s.out(dx.NAME) / "summary.json").exists()


def test_run_with_planted_backend_refusal_and_news(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = dx.build_items(SMALL)
    refused = next(it for it in items if it.info["dated"])
    refuse = {str(refused.state["facts"][1])}
    monkeypatch.setattr(dx, "backend_for", lambda _s: lambda: PlantedBackend(refuse))
    s = _settings(tmp_path)
    cfg = dx.Config(
        events=12, replicates=1, bootstrap=50, news_reference_dir=str(_news(tmp_path))
    )
    summary = dx.run(s, cfg)
    assert summary["errors"] == {"RefusalError": 2}
    assert summary["complete_items"] == len(items) - 2
    res = summary["results"]
    assert res["boundary"] == BOUNDARY
    assert res["n"]["refused_share"]["choice"] == pytest.approx(1 / (12 * 13))
    step = res["primary_step"]
    assert step["p_known"]["diff"] == pytest.approx(-0.6)
    assert step["p_known"]["n_events"] == 12
    assert step["p_known"]["ci95"][1] < 0
    assert step["p_max"]["diff"] == pytest.approx(-0.3)
    sec = res["secondary"]
    assert sec["step_yes_no"]["p_no"]["diff"] == pytest.approx(-0.3)
    assert sec["step_yes_no"]["p_known"]["diff"] == pytest.approx(-0.6)
    news = res["primary_made_up_vs_news"]["result"]
    assert news["news_mean"] == pytest.approx(0.9)
    assert news["made_up_mean"] == pytest.approx(0.8)
    assert news["diff"] == pytest.approx(-0.1)
    assert news["n_news"] == 36
    assert news["news_months"] == 12
    for f in ("choice", "yes_no"):
        cp = sec["change_point"][f]
        assert cp["first_post_month"] == BOUNDARY
        assert cp["months_from_boundary"] == 0
        tr = sec["trend_vs_step"][f]
        assert tr["detrended_step"]["estimate"] == pytest.approx(-0.6, abs=1e-6)
        assert tr["raw_step"]["estimate"] == pytest.approx(-0.6)
        assert tr["slope_per_month"]["estimate"] < 0
        undated = sec["no_date"][f]
        assert undated["minus_pre"]["mean"] == pytest.approx(-0.3)
        assert undated["minus_post"]["mean"] == pytest.approx(0.3)
        st = sec["settled"][f]
        assert st["pre"]["mean"] == pytest.approx(0.9)
        assert st["post"]["share_below_0.5"] == 1.0
        desc = res["descriptive"][f]
        assert desc["no_date"]["p_known"] == pytest.approx(0.5)
        assert desc["by_relative_month"]["0"]["p_known"] == pytest.approx(0.2)
        assert desc["by_month"]["2020-01"]["p_known"] == pytest.approx(0.8)
    assert sec["p_max_vs_chance"]["mean"] > 0.25
    assert res["descriptive"]["choice"]["share_first_listed"] == 1.0
    assert res["descriptive"]["yes_no"]["share_first_listed"] is None
    assert (s.out(dx.NAME) / "rows.jsonl").exists()


def test_news_rows_missing_and_unavailable(tmp_path: Path) -> None:
    assert dx.news_rows(dx.Config()) is None
    with pytest.raises(FileNotFoundError):
        dx.news_rows(dx.Config(news_reference_dir=str(tmp_path)))
    rng = np.random.default_rng(0)
    made_up = pd.DataFrame({"event": [0, 1], "p_known": [0.5, 0.6]})
    late = pd.DataFrame({"set": ["oracle_tf"], "month": ["2026-01"], "p_known": [1.0]})
    assert dx.made_up_vs_news(made_up, None, BOUNDARY, 5, 6, rng) == "not available"
    assert dx.made_up_vs_news(made_up, late, BOUNDARY, 5, 6, rng) == "not available"


def test_degenerate_inputs_are_reported_not_raised() -> None:
    rng = np.random.default_rng(0)
    pre_only = pd.DataFrame(
        {
            "event": [0, 0, 1],
            "post": [False, False, False],
            "p_known": [0.1, 0.2, 0.3],
            "month": ["2020-01", "2020-02", "2020-03"],
            "rel": [-50, -49, -48],
            "t": [0, 1, 2],
            "dated": [True, True, True],
        }
    )
    assert dx.paired_step(pre_only, "p_known", 5, rng)["n_events"] == 0
    assert dx.trend_vs_step(pre_only, 1, 5, rng)["available"] is False
    cp = dx.reselected_change_point(pre_only, BOUNDARY, 3)
    assert cp == {"available": False, "months": 3}
    undated = dx.no_date_contrast(pre_only, 5, rng)
    assert undated["mean_no_date"] is None
    assert undated["minus_pre"]["n_events"] == 0
    st = dx.settled_summary(pre_only.assign(p_settled=0.2))
    assert st["no_date"]["mean"] is None
    assert st["pre"]["share_below_0.5"] == 1.0


def test_registered() -> None:
    assert load("dated_events") is dx.EXPERIMENT
    assert dx.EXPERIMENT.config_type is dx.Config
