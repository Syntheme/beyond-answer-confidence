import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.analyses import refusal_signal as rs
from beyond_answer_confidence.backends.base import Request
from beyond_answer_confidence.backends.cache import request_key
from beyond_answer_confidence.experiments.base import Experiment, write_jsonl
from beyond_answer_confidence.metrics.ranking import aurc, auroc, selective_at
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.tasks.schema import Item, Task, item_tasks

MODEL = "toy-model"
REFUSAL = {"type": "refusal", "question_type": "choice", "options": ["A", "B"]}
NOUL_REFUSAL = {"type": "refusal", "question_type": "noul", "options": []}
CHOICE = {"type": "choice", "probabilities": {"A": 0.7, "B": 0.3}}


def _entry(req: Request, answers: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": request_key(MODEL, req.state, req.questions, req.replicate),
        "response": {"model": MODEL, "answers": answers},
    }


def _write_cache(path: Path, entries: list[dict[str, Any]], extra: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in entries)
        f.write(extra)


# --- lookup ------------------------------------------------------------------------


def test_cached_refusals_reads_keys_names_and_skips_bad_lines(tmp_path: Path) -> None:
    cache = tmp_path / "c.jsonl"
    entries = [
        {"key": "k1", "response": {"answers": {"answer": REFUSAL, "known": CHOICE}}},
        {"key": "k2", "response": {"answers": {"answer": CHOICE}}},
        {"key": "k3", "response": {"answers": {"known": NOUL_REFUSAL}}},
        {"key": "k3", "response": {"answers": {"known": {"type": "noul", "noul": 1}}}},
    ]
    _write_cache(cache, entries, extra='not json\n{"key": 1}\n')
    keys, refused = rs.cached_refusals(cache)
    assert keys == {"k1", "k2", "k3"}
    assert refused == {"k1": ["answer"]}  # k3's later answer replaces its refusal


def _items() -> list[Item]:
    return [
        Item(unit=u, state={"q": u}, options=("A", "B"), gold="A", nouls={"known": "?"})
        for u in ("u_ans", "u_known", "u_ok", "u_uncached")
    ]


def test_unit_refusals_flags_kinds_and_partial_replicates(tmp_path: Path) -> None:
    tasks = item_tasks(_items(), 2)
    by = {(t.unit, t.request.replicate): t.request for t in tasks}
    entries = [
        _entry(by[("u_ans", 0)], {"answer": REFUSAL, "known": CHOICE}),
        _entry(by[("u_ans", 1)], {"answer": CHOICE, "known": CHOICE}),
        _entry(by[("u_known", 0)], {"answer": CHOICE, "known": NOUL_REFUSAL}),
        _entry(by[("u_known", 1)], {"answer": CHOICE, "known": NOUL_REFUSAL}),
        _entry(by[("u_ok", 0)], {"answer": CHOICE}),
        _entry(by[("u_ok", 1)], {"answer": CHOICE}),
    ]
    cache = tmp_path / "c.jsonl"
    _write_cache(cache, entries)
    table, lookup = rs.unit_refusals(tasks, MODEL, cache)
    assert list(table.loc["u_ans", list(rs.KINDS)]) == [
        True,
        True,
        False,
    ]
    assert list(table.loc["u_known", list(rs.KINDS)]) == [
        True,
        False,
        True,
    ]
    assert not table.loc["u_ok", "any"]
    assert table.loc["u_uncached", "cached"] == 0
    assert lookup["requests"] == 8
    assert lookup["cached_requests"] == 6
    assert lookup["refused_requests"] == 3
    assert lookup["refused_units"] == {"any": 2, "answer": 1, "other": 1}
    assert lookup["refused_questions"] == {"known": 2, "answer": 1}
    assert lookup["units_refused_in_some_replicates_only"] == 1
    # A missing cache: nothing cached, nothing refused.
    _, none = rs.unit_refusals(tasks, MODEL, tmp_path / "missing.jsonl")
    assert none["cache_found"] is False
    assert none["refused_requests"] == 0


def test_experiment_config_and_tasks_follow_the_saved_summary(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path / "d", output_dir=tmp_path / "o", model=MODEL)
    out = s.out("synthetic_worlds")
    out.mkdir(parents=True)
    cfg = {"scenarios": 2, "alone_scenarios": 1, "replicates": 1, "unknown": 5}
    (out / "summary.json").write_text(json.dumps({"config": cfg}))
    tasks, cache = rs.experiment_tasks(s, "synthetic_worlds")
    assert len(tasks) == 2 * 12 + 1 * 2
    assert cache == tmp_path / "d" / "cache" / "synthetic_worlds.jsonl"


def test_experiment_config_converts_lists_and_defaults(tmp_path: Path) -> None:
    @dataclass(frozen=True)
    class Cfg:
        sizes: tuple[int, ...] = (1,)
        seed: int = 0

    exp = Experiment("toy", "", Cfg, lambda s, c: [], lambda s, c: {})
    s = Settings(output_dir=tmp_path)
    assert rs.experiment_config(exp, s) == Cfg()
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "summary.json").write_text(
        json.dumps({"config": {"sizes": [2, 3]}})
    )
    assert rs.experiment_config(exp, s) == Cfg(sizes=(2, 3))


def test_with_units_attach_and_cross_check() -> None:
    sw = pd.DataFrame(
        {"scenario": [0, 0], "cell": ["D0", "D0"], "alone": [False, True]}
    )
    assert rs.with_units("synthetic_worlds", sw)["unit"].tolist() == [
        "0:D0",
        "0:D0:alone",
    ]
    other = pd.DataFrame({"unit": ["a"]})
    assert rs.with_units("knowledge_boundary", other) is other
    table = pd.DataFrame(
        {"refused_requests": [3], "any": [True], "answer": [True], "other": [False]},
        index=["a"],
    )
    rows = rs.attach(
        pd.DataFrame({"unit": ["a", "b", "c", "d"], "p_max": [0.25, 0.9, 0.8, 0.7]}),
        table,
    )
    assert rows["any"].tolist() == [True, False, False, False]
    assert rows["refused_requests"].tolist() == [3, 0, 0, 0]
    exclude = pd.DataFrame({"unit": ["b", "d", "z"], "p_max": [0.9, 0.6, 0.5]})
    res = rs.cross_check(rows, exclude)
    assert res["refused_and_missing"] == 1
    assert res["missing_only"] == 1  # "c" missing without a refusal
    assert res["neither"] == 2
    assert res["agreement"] == pytest.approx(0.75)
    assert res["units_only_in_exclude_rows"] == 1
    assert res["max_abs_p_max_difference_on_shared_units"] == pytest.approx(0.1)


# --- fast statistics ---------------------------------------------------------------


def test_grouped_auroc_matches_rank_auroc() -> None:
    rng = np.random.default_rng(1)
    score = rng.integers(0, 7, 300).astype(float)
    y = rng.random(300) < 0.4
    codes, n = rs._codes(score)
    assert rs.grouped_auroc(codes, y, n) == pytest.approx(auroc(score, y))
    assert np.isnan(rs.grouped_auroc(codes, np.ones(300, bool), n))


def test_curve_stats_match_ranking_metrics() -> None:
    rng = np.random.default_rng(2)
    tied = np.round(rng.random(200), 1)
    ok = rng.random(200) < 0.6
    risk, _ = rs.curve_stats(tied, ok, [0.5])
    assert risk == pytest.approx(aurc(tied, ok, ties="average"))
    distinct = rng.random(200)
    _, accs = rs.curve_stats(distinct, ok, [0.5, 0.8, 0.0])
    assert accs[0] == pytest.approx(
        selective_at(distinct, ok, 0.5)["selective_accuracy"]
    )
    assert accs[1] == pytest.approx(
        selective_at(distinct, ok, 0.8)["selective_accuracy"]
    )
    assert accs[2] is None
    empty_risk, empty_acc = rs.curve_stats(np.array([]), np.array([], bool), [0.5])
    assert np.isnan(empty_risk)
    assert empty_acc == [None]
    assert len(rs.tie_averaged_correct(np.array([]), np.array([], bool))) == 0


def test_flag_first_is_exact_and_lexicographic() -> None:
    p = np.array([0.55, 0.549999999999999, 0.25, 0.9])
    flag = np.array([False, False, True, False])
    s = rs.flag_first(flag, p)
    assert np.argmax(s) == 2
    assert s[0] > s[1]  # the float near-tie survives
    assert list(np.argsort(-s[~flag])) == [2, 0, 1]


# --- block 1 -----------------------------------------------------------------------


def _items_frame(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n) < n // 2
    refused = y & (rng.random(n) < 0.6) | (~y & (rng.random(n) < 0.1))
    p = np.where(refused, 0.25, np.where(y, rng.uniform(0.3, 0.9, n), 0.9))
    frame = pd.DataFrame(
        {"p_max": p, "any": refused, "answer": refused, "other": np.zeros(n, bool)}
    )
    return frame, y


def test_contrast_refusal_auroc_is_balanced_accuracy() -> None:
    frame, y = _items_frame()
    clusters = np.arange(len(y)) // 4
    res = rs.contrast(frame, y, clusters, ["any"], 50, np.random.default_rng(0))
    r = res["any"]
    assert r["auroc_refusal"] == pytest.approx(0.5 * (r["tpr"] + r["tnr"]))
    assert res["refusal_rate"]["any"]["unknowable"] == pytest.approx(r["tpr"])
    assert res["refusal_rate"]["other"]["unknowable"] == 0.0
    assert r["auroc_combined"] >= r["auroc_refusal"]
    assert r["ci95"]["refusal"][0] <= r["auroc_refusal"] <= r["ci95"]["refusal"][1]
    assert res["clusters"] == 50
    assert "answer" not in res


def test_contrast_without_refusals_or_one_class() -> None:
    frame, y = _items_frame()
    frame["any"] = False
    res = rs.contrast(
        frame, y, np.arange(len(y)), ["any"], 20, np.random.default_rng(0)
    )
    assert res["any"]["auroc_refusal"] == 0.5
    assert res["any"]["auroc_combined"] == pytest.approx(res["any"]["auroc_1-p_max"])
    assert res["any"]["ci95"]["combined_minus_1-p_max"] == [0.0, 0.0]
    one = rs.contrast(
        frame,
        np.ones(len(y), bool),
        np.arange(len(y)),
        ["any"],
        5,
        np.random.default_rng(0),
    )
    assert "any" not in one
    assert one["refusal_rate"]["any"]["knowable"] is None


# --- block 2 -----------------------------------------------------------------------


def test_selective_refusals_first_and_leave_out() -> None:
    rng = np.random.default_rng(3)
    n = 400
    refused = rng.random(n) < 0.2
    p = np.where(refused, 0.25, rng.uniform(0.3, 1, n))
    ok = np.where(refused, rng.random(n) < 0.25, rng.random(n) < p)
    res = rs.selective(
        ok, p, refused, np.arange(n) // 5, (0.5, 0.8), 30, np.random.default_rng(0)
    )
    assert res["refusal_coverage"] == pytest.approx(1 - refused.mean())
    at_r = res["selective_accuracy"]["refusal_coverage"]["refusals_then_p_max"]
    assert at_r == pytest.approx(ok[~refused].mean())
    assert res["leave_refused_out"]["accuracy"] == pytest.approx(at_r)
    assert res["leave_refused_out"]["n"] == int((~refused).sum())
    assert res["aurc"]["p_max"] == pytest.approx(
        res["aurc"]["check_ranking_aurc_p_max"]
    )
    assert set(res["difference_ci95"]) == {
        "aurc",
        "refusal_coverage",
        "coverage_0.5",
        "coverage_0.8",
    }


def test_selective_without_refusals_has_zero_differences() -> None:
    rng = np.random.default_rng(4)
    p = np.round(rng.uniform(0.3, 1, 300), 2)
    ok = rng.random(300) < p
    res = rs.selective(
        ok, p, np.zeros(300, bool), np.arange(300), (0.5,), 20, np.random.default_rng(0)
    )
    assert res["difference_refusals_minus_p_max"]["aurc"] == 0.0
    assert res["difference_ci95"]["coverage_0.5"] == [0.0, 0.0]
    assert res["refusal_coverage"] == 1.0


# --- block 3 -----------------------------------------------------------------------


def test_best_threshold_and_utilities() -> None:
    p = np.array([0.9, 0.8, 0.8, 0.6, 0.3])
    ok = np.array([True, True, False, False, False])
    best = rs.best_threshold(p, ok, np.ones(5, bool), cost=1.0)
    # Cutting inside the 0.8 tie is not allowed: best is answering 0.9 only
    # (utility 1) or down to 0.8 (1 + 1 - 1 = 1); the first maximum wins.
    assert best == {"utility": pytest.approx(0.2), "threshold": 0.9, "coverage": 0.2}
    none = rs.best_threshold(p, np.zeros(5, bool), np.ones(5, bool), cost=1.0)
    assert none == {"utility": 0.0, "threshold": None, "coverage": 0.0}
    refused = np.array([False, False, False, False, True])
    extra = {"option": (np.array([True, False, False, False, False]), ok)}
    u = rs.utilities(p, ok, refused, (1.0, 4.0), extra)
    assert u["1"]["answer_all"] == pytest.approx((2 - 3) / 5)
    assert u["1"]["refusals_only"] == pytest.approx((2 - 2) / 5)
    assert u["4"]["option"] == pytest.approx(0.2)
    assert u["4"]["refusals_plus_p_max_threshold"]["threshold"] == 0.9


def test_follow_up_pairs_treats_refused_option_answers_as_abstaining() -> None:
    follow = pd.DataFrame(
        {
            "unit": [
                "cutoff:base:q1",
                "cutoff:unknown:q1",
                "cutoff:base:q2",
                "cutoff:unknown:q2",
                "cutoff:base:q3",
                "odds:noul:0",
            ],
            "cond": ["base", "unknown", "base", "unknown", "base", None],
            "gold": ["yes", "yes", "no", "no", "yes", None],
            "top": ["yes", "yes", "yes", "unknown", "yes", None],
            "p_max": [0.8, 0.6, 0.7, 0.5, 0.9, None],
            "dist": [
                {},
                {"yes": 0.6, "no": 0.1, "unknown": 0.3},
                {},
                {"yes": 0.2, "no": 0.3, "unknown": 0.5},
                {},
                None,
            ],
            "any": [True, True, False, False, False, False],
            "answer": [False, True, False, False, False, False],
            "other": [True, False, False, False, False, False],
        }
    )
    pairs = rs.follow_up_pairs(follow)
    assert list(pairs.index) == ["q1", "q2"]
    assert pairs["option_answered"].tolist() == [False, False]
    assert pairs["option_correct"].tolist() == [True, True]
    assert pairs["correct"].tolist() == [True, False]
    assert pairs["any"].tolist() == [True, False]


# --- run ---------------------------------------------------------------------------


def _months() -> list[str]:
    return [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]


def _rows(rng: np.random.Generator) -> dict[str, list[dict[str, Any]]]:
    months = _months()
    kb: list[dict[str, Any]] = [
        {
            "unit": f"popqa:{i}",
            "set": "popqa",
            "prop": f"r{i % 4}",
            "s_pop": int(rng.integers(1, 1000)),
            "correct": bool(rng.random() < 0.7),
            "p_max": float(rng.uniform(0.3, 1)),
        }
        for i in range(100)
    ]
    kb += [
        {
            "unit": f"fab:{i}",
            "set": "fabricated",
            "prop": f"r{i % 4}",
            "correct": None,
            "p_max": float(rng.uniform(0.25, 0.8)),
        }
        for i in range(40)
    ]
    for s in ("oracle_tf", "oracle_mc"):
        for i, m in enumerate(months * 3):
            kb.append(
                {
                    "unit": f"{s}:{i}",
                    "set": s,
                    "month": m,
                    "correct": bool(rng.random() < 0.6),
                    "p_max": float(rng.uniform(0.5, 1)),
                }
            )
    sw = [
        {
            "scenario": sc,
            "cell": c,
            "alone": False,
            "profile": "uniform" if sc % 2 else "skewed",
            "p_max": 1.0 if c == "D3" else float(rng.uniform(0.25, 0.7)),
        }
        for sc in range(10)
        for c in ("D0", "D3", "SFp", "US")
    ] + [
        {"scenario": 0, "cell": "D0", "alone": True, "profile": "skewed", "p_max": 0.3}
    ]
    sc_rows = [
        {
            "unit": f"masked:oracle_tf:{i}",
            "part": "masked",
            "month": m,
            "p_max": float(rng.uniform(0.5, 1)),
            "correct": True,
        }
        for i, m in enumerate(months * 2)
    ] + [{"unit": "negated:x", "part": "negated", "p_wrong": 0.1}]
    fu: list[dict[str, Any]] = []
    for i, m in enumerate(months * 2):
        gold = "yes" if i % 2 else "no"
        fu.append(
            {
                "unit": f"cutoff:base:oracle_tf:{i}",
                "cond": "base",
                "month": m,
                "gold": gold,
                "top": "yes",
                "p_max": float(rng.uniform(0.5, 1)),
                "dist": {"yes": 0.7, "no": 0.3},
            }
        )
        top = "unknown" if i % 3 == 0 else "yes"
        fu.append(
            {
                "unit": f"cutoff:unknown:oracle_tf:{i}",
                "cond": "unknown",
                "month": m,
                "gold": gold,
                "top": top,
                "p_max": 0.6,
                "dist": {"yes": 0.6, "no": 0.1, "unknown": 0.3},
            }
        )
    inf = [
        {
            "unit": f"tense:e{e}:{st}",
            "cond": "tense",
            "status": st,
            "event": f"e{e}",
            "p_max": float(rng.uniform(0.25, 0.8)),
        }
        for e in range(10)
        for st in ("past", "future")
    ]
    return {
        "knowledge_boundary": kb,
        "synthetic_worlds": sw,
        "shortcut_controls": sc_rows,
        "follow_up_questions": fu,
        "inferred_settledness": inf,
    }


def _unit_of(name: str, r: dict[str, Any]) -> str:
    if name == "synthetic_worlds":
        return f"{r['scenario']}:{r['cell']}" + (":alone" if r["alone"] else "")
    return str(r["unit"])


def _refuse(name: str, r: dict[str, Any]) -> str | None:
    """Which question the toy model refuses for a row, if any."""
    if name == "knowledge_boundary" and r["unit"] in {"fab:0", "fab:1"}:
        return "answer"
    if (
        name == "synthetic_worlds"
        and r["cell"] == "D0"
        and r["scenario"] < 7
        and not r["alone"]
    ):
        return "answer"
    if name == "follow_up_questions" and r["unit"].endswith(":3"):
        return "known"
    return None


@pytest.fixture
def toy_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    rows = _rows(rng)
    uniform, exclude = tmp_path / "uniform", tmp_path / "exclude"
    tasks_by: dict[str, list[Task]] = {}
    for name, rs_rows in rows.items():
        write_jsonl(uniform / name / "rows.jsonl", rs_rows)
        kept, tasks, entries = [], [], []
        for r in rs_rows:
            unit = _unit_of(name, r)
            req = Request({"unit": unit}, {"answer": {}, "known": {}}, 0)
            tasks.append(Task(unit, req))
            q = _refuse(name, r)
            if q is None:
                kept.append(r)
                entries.append(_entry(req, {"answer": CHOICE}))
            else:
                entries.append(_entry(req, {q: REFUSAL}))
        write_jsonl(exclude / name / "rows.jsonl", kept)
        _write_cache(tmp_path / "data" / "cache" / f"{name}.jsonl", entries)
        tasks_by[name] = tasks

    def fake_tasks(settings: Settings, name: str) -> tuple[list[Task], Path]:
        return tasks_by[name], settings.cache_file(name)

    monkeypatch.setattr(rs, "experiment_tasks", fake_tasks)
    return {"tmp": tmp_path, "uniform": uniform, "exclude": exclude}


def test_run_writes_every_block(toy_run: dict[str, Any]) -> None:
    s = Settings(
        data_dir=toy_run["tmp"] / "data", output_dir=toy_run["uniform"], model=MODEL
    )
    cfg = rs.Config(bootstrap=20, leave_out_dir=str(toy_run["exclude"]))
    res = rs.run(s, cfg)
    saved = json.loads((toy_run["uniform"] / rs.NAME / "summary.json").read_text())
    assert saved["config"]["kinds"] == ["any", "answer"]
    assert res["lookup"]["knowledge_boundary"]["refused_units"]["answer"] == 2
    assert res["lookup"]["synthetic_worlds"]["refused_units"]["any"] == 7
    assert res["lookup"]["follow_up_questions"]["refused_units"]["other"] == 2
    assert res["lookup"]["total"]["refused_requests"] == 2 + 7 + 2
    assert all(c["agreement"] == 1.0 for c in res["cross_check"].values())
    sep = res["separation"]
    assert (
        sep["fixed_unknown_fact_vs_stated"]["refusal_rate"]["any"]["unknowable"] == 0.7
    )
    assert sep["future_event_equal_chances_vs_stated"]["n_unknowable"] == 5
    assert sep["synthetic_rates_by_cell"]["D0"]["answered"] == 3
    assert "D0:alone" in sep["synthetic_rates_by_cell"]
    assert sep["fabricated_vs_popqa"]["n_unknowable"] == 40
    assert sep["news_yes_no_after_vs_before"]["cutoff_month"] == "2024-11"
    assert "news_dates_removed_after_vs_before" in sep
    assert "rates_by_condition" in sep["made_up_event_future_vs_past"]
    rc = res["risk_coverage"]["popqa_and_fabricated"]
    assert rc["any"]["refused"] == 2
    assert rc["exclude_mode_rows"]["n"] == rc["any"]["leave_refused_out"]["n"]
    assert rc["exclude_mode_rows"]["aurc_p_max"] == pytest.approx(
        rc["any"]["leave_refused_out"]["aurc_p_max"]
    )
    ut = res["utility"]
    assert set(ut["news_follow_up_cutoff"]["any"]["1"]) >= {"not_known_option"}
    assert ut["news_follow_up_cutoff"]["option_coverage"] == pytest.approx(2 / 3)


def test_run_without_refusals_or_optional_rows(toy_run: dict[str, Any]) -> None:
    for name in ("shortcut_controls", "inferred_settledness"):
        (toy_run["uniform"] / name / "rows.jsonl").unlink()
    for cache in (toy_run["tmp"] / "data" / "cache").glob("*.jsonl"):
        cache.unlink()
    s = Settings(
        data_dir=toy_run["tmp"] / "data", output_dir=toy_run["uniform"], model=MODEL
    )
    res = rs.run(s, rs.Config(bootstrap=10, kinds=("answer",)))
    assert res["cross_check"] is None
    assert res["lookup"]["total"]["refused_requests"] == 0
    sep = res["separation"]
    assert sep["fabricated_vs_popqa"]["answer"]["auroc_refusal"] == 0.5
    assert "news_dates_removed_after_vs_before" not in sep
    assert "made_up_event_future_vs_past" not in sep
    rc = res["risk_coverage"]["news_yes_no"]["answer"]
    assert rc["difference_refusals_minus_p_max"]["aurc"] == 0.0
    ut = res["utility"]["popqa_and_fabricated"]["answer"]["2"]
    assert ut["refusals_only"] == ut["answer_all"]
    with pytest.raises(ValueError, match="unknown refusal kinds"):
        rs.run(s, rs.Config(kinds=("never",)))


def test_run_skips_follow_up_utility_without_rows(toy_run: dict[str, Any]) -> None:
    (toy_run["uniform"] / "follow_up_questions" / "rows.jsonl").unlink()
    (toy_run["uniform"] / "knowledge_boundary" / "rows.jsonl").unlink()
    s = Settings(
        data_dir=toy_run["tmp"] / "data", output_dir=toy_run["uniform"], model=MODEL
    )
    res = rs.run(s, rs.Config(bootstrap=5))
    assert res["utility"]["news_follow_up_cutoff"] is None
    assert res["risk_coverage"] == {}
    assert "fixed_unknown_fact_vs_stated" in res["separation"]
