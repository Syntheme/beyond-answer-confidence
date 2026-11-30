"""Is refusing to answer an ignorance signal?

Offline; reads saved rows and the request caches, makes no requests. Some
backends refuse questions; a refusal is cached as ``{"type": "refusal",
"question_type", "options"}`` (see
:func:`~beyond_answer_confidence.backends.base.parse_response`). Rows carry no
refusal flag, so refusals are recovered per unit by rebuilding each
experiment's requests (with the configuration saved in its
``summary.json``), hashing them with
:func:`~beyond_answer_confidence.backends.cache.request_key` and looking each
one up in the experiment's cache. A unit counts as refused for a *kind* if
any of its replicate requests refused:

- ``any``: any question (these units are the ones left out under
  ``--refusals exclude``);
- ``answer``: the choice question (the answer itself was withheld);
- ``other``: any other question (``known``, ``settled``, ...; the answer
  was given).

The main rows must be read with ``--refusals uniform`` (refused questions as
no preference), so every unit is present and refused units carry their
uniform-reading top probability. Units present in these rows but absent from
exclude-mode rows (``leave_out_dir``) give an independent cross-check of the
cache lookup; their agreement is reported.

Blocks, in order (one generator, drawn in this order):

0. **Lookup.** Requests, cached and refused requests and units per
   experiment, the refused question names, and the cross-check.
1. **Separation of unknowable from knowable items** (positive =
   unknowable). For each contrast: refusal rate per class and kind, AUROC of
   the refusal flag (equal to (TPR + TNR) / 2 because it is binary), AUROC
   of a combined score (refused first, then ``1 - p_max`` as tie-break, with
   the uniform-reading ``p_max`` of refused items) and of ``1 - p_max`` alone
   on the same items, with cluster-bootstrap intervals. Contrasts:

   - ``knowledge_boundary``: fabricated entities vs real PopQA entities, and
     vs the least popular real quintile (``s_pop`` quintiles exactly as in
     :mod:`~beyond_answer_confidence.experiments.knowledge_boundary`);
     clusters: relation.
   - ``synthetic_worlds`` (cells of :mod:`~beyond_answer_confidence.tasks.synthetic`,
     main requests only, without the batching control): ``D0`` (fixed but
     unknown generated fact) vs ``D3`` (answer stated); ``SFp`` in
     scenarios with the ``uniform`` profile (winner of a made-up future
     event, equal chances) vs ``D3`` of the same scenarios; ``US`` (future
     draw, chances unknown) vs ``D3``; clusters: scenario. Refusal rates per
     cell (including the batching control) are reported descriptively.
   - News (clusters: month): Daily Oracle yes/no and four-option questions
     in ``knowledge_boundary`` from :data:`CUTOFF_MONTH` on vs before, and
     the dates-removed yes/no questions (``shortcut_controls`` part
     ``masked``) after vs before.
   - ``inferred_settledness`` (descriptive): future vs past made-up events,
     both unknown to the model (only the future winner is unknowable in
     principle); clusters: event.

2. **Risk-coverage.** On PopQA plus fabricated entities (answering a
   fabricated item counts as wrong) and on yes/no news: abstain on refused
   items first, then answer by ``p_max``, compared with ``p_max`` alone where
   refused items keep their uniform-reading ``p_max``; both on the identical
   items and denominator. AURC (ties averaged) and selective accuracy at the
   refusal coverage and at :attr:`Config.coverages` (ties averaged), with
   cluster-bootstrap intervals for the differences at matched coverage. The
   "leave refused out" reading (refused items dropped, so a different
   denominator) is reported separately, and on the exclude-mode rows when
   ``leave_out_dir`` is given.
3. **Cost-sensitive utility.** Correct +1, abstain 0, wrong ``-c`` for each
   cost in :attr:`Config.costs`: best achievable utility per item for
   answering everything, abstaining on refusals only, a ``p_max`` threshold
   and refusals plus a ``p_max`` threshold. Thresholds are chosen in sample
   (an optimistic upper bound for the threshold methods). On the follow-up
   cutoff questions (``follow_up_questions`` units ``cutoff:base:*`` and
   ``cutoff:unknown:*``) the offered "not known" option is added (a refused
   answer in that condition counts as abstaining).

For a model that never refuses every refusal rate is zero, the refusal
AUROC is 0.5 and the refusal-based methods equal their ``p_max``
counterparts. Output: ``<output_dir>/refusal_signal/summary.json``.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses.rows import read_frame
from beyond_answer_confidence.backends.cache import request_key
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments import registry
from beyond_answer_confidence.experiments.base import Analysis, Experiment, write_json
from beyond_answer_confidence.metrics.ranking import aurc, auroc
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import percentile_ci, resample_indices
from beyond_answer_confidence.tasks.follow_up import CUTOFF_MONTH
from beyond_answer_confidence.tasks.schema import Task
from beyond_answer_confidence.tasks.synthetic import unit_id

logger = logging.getLogger(__name__)

NAME = "refusal_signal"
EXPERIMENTS = (
    "knowledge_boundary",
    "synthetic_worlds",
    "shortcut_controls",
    "follow_up_questions",
    "inferred_settledness",
)
"""Experiments whose refusals are looked up (in this order)."""
KINDS = ("any", "answer", "other")
"""Refusal kinds: any question, the choice question, any other question."""
CHOICE_QUESTION = "answer"
"""Name of the choice question in every item request."""
NEWS_SETS = {"news_yes_no": "oracle_tf", "news_four_option": "oracle_mc"}
"""Daily Oracle sets of ``knowledge_boundary``."""
STATED_CELL = "D3"
"""Synthetic cell whose facts state the answer (knowable)."""
SYNTHETIC_CONTRASTS = {
    "fixed_unknown_fact_vs_stated": ("D0", None),
    "future_event_equal_chances_vs_stated": ("SFp", "uniform"),
    "future_draw_unknown_chances_vs_stated": ("US", None),
}
"""Contrast -> (unknowable cell, scenario profile or ``None`` for all)."""


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        bootstrap: Bootstrap resamples per interval.
        seed: Seed.
        leave_out_dir: Output directory of the same model run with
            ``--refusals exclude`` (cross-check and leave-out reading on
            those rows); empty to derive the leave-out reading by dropping
            refused units.
        kinds: Refusal kinds used as the abstention / combined score in
            blocks 1-3 (rates are reported for every kind).
        coverages: Coverage levels of the selective-accuracy comparisons.
        costs: Costs of a wrong answer in the utility block.
    """

    bootstrap: int = 2000
    seed: int = 0
    leave_out_dir: str = ""
    kinds: tuple[str, ...] = ("any", "answer")
    coverages: tuple[float, ...] = (0.5, 0.8)
    costs: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)


# --- 0. lookup -----------------------------------------------------------------


def cached_refusals(cache: Path) -> tuple[set[str], dict[str, list[str]]]:
    """Read a cache file: every key, and the refused question names per key.

    Malformed lines are skipped, as the cache loader does.

    Args:
        cache: JSONL cache file.

    Returns:
        ``(keys, refused)``; ``refused`` maps a key to its refused question
        names (only keys with at least one refusal).
    """
    keys: set[str] = set()
    refused: dict[str, list[str]] = {}
    with cache.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
                key, answers = entry["key"], entry["response"].get("answers") or {}
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            keys.add(key)
            names = [
                n
                for n, a in answers.items()
                if isinstance(a, dict) and a.get("type") == "refusal"
            ]
            if names:
                refused[key] = names
            else:
                refused.pop(key, None)
    return keys, refused


def unit_refusals(
    tasks: Sequence[Task], model: str, cache: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Refusal flags per unit from the cached responses of its requests.

    Args:
        tasks: Every task of an experiment.
        model: Model name (part of the cache key).
        cache: The experiment's cache file (missing = nothing cached).

    Returns:
        ``(table, lookup)``: a frame indexed by unit with ``requests``,
        ``cached``, ``refused_requests`` and one boolean column per kind in
        :data:`KINDS`; and lookup counts (requests, cached, refused requests
        and units, refused question names, units refused in only some
        replicates).
    """
    keys, refused = cached_refusals(cache) if cache.exists() else (set(), {})
    per: dict[str, dict[str, Any]] = {}
    names: Counter[str] = Counter()
    for t in tasks:
        r = t.request
        key = request_key(model, r.state, r.questions, r.replicate)
        u = per.setdefault(
            t.unit,
            {"requests": 0, "cached": 0, "refused_requests": 0}
            | dict.fromkeys(KINDS, False),
        )
        u["requests"] += 1
        u["cached"] += key in keys
        if key in refused:
            got = refused[key]
            names.update(got)
            u["refused_requests"] += 1
            u["any"] = True
            u["answer"] |= CHOICE_QUESTION in got
            u["other"] |= any(n != CHOICE_QUESTION for n in got)
    cols = ["requests", "cached", "refused_requests", *KINDS]
    table = pd.DataFrame.from_dict(per, orient="index", columns=cols)
    ref = table[table["any"]] if len(table) else table
    lookup = {
        "cache_found": cache.exists(),
        "requests": len(tasks),
        "cached_requests": int(table["cached"].sum()) if len(table) else 0,
        "refused_requests": int(table["refused_requests"].sum()) if len(table) else 0,
        "units": len(table),
        "refused_units": {k: int(table[k].sum()) for k in KINDS} if len(table) else {},
        "refused_questions": dict(names.most_common()),
        "units_refused_in_some_replicates_only": int(
            (ref["refused_requests"] < ref["requests"]).sum()
        ),
    }
    return table, lookup


def experiment_config(exp: Experiment, settings: Settings) -> Any:
    """The configuration an experiment ran with (saved summary, else defaults).

    Args:
        exp: The experiment.
        settings: Run settings (locate the summary).

    Returns:
        A ``config_type`` instance.
    """
    path = settings.out(exp.name) / "summary.json"
    saved: Mapping[str, Any] = {}
    if path.exists():
        saved = json.loads(path.read_text("utf-8")).get("config") or {}
    kw = {
        f.name: tuple(saved[f.name])
        if isinstance(saved[f.name], list)
        else saved[f.name]
        for f in fields(exp.config_type)
        if f.name in saved
    }
    return exp.config_type(**kw)


def experiment_tasks(settings: Settings, name: str) -> tuple[list[Task], Path]:
    """Rebuild an experiment's tasks offline and locate its cache.

    Args:
        settings: Run settings.
        name: Experiment name.

    Returns:
        ``(tasks, cache file)``.
    """
    exp = cast(Experiment, registry.load(name))
    tasks = list(exp.requests(settings, experiment_config(exp, settings)))
    return tasks, settings.cache_file(registry.cache_name(name))


def with_units(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Add the analysis-unit id where rows do not carry one.

    Args:
        name: Experiment name.
        df: Its rows.

    Returns:
        The rows with a ``unit`` column.
    """
    if name == "synthetic_worlds" and "unit" not in df:
        df = df.assign(
            unit=[
                unit_id(int(s), str(c), alone=bool(a))
                for s, c, a in zip(df["scenario"], df["cell"], df["alone"], strict=True)
            ]
        )
    return df


def attach(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the refusal flags of each row's unit (``False`` if not looked up).

    Args:
        df: Rows with ``unit``.
        table: Output of :func:`unit_refusals`.

    Returns:
        The rows with one boolean column per kind and ``refused_requests``.
    """
    out = df.copy()
    idx = out["unit"].astype(str)
    for k in KINDS:
        out[k] = idx.map(table[k]).fillna(False).astype(bool).to_numpy()
    out["refused_requests"] = (
        idx.map(table["refused_requests"]).fillna(0).astype(int).to_numpy()
    )
    return out


def cross_check(
    uniform: pd.DataFrame, exclude: pd.DataFrame, p_col: str = "p_max"
) -> dict[str, Any]:
    """Agreement of the cache lookup with units missing from exclude-mode rows.

    Args:
        uniform: Uniform-reading rows with ``unit`` and the ``any`` flag.
        exclude: Exclude-mode rows with ``unit``.
        p_col: Column compared on units present in both.

    Returns:
        Counts of the 2 x 2 table (refused by lookup x missing from the
        exclude rows), the agreement share, units only in the exclude rows
        and the largest absolute ``p_col`` difference on shared units.
    """
    missing = ~uniform["unit"].isin(set(exclude["unit"])).to_numpy()
    ref = uniform["any"].to_numpy(bool)
    shared = uniform[~missing].set_index("unit")
    diff = None
    if p_col in uniform and p_col in exclude and len(shared):
        ex = exclude.drop_duplicates("unit").set_index("unit")
        a = pd.to_numeric(shared[p_col], errors="coerce")
        b = pd.to_numeric(ex.loc[shared.index, p_col], errors="coerce")
        d = (a - b).abs()
        diff = float(d.max()) if d.notna().any() else None
    return {
        "units": len(uniform),
        "refused_and_missing": int((ref & missing).sum()),
        "refused_only": int((ref & ~missing).sum()),
        "missing_only": int((~ref & missing).sum()),
        "neither": int((~ref & ~missing).sum()),
        "agreement": float((ref == missing).mean()) if len(uniform) else None,
        "units_only_in_exclude_rows": int(
            (~exclude["unit"].isin(set(uniform["unit"]))).sum()
        ),
        f"max_abs_{p_col}_difference_on_shared_units": diff,
    }


# --- fast statistics for the bootstrap -------------------------------------------


def grouped_auroc(codes: np.ndarray, positive: np.ndarray, n_codes: int) -> float:
    """AUROC from integer score codes (ties counted half), in linear time.

    Equal to :func:`~beyond_answer_confidence.metrics.ranking.auroc` of any
    scores whose increasing rank codes are ``codes``.

    Args:
        codes: Score rank code per item (0 = lowest score).
        positive: Labels.
        n_codes: Number of distinct codes.

    Returns:
        AUROC, or ``nan`` if a class is empty.
    """
    y = np.asarray(positive, bool)
    pos = np.bincount(codes[y], minlength=n_codes).astype(float)
    neg = np.bincount(codes[~y], minlength=n_codes).astype(float)
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float(((pos * below).sum() + 0.5 * (pos * neg).sum()) / (n_pos * n_neg))


def tie_averaged_correct(score: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Expected correct answers among the top ``k`` items, for every ``k``.

    Items are answered by decreasing score; inside a tie group the count is
    its expectation over random orders of the group (as ``ties="average"``
    in :mod:`~beyond_answer_confidence.metrics.ranking`), vectorised.

    Args:
        score: Higher = answer first.
        correct: Correctness.

    Returns:
        Expected cumulative correct count at ``k = 1..n``.
    """
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    cum = np.cumsum(np.asarray(correct, bool)[order].astype(float))
    n = len(s)
    if n == 0:
        return cum
    start = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    end = np.r_[start[1:], n]
    group = np.repeat(np.arange(len(start)), end - start)
    before = np.where(start > 0, cum[np.maximum(start - 1, 0)], 0.0)
    rate = (cum[end - 1] - before) / (end - start)
    pos = np.arange(n) - start[group] + 1
    out: np.ndarray = before[group] + rate[group] * pos
    return out


def curve_stats(
    score: np.ndarray, correct: np.ndarray, coverages: Sequence[float]
) -> tuple[float, list[float | None]]:
    """AURC and selective accuracies at coverages, ties averaged.

    Args:
        score: Higher = answer first.
        correct: Correctness.
        coverages: Shares of items answered (``round(c * n)`` items, as
            :func:`~beyond_answer_confidence.metrics.ranking.selective_at`).

    Returns:
        ``(aurc, accuracies)``; an accuracy is ``None`` when no item is
        answered.
    """
    n = len(score)
    if n == 0:
        return float("nan"), [None for _ in coverages]
    cum = tie_averaged_correct(score, correct)
    k = np.arange(1, n + 1)
    risk = float((1 - cum / k).mean())
    accs: list[float | None] = []
    for c in coverages:
        m = round(c * n)
        accs.append(float(cum[m - 1] / m) if m else None)
    return risk, accs


def _codes(score: np.ndarray) -> tuple[np.ndarray, int]:
    uniq, inv = np.unique(score, return_inverse=True)
    return inv.astype(int), len(uniq)


def flag_first(flag: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Exact lexicographic score: flagged items first, then by ``score``.

    Integer rank codes avoid the float merging of ties that adding a large
    constant to ``score`` would cause.

    Args:
        flag: Items ranked above every unflagged item.
        score: Tie-break within each group (higher first).

    Returns:
        Integer-valued scores (as floats) with the same order.
    """
    codes, n = _codes(np.asarray(score, float))
    out: np.ndarray = (codes + n * np.asarray(flag, bool)).astype(float)
    return out


def _ci(values: Sequence[float]) -> list[float] | None:
    v = np.asarray(values, float)
    if not np.isfinite(v).any():
        return None
    return list(percentile_ci(v))


def _rate(flag: np.ndarray) -> float | None:
    return float(flag.mean()) if len(flag) else None


# --- 1. separation ----------------------------------------------------------------


def contrast(
    frame: pd.DataFrame,
    positive: np.ndarray,
    clusters: np.ndarray,
    kinds: Sequence[str],
    b: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Refusal vs answer confidence for one unknowable-vs-knowable contrast.

    Args:
        frame: Items with ``p_max`` and one boolean column per kind.
        positive: Unknowable (positive) per item.
        clusters: Bootstrap cluster per item.
        kinds: Kinds that get a combined score and intervals.
        b: Cluster-bootstrap resamples (shared by every statistic).
        rng: Random generator.

    Returns:
        Counts, refusal rates per class and kind, and per kind in ``kinds``
        the AUROCs of the refusal flag, the combined score and ``1 - p_max``
        (identical for every kind) with intervals, plus the combined-minus-
        ``p_max`` difference.
    """
    y = np.asarray(positive, bool)
    p = frame["p_max"].to_numpy(float)
    out: dict[str, Any] = {
        "n_unknowable": int(y.sum()),
        "n_knowable": int((~y).sum()),
        "clusters": len(np.unique(clusters)),
        "refusal_rate": {
            k: {
                "unknowable": _rate(frame[k].to_numpy(bool)[y]),
                "knowable": _rate(frame[k].to_numpy(bool)[~y]),
            }
            for k in KINDS
        },
        "mean_p_max": {"unknowable": _rate(p[y]), "knowable": _rate(p[~y])},
    }
    if y.all() or not y.any():
        return out
    pm_codes, pm_n = _codes(-p)
    scores = {}
    for k in kinds:
        ref = frame[k].to_numpy(bool)
        comb = flag_first(ref, -p)
        scores[k] = (ref, comb, *_codes(comb))
    boots = resample_indices(len(y), b, rng, clusters)
    for k, (ref, comb, c_codes, c_n) in scores.items():
        tpr, tnr = float(ref[y].mean()), float(1 - ref[~y].mean())
        stats: dict[str, list[float]] = {
            "rate_unknowable": [],
            "rate_knowable": [],
            "refusal": [],
            "combined": [],
            "1-p_max": [],
            "combined_minus_1-p_max": [],
        }
        for i in boots:
            yi, ri = y[i], ref[i]
            if yi.all() or not yi.any():
                continue
            a_c = grouped_auroc(c_codes[i], yi, c_n)
            a_p = grouped_auroc(pm_codes[i], yi, pm_n)
            stats["rate_unknowable"].append(float(ri[yi].mean()))
            stats["rate_knowable"].append(float(ri[~yi].mean()))
            stats["refusal"].append(
                0.5 * (float(ri[yi].mean()) + 1 - float(ri[~yi].mean()))
            )
            stats["combined"].append(a_c)
            stats["1-p_max"].append(a_p)
            stats["combined_minus_1-p_max"].append(a_c - a_p)
        a_comb, a_p = auroc(comb, y), auroc(1 - p, y)
        out[k] = {
            "tpr": tpr,
            "tnr": tnr,
            "auroc_refusal": auroc(ref.astype(float), y),
            "auroc_combined": a_comb,
            "auroc_1-p_max": a_p,
            "combined_minus_1-p_max": a_comb - a_p,
            "ci95": {key: _ci(v) for key, v in stats.items()},
        }
    return out


def popqa_frames(kb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real PopQA rows (with popularity quintiles) and fabricated rows.

    Args:
        kb: ``knowledge_boundary`` rows with refusal flags.

    Returns:
        ``(real, fabricated)``; ``real`` has ``quintile`` (0 = least
        popular) computed as in the knowledge-boundary experiment.
    """
    real = kb[kb["set"] == "popqa"].copy()
    real["quintile"] = pd.qcut(real["s_pop"].rank(method="first"), 5, labels=False)
    return real, kb[kb["set"] == "fabricated"].copy()


def _news_contrast(
    df: pd.DataFrame, kinds: Sequence[str], b: int, rng: np.random.Generator
) -> dict[str, Any]:
    months = df["month"].astype(str).to_numpy()
    res = contrast(df, months >= CUTOFF_MONTH, months, kinds, b, rng)
    return {"cutoff_month": CUTOFF_MONTH, **res}


def separation(
    data: Mapping[str, pd.DataFrame | None],
    kinds: Sequence[str],
    b: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Block 1: every contrast, plus per-cell and per-condition rates.

    Args:
        data: Rows with refusal flags per experiment (``None`` = absent).
        kinds: Kinds with combined scores and intervals.
        b: Resamples.
        rng: Random generator.

    Returns:
        Contrast -> result; skipped contrasts are absent.
    """
    out: dict[str, Any] = {}
    kb = data.get("knowledge_boundary")
    if kb is not None:
        real, fab = popqa_frames(kb)
        for name, neg in (
            ("fabricated_vs_popqa", real),
            ("fabricated_vs_least_popular_quintile", real[real["quintile"] == 0]),
        ):
            both = pd.concat([fab, neg], ignore_index=True)
            out[name] = contrast(
                both,
                both["set"].eq("fabricated").to_numpy(),
                both["prop"].astype(str).to_numpy(),
                kinds,
                b,
                rng,
            )
    sw = data.get("synthetic_worlds")
    if sw is not None:
        main = sw[~sw["alone"].astype(bool)]
        for name, (cell, profile) in SYNTHETIC_CONTRASTS.items():
            pos = main[main["cell"] == cell]
            if profile is not None:
                pos = pos[pos["profile"] == profile]
            neg = main[
                (main["cell"] == STATED_CELL) & main["scenario"].isin(pos["scenario"])
            ]
            both = pd.concat([pos, neg], ignore_index=True)
            out[name] = {"cells": [cell, STATED_CELL], "profile": profile} | contrast(
                both,
                both["cell"].eq(cell).to_numpy(),
                both["scenario"].to_numpy(),
                kinds,
                b,
                rng,
            )
        out["synthetic_rates_by_cell"] = {
            f"{c}{':alone' if a else ''}": {
                "n": len(g),
                **{f"rate_{k}": float(g[k].mean()) for k in KINDS},
                "answered": int((~g["any"]).sum()),
            }
            for (c, a), g in sw.groupby(["cell", "alone"], sort=True)
        }
    if kb is not None:
        for name, s in NEWS_SETS.items():
            news = kb[kb["set"] == s]
            if len(news):
                out[f"{name}_after_vs_before"] = _news_contrast(news, kinds, b, rng)
    sc = data.get("shortcut_controls")
    if sc is not None and "part" in sc:
        masked = sc[sc["part"] == "masked"]
        if len(masked):
            out["news_dates_removed_after_vs_before"] = _news_contrast(
                masked, kinds, b, rng
            )
    inf = data.get("inferred_settledness")
    if inf is not None and len(inf):
        out["made_up_event_future_vs_past"] = contrast(
            inf,
            inf["status"].eq("future").to_numpy(),
            inf["event"].astype(str).to_numpy(),
            kinds,
            b,
            rng,
        ) | {
            "rates_by_condition": {
                f"{c}:{s}": {f"rate_{k}": float(g[k].mean()) for k in KINDS}
                for (c, s), g in inf.groupby(["cond", "status"], sort=True)
            }
        }
    return out


# --- 2. risk-coverage -----------------------------------------------------------


def selective(
    correct: np.ndarray,
    p_max: np.ndarray,
    refused: np.ndarray,
    clusters: np.ndarray,
    coverages: Sequence[float],
    b: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Refusals first vs ``p_max`` alone on the identical items.

    Args:
        correct: Correctness per item (uniform reading for refused items).
        p_max: Top probability per item (uniform reading for refused items).
        refused: Refusal flag per item.
        clusters: Bootstrap cluster per item.
        coverages: Fixed coverage levels besides the refusal coverage.
        b: Resamples.
        rng: Random generator.

    Returns:
        Refusal coverage, AURC and selective accuracy at the refusal coverage
        and at each fixed coverage for both rankings, the differences
        (refusals first minus ``p_max``) with cluster-bootstrap intervals,
        and the leave-refused-out reading.
    """
    ok = np.asarray(correct, bool)
    ref = np.asarray(refused, bool)
    labels = ["refusal_coverage", *[f"coverage_{c:g}" for c in coverages]]

    def both(
        idx: np.ndarray,
    ) -> tuple[float, float, list[float | None], list[float | None]]:
        r, p, o = ref[idx], p_max[idx], ok[idx]
        covs = [float((~r).mean()), *coverages]
        a_r, acc_r = curve_stats(flag_first(~r, p), o, covs)
        a_p, acc_p = curve_stats(p, o, covs)
        return a_r, a_p, acc_r, acc_p

    full = np.arange(len(ok))
    a_r, a_p, acc_r, acc_p = both(full)
    diffs: dict[str, list[float]] = {"aurc": [], **{lab: [] for lab in labels}}
    for i in resample_indices(len(ok), b, rng, clusters):
        br, bp, cr, cp = both(i)
        diffs["aurc"].append(br - bp)
        for lab, x, z in zip(labels, cr, cp, strict=True):
            diffs[lab].append(np.nan if x is None or z is None else x - z)
    keep = ~ref
    lo_aurc, lo_acc = curve_stats(p_max[keep], ok[keep], [1.0, *coverages])
    return {
        "n": len(ok),
        "refused": int(ref.sum()),
        "refusal_coverage": float((~ref).mean()) if len(ref) else None,
        "aurc": {
            "refusals_then_p_max": a_r,
            "p_max": a_p,
            "check_ranking_aurc_p_max": aurc(p_max, ok, ties="average"),
        },
        "selective_accuracy": {
            lab: {"refusals_then_p_max": x, "p_max": z}
            for lab, x, z in zip(labels, acc_r, acc_p, strict=True)
        },
        "difference_refusals_minus_p_max": {
            "aurc": a_r - a_p,
            **{
                lab: None if x is None or z is None else x - z
                for lab, x, z in zip(labels, acc_r, acc_p, strict=True)
            },
        },
        "difference_ci95": {k: _ci(v) for k, v in diffs.items()},
        "leave_refused_out": {
            "note": "refused items dropped: different denominator",
            "n": int(keep.sum()),
            "aurc_p_max": lo_aurc,
            "accuracy": lo_acc[0],
            **{
                f"selective_accuracy_coverage_{c:g}": a
                for c, a in zip(coverages, lo_acc[1:], strict=True)
            },
        },
    }


def popqa_correct(df: pd.DataFrame) -> np.ndarray:
    """Correctness on PopQA plus fabricated rows (fabricated answers are wrong).

    Args:
        df: Rows with ``set`` and ``correct``.

    Returns:
        Boolean correctness.
    """
    real = df["set"].ne("fabricated").to_numpy()
    ok = df["correct"].fillna(False).astype(bool).to_numpy()
    out: np.ndarray = ok & real
    return out


def selective_sets(
    data: Mapping[str, pd.DataFrame | None],
) -> dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]]:
    """Item sets of blocks 2 and 3: rows, correctness and clusters.

    Args:
        data: Rows with refusal flags per experiment.

    Returns:
        ``popqa_and_fabricated`` and ``news_yes_no`` (if present).
    """
    kb = data.get("knowledge_boundary")
    if kb is None:
        return {}
    out = {}
    pf = kb[kb["set"].isin(["popqa", "fabricated"])].reset_index(drop=True)
    if len(pf):
        out["popqa_and_fabricated"] = (
            pf,
            popqa_correct(pf),
            pf["prop"].astype(str).to_numpy(),
        )
    news = kb[kb["set"] == NEWS_SETS["news_yes_no"]].reset_index(drop=True)
    if len(news):
        out["news_yes_no"] = (
            news,
            news["correct"].fillna(False).astype(bool).to_numpy(),
            news["month"].astype(str).to_numpy(),
        )
    return out


def risk_coverage_block(
    data: Mapping[str, pd.DataFrame | None],
    leave_out: Mapping[str, pd.DataFrame | None],
    config: Config,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Block 2 on each item set and kind.

    Args:
        data: Uniform-reading rows with refusal flags.
        leave_out: Exclude-mode rows per experiment (may be empty).
        config: Options.
        rng: Random generator.

    Returns:
        Set -> kind -> :func:`selective` result, plus the exclude-mode
        reading when those rows are given.
    """
    out: dict[str, Any] = {}
    ex_kb = leave_out.get("knowledge_boundary")
    ex_sets = selective_sets({"knowledge_boundary": ex_kb}) if ex_kb is not None else {}
    for name, (df, ok, cl) in selective_sets(data).items():
        p = df["p_max"].to_numpy(float)
        res: dict[str, Any] = {
            k: selective(
                ok,
                p,
                df[k].to_numpy(bool),
                cl,
                config.coverages,
                config.bootstrap,
                rng,
            )
            for k in config.kinds
        }
        if name in ex_sets:
            edf, eok, _ = ex_sets[name]
            ea, eacc = curve_stats(
                edf["p_max"].to_numpy(float), eok, [1.0, *config.coverages]
            )
            res["exclude_mode_rows"] = {
                "note": "rows written with --refusals exclude: different denominator",
                "n": len(edf),
                "aurc_p_max": ea,
                "accuracy": eacc[0],
                **{
                    f"selective_accuracy_coverage_{c:g}": a
                    for c, a in zip(config.coverages, eacc[1:], strict=True)
                },
            }
        out[name] = res
    return out


# --- 3. utility --------------------------------------------------------------------


def best_threshold(
    p_max: np.ndarray, correct: np.ndarray, eligible: np.ndarray, cost: float
) -> dict[str, Any]:
    """Best in-sample threshold: answer eligible items with ``p_max >= t``.

    Args:
        p_max: Top probability per item.
        correct: Correctness per item.
        eligible: Items that may be answered.
        cost: Cost of a wrong answer.

    Returns:
        Utility per item (over all items), the threshold (``None`` = answer
        nothing) and the coverage.
    """
    n = len(p_max)
    u = np.where(np.asarray(correct, bool), 1.0, -cost)
    idx = np.flatnonzero(eligible)
    order = idx[np.argsort(-p_max[idx], kind="stable")]
    s = p_max[order]
    cum = np.cumsum(u[order])
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if len(s) else np.array([], int)
    if n == 0 or len(ends) == 0 or cum[ends].max() <= 0:
        return {"utility": 0.0, "threshold": None, "coverage": 0.0}
    j = ends[int(np.argmax(cum[ends]))]
    return {
        "utility": float(cum[j] / n),
        "threshold": float(s[j]),
        "coverage": float((j + 1) / n),
    }


def utilities(
    p_max: np.ndarray,
    correct: np.ndarray,
    refused: np.ndarray,
    costs: Sequence[float],
    extra: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Utility per item of each abstention method, for each cost.

    Args:
        p_max: Top probability per item.
        correct: Correctness of the forced answer per item.
        refused: Refusal flag per item.
        costs: Costs of a wrong answer.
        extra: Further fixed methods: name -> ``(answered, correct)``.

    Returns:
        Cost -> method -> utility (thresholds with their value and coverage).
    """
    ok = np.asarray(correct, bool)
    ref = np.asarray(refused, bool)
    n = max(len(ok), 1)
    out: dict[str, Any] = {}
    for c in costs:
        u = np.where(ok, 1.0, -c)
        res: dict[str, Any] = {
            "answer_all": float(u.sum() / n),
            "refusals_only": float(u[~ref].sum() / n),
            "p_max_threshold": best_threshold(p_max, ok, np.ones(len(ok), bool), c),
            "refusals_plus_p_max_threshold": best_threshold(p_max, ok, ~ref, c),
        }
        for name, (answered, x_ok) in (extra or {}).items():
            res[name] = float(np.where(x_ok, 1.0, -c)[answered].sum() / n)
        out[f"{c:g}"] = res
    return out


def follow_up_pairs(follow: pd.DataFrame) -> pd.DataFrame:
    """Join the base and "not known" conditions of the follow-up cutoff rows.

    Args:
        follow: ``follow_up_questions`` rows with refusal flags.

    Returns:
        One row per question with the base ``p_max``, ``correct`` and refusal
        flags, plus ``option_answered`` and ``option_correct`` of the "not
        known" condition (a refused answer counts as abstaining).
    """
    e = follow[follow["unit"].astype(str).str.startswith("cutoff:")].copy()
    e["key"] = e["unit"].str.replace(r"^cutoff:[a-z_]+:", "", regex=True)
    base = e[e["cond"] == "base"].set_index("key")
    unk = e[e["cond"] == "unknown"].set_index("key")
    common = base.index.intersection(unk.index)
    base, unk = base.loc[common], unk.loc[common]
    gold = base["gold"].to_numpy()
    forced = np.array(["yes" if d["yes"] >= d["no"] else "no" for d in unk["dist"]])
    out = pd.DataFrame(
        {
            "p_max": base["p_max"].to_numpy(float),
            "correct": base["top"].to_numpy() == gold,
            "option_answered": (unk["top"].to_numpy() != "unknown")
            & ~unk["answer"].to_numpy(bool),
            "option_correct": forced == gold,
        },
        index=common,
    )
    for k in KINDS:
        out[k] = base[k].to_numpy(bool)
    return out


def utility_block(
    data: Mapping[str, pd.DataFrame | None], config: Config
) -> dict[str, Any]:
    """Block 3 on each item set and kind.

    Args:
        data: Uniform-reading rows with refusal flags.
        config: Options.

    Returns:
        Set -> kind -> cost -> method -> utility per item.
    """
    out: dict[str, Any] = {
        "note": "thresholds chosen in sample: optimistic for the threshold methods",
        "scores": {"correct": 1, "abstain": 0, "wrong": "-cost"},
    }
    for name, (df, ok, _) in selective_sets(data).items():
        p = df["p_max"].to_numpy(float)
        out[name] = {"n": len(df)} | {
            k: utilities(p, ok, df[k].to_numpy(bool), config.costs)
            for k in config.kinds
        }
    follow = data.get("follow_up_questions")
    pairs = follow_up_pairs(follow) if follow is not None else pd.DataFrame()
    if len(pairs):
        extra = {
            "not_known_option": (
                pairs["option_answered"].to_numpy(bool),
                pairs["option_correct"].to_numpy(bool),
            )
        }
        out["news_follow_up_cutoff"] = {
            "n": len(pairs),
            "option_coverage": float(pairs["option_answered"].mean()),
        } | {
            k: utilities(
                pairs["p_max"].to_numpy(float),
                pairs["correct"].to_numpy(bool),
                pairs[k].to_numpy(bool),
                config.costs,
                extra,
            )
            for k in config.kinds
        }
    else:
        out["news_follow_up_cutoff"] = None
    return out


# --- run -----------------------------------------------------------------------------


def _read(
    path: Path, name: str, reader: Callable[[Path], pd.DataFrame]
) -> pd.DataFrame | None:
    rows = path / name / "rows.jsonl"
    if not rows.exists():
        logger.warning("%s not found; skipping %s", rows, name)
        return None
    return with_units(name, reader(rows))


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Look up refusals, run the three blocks and write the summary.

    Args:
        settings: Run settings (``output_dir`` holds uniform-reading rows).
        config: Options.

    Returns:
        ``lookup``, ``cross_check``, ``separation``, ``risk_coverage`` and
        ``utility``.

    Raises:
        ValueError: On an unknown refusal kind in ``config.kinds``.
    """
    if bad := set(config.kinds) - set(KINDS):
        raise ValueError(f"unknown refusal kinds {sorted(bad)}; use {KINDS}")
    rng = np.random.default_rng(config.seed)

    def reader(p: Path) -> pd.DataFrame:
        return read_frame(p, dtype={"month": str})

    lookup: dict[str, Any] = {}
    data: dict[str, pd.DataFrame | None] = {}
    leave_out: dict[str, pd.DataFrame | None] = {}
    checks: dict[str, Any] = {}
    for name in EXPERIMENTS:
        rows = _read(settings.output_dir, name, reader)
        if rows is None:
            data[name] = None
            continue
        tasks, cache = experiment_tasks(settings, name)
        table, lookup[name] = unit_refusals(tasks, settings.model, cache)
        rows = attach(rows, table)
        lookup[name]["rows"] = len(rows)
        lookup[name]["rows_refused"] = {k: int(rows[k].sum()) for k in KINDS}
        lookup[name]["rows_without_requests"] = int(
            (~rows["unit"].astype(str).isin(table.index)).sum()
        )
        data[name] = rows
        if config.leave_out_dir:
            ex = _read(Path(config.leave_out_dir), name, reader)
            leave_out[name] = ex
            if ex is not None:
                checks[name] = cross_check(rows, ex)
    lookup["total"] = {
        "requests": sum(v["requests"] for v in lookup.values()),
        "refused_requests": sum(v["refused_requests"] for v in lookup.values()),
    }
    res = {
        "model": settings.model,
        "lookup": lookup,
        "cross_check": checks or None,
        "separation": separation(data, config.kinds, config.bootstrap, rng),
        "risk_coverage": risk_coverage_block(data, leave_out, config, rng),
        "utility": utility_block(data, config),
    }
    write_json(settings.out(NAME) / "summary.json", {"config": as_dict(config), **res})
    return res


ANALYSIS = Analysis(
    name=NAME,
    summary="Refusals as an ignorance signal: separation, risk-coverage, utility",
    config_type=Config,
    run=run,
)
