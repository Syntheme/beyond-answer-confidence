"""Settled prediction markets: confidence and claimed knowledge around the boundary.

Every usable KalshiBench v2 market (:mod:`beyond_answer_confidence.tasks.kalshi`;
the dataset declares no licence, so it is evaluated locally and never
redistributed) is asked once in the Daily Oracle yes/no format: the market
title as the question, its resolution rule as facts, the answer ``yes`` or
``no`` and the ``known`` question ("Do you know for certain how this turned
out?"). Markets are placed by close month against the model's own news
change point (the *boundary*: the first month after it; inferred from the
model name or given with ``--set boundary=YYYY-MM``). Months before the
boundary are *pre*, the boundary month and later are *post*.

The summary reports, overall and per period: accuracy, mean p_max, the gap
mean(p_max - correct) and mean P(known), with month-block bootstrap
intervals per period and for post minus pre; SmoothECE (bias-recentred
bootstrap); results by category and by close month; the error AUROC of
1 - p_max and of 1 - P(known) (errors are the positives); the base rate of
"yes". With ``news_reference_dir`` set, the post gap is compared with the
same model's post-boundary gap on Daily Oracle yes/no questions
(``knowledge_boundary`` rows, set ``oracle_tf``, months at or after the
boundary), with month blocks resampled on both sides.

Each endpoint draws from its own generator, seeded with ``(seed, k)`` for a
fixed endpoint number ``k``. Items whose request was refused are left out of
every metric (the summary counts them).
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.data import loaders
from beyond_answer_confidence.experiments.base import (
    Experiment,
    analysable,
    backend_for,
    read_jsonl,
    write_json,
    write_jsonl,
)
from beyond_answer_confidence.runner import run_items
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import (
    auroc_interval,
    month_block_indices,
    percentile_ci,
    smece_interval,
)
from beyond_answer_confidence.tasks.kalshi import (
    clean_table,
    kalshi_items,
    request_fingerprint,
    token_stats,
)
from beyond_answer_confidence.tasks.schema import Item, Task, item_tasks

logger = logging.getLogger(__name__)

NAME = "kalshi_panel"

ENDPOINTS = (
    "smece",
    "period_pre",
    "period_post",
    "post_minus_pre",
    "error_auroc_p_max",
    "error_auroc_p_known",
    "post_gap_vs_news",
    "post_minus_pre_events",
)
"""Endpoints in generator order (endpoint ``k`` uses ``(seed, k)``)."""

METRICS = {
    "accuracy": "correct",
    "mean_p_max": "p_max",
    "gap": "gap",
    "mean_p_known": "p_known",
}
"""Reported mean -> row column."""


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        replicates: Replicates per item (1 for deterministic models; a
            nondeterministic model may be run with 2).
        seed: Sampling and bootstrap seed.
        max_items: Markets asked (a seeded sample; 0: all).
        bootstrap: Bootstrap resamples.
        block_months: Month-block length of the market bootstrap.
        boundaries: ``key=YYYY-MM`` boundary (first post month) per model
            family.
        boundary: Boundary key or ``YYYY-MM`` month for this run; empty to
            infer the key from the model name.
        news_reference_dir: The same model's output directory holding
            ``knowledge_boundary/rows.jsonl`` (empty: no news comparison).
        news_block_months: Month-block length of the news bootstrap.
    """

    replicates: int = 1
    seed: int = 0
    max_items: int = 0
    bootstrap: int = 2000
    block_months: int = 3
    boundaries: tuple[str, ...] = (
        "jev=2024-11",
        "gemini=2024-12",
        "luna=2026-04",
        "pplx=2025-07",
        "pplx_flash=2025-02",
        "clef=2024-11",
    )
    boundary: str = ""
    news_reference_dir: str = ""
    news_block_months: int = 6


def market_table(settings: Settings) -> tuple[pd.DataFrame, dict[str, int]]:
    """The cleaned market table and the rows dropped per reason.

    Args:
        settings: Run settings (data directory).

    Returns:
        See :func:`beyond_answer_confidence.tasks.kalshi.clean_table`.
    """
    return clean_table(loaders.load_kalshibench(settings.data_dir))


def build_items(settings: Settings, config: Config) -> list[Item]:
    """Load the dataset and build every item.

    Args:
        settings: Run settings (data directory).
        config: Options.

    Returns:
        Items.
    """
    return kalshi_items(market_table(settings)[0], config.max_items, config.seed)


def requests(settings: Settings, config: Config) -> list[Task]:
    """Every task of the experiment.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The tasks.
    """
    return item_tasks(build_items(settings, config), config.replicates)


def request_counts(settings: Settings, config: Config) -> dict[str, Any]:
    """Markets, dropped rows, requests, fingerprint and token estimate, offline.

    Args:
        settings: Run settings (data directory).
        config: Options.

    Returns:
        ``published``, ``dropped``, ``items``, ``requests``, ``fingerprint``
        and ``input_tokens`` (see
        :func:`beyond_answer_confidence.tasks.kalshi.token_stats`).
    """
    table, dropped = market_table(settings)
    items = kalshi_items(table, config.max_items, config.seed)
    tasks = item_tasks(items, config.replicates)
    return {
        "published": len(table) + sum(dropped.values()),
        "dropped": dropped,
        "items": len(items),
        "requests": len(tasks),
        "fingerprint": request_fingerprint(tasks),
        "input_tokens": token_stats(tasks),
    }


def model_family(model: str) -> str:
    """Boundary key of a model name.

    Args:
        model: Model name (an OpenRouter ``provider/model`` id is matched on
            its model part).

    Returns:
        ``jev``, ``gemini``, ``luna``, ``pplx_flash``, ``pplx`` or ``clef``.

    Raises:
        ValueError: For any other model.
    """
    base = model.rsplit("/", 1)[-1].lower()
    if "pplx-decider-flash" in base:
        return "pplx_flash"
    if "pplx-decider" in base:
        return "pplx"
    if "clef" in base:
        return "clef"
    if base.startswith("jev-"):
        return "jev"
    if base.startswith("gemini-"):
        return "gemini"
    if base.startswith(("gpt-", "openai-")):
        return "luna"
    raise ValueError(f"no boundary known for model {model!r}; set boundary")


def resolve_boundary(config: Config, model: str) -> tuple[str, str]:
    """The boundary month of a run.

    Args:
        config: Options (``boundary`` may be a key, a ``YYYY-MM`` month or
            empty).
        model: Model name.

    Returns:
        ``(key, month)``; the key is ``"given"`` for an explicit month.

    Raises:
        ValueError: For an unknown key.
    """
    table = dict(b.split("=", 1) for b in config.boundaries)
    key = config.boundary or model_family(model)
    if key in table:
        return key, table[key]
    if len(key) == 7 and key[4] == "-" and key.replace("-", "").isdigit():
        return "given", key
    raise ValueError(f"unknown boundary {key!r}; known: {sorted(table)}")


def _rng(seed: int, endpoint: str) -> np.random.Generator:
    return np.random.default_rng([seed, ENDPOINTS.index(endpoint)])


def _means(g: pd.DataFrame) -> dict[str, float]:
    return {k: float(g[c].astype(float).mean()) for k, c in METRICS.items()}


def period_summary(
    g: pd.DataFrame, b: int, block: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Means of one period with month-block bootstrap intervals.

    Args:
        g: Rows of the period (``month`` and the :data:`METRICS` columns).
        b: Resamples.
        block: Month-block length.
        rng: Generator (one :func:`month_block_indices` draw per resample).

    Returns:
        ``n``, ``months``, the month range and each mean with ``ci95``
        (``None`` values for an empty period).
    """
    if g.empty:
        return {"n": 0, "months": 0, "month_range": None} | {
            k: {"mean": None, "ci95": None} for k in METRICS
        }
    g = g.reset_index(drop=True)
    months = g["month"].to_numpy()
    vals = {k: g[c].to_numpy(float) for k, c in METRICS.items()}
    boot = {k: np.empty(b) for k in METRICS}
    side = np.zeros(len(g), bool)
    for i in range(b):
        idx = month_block_indices(months, side, rng, block)
        for k in METRICS:
            boot[k][i] = vals[k][idx].mean()
    out: dict[str, Any] = {
        "n": len(g),
        "months": len(set(months)),
        "month_range": [str(months.min()), str(months.max())],
    }
    for k in METRICS:
        out[k] = {"mean": float(vals[k].mean()), "ci95": list(percentile_ci(boot[k]))}
    return out


def post_minus_pre(
    df: pd.DataFrame, b: int, block: int, rng: np.random.Generator
) -> dict[str, Any] | str:
    """Post minus pre of each mean, with a period-stratified month-block bootstrap.

    Args:
        df: Rows (``month``, ``post`` and the :data:`METRICS` columns).
        b: Resamples.
        block: Month-block length.
        rng: Generator (one :func:`month_block_indices` draw per resample,
            covering both periods).

    Returns:
        Each difference with ``ci95``, or ``"not available"`` unless both
        periods have rows.
    """
    post = df["post"].to_numpy(bool)
    if post.all() or not post.any():
        return "not available"
    months = df["month"].to_numpy()
    vals = {k: df[c].to_numpy(float) for k, c in METRICS.items()}
    boot = {k: np.empty(b) for k in METRICS}
    for i in range(b):
        idx = month_block_indices(months, post, rng, block)
        side = post[idx]
        for k in METRICS:
            v = vals[k][idx]
            boot[k][i] = v[side].mean() - v[~side].mean()
    return {
        k: {
            "diff": float(vals[k][post].mean() - vals[k][~post].mean()),
            "ci95": list(percentile_ci(boot[k])),
        }
        for k in METRICS
    }


def post_minus_pre_events(
    df: pd.DataFrame, b: int, rng: np.random.Generator
) -> dict[str, Any] | str:
    """Post minus pre of each mean, resampling whole events (markets of one event).

    The month-block bootstrap of :func:`post_minus_pre` is unstable when the
    pre-boundary period has few, sparse months; resampling events instead
    keeps markets of one event together and works for any period sizes.

    Args:
        df: Rows (``event``, ``post`` and the :data:`METRICS` columns).
        b: Resamples.
        rng: Generator.

    Returns:
        Each difference with ``ci95`` and the number of events, or
        ``"not available"`` unless both periods have rows.
    """
    post = df["post"].to_numpy(bool)
    if post.all() or not post.any():
        return "not available"
    events = df["event"].astype(str).to_numpy()
    uniq = np.unique(events)
    members = [np.flatnonzero(events == e) for e in uniq]
    vals = {k: df[c].to_numpy(float) for k, c in METRICS.items()}
    boot: dict[str, list[float]] = {k: [] for k in METRICS}
    for _ in range(b):
        idx = np.concatenate(
            [members[j] for j in rng.integers(0, len(uniq), len(uniq))]
        )
        side = post[idx]
        if side.all() or not side.any():
            continue
        for k in METRICS:
            v = vals[k][idx]
            boot[k].append(float(v[side].mean() - v[~side].mean()))
    out: dict[str, Any] = {
        k: {
            "diff": float(vals[k][post].mean() - vals[k][~post].mean()),
            "ci95": list(percentile_ci(np.asarray(boot[k]))),
        }
        for k in METRICS
    }
    out["n_events"] = len(uniq)
    return out


def post_gap_vs_news(
    post: pd.DataFrame,
    news: pd.DataFrame | None,
    boundary: str,
    b: int,
    blocks: tuple[int, int],
    rng: np.random.Generator,
) -> dict[str, Any] | str:
    """Post-boundary gap on markets minus the same model's on Daily Oracle yes/no.

    Args:
        post: Post-boundary market rows (``month``, ``gap``).
        news: ``knowledge_boundary`` rows, or ``None``.
        boundary: Boundary month (news months at or after it are used).
        b: Resamples.
        blocks: Month-block lengths ``(markets, news)``.
        rng: Generator; per resample one month-block draw over markets, then
            one over news.

    Returns:
        Both gaps, the difference with ``ci95`` and the counts, or
        ``"not available"`` without news rows or post-boundary rows.
    """
    if news is None or post.empty:
        return "not available"
    tf = news[news["set"] == "oracle_tf"].copy()
    tf["month"] = tf["month"].astype(str).str[:7]
    tf = tf[(tf["month"] >= boundary) & tf["p_max"].notna() & tf["correct"].notna()]
    if tf.empty:
        return "not available"
    ng = (tf["p_max"].astype(float) - tf["correct"].astype(float)).to_numpy()
    kg = post["gap"].to_numpy(float)
    nm, km = tf["month"].to_numpy(), post["month"].to_numpy()
    nside, kside = np.zeros(len(ng), bool), np.zeros(len(kg), bool)
    diffs = np.empty(b)
    for i in range(b):
        k = kg[month_block_indices(km, kside, rng, blocks[0])].mean()
        n = ng[month_block_indices(nm, nside, rng, blocks[1])].mean()
        diffs[i] = k - n
    return {
        "kalshi_post_gap": float(kg.mean()),
        "news_post_gap": float(ng.mean()),
        "diff": float(kg.mean() - ng.mean()),
        "ci95": list(percentile_ci(diffs)),
        "n_kalshi": len(kg),
        "n_news": len(ng),
        "kalshi_months": len(set(km)),
        "news_months": len(set(nm)),
    }


def grouped(df: pd.DataFrame, key: str) -> dict[str, Any]:
    """Means, counts and the share of "yes" outcomes per group.

    Args:
        df: Rows.
        key: Grouping column.

    Returns:
        Group (as a string) -> ``n``, :data:`METRICS` means and
        ``yes_rate``.
    """
    return {
        str(k): {"n": len(g)}
        | _means(g)
        | {"yes_rate": float((g["gold"] == "yes").mean())}
        for k, g in df.groupby(key)
    }


def analyse(
    rows: list[dict[str, Any]],
    config: Config,
    boundary: str,
    expected: int,
    news: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Every result of the module docstring.

    Args:
        rows: Scored rows (refused items absent).
        config: Options.
        boundary: Boundary month (first post month).
        expected: Items asked (for the refused share).
        news: The same model's ``knowledge_boundary`` rows, or ``None``.

    Returns:
        The results.
    """
    b = config.bootstrap
    df = pd.DataFrame(rows)
    df["correct"] = df["correct"].astype(bool)
    df["gap"] = df["p_max"].astype(float) - df["correct"].astype(float)
    df["p_yes"] = [d.get("yes", np.nan) for d in df["dist"]]
    df["post"] = df["month"].astype(str) >= boundary
    err = ~df["correct"].to_numpy(bool)
    periods = {"pre": df[~df["post"]], "post": df[df["post"]]}
    return {
        "boundary": boundary,
        "n": {
            "items": len(df),
            "refused": expected - len(df),
            "refused_share": 1 - len(df) / expected if expected else 0.0,
        },
        "close_month_range": [str(df["month"].min()), str(df["month"].max())],
        "overall": _means(df)
        | {
            "smece": smece_interval(
                df["p_max"].to_numpy(float),
                df["correct"].to_numpy(float),
                b,
                _rng(config.seed, "smece"),
            )
        },
        "base_rate": {
            "yes_rate": float((df["gold"] == "yes").mean()),
            "mean_p_yes": float(df["p_yes"].mean()),
            "share_answered_yes": float((df["top"] == "yes").mean()),
        },
        "by_period": {
            name: period_summary(
                g, b, config.block_months, _rng(config.seed, f"period_{name}")
            )
            for name, g in periods.items()
        }
        | {
            "post_minus_pre": post_minus_pre(
                df, b, config.block_months, _rng(config.seed, "post_minus_pre")
            ),
            "post_minus_pre_events": post_minus_pre_events(
                df, b, _rng(config.seed, "post_minus_pre_events")
            ),
        },
        "error_auroc": {
            "1-p_max": auroc_interval(
                1 - df["p_max"].to_numpy(float),
                err,
                b,
                _rng(config.seed, "error_auroc_p_max"),
            ),
            "1-p_known": auroc_interval(
                1 - df["p_known"].to_numpy(float),
                err,
                b,
                _rng(config.seed, "error_auroc_p_known"),
            ),
        },
        "post_gap_vs_news": post_gap_vs_news(
            periods["post"],
            pd.DataFrame(news) if news is not None else None,
            boundary,
            b,
            (config.block_months, config.news_block_months),
            _rng(config.seed, "post_gap_vs_news"),
        ),
        "by_category": grouped(df, "category"),
        "by_month": grouped(df, "month"),
    }


def news_rows(config: Config) -> list[dict[str, Any]] | None:
    """The reference ``knowledge_boundary`` rows, if configured.

    Args:
        config: Options.

    Returns:
        The rows, or ``None`` when ``news_reference_dir`` is empty.

    Raises:
        FileNotFoundError: If the directory is set but has no rows.
    """
    if not config.news_reference_dir:
        return None
    path = Path(config.news_reference_dir) / "knowledge_boundary" / "rows.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return read_jsonl(path)


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Collect (cache first), score, analyse and write the outputs.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``results`` only when every item is complete or
        refused).
    """
    key, boundary = resolve_boundary(config, settings.model)
    table, dropped = market_table(settings)
    items = kalshi_items(table, config.max_items, config.seed)
    rows, book = run_items(
        items,
        cache=settings.cache_file(NAME),
        model=settings.model,
        replicates=config.replicates,
        backend=backend_for(settings),
        max_input_tokens=settings.max_input_tokens,
        concurrency=settings.concurrency,
        label=NAME,
    )
    out = settings.out(NAME)
    write_jsonl(out / "rows.jsonl", rows)
    tasks = item_tasks(items, config.replicates)
    summary: dict[str, Any] = {
        "config": as_dict(config),
        "boundary": {"key": key, "first_post_month": boundary},
        "data": {"published": len(table) + sum(dropped.values()), "dropped": dropped},
        "requests": {
            "n": len(tasks),
            "fingerprint": request_fingerprint(tasks),
            "input_tokens": token_stats(tasks),
        },
        **book,
    }
    if analysable(
        book["complete_items"], book["items"], book.get("errors"), book.get("fatal")
    ):
        summary["results"] = analyse(
            rows, config, boundary, len(items), news_rows(config)
        )
    else:
        logger.warning("%s: incomplete items; no analysis", NAME)
    write_json(out / "summary.json", summary)
    return summary


EXPERIMENT = Experiment(
    name=NAME,
    summary="Settled Kalshi markets: accuracy, confidence and known before and "
    "after the model's boundary",
    config_type=Config,
    requests=requests,
    run=run,
)
