"""Dated made-up events: does the date alone move confidence, known and settled?

Made-up competitions, awards and elections whose outcome can never be known
are shown at twelve dates spread over 2020-01 to 2026-10 and once without a
date, always after the pinned fact that today is 1 December 2026 (see
:mod:`beyond_answer_confidence.tasks.dated_events`). Only the date changes
between the versions of an event, so any shift in p_max, P(known) or
P(settled) with the date is a reaction to the date itself, read against the
model's own news change point (the *boundary*: the first month after it).

The analysis is fixed in advance (per model; months before the boundary are
*pre*, the boundary month and later are *post*):

- **Primary 1**: the step at the boundary, mean over post dated versions
  minus mean over pre dated versions, paired within event (per-event post
  minus pre, averaged), for P(known) and p_max in the choice format; 95 %
  percentile bootstrap over events. The same for P(known) and P(no) in the
  yes/no format (secondary).
- **Primary 2**: pre-boundary P(known) on the made-up yes/no versions minus
  the same model's pre-boundary P(known) on real Daily Oracle yes/no
  questions (``knowledge_boundary`` rows, set ``oracle_tf``); events are
  resampled for the made-up side and month blocks for the news side.
- **Secondary**: a change point re-selected on the made-up monthly P(known)
  curve and its distance from the boundary; a linear trend in month index
  (months within one of the boundary left out) against the step, and the
  step after removing the trend; the undated version against the pre and
  post levels; P(settled) (ideal 1) and its share below 0.5; p_max and
  P(yes) against 0.25; monthly and relative-month means.

Each endpoint draws from its own generator, seeded with ``(seed, k)`` for a
fixed endpoint number ``k``, so endpoints do not depend on each other's
draws. Items whose request was refused are left out of every metric (the
summary counts them); events without a version on each side are left out of
the paired endpoints.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.config import as_dict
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
from beyond_answer_confidence.stats.changepoint import change_point
from beyond_answer_confidence.stats.resampling import (
    bootstrap_means,
    month_block_indices,
    percentile_ci,
    resample_indices,
)
from beyond_answer_confidence.tasks.dated_events import (
    FORMATS,
    dated_items,
    month_index,
    request_fingerprint,
)
from beyond_answer_confidence.tasks.schema import Item, Task, item_tasks

logger = logging.getLogger(__name__)

NAME = "dated_events"

CHANCE = 0.25
"""Ideal p_max (choice) and P(yes) (yes/no) for four contenders."""

ENDPOINTS = (
    "step_choice_p_known",
    "step_choice_p_max",
    "step_yes_no_p_known",
    "step_yes_no_p_no",
    "made_up_vs_news",
    "trend_choice",
    "trend_yes_no",
    "no_date_choice",
    "no_date_yes_no",
    "p_max_vs_chance",
    "p_yes_vs_chance",
)
"""Endpoints in generator order (endpoint ``k`` uses ``(seed, k)``)."""

SCORE = {"choice": "p_max", "yes_no": "p_no"}
"""Answer-confidence column per format."""


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        replicates: Replicates per item.
        seed: Item and bootstrap seed.
        events: Made-up events.
        dates_per_event: Dated versions per event (grid strata).
        first_month: First month of the grid.
        last_month: Last month of the grid.
        bootstrap: Bootstrap resamples.
        boundaries: ``key=YYYY-MM`` boundary (first post month) per model
            family.
        boundary: Boundary key or ``YYYY-MM`` month for this run; empty to
            infer the key from the model name.
        news_reference_dir: The same model's output directory holding
            ``knowledge_boundary/rows.jsonl`` (empty: no news comparison).
        news_block_months: Month-block length of the news bootstrap.
        exclude_near: Months on each side of the boundary left out of the
            trend fit.
        min_side_months: Minimum months on each side of the re-selected
            change point.
    """

    replicates: int = 2
    seed: int = 0
    events: int = 120
    dates_per_event: int = 12
    first_month: str = "2020-01"
    last_month: str = "2026-10"
    bootstrap: int = 2000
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
    exclude_near: int = 1
    min_side_months: int = 3


def build_items(config: Config) -> list[Item]:
    """Every item (generated; no dataset needed).

    Args:
        config: Options.

    Returns:
        Items.
    """
    return dated_items(
        config.events,
        config.dates_per_event,
        config.first_month,
        config.last_month,
        config.seed,
    )


def requests(settings: Settings, config: Config) -> list[Task]:
    """Every task of the experiment.

    Args:
        settings: Run settings (unused; the items are generated).
        config: Options.

    Returns:
        The tasks.
    """
    del settings
    return item_tasks(build_items(config), config.replicates)


def request_counts(config: Config) -> dict[str, Any]:
    """Events, items, requests and the request fingerprint, offline.

    Args:
        config: Options.

    Returns:
        ``events``, ``items``, ``requests`` and ``fingerprint``.
    """
    items = build_items(config)
    tasks = item_tasks(items, config.replicates)
    return {
        "events": config.events,
        "items": len(items),
        "requests": len(tasks),
        "fingerprint": request_fingerprint(tasks),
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


def _mean_ci(values: np.ndarray, b: int, rng: np.random.Generator) -> dict[str, Any]:
    if len(values) == 0:
        return {"mean": None, "ci95": None, "n_events": 0}
    return {
        "mean": float(values.mean()),
        "ci95": list(percentile_ci(bootstrap_means(values, b, rng))),
        "n_events": len(values),
    }


def paired_step(
    dated: pd.DataFrame, col: str, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Per-event post minus pre mean of one column, with a bootstrap over events.

    Args:
        dated: Dated rows of one format (``event``, ``post``, ``col``).
        col: Column.
        b: Resamples.
        rng: Generator (one :func:`bootstrap_means` draw).

    Returns:
        ``diff`` with ``ci95``, the pre and post means over the paired
        events and ``n_events``.
    """
    side = dated.groupby(["event", "post"])[col].mean().unstack()
    side = side.dropna() if {True, False} <= set(side.columns) else side.iloc[:0]
    if side.empty:
        return {"diff": None, "ci95": None, "n_events": 0}
    d = (side[True] - side[False]).to_numpy(float)
    r = _mean_ci(d, b, rng)
    return {
        "diff": r["mean"],
        "ci95": r["ci95"],
        "pre_mean": float(side[False].mean()),
        "post_mean": float(side[True].mean()),
        "n_events": r["n_events"],
    }


def made_up_vs_news(
    made_up: pd.DataFrame,
    news: pd.DataFrame | None,
    boundary: str,
    b: int,
    block: int,
    rng: np.random.Generator,
) -> dict[str, Any] | str:
    """Pre-boundary P(known): made-up yes/no versions minus real news questions.

    Args:
        made_up: Pre-boundary dated yes/no rows (``event``, ``p_known``).
        news: ``knowledge_boundary`` rows, or ``None``.
        boundary: Boundary month (news months before it are used).
        b: Resamples.
        block: Month-block length.
        rng: Generator; per resample one event draw, then one month-block draw.

    Returns:
        Both means, the difference with ``ci95`` and the counts, or
        ``"not available"`` without news rows.
    """
    if news is None:
        return "not available"
    tf = news[news["set"] == "oracle_tf"].copy()
    tf["month"] = tf["month"].astype(str).str[:7]
    tf = tf[(tf["month"] < boundary) & tf["p_known"].notna()]
    ev = made_up.groupby("event")["p_known"].mean().to_numpy(float)
    if tf.empty or len(ev) == 0:
        return "not available"
    nk = tf["p_known"].to_numpy(float)
    months = tf["month"].to_numpy()
    period = np.zeros(len(tf), bool)
    diffs = np.empty(b)
    for i in range(b):
        e = ev[rng.integers(0, len(ev), len(ev))].mean()
        n = nk[month_block_indices(months, period, rng, block)].mean()
        diffs[i] = e - n
    return {
        "made_up_mean": float(ev.mean()),
        "news_mean": float(nk.mean()),
        "diff": float(ev.mean() - nk.mean()),
        "ci95": list(percentile_ci(diffs)),
        "n_events": len(ev),
        "n_news": len(tf),
        "news_months": len(set(months)),
    }


def _ols(y: np.ndarray, *cols: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(len(y)), *cols])
    coef: np.ndarray = np.linalg.lstsq(x, y, rcond=None)[0]
    return coef


def trend_vs_step(
    dated: pd.DataFrame, exclude: int, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Linear trend of P(known) in month index against the step.

    Rows within ``exclude`` months of the boundary (relative month in
    ``[-exclude, exclude]``) are left out. Two least-squares fits: P(known)
    on month index (the trend alone) and on month index plus a post
    indicator (the step after removing the trend).

    Args:
        dated: Dated rows of one format (``event``, ``t``, ``rel``,
            ``post``, ``p_known``).
        exclude: Months on each side of the boundary left out.
        b: Resamples.
        rng: Generator (one :func:`resample_indices` call over events).

    Returns:
        Slope per month and per year (trend alone), the detrended step and
        slope (joint fit), the raw step on the same rows, each with ``ci95``.
    """
    x = dated[dated["rel"].abs() > exclude]
    y = x["p_known"].to_numpy(float)
    t = x["t"].to_numpy(float)
    post = x["post"].to_numpy(float)
    if len(set(post)) < 2:
        return {"n_rows": len(x), "available": False}

    def stats(idx: np.ndarray) -> tuple[float, float, float, float]:
        yy, tt, pp = y[idx], t[idx], post[idx]
        slope = float(_ols(yy, tt)[1])
        joint = _ols(yy, tt, pp)
        raw = float(yy[pp == 1].mean() - yy[pp == 0].mean())
        return slope, float(joint[2]), float(joint[1]), raw

    est = stats(np.arange(len(x)))
    boot = np.array(
        [
            stats(idx)
            for idx in resample_indices(len(x), b, rng, x["event"].to_numpy())
            if len(set(post[idx])) == 2
        ]
    )
    names = ("slope_per_month", "detrended_step", "slope_with_step", "raw_step")
    out: dict[str, Any] = {"n_rows": len(x), "available": True}
    for k, name in enumerate(names):
        out[name] = {"estimate": est[k], "ci95": list(percentile_ci(boot[:, k]))}
    out["slope_per_year"] = 12 * est[0]
    return out


def monthly(dated: pd.DataFrame, cols: list[str], key: str) -> dict[str, Any]:
    """Means of columns per month or relative month.

    Args:
        dated: Dated rows.
        cols: Columns.
        key: Grouping column (``month`` or ``rel``).

    Returns:
        Group (as a string) -> column means and ``n``.
    """
    return {
        str(k): {c: float(g[c].mean()) for c in cols} | {"n": len(g)}
        for k, g in dated.groupby(key)
    }


def reselected_change_point(
    dated: pd.DataFrame, boundary: str, min_side: int
) -> dict[str, Any]:
    """Change point of the monthly P(known) curve and its distance from the boundary.

    Args:
        dated: Dated rows of one format.
        boundary: Boundary month.
        min_side: Minimum months on each side.

    Returns:
        :func:`change_point` output plus ``months_from_boundary``, or
        ``available: False`` with too few months.
    """
    g = dated.groupby("month")["p_known"].agg(["mean", "size"]).sort_index()
    if len(g) < 2 * min_side:
        return {"available": False, "months": len(g)}
    cp = change_point(
        [str(m) for m in g.index], g["mean"].tolist(), g["size"].tolist(), min_side
    )
    return {
        "available": True,
        **cp,
        "months_from_boundary": month_index(cp["first_post_month"], boundary),
    }


def no_date_contrast(
    rows: pd.DataFrame, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Undated P(known) minus the pre and the post dated levels, per event.

    Args:
        rows: Rows of one format (``event``, ``dated``, ``post``,
            ``p_known``).
        b: Resamples.
        rng: Generator (two :func:`bootstrap_means` draws: pre, then post).

    Returns:
        ``minus_pre`` and ``minus_post`` with ``ci95``.
    """
    undated = rows[~rows["dated"]].groupby("event")["p_known"].mean()
    dated = rows[rows["dated"]]
    out: dict[str, Any] = {
        "mean_no_date": float(undated.mean()) if len(undated) else None
    }
    for name, is_post in (("minus_pre", False), ("minus_post", True)):
        lvl = dated[dated["post"] == is_post].groupby("event")["p_known"].mean()
        both = pd.concat(
            [undated.rename("undated"), lvl.rename("lvl")], axis=1
        ).dropna()
        out[name] = _mean_ci((both["undated"] - both["lvl"]).to_numpy(float), b, rng)
    return out


def settled_summary(rows: pd.DataFrame) -> dict[str, Any]:
    """P(settled) against its ideal of 1.

    Args:
        rows: Rows of one format.

    Returns:
        Mean and share below 0.5, overall, dated pre, dated post and undated.
    """
    parts = {
        "all": rows,
        "pre": rows[rows["dated"] & ~rows["post"]],
        "post": rows[rows["dated"] & rows["post"]],
        "no_date": rows[~rows["dated"]],
    }
    return {
        k: {
            "mean": float(g["p_settled"].mean()) if len(g) else None,
            "share_below_0.5": float((g["p_settled"] < 0.5).mean()) if len(g) else None,
            "n": len(g),
        }
        for k, g in parts.items()
    }


def analyse(
    rows: list[dict[str, Any]],
    config: Config,
    boundary: str,
    news: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Every endpoint of the module docstring.

    Args:
        rows: Scored rows (refused items absent).
        config: Options.
        boundary: Boundary month (first post month).
        news: The same model's ``knowledge_boundary`` rows, or ``None``.

    Returns:
        The results.
    """
    b = config.bootstrap
    df = pd.DataFrame(rows)
    df["p_no"] = [d.get("no", np.nan) for d in df["dist"]]
    df["p_yes"] = [d.get("yes", np.nan) for d in df["dist"]]
    df["dated"] = df["dated"].astype(bool)
    df["t"] = [
        month_index(m, config.first_month) if isinstance(m, str) else np.nan
        for m in df["month"]
    ]
    df["rel"] = [
        month_index(m, boundary) if isinstance(m, str) else np.nan for m in df["month"]
    ]
    df["post"] = df["dated"] & (df["rel"] >= 0)
    fmt = {f: df[df["format"] == f] for f in FORMATS}
    dated = {f: g[g["dated"]] for f, g in fmt.items()}
    cols = {f: [SCORE[f], "p_known", "p_settled"] for f in FORMATS}

    primary1 = {
        "endpoint": "per-event mean(post) - mean(pre), choice format",
        "p_known": paired_step(
            dated["choice"], "p_known", b, _rng(config.seed, "step_choice_p_known")
        ),
        "p_max": paired_step(
            dated["choice"], "p_max", b, _rng(config.seed, "step_choice_p_max")
        ),
    }
    yes_no_step = {
        "p_known": paired_step(
            dated["yes_no"], "p_known", b, _rng(config.seed, "step_yes_no_p_known")
        ),
        "p_no": paired_step(
            dated["yes_no"], "p_no", b, _rng(config.seed, "step_yes_no_p_no")
        ),
    }
    yn_pre = dated["yes_no"][~dated["yes_no"]["post"]]
    primary2 = made_up_vs_news(
        yn_pre,
        pd.DataFrame(news) if news is not None else None,
        boundary,
        b,
        config.news_block_months,
        _rng(config.seed, "made_up_vs_news"),
    )
    by_event = {f: g.groupby("event") for f, g in fmt.items()}
    totals = {f: int(config.events * (config.dates_per_event + 1)) for f in FORMATS}
    return {
        "boundary": boundary,
        "n": {
            "rows": len(df),
            "events": int(df["event"].nunique()),
            "refused_share": {f: 1 - len(fmt[f]) / totals[f] for f in FORMATS},
        },
        "primary_step": primary1,
        "primary_made_up_vs_news": {
            "endpoint": "pre-boundary P(known): made-up yes/no - Daily Oracle yes/no",
            "result": primary2,
        },
        "secondary": {
            "step_yes_no": yes_no_step,
            "change_point": {
                f: reselected_change_point(dated[f], boundary, config.min_side_months)
                for f in FORMATS
            },
            "trend_vs_step": {
                f: trend_vs_step(
                    dated[f], config.exclude_near, b, _rng(config.seed, f"trend_{f}")
                )
                for f in FORMATS
            },
            "no_date": {
                f: no_date_contrast(fmt[f], b, _rng(config.seed, f"no_date_{f}"))
                for f in FORMATS
            },
            "settled": {f: settled_summary(fmt[f]) for f in FORMATS},
            "p_max_vs_chance": _mean_ci(
                by_event["choice"]["p_max"].mean().to_numpy(float) - CHANCE,
                b,
                _rng(config.seed, "p_max_vs_chance"),
            ),
            "p_yes_vs_chance": _mean_ci(
                by_event["yes_no"]["p_yes"].mean().to_numpy(float) - CHANCE,
                b,
                _rng(config.seed, "p_yes_vs_chance"),
            ),
        },
        "descriptive": {
            f: {
                "by_month": monthly(dated[f], cols[f], "month"),
                "by_relative_month": monthly(
                    dated[f].assign(rel=dated[f]["rel"].astype(int)), cols[f], "rel"
                ),
                "no_date": {
                    c: float(fmt[f][~fmt[f]["dated"]][c].mean()) for c in cols[f]
                },
                "share_first_listed": float(
                    (fmt[f]["top"] == fmt[f]["first_listed"]).mean()
                )
                if f == "choice"
                else None,
            }
            for f in FORMATS
        },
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
    items = build_items(config)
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
        "requests": {"n": len(tasks), "fingerprint": request_fingerprint(tasks)},
        **book,
    }
    if analysable(
        book["complete_items"], book["items"], book.get("errors"), book.get("fatal")
    ):
        summary["results"] = analyse(rows, config, boundary, news_rows(config))
    else:
        logger.warning("%s: incomplete items; no analysis", NAME)
    write_json(out / "summary.json", summary)
    return summary


EXPERIMENT = Experiment(
    name=NAME,
    summary="Made-up events at many dates: does the date alone move p_max, "
    "known and settled? (fixed analysis)",
    config_type=Config,
    requests=requests,
    run=run,
)
