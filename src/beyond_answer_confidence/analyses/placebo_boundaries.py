"""Contiguous placebo boundaries for the every-map bounds across the cutoff.

Offline; reads the dated yes/no news rows. Two statistics bound from below
the mean absolute period-conditional calibration gap that a recalibration
of ``p_max`` can reach on both sides of a boundary:

- ``interval_partition``: the exact minimum over maps whose level sets are
  intervals of ``p_max`` (dynamic programming,
  :func:`beyond_answer_confidence.analyses.level_merging.best_interval_partition`;
  a lower bound for every monotone map);
- ``valuewise``: the bound for every function of ``p_max`` value by value
  (:func:`beyond_answer_confidence.stats.recalibration.lower_bound` on
  :func:`~beyond_answer_confidence.stats.recalibration.level_table`).

The existing null labels a random, scattered set of months "after". Here
the "after" period is instead a *contiguous* window placed entirely before
the real cutoff (:data:`CUTOFF_MONTH`), so each placebo has the same shape
as the real split. ``W`` is the number of months from the cutoff on in the
panel (read from the data). Placebo positions slide the after window
``[s, s + W)`` one month at a time over the months strictly before the
cutoff; three variants:

1. ``fixed_before``: before = every pre-cutoff month earlier than the
   window (at least ``min_before_months``); the real split is all months
   before the cutoff against all months from it. Both bounds grow when the
   per-value counts shrink, and every placebo has fewer before-items than
   the real split, so sizes are matched by *downsampling*: the real split
   and every placebo are subsampled (items without replacement) to one
   common pair of sizes, ``n_before`` = the smallest before set (the first
   position) and ``n_after`` = the smallest after set, ``repeats`` times;
   each statistic is the mean over repeats. Upsampling the placebos to the
   real sizes is impossible, and matching the real split to each placebo
   separately would give ``K`` different real values; one common size
   gives one real value computed exactly as every placebo.
2. ``equal_windows``: before = the ``W`` months immediately preceding the
   after window; the real split is recomputed the same way (the ``W``
   months before the cutoff against the ``W`` months from it). No
   subsampling: equal months give like-for-like sizes when months hold
   equal numbers of items (the item counts are reported).
3. ``reselected``: on each ``equal_windows`` panel (``2 W`` months) the
   change point of monthly accuracy is re-selected
   (:func:`beyond_answer_confidence.stats.changepoint.change_point`, the
   same ``min_side`` as :mod:`knowledge_cutoff`) and the bounds are
   computed at the selected split; the real panel gets the same treatment.
   This mimics choosing the real break from the data.

Per variant and statistic: the number of positions ``K``, the real value,
its rank (``1 +`` placebos at least as large; 1 is the largest), the
descriptive ``p = rank / (K + 1)``, the smallest attainable ``p = 1 / (K +
1)``, and the placebo mean, median, 95th percentile and maximum. Adjacent
windows share all but one month, so the placebos are strongly dependent
and ``p`` is descriptive, not a test level.

With (nearly) continuous ``p_max`` every value holds about one item, the
singleton partition reaches 0 and the comparison is not informative: the
analysis reports this and skips the placebos (also when the real bound is
0).

One generator seeded from ``Config.seed`` serves the ``fixed_before``
subsamples: the real split first, then each position in order; per repeat
one before draw, then one after draw.

Inputs: ``knowledge_boundary`` rows. Output:
``<output_dir>/placebo_boundaries/summary.json``.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses.cutoff_calibration import CUTOFF_MONTH
from beyond_answer_confidence.analyses.level_merging import (
    best_interval_partition,
    level_counts,
)
from beyond_answer_confidence.analyses.recalibration import news_frame
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import Analysis, write_json
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.changepoint import change_point
from beyond_answer_confidence.stats.recalibration import level_table, lower_bound

NAME = "placebo_boundaries"
STATISTICS = ("interval_partition", "valuewise")
DEPENDENCE_NOTE = (
    "adjacent placebo windows share all but one month, so the placebo "
    "statistics are strongly dependent; p is descriptive, not a test level"
)


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        seed: Seed of the ``fixed_before`` subsampling generator.
        repeats: Subsamples per split in ``fixed_before`` (statistics are
            averaged over them).
        min_before_months: Fewest earlier months a ``fixed_before`` placebo
            needs before its after window.
        min_side: Minimum months on each side of a re-selected change point
            (``knowledge_cutoff`` uses the
            :func:`~beyond_answer_confidence.stats.changepoint.change_point`
            default, 6).
        max_distinct_values: Above this many distinct ``p_max`` values the
            score is treated as continuous and the placebos are skipped.
    """

    seed: int = 0
    repeats: int = 20
    min_before_months: int = 12
    min_side: int = 6
    max_distinct_values: int = 1000


def bounds(tf: pd.DataFrame) -> dict[str, float]:
    """Both every-map bounds of one split.

    Args:
        tf: Rows with ``p_max``, ``correct`` and ``post``.

    Returns:
        ``interval_partition`` and ``valuewise`` (means over all items).
    """
    _, *counts = level_counts(
        tf["p_max"].to_numpy(float),
        tf["correct"].to_numpy(bool),
        tf["post"].to_numpy(bool),
    )
    return {
        "interval_partition": best_interval_partition(*counts)[0] / len(tf),
        "valuewise": lower_bound(level_table(tf)),
    }


def compare(
    real: dict[str, float], placebos: Sequence[dict[str, float]]
) -> dict[str, Any]:
    """Rank of the real value among placebo values, per statistic.

    Args:
        real: Real value per statistic.
        placebos: Placebo values per statistic, one dict per position.

    Returns:
        Per statistic: ``real``, ``rank`` (``1 +`` placebos at least as
        large), ``p`` (``rank / (K + 1)``), ``smallest_p`` and the placebo
        distribution; plus ``positions`` (``K``). Without placebos only
        ``real`` is given.
    """
    k = len(placebos)
    out: dict[str, Any] = {"positions": k}
    for s in STATISTICS:
        if k == 0:
            out[s] = {"real": real[s]}
            continue
        vals = np.array([pl[s] for pl in placebos])
        rank = 1 + int(np.sum(vals >= real[s]))
        out[s] = {
            "real": real[s],
            "rank": rank,
            "p": rank / (k + 1),
            "smallest_p": 1 / (k + 1),
            "placebo": {
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95)),
                "max": float(vals.max()),
            },
        }
    return out


def _span(months: Sequence[str]) -> str:
    return f"{months[0]}..{months[-1]}"


def _split(
    tf: pd.DataFrame, before: Sequence[str], after: Sequence[str]
) -> pd.DataFrame:
    rows = tf[tf["month"].isin(set(before) | set(after))]
    return rows.assign(post=rows["month"].isin(set(after)))


def _subsampled(
    tf: pd.DataFrame,
    n_before: int,
    n_after: int,
    repeats: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    pre_idx = np.flatnonzero(~tf["post"].to_numpy(bool))
    post_idx = np.flatnonzero(tf["post"].to_numpy(bool))
    draws = []
    for _ in range(repeats):
        pick = np.concatenate(
            [
                rng.choice(pre_idx, n_before, replace=False),
                rng.choice(post_idx, n_after, replace=False),
            ]
        )
        draws.append(bounds(tf.iloc[np.sort(pick)]))
    return {s: float(np.mean([d[s] for d in draws])) for s in STATISTICS}


def fixed_before(
    tf: pd.DataFrame,
    pre: Sequence[str],
    post: Sequence[str],
    config: Config,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """All earlier months against a ``W``-month window, at matched sizes.

    Args:
        tf: Dated yes/no rows (``month``, ``p_max``, ``correct``).
        pre: Months before the cutoff, in order.
        post: Months from the cutoff on, in order (``W`` of them).
        config: Options.
        rng: Random generator.

    Returns:
        :func:`compare` output plus the matched sizes and every window.
    """
    w = len(post)
    starts = range(config.min_before_months, len(pre) - w + 1)
    splits = [_split(tf, pre[:s], pre[s : s + w]) for s in starts]
    real = _split(tf, pre, post)
    sizes = [(int((~d["post"]).sum()), int(d["post"].sum())) for d in [real, *splits]]
    n_before = min(b for b, _ in sizes)
    n_after = min(a for _, a in sizes)
    real_stat = _subsampled(real, n_before, n_after, config.repeats, rng)
    placebos = [_subsampled(d, n_before, n_after, config.repeats, rng) for d in splits]
    return {
        **compare(real_stat, placebos),
        "n_before": n_before,
        "n_after": n_after,
        "windows": [
            {"before": _span(pre[:s]), "after": _span(pre[s : s + w]), **pl}
            for s, pl in zip(starts, placebos, strict=True)
        ],
    }


def _equal_panels(
    pre: Sequence[str], post: Sequence[str]
) -> tuple[tuple[list[str], list[str]], list[tuple[list[str], list[str]]]]:
    w = len(post)
    real = (list(pre[len(pre) - w :]), list(post))
    placebos = [
        (list(pre[s - w : s]), list(pre[s : s + w])) for s in range(w, len(pre) - w + 1)
    ]
    return real, placebos


def equal_windows(
    tf: pd.DataFrame, pre: Sequence[str], post: Sequence[str]
) -> dict[str, Any]:
    """``W`` months against the next ``W`` months, real and placebo alike.

    Args:
        tf: Dated yes/no rows (``month``, ``p_max``, ``correct``).
        pre: Months before the cutoff, in order.
        post: Months from the cutoff on, in order (``W`` of them).

    Returns:
        :func:`compare` output plus the real item counts and every window.
    """
    (rb, ra), panels = _equal_panels(pre, post)
    real = _split(tf, rb, ra)
    placebos = [bounds(_split(tf, b, a)) for b, a in panels]
    return {
        **compare(bounds(real), placebos),
        "real_n_before": int((~real["post"]).sum()),
        "real_n_after": int(real["post"].sum()),
        "windows": [
            {"before": _span(b), "after": _span(a), **pl}
            for (b, a), pl in zip(panels, placebos, strict=True)
        ],
    }


def reselected_split(tf: pd.DataFrame, min_side: int) -> tuple[str, dict[str, float]]:
    """Change point of monthly accuracy and both bounds at it.

    Args:
        tf: Rows of one panel (``month``, ``p_max``, ``correct``).
        min_side: Minimum months on each side.

    Returns:
        The selected first later month and the bounds at that split.
    """
    monthly = (
        tf.groupby("month")
        .agg(acc=("correct", "mean"), n=("correct", "size"))
        .sort_index()
    )
    cp = change_point(
        list(monthly.index), list(monthly["acc"]), list(monthly["n"]), min_side
    )
    first = str(cp["first_post_month"])
    return first, bounds(tf.assign(post=tf["month"] >= first))


def reselected(
    tf: pd.DataFrame, pre: Sequence[str], post: Sequence[str], min_side: int
) -> dict[str, Any]:
    """Bounds at the change point re-selected in each ``equal_windows`` panel.

    Args:
        tf: Dated yes/no rows (``month``, ``p_max``, ``correct``).
        pre: Months before the cutoff, in order.
        post: Months from the cutoff on, in order.
        min_side: Minimum months on each side of the change point.

    Returns:
        :func:`compare` output plus the real selected month and every
        panel's selected month. Without enough months for a change point,
        ``skipped`` says why.
    """
    (rb, ra), panels = _equal_panels(pre, post)
    if len(rb) + len(ra) < 2 * min_side:
        return {"skipped": f"panels of {len(rb) + len(ra)} months, need {2 * min_side}"}
    real_month, real = reselected_split(_split(tf, rb, ra), min_side)
    picked = [reselected_split(_split(tf, b, a), min_side) for b, a in panels]
    return {
        **compare(real, [p for _, p in picked]),
        "real_selected_month": real_month,
        "real_selected_at_cutoff": real_month == post[0],
        "placebo_selected_at_window_start": float(
            np.mean([m == a[0] for (_, a), (m, _) in zip(panels, picked, strict=True)])
        )
        if panels
        else None,
        "windows": [
            {"panel": _span(b + a), "selected": m, **p}
            for (b, a), (m, p) in zip(panels, picked, strict=True)
        ],
    }


def analyse(
    tf: pd.DataFrame, config: Config, cutoff: str = CUTOFF_MONTH
) -> dict[str, Any]:
    """Real bounds and the three placebo variants of one model's news panel.

    Args:
        tf: Dated yes/no rows (``month``, ``p_max``, ``correct``).
        config: Options.
        cutoff: First month of the real later period.

    Returns:
        Panel description, ``informative`` (with ``reason`` when not),
        ``real_full_panel`` bounds and, when informative, ``fixed_before``,
        ``equal_windows`` and ``reselected``.
    """
    tf = tf.assign(post=tf["month"] >= cutoff).reset_index(drop=True)
    months = sorted(tf["month"].unique())
    pre = [m for m in months if m < cutoff]
    post = [m for m in months if m >= cutoff]
    _, n_pre, _, n_post, _ = level_counts(
        tf["p_max"].to_numpy(float),
        tf["correct"].to_numpy(bool),
        tf["post"].to_numpy(bool),
    )
    out: dict[str, Any] = {
        "n": len(tf),
        "cutoff_month": cutoff,
        "months_before": len(pre),
        "months_after": len(post),
        "window_months": len(post),
        "distinct_values": len(n_pre),
        "values_seen_in_both_periods": int(np.sum((n_pre > 0) & (n_post > 0))),
        "dependence": DEPENDENCE_NOTE,
    }
    if len(n_pre) > config.max_distinct_values:
        reason = (
            f"{len(n_pre)} distinct p_max values (continuous score): singleton "
            "groups bring both bounds to about 0 by construction"
        )
        return out | {"informative": False, "reason": reason}
    out["real_full_panel"] = bounds(tf)
    if out["real_full_panel"]["interval_partition"] == 0 or not post:
        return out | {
            "informative": False,
            "reason": "the real interval-partition bound is 0, nothing to rank",
        }
    rng = np.random.default_rng(config.seed)
    variants: dict[str, Callable[[], dict[str, Any]]] = {
        "fixed_before": lambda: fixed_before(tf, pre, post, config, rng),
        "equal_windows": lambda: equal_windows(tf, pre, post),
        "reselected": lambda: reselected(tf, pre, post, config.min_side),
    }
    return out | {"informative": True} | {k: f() for k, f in variants.items()}


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Read the dated yes/no news rows, analyse and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config`` and ``results``).
    """
    summary = {
        "config": as_dict(config),
        "results": analyse(news_frame(settings), config),
    }
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="Contiguous placebo boundaries for the every-map bounds across the cutoff",
    config_type=Config,
    run=run,
)
