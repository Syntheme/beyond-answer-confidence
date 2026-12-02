"""The news change point selected on one half of the items, measured on the other.

The change point of the dated yes/no news panel and the statistics after it
(accuracy drop, calibration gap, gap left by a confidence-only recalibrator)
have so far been computed on the same items. This analysis separates the two
steps:

1. **Within-month splits.** For each of ``splits`` random splits, every
   month's items are divided 50/50 into halves A and B (seeded per split).
   The change point is selected on A with each selector:

   - ``accuracy_trend``: the weighted two-mean change point with at least
     ``min_side`` months per side (the selector of :mod:`accuracy_trend`);
   - ``knowledge_cutoff``: the selector of :mod:`knowledge_cutoff` (at least
     six months per side).

   On B, at A's month, the analysis computes the post-boundary gap (mean
   ``p_max`` minus correctness from that month on), the accuracy drop
   (accuracy before minus after) and the recalibrated gap: an isotonic map of
   correctness on ``p_max`` (the ``isotonic_p_max`` recalibrator of
   :mod:`forward_recalibration`) fitted on A's rows before the month and
   applied to B's rows from it on (mean mapped value minus correctness). The
   same three quantities are computed on B at the month selected on the full
   panel, for comparison.
2. **Alternating months.** Halves made of every other month (A the odd
   month positions, B the even ones, and swapped); one deterministic split
   each way, same quantities.

Output: ``<output_dir>/split_change_point/summary.json``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses import accuracy_trend, knowledge_cutoff
from beyond_answer_confidence.analyses.cutoff_calibration import NEWS_SET
from beyond_answer_confidence.analyses.forward_recalibration import make_models
from beyond_answer_confidence.analyses.rows import experiment_frame
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import Analysis, write_json
from beyond_answer_confidence.settings import Settings

NAME = "split_change_point"

QUANTITIES = ("post_gap", "accuracy_drop", "recalibrated_gap")
"""Held-out quantities measured on half B."""

TOP_MONTHS = 5
"""Selected months listed per selector (most frequent first)."""

Selector = Callable[[pd.DataFrame], dict[str, Any]]
Recalibrator = Callable[[pd.DataFrame], Callable[[pd.DataFrame], np.ndarray]]


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        splits: Random within-month splits.
        seed: Seed (split ``s`` uses the generator seeded ``(seed, s)``).
        min_side: Minimum months per side of the ``accuracy_trend`` selector.
        selectors: Selectors to run (``accuracy_trend``, ``knowledge_cutoff``).
    """

    splits: int = 1000
    seed: int = 0
    min_side: int = 3
    selectors: tuple[str, ...] = ("accuracy_trend", "knowledge_cutoff")


def selectors(min_side: int) -> dict[str, Selector]:
    """The available change-point selectors.

    Args:
        min_side: Minimum months per side of the ``accuracy_trend`` selector.

    Returns:
        Name -> function from rows to a change-point result.
    """
    return {
        "accuracy_trend": lambda d: accuracy_trend._select(d, min_side),
        "knowledge_cutoff": knowledge_cutoff.select,
    }


def held_out(
    a: pd.DataFrame, b: pd.DataFrame, month: str, recalibrator: Recalibrator
) -> dict[str, float]:
    """Quantities on half ``b`` at a first post-boundary month.

    Args:
        a: Selection half (its rows before ``month`` train the recalibrator).
        b: Measurement half.
        month: First month counted as after the boundary.
        recalibrator: Training rows -> predictor of P(correct) from ``p_max``.

    Returns:
        ``post_gap``, ``accuracy_drop`` and ``recalibrated_gap`` (NaN when a
        side is empty).
    """
    pre, post = b[b["month"] < month], b[b["month"] >= month]
    train = a[a["month"] < month]
    nan = float("nan")
    if len(post) == 0:
        return dict.fromkeys(QUANTITIES, nan)
    y = post["correct"].to_numpy(float)
    gap = float((post["p_max"].to_numpy(float) - y).mean())
    drop = float(pre["correct"].mean() - y.mean()) if len(pre) else nan
    recal = float(recalibrator(train)(post).mean() - y.mean()) if len(train) else nan
    return {"post_gap": gap, "accuracy_drop": drop, "recalibrated_gap": recal}


def within_month_halves(tf: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Assign half of each month's items to half A at random.

    Args:
        tf: Rows with ``month``.
        rng: Random generator (one ``permutation`` per month, in month order).

    Returns:
        Boolean mask of half A (``n // 2`` items per month; B gets the rest).
    """
    mask = np.zeros(len(tf), bool)
    for g in tf.groupby("month").indices.values():
        mask[rng.permutation(g)[: len(g) // 2]] = True
    return mask


def describe(values: np.ndarray) -> dict[str, float | int]:
    """Mean, median and 2.5/97.5 percentiles (NaNs ignored).

    Args:
        values: Values over splits.

    Returns:
        Summary with the number of finite values.
    """
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return {"n": 0}
    lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
    return {
        "n": len(v),
        "mean": float(v.mean()),
        "median": float(med),
        "p2_5": float(lo),
        "p97_5": float(hi),
    }


def full_panel(
    tf: pd.DataFrame, select: Selector, recalibrator: Recalibrator
) -> dict[str, Any]:
    """Selection and quantities on the whole panel (in-sample).

    Args:
        tf: Rows.
        select: Selector.
        recalibrator: Recalibrator.

    Returns:
        The change point and the three quantities at it, with the
        recalibrator fitted on the rows before the month.
    """
    cp = select(tf)
    return {
        "selected": cp,
        **held_out(tf, tf, cp["first_post_month"], recalibrator),
    }


def random_splits(
    tf: pd.DataFrame,
    select: Selector,
    fixed_month: str,
    recalibrator: Recalibrator,
    config: Config,
) -> dict[str, Any]:
    """Within-month splits: select on A, measure on B.

    Args:
        tf: Rows.
        select: Selector.
        fixed_month: Month selected on the full panel.
        recalibrator: Recalibrator.
        config: Options.

    Returns:
        Shares of the selected months, the share selecting ``fixed_month``
        and the distributions of the quantities on B at A's month and at
        ``fixed_month``.
    """
    months, at_sel, at_fixed = [], [], []
    for s in range(config.splits):
        mask = within_month_halves(tf, np.random.default_rng([config.seed, s]))
        a, b = tf[mask], tf[~mask]
        month = str(select(a)["first_post_month"])
        months.append(month)
        at_sel.append(held_out(a, b, month, recalibrator))
        at_fixed.append(held_out(a, b, fixed_month, recalibrator))
    counts = pd.Series(months).value_counts()
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    sel, fix = pd.DataFrame(at_sel), pd.DataFrame(at_fixed)
    n = config.splits
    return {
        "splits": n,
        "distinct_months": len(counts),
        "top_selected_months": {
            str(k): float(v / n) for k, v in counts.head(TOP_MONTHS).items()
        },
        "share_selecting_full_panel_month": float(
            np.mean(np.array(months) == fixed_month)
        ),
        "at_selected_month": {q: describe(sel[q].to_numpy(float)) for q in QUANTITIES},
        "at_full_panel_month": {
            q: describe(fix[q].to_numpy(float)) for q in QUANTITIES
        },
    }


def alternating_months(
    tf: pd.DataFrame, select: Selector, fixed_month: str, recalibrator: Recalibrator
) -> dict[str, Any]:
    """Halves of alternating months, one split each way.

    Args:
        tf: Rows.
        select: Selector.
        fixed_month: Month selected on the full panel.
        recalibrator: Recalibrator.

    Returns:
        ``odd_to_even`` (select on odd month positions, measure on even) and
        ``even_to_odd``: the selected change point and the quantities at it
        and at ``fixed_month``.
    """
    order = {m: i for i, m in enumerate(sorted(tf["month"].unique()))}
    odd = (tf["month"].map(order) % 2 == 1).to_numpy()
    out = {}
    for name, mask in (("odd_to_even", odd), ("even_to_odd", ~odd)):
        a, b = tf[mask], tf[~mask]
        cp = select(a)
        out[name] = {
            "selected": cp,
            "at_selected_month": held_out(a, b, cp["first_post_month"], recalibrator),
            "at_full_panel_month": held_out(a, b, fixed_month, recalibrator),
        }
    return out


def analyse(tf: pd.DataFrame, config: Config) -> dict[str, Any]:
    """Every selector, every split, on one model's news panel.

    Args:
        tf: Dated yes/no rows (``month``, ``p_max``, boolean ``correct``).
        config: Options.

    Returns:
        Counts and, per selector, the full-panel values, the within-month
        splits and the alternating-month splits.

    Raises:
        ValueError: For an unknown selector.
    """
    available = selectors(config.min_side)
    unknown = sorted(set(config.selectors) - set(available))
    if unknown:
        raise ValueError(f"unknown selectors: {unknown}")
    recalibrator: Recalibrator = make_models(1.0)["isotonic_p_max"]
    out: dict[str, Any] = {}
    for name in config.selectors:
        select = available[name]
        full = full_panel(tf, select, recalibrator)
        month = str(full["selected"]["first_post_month"])
        out[name] = {
            "full_panel": full,
            "within_month_splits": random_splits(
                tf, select, month, recalibrator, config
            ),
            "alternating_months": alternating_months(tf, select, month, recalibrator),
        }
    return {
        "n": len(tf),
        "months": int(tf["month"].nunique()),
        "selectors": out,
    }


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Read the dated yes/no news rows, analyse and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config`` and ``results``).
    """
    rows = experiment_frame(settings, "knowledge_boundary", dtype={"month": str})
    tf = rows[rows["set"] == NEWS_SET].reset_index(drop=True)
    tf["correct"] = tf["correct"].astype(bool)
    summary = {"config": as_dict(config), "results": analyse(tf, config)}
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="News change point selected on half the items, measured on the other half",
    config_type=Config,
    run=run,
)
