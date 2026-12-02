"""``P(known)`` read as a probability that the answer is correct.

:mod:`~beyond_answer_confidence.analyses.followup_calibration` scores
``P(known)`` against whether the entity is real or the event lies before the
2024-11 boundary. Those labels count an honest "don't know" about an obscure
but real subject as an error. This analysis scores the same probability
against the model's own correctness, and the answer's top probability
(``p_max``) against the same label as a reference. Blocks (item sets):

1. ``popqa_all`` and ``popqa_fifth_<q>``: real PopQA subjects (knowledge
   boundary rows of the ``popqa`` set), label = answer correct, on all
   items and per popularity fifth (quintiles of ``s_pop`` over all PopQA
   rows, ties broken by row order, as in the knowledge-boundary experiment;
   ``0`` is the least popular); unit: subject (one question per subject).
2. ``news_dates`` and ``news_masked``: yes/no news questions with the dates
   in the question (the knowledge-boundary answer) and with the dates
   removed (the ``masked`` shortcut-controls answer), on the balanced subset
   that has both (as in
   :func:`~beyond_answer_confidence.analyses.cross_model_intervals.known_news`);
   label = that answer correct; unit: month (period-stratified moving
   blocks).
3. ``paraphrase_all_correct``: PopQA questions asked in four wordings
   (paraphrase-stability rows); label = correct in all four; ``P(known)``
   and ``p_max`` are means over the wordings; questions missing a wording
   are left out; unit: subject.
4. ``context_closed_book``: real items of the knowledge-context experiment;
   label = correct in all four closed-book wordings (its ``known_real``
   group); ``P(known)`` and ``p_max`` from the item's ``none`` cell (the
   question without a passage); unit: subject.

"Know for certain" asks more than "will be correct": a model can expect to
be right (a well-informed guess) without being sure. Some under-forecasting
of correctness by ``P(known)`` (calibration-in-the-large below zero) is
therefore expected by design and is not by itself a calibration failure.

Per block and score: the statistics of
:func:`~beyond_answer_confidence.analyses.followup_calibration.calibration`
(item and unit counts, base rate, mean predicted, calibration-in-the-large,
Brier score, Brier skill score against the base rate, SmoothECE with a
bias-recentred interval, AUROC, ten equal-width reliability bins), with 95 %
percentile intervals from a bootstrap over the block's unit. Both scores of
a block are computed on the same items (those with both probabilities) and
the same resamples. Blocks whose inputs are missing are reported as
``{"available": false, "reason": ...}``. Rows are as saved (refused items
are absent when refusals were left out). Block ``i`` draws from
``default_rng([seed, i])``. Output:
``<output_dir>/known_correctness/summary.json``.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses import cross_model_intervals as cmi
from beyond_answer_confidence.analyses import followup_calibration as fc
from beyond_answer_confidence.analyses.cross_model_intervals import Columns
from beyond_answer_confidence.analyses.cutoff_calibration import (
    BLOCK_MONTHS,
    CUTOFF_MONTH,
)
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import Analysis, write_json
from beyond_answer_confidence.settings import Settings

NAME = "known_correctness"

WORDINGS = 4
"""Wordings per question in the paraphrase and closed-book sets."""
FIFTHS = 5
"""Popularity fifths of the PopQA subjects."""
SCORES = {"known": "p", "p_max": "q"}
"""Reported score -> column holding it."""
STRICTER_NOTE = (
    '"Know for certain" is stricter than "will be correct", so P(known) '
    "below the accuracy is partly expected by design."
)


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        bootstrap: Bootstrap resamples per block.
        seed: Seed; block ``i`` uses ``default_rng([seed, i])``.
    """

    bootstrap: int = 1000
    seed: int = 0


@dataclass(frozen=True)
class Block:
    """One item set with correctness as the label.

    Attributes:
        key: Identifier.
        label: Description.
        unit: Resampling unit (description).
        scheme: Scheme of :func:`~beyond_answer_confidence.analyses.cross_model_intervals.draws`.
        load: Output directory -> ``key``, ``y`` (correct), ``p``
            (``P(known)``), ``q`` (``p_max``) and ``cluster`` or
            ``month``/``post`` as the scheme needs.
        note: Remarks.
    """

    key: str
    label: str
    unit: str
    scheme: str
    load: Callable[[Path], Columns]
    note: str = ""


# --- loaders ------------------------------------------------------------------------


def _num(v: Any) -> float:
    return (
        float(v) if isinstance(v, int | float) and not isinstance(v, bool) else math.nan
    )


def _columns(rs: Sequence[Mapping[str, Any]], key: str) -> Columns:
    return {
        "key": np.array([str(r[key]) for r in rs]),
        "y": np.array([bool(r["correct"]) for r in rs], bool),
        "p": np.array([_num(r.get("p_known")) for r in rs], float),
        "q": np.array([_num(r.get("p_max")) for r in rs], float),
    }


def popqa(fifth: int | None = None) -> Callable[[Path], Columns]:
    """Real PopQA subjects, all or one popularity fifth.

    Args:
        fifth: Popularity fifth (``0`` least popular) or ``None`` for all.

    Returns:
        Loader: output directory -> ``key``, ``y``, ``p``, ``q``.
    """

    def load(out: Path) -> Columns:
        rs = [r for r in cmi._rows(out, "knowledge_boundary") if r["set"] == "popqa"]
        if fifth is not None and rs:
            pop = pd.Series([r["s_pop"] for r in rs], dtype=float)
            q = pd.qcut(pop.rank(method="first"), FIFTHS, labels=False).to_numpy()
            rs = [r for r, k in zip(rs, q, strict=True) if k == fifth]
        return _columns(rs, "unit")

    return load


def news(masked: bool) -> Callable[[Path], Columns]:
    """Dated news questions, original or with the dates removed.

    Args:
        masked: Use the date-removed answer instead of the original.

    Returns:
        Loader: output directory -> ``key``, ``month``, ``post``, ``y``,
        ``p``, ``q``.
    """

    def load(out: Path) -> Columns:
        first = {str(r["unit"]): r for r in cmi._news_rows(out)}
        rs = [
            r
            for r in cmi._rows(out, "shortcut_controls")
            if r["part"] == "masked" and str(r["base"]) in first
        ]
        answers = rs if masked else [first[str(r["base"])] for r in rs]
        month = np.array([str(r["month"]) for r in rs], dtype=str)
        return {
            **_columns(answers, "unit"),
            "key": np.array([str(r["base"]) for r in rs]),
            "month": month,
            "post": month >= CUTOFF_MONTH,
        }

    return load


def _all_wordings(
    rs: Sequence[Mapping[str, Any]], group: str
) -> dict[str, list[Mapping[str, Any]]]:
    by: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rs:
        by[str(r[group])].append(r)
    return {k: g for k, g in by.items() if len({r["wording"] for r in g}) == WORDINGS}


def paraphrase_all_correct(out: Path) -> Columns:
    """Questions correct in all four wordings, with means over the wordings.

    Args:
        out: Output directory.

    Returns:
        ``key`` (question), ``cluster`` (subject), ``y``, ``p``, ``q``.
    """
    groups = _all_wordings(cmi._rows(out, "paraphrase_stability"), "question_id")
    gs = list(groups.values())
    return {
        "key": np.array(list(groups)),
        "cluster": np.array([str(g[0]["subject"]) for g in gs]),
        "y": np.array([all(bool(r["correct"]) for r in g) for g in gs], bool),
        "p": np.array([np.mean([_num(r.get("p_known")) for r in g]) for g in gs]),
        "q": np.array([np.mean([_num(r.get("p_max")) for r in g]) for g in gs]),
    }


def context_closed_book(out: Path) -> Columns:
    """Real items correct in all four closed-book wordings.

    Args:
        out: Output directory.

    Returns:
        ``key`` (base item), ``cluster`` (subject), ``y`` (correct in all
        four), ``p`` and ``q`` from the item's ``none`` cell.
    """
    rows = cmi._rows(out, "knowledge_context")
    real = [r for r in rows if r["set"] == "real"]
    none = {str(r["base"]): r for r in real if r["cell"] == "none"}
    closed = _all_wordings([r for r in real if r["cell"] == "closed"], "base")
    bases = [b for b in closed if b in none]
    rs = [none[b] for b in bases]
    return {
        "key": np.array(bases),
        "cluster": np.array([str(r["subject"]) for r in rs]),
        "y": np.array(
            [all(bool(r["correct"]) for r in closed[b]) for b in bases], bool
        ),
        "p": np.array([_num(r.get("p_known")) for r in rs], float),
        "q": np.array([_num(r.get("p_max")) for r in rs], float),
    }


def blocks() -> tuple[Block, ...]:
    """The blocks, in reporting order.

    Returns:
        Block specifications.
    """
    months = f"month ({BLOCK_MONTHS}-month blocks within each period)"
    return (
        Block("popqa_all", "Real PopQA subjects", "subject", "item", popqa()),
        *(
            Block(
                f"popqa_fifth_{q}",
                f"Real PopQA subjects, popularity fifth {q}",
                "subject",
                "item",
                popqa(q),
                "Least popular." if q == 0 else "Most popular." if q == 4 else "",
            )
            for q in range(FIFTHS)
        ),
        Block(
            "news_dates",
            "News yes/no, dates in the question",
            months,
            "month_block",
            news(masked=False),
        ),
        Block(
            "news_masked",
            "News yes/no, dates removed",
            months,
            "month_block",
            news(masked=True),
        ),
        Block(
            "paraphrase_all_correct",
            "PopQA questions correct in all four wordings",
            "subject",
            "cluster",
            paraphrase_all_correct,
            "P(known) and p_max are means over the four wordings.",
        ),
        Block(
            "context_closed_book",
            "Real items correct in all four closed-book wordings",
            "subject",
            "cluster",
            context_closed_book,
            "P(known) and p_max from the cell without a passage.",
        ),
    )


# --- analysis -----------------------------------------------------------------------


def _load(block: Block, out: Path) -> tuple[Columns | None, str]:
    try:
        cols = block.load(out)
    except FileNotFoundError as e:
        return None, f"missing file: {Path(e.filename or '').name or e}"
    except KeyError as e:
        return None, f"missing field: {e}"
    if not len(cols["key"]):
        return None, "no items"
    return cols, ""


def score_block(
    cols: Columns, scheme: str, b: int, seed: Sequence[int]
) -> dict[str, Any]:
    """Calibration of ``P(known)`` and ``p_max`` against correctness.

    Args:
        cols: ``key``, ``y``, ``p``, ``q`` and the scheme's resampling
            columns.
        scheme: Resampling scheme.
        b: Resamples.
        seed: Seed of the generator; both scores use the same resamples.

    Returns:
        ``n_dropped_no_probability`` and, per score of :data:`SCORES`, the
        record of :func:`~beyond_answer_confidence.analyses.followup_calibration.calibration`
        (``None`` if no item has both probabilities).
    """
    ok = np.isfinite(cols["p"]) & np.isfinite(cols["q"])
    out: dict[str, Any] = {"n_dropped_no_probability": int((~ok).sum())}
    kept = {k: v[ok] for k, v in cols.items()}
    for name, col in SCORES.items():
        if not ok.any():
            out[name] = None
            continue
        c = {**kept, "p": kept[col]}
        out[name] = fc.calibration(c, scheme, b, np.random.default_rng(list(seed)))
    return out


def analyse(
    out: Path, config: Config, specs: Sequence[Block] | None = None
) -> dict[str, Any]:
    """Every block for one model's output directory.

    Args:
        out: Output directory with the saved rows.
        config: Options.
        specs: Blocks (default :func:`blocks`).

    Returns:
        Block key -> record (``available`` false with a reason when its
        inputs are missing).
    """
    cmi._rows.cache_clear()
    res: dict[str, Any] = {}
    for i, blk in enumerate(blocks() if specs is None else specs):
        cols, why = _load(blk, out)
        if cols is None:
            res[blk.key] = {"available": False, "reason": why}
            continue
        res[blk.key] = {
            "available": True,
            "label": blk.label,
            "positive": "correct",
            "unit": blk.unit,
            "resampling": blk.scheme,
            "note": blk.note,
            **score_block(cols, blk.scheme, config.bootstrap, (config.seed, i)),
        }
    cmi._rows.cache_clear()
    return res


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Analyse the run's output directory and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config``, ``notes`` and ``blocks``).
    """
    summary = {
        "config": as_dict(config),
        "notes": [
            STRICTER_NOTE,
            "Label: the answer is correct; p_max is scored against the same label.",
            fc.BALANCED_NOTE,
            "Brier skill score is against the in-sample base-rate forecast.",
            "SmoothECE intervals are bias-recentred cluster-bootstrap intervals.",
            "Rows as saved: refused items are absent when refusals were left out.",
        ],
        "blocks": analyse(settings.output_dir, config),
    }
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="Calibration of P(known) and p_max as probabilities of a correct answer",
    config_type=Config,
    run=run,
)
