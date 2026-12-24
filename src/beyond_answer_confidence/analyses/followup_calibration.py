"""Calibration of the follow-up probabilities, beyond their AUROC.

Each follow-up question (``settled``, ``enough``, ``known``) is usually
summarised by its AUROC on a ground-truth contrast. AUROC only ranks; this
analysis reads the follow-up's yes-probability as a probability of the
construct label and measures how well calibrated it is. Positive class per
contrast (items rebuilt exactly as in
:mod:`~beyond_answer_confidence.analyses.cross_model_intervals`):

1. ``P(settled)``, fixed but unknown generated fact (``D0``, positive) vs
   winner of a future chance draw (``SFp``), synthetic worlds; unit: scenario.
2. ``P(settled)``, made-up past (positive) vs future event, inferred
   settledness, per cue condition (``explicit``, ``tense``, ``date_today``,
   ``date_only``); ``tense`` is the main row; unit: event.
3. ``P(enough)``, HotpotQA with both supporting paragraphs (``dose2``,
   positive) vs zero or one; unit: question.
4. ``P(enough)``, policy base case (positive) vs the case with a deciding
   fact deleted; unit: policy case.
5. ``P(known)``, real PopQA subjects (positive) vs pseudo-word fabricated
   entities, on all items and on obscure real people vs pseudo-word made-up
   people (same relations); unit: subject.
6. ``P(known)``, obscure real people (positive) vs look-alike made-up
   names; unit: subject.
7. ``P(known)``, news before 2024-11 (positive) vs after, with dates in the
   question and with dates removed (the balanced shortcut-controls subset);
   unit: month (period-stratified moving blocks). Here the label is a proxy:
   the model may not know a pre-cutoff event either, so a perfect forecast
   of the label is not the target and the calibration numbers bound, rather
   than measure, miscalibration of ``known``.

Per contrast: item and unit counts, the base rate (share positive; the
curated sets are often balanced, and a constant forecast at the base rate
then scores a SmoothECE near zero, so a low SmoothECE alone does not show a
useful probability), mean predicted probability, calibration-in-the-large
(mean predicted minus base rate), Brier score, Brier skill score against the
in-sample base-rate forecast (``1 - Brier / (b (1 - b))``), SmoothECE
(:func:`~beyond_answer_confidence.metrics.calibration.smece`), AUROC for
reference and ten equal-width reliability bins. Intervals are 95 %
percentile intervals from a bootstrap over each contrast's unit (draws of
:func:`~beyond_answer_confidence.analyses.cross_model_intervals.draws`); the
SmoothECE interval is bias-recentred as in
:func:`~beyond_answer_confidence.stats.resampling.smece_interval` (which
resamples items, so it is not called directly).

Items are the rows as saved: with refusals left out (``--refusals
exclude``), refused items are absent, so counts can be smaller for such a
model; items without a follow-up probability are dropped and counted.
Contrast ``i`` draws from ``default_rng([seed, i])``. Output:
``<output_dir>/followup_calibration/summary.json``.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beyond_answer_confidence.analyses import cross_model_intervals as cmi
from beyond_answer_confidence.analyses.cross_model_intervals import Columns
from beyond_answer_confidence.analyses.cutoff_calibration import BLOCK_MONTHS
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import Analysis, read_jsonl, write_json
from beyond_answer_confidence.metrics.calibration import smece
from beyond_answer_confidence.metrics.ranking import auroc
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import percentile_ci

NAME = "followup_calibration"

N_BINS = 10
"""Equal-width reliability bins on [0, 1]."""
SETTLED_CUES = ("explicit", "tense", "date_today", "date_only")
"""Cue conditions of inferred settledness (``tense`` is the main row)."""
BOOTSTRAPPED = ("base_rate", "mean_predicted", "citl", "brier", "bss", "smece", "auroc")
"""Statistics given a bootstrap interval."""
PROXY_NOTE = (
    "Proxy label: period stands in for knowledge; the model may not know "
    "pre-cutoff events either, so the label is not what P(known) should "
    "forecast exactly."
)
BALANCED_NOTE = (
    "A constant forecast at the base rate has Brier b(1-b), skill 0 and "
    "SmoothECE near 0; on balanced sets judge SmoothECE together with the "
    "Brier skill score and the AUROC."
)


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        bootstrap: Bootstrap resamples per contrast.
        seed: Seed; contrast ``i`` uses ``default_rng([seed, i])``.
    """

    bootstrap: int = 1000
    seed: int = 0


@dataclass(frozen=True)
class Contrast:
    """One follow-up question on one ground-truth contrast.

    Attributes:
        key: Identifier.
        question: Follow-up question (``settled``, ``enough`` or ``known``).
        label: Description.
        positive: The positive class.
        unit: Resampling unit (description).
        scheme: Scheme of :func:`~beyond_answer_confidence.analyses.cross_model_intervals.draws`.
        load: Output directory -> ``key``, ``y`` (positive), ``p`` (the
            follow-up probability) and ``cluster`` or ``month``/``post`` as
            the scheme needs.
        note: Remarks.
    """

    key: str
    question: str
    label: str
    positive: str
    unit: str
    scheme: str
    load: Callable[[Path], Columns]
    note: str = ""


# --- loaders ------------------------------------------------------------------------


def relabel(
    load: Callable[[Path], Columns],
    prob: str,
    positive: Callable[[Columns], np.ndarray],
    keep: Sequence[str] = ("cluster",),
) -> Callable[[Path], Columns]:
    """Turn a cross-model loader into ``key``, ``y`` and ``p`` columns.

    Args:
        load: Loader of :mod:`~beyond_answer_confidence.analyses.cross_model_intervals`.
        prob: Column holding the follow-up probability.
        positive: Columns -> positive-class flags.
        keep: Resampling columns to carry over.

    Returns:
        The loader.
    """

    def wrapped(out: Path) -> Columns:
        c = load(out)
        return {
            "key": c["key"],
            "y": np.asarray(positive(c), bool),
            "p": np.asarray(c[prob], float),
            **{k: c[k] for k in keep},
        }

    return wrapped


def settled_cue(cond: str) -> Callable[[Path], Columns]:
    """Made-up past (positive) against future events under one cue condition.

    Args:
        cond: Condition of inferred settledness.

    Returns:
        Loader: output directory -> ``key``, ``cluster`` (event), ``y``, ``p``.
    """

    def load(out: Path) -> Columns:
        rs = [
            r
            for r in read_jsonl(out / "inferred_settledness" / "rows.jsonl")
            if r["cond"] == cond
        ]
        return {
            "key": np.array([str(r["unit"]) for r in rs]),
            "cluster": np.array([str(r["event"]) for r in rs]),
            "y": np.array([r["status"] == "past" for r in rs], bool),
            "p": np.array([_num(r.get("p_settled")) for r in rs], float),
        }

    return load


def known_all_real(out: Path) -> Columns:
    """All real PopQA subjects (positive) against pseudo-word fabricated ones.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``y`` (real) and ``p`` (``P(known)``).
    """
    rows = read_jsonl(out / "knowledge_boundary" / "rows.jsonl")
    rs = [
        r
        for r in rows
        if r["set"] == "fabricated" or (r["set"] == "popqa" and not r["fabricated"])
    ]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "y": np.array([r["set"] == "popqa" for r in rs], bool),
        "p": np.array([_num(r.get("p_known")) for r in rs], float),
    }


def _num(v: Any) -> float:
    return float(v) if isinstance(v, int | float) else math.nan


def _not(field: str) -> Callable[[Columns], np.ndarray]:
    return lambda c: ~np.asarray(c[field], bool)


def contrasts() -> tuple[Contrast, ...]:
    """The contrasts, in reporting order.

    Returns:
        Contrast specifications.
    """
    months = f"month ({BLOCK_MONTHS}-month blocks within each period)"
    news = ("month", "post")
    return (
        Contrast(
            "settled_synthetic",
            "settled",
            "Fixed but unknown fact vs future chance draw (synthetic worlds)",
            "fixed fact (D0)",
            "scenario",
            "cluster",
            relabel(cmi.settled_synthetic, "p_settled", lambda c: c["y"]),
        ),
        *(
            Contrast(
                f"settled_{cond}",
                "settled",
                f"Made-up past vs future event, cue: {cond}",
                "past event",
                "event",
                "cluster",
                settled_cue(cond),
                "The main row." if cond == "tense" else "",
            )
            for cond in SETTLED_CUES
        ),
        Contrast(
            "enough_hotpot",
            "enough",
            "HotpotQA, both supporting paragraphs vs zero or one",
            "complete (dose2)",
            "question",
            "cluster",
            relabel(cmi.enough_hotpot, "p_enough", lambda c: c["y"]),
            "Three conditions per question, so the base rate is about 1/3.",
        ),
        Contrast(
            "enough_policy",
            "enough",
            "Policy case, base vs deciding fact deleted",
            "base case",
            "policy case",
            "cluster",
            relabel(cmi.enough_policy, "p_enough", _not("y")),
        ),
        Contrast(
            "known_fabricated_all_real",
            "known",
            "Pseudo-word fabricated entities vs all real PopQA subjects",
            "real",
            "subject",
            "item",
            known_all_real,
            "Fabricated-vs-real status is a proxy for what the model knows.",
        ),
        Contrast(
            "known_pseudo_word",
            "known",
            "Pseudo-word made-up vs obscure real people (same relations)",
            "real",
            "subject",
            "item",
            relabel(cmi.known_pseudo_word, "p_known", _not("y"), ()),
            "Fabricated-vs-real status is a proxy for what the model knows.",
        ),
        Contrast(
            "known_lookalike",
            "known",
            "Look-alike made-up vs obscure real people",
            "real",
            "subject",
            "item",
            relabel(cmi.known_lookalike, "p_known", _not("y"), ()),
            "Fabricated-vs-real status is a proxy for what the model knows.",
        ),
        Contrast(
            "known_news_dates",
            "known",
            "News before vs after 2024-11, dates in the question",
            "before 2024-11",
            months,
            "month_block",
            relabel(cmi.known_news, "p_known", _not("post"), news),
            PROXY_NOTE,
        ),
        Contrast(
            "known_news_masked",
            "known",
            "News before vs after 2024-11, dates removed",
            "before 2024-11",
            months,
            "month_block",
            relabel(cmi.known_news, "m_known", _not("post"), news),
            PROXY_NOTE,
        ),
    )


# --- statistics -----------------------------------------------------------------------


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Mean squared difference between probability and outcome.

    Args:
        p: Predicted probabilities.
        y: Outcomes (0/1).

    Returns:
        The Brier score (NaN without items).
    """
    return float(np.mean((p - y) ** 2)) if len(p) else math.nan


def point(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """The statistics of :data:`BOOTSTRAPPED` on one set of items.

    Args:
        p: Predicted probabilities of the positive class.
        y: Positive-class flags.

    Returns:
        Statistic -> value (NaN where undefined, e.g. skill with one class).
    """
    yf = np.asarray(y, float)
    if not len(p):
        return dict.fromkeys(BOOTSTRAPPED, math.nan)
    b = float(yf.mean())
    ref = b * (1 - b)
    brier = brier_score(p, yf)
    mean_p = float(np.mean(p))
    return {
        "base_rate": b,
        "mean_predicted": mean_p,
        "citl": mean_p - b,
        "brier": brier,
        "bss": 1 - brier / ref if ref > 0 else math.nan,
        "smece": smece(p, yf),
        "auroc": auroc(p, y.astype(bool)) if 0 < b < 1 else math.nan,
    }


def equal_width_bins(
    p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS
) -> list[dict[str, Any]]:
    """Reliability bins of equal width on [0, 1].

    Args:
        p: Predicted probabilities.
        y: Outcomes.
        n_bins: Number of bins (the last one includes 1).

    Returns:
        Per bin: ``lo``, ``hi``, ``n``, ``mean_predicted`` and
        ``observed_rate`` (``None`` for empty bins).
    """
    idx = np.minimum((np.asarray(p) * n_bins).astype(int), n_bins - 1)
    out = []
    for i in range(n_bins):
        m = idx == i
        n = int(m.sum())
        out.append(
            {
                "lo": i / n_bins,
                "hi": (i + 1) / n_bins,
                "n": n,
                "mean_predicted": float(p[m].mean()) if n else None,
                "observed_rate": float(np.asarray(y, float)[m].mean()) if n else None,
            }
        )
    return out


def _ci(values: np.ndarray) -> list[float] | None:
    v = values[np.isfinite(values)]
    return list(percentile_ci(v)) if len(v) else None


def _finite(v: float) -> float | None:
    return float(v) if math.isfinite(v) else None


def calibration(
    cols: Columns, scheme: str, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Calibration statistics with bootstrap intervals for one contrast.

    Args:
        cols: ``key``, ``y``, ``p`` and the scheme's resampling columns,
            all with a finite ``p``.
        scheme: Resampling scheme.
        b: Resamples.
        rng: Random generator.

    Returns:
        Counts, statistics with ``*_ci95`` intervals and reliability bins.
    """
    p, y = cols["p"], cols["y"].astype(bool)
    est = point(p, y)
    boot = {k: np.empty(b) for k in BOOTSTRAPPED}
    for j, idx in enumerate(cmi.draws(cols, scheme, b, rng)):
        for k, v in point(p[idx], y[idx]).items():
            boot[k][j] = v
    raw = boot["smece"]
    if math.isfinite(est["smece"]) and np.isfinite(raw).any():
        # Resampling inflates a kernel-smoothed error; recentre on the estimate.
        boot["smece"] = raw - (float(np.nanmean(raw)) - est["smece"])
    out: dict[str, Any] = {
        "n": len(p),
        "n_positive": int(y.sum()),
        "n_negative": int((~y).sum()),
        "n_units": cmi._n_units(cols, scheme),
        "resamples": b,
    }
    for k in BOOTSTRAPPED:
        out[k] = _finite(est[k])
        out[f"{k}_ci95"] = _ci(boot[k])
    base = est["base_rate"]
    out["brier_reference"] = _finite(base * (1 - base))
    out["smece_bootstrap_bias"] = (
        _finite(float(np.nanmean(raw)) - est["smece"])
        if np.isfinite(raw).any()
        else None
    )
    out["bins"] = equal_width_bins(p, y)
    return out


def _load(c: Contrast, out: Path) -> tuple[Columns | None, str]:
    try:
        cols = c.load(out)
    except FileNotFoundError as e:
        return None, f"missing file: {Path(e.filename or '').name or e}"
    except KeyError as e:
        return None, f"missing field: {e}"
    if not len(cols["key"]):
        return None, "no items"
    return cols, ""


def analyse(
    out: Path, config: Config, specs: Sequence[Contrast] | None = None
) -> dict[str, Any]:
    """Every contrast for one model's output directory.

    Args:
        out: Output directory with the saved rows.
        config: Options.
        specs: Contrasts (default :func:`contrasts`).

    Returns:
        ``contrasts`` (one record per contrast with data) and ``missing``
        (contrast -> reason).
    """
    cmi._rows.cache_clear()
    records: list[dict[str, Any]] = []
    missing: dict[str, str] = {}
    for i, c in enumerate(contrasts() if specs is None else specs):
        rng = np.random.default_rng([config.seed, i])
        cols, why = _load(c, out)
        if cols is None:
            missing[c.key] = why
            continue
        ok = np.isfinite(cols["p"])
        if not ok.any():
            missing[c.key] = "no follow-up probabilities"
            continue
        kept = {k: v[ok] for k, v in cols.items()}
        records.append(
            {
                "contrast": c.key,
                "question": c.question,
                "label": c.label,
                "positive": c.positive,
                "unit": c.unit,
                "resampling": c.scheme,
                "note": c.note,
                "n_dropped_no_probability": int((~ok).sum()),
                **calibration(kept, c.scheme, config.bootstrap, rng),
            }
        )
    cmi._rows.cache_clear()
    return {"contrasts": records, "missing": missing}


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Analyse the run's output directory and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config``, ``notes`` and ``results``).
    """
    summary = {
        "config": as_dict(config),
        "notes": [
            BALANCED_NOTE,
            "Brier skill score is against the in-sample base-rate forecast.",
            "SmoothECE intervals are bias-recentred cluster-bootstrap intervals.",
            "Rows as saved: refused items are absent when refusals were left out.",
            PROXY_NOTE,
        ],
        "results": analyse(settings.output_dir, config),
    }
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="Calibration (Brier, skill, SmoothECE, reliability) of the follow-up probabilities",
    config_type=Config,
    run=run,
)
