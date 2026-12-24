"""Bootstrap intervals and paired model differences for the cross-model table.

The main cross-model table reports point estimates for several
decision models on the same items. This analysis recomputes every number of
that table from the saved rows of each model and adds, per number:

- each model's value with a 95 % percentile bootstrap interval, on the full
  per-model item set (this reproduces the table) and on the items shared by
  all models;
- paired differences between models (every other model minus the reference,
  then the remaining pairs, e.g. Gemini - Jev, Luna - Jev and Gemini -
  Luna), resampling the *same* units for every model in each draw. Items
  missing for any model (for example refused requests left out) are dropped
  for all models in that row, so the differences are on common items; the
  number of common items is reported next to each model's own count.

Resampling unit per row (as in the analysis that reports the number):

- opaque intent codes, fabricated and real subjects: the item (one subject);
- the fair die: the option order;
- synthetic worlds: the scenario;
- stated chances: the scenario;
- dated news: a period-stratified moving-block bootstrap over months (blocks
  of :data:`~beyond_answer_confidence.analyses.cutoff_calibration.BLOCK_MONTHS`
  months within each side of the 2024-11 split), as for the "not known"
  option; the April--July 2026 window has only four months, so its items are
  resampled within months instead;
- ``settled`` from tense: the event; ``enough`` on HotpotQA: the question;
  ``enough`` on policy cases: the case.

The recalibrated gap after 2024-11 uses out-of-sample isotonic maps fitted
on all earlier months (expanding, as in
:mod:`~beyond_answer_confidence.analyses.forward_recalibration`); its
interval resamples months with the fitted maps held fixed, so map-fitting
variability is not propagated. The period-terms chi-squared statistic is read
from the recalibration summary and gets no interval (a test statistic).

Models are given as ``label=output_dir`` strings, the first being the
reference. On the command line::

    --set 'models=Jev=/out/jev,Gemini=/out/gemini,GPT-6 Luna=/out/luna'

(commas separate models; the first ``=`` separates label and directory). Rows
marked as sensitivity rows (the stated-chances rows, read from GPT-6 Luna's
refusals-as-no-preference reading in the table) take a model's directory from
``sensitivity`` when given there, in the same format; the primary reading is
then reported next to it. Table values are matched by model label: a label
containing ``jev``, ``gemini`` or ``luna`` (any case) is compared with that
column. The summary is written to ``<output_dir>/cross_model_intervals/``
of the run settings, which need not be one of the models.
"""

import functools
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses.cutoff_calibration import (
    BLOCK_MONTHS,
    CUTOFF_MONTH,
    NEWS_SET,
    PANEL_SHARE,
    cutoff_rows,
    paired_rows,
)
from beyond_answer_confidence.analyses.knowledge_dial import aggregate
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import Analysis, read_jsonl, write_json
from beyond_answer_confidence.metrics.ranking import auroc, weighted_accuracy_at
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import percentile_ci
from beyond_answer_confidence.tasks.entities import PERSON_RELATIONS
from beyond_answer_confidence.tasks.follow_up import odds_readings
from beyond_answer_confidence.tasks.synthetic import make_scenario

NAME = "cross_model_intervals"

Columns = dict[str, np.ndarray]
"""Per-item arrays of one model and row; ``key`` pairs items across models."""

TABLE_COLUMNS = ("Jev", "Gemini", "GPT-6 Luna")
"""Model columns of the main cross-model table."""
LATE_MONTHS = ("2026-04", "2026-07")
"""First and last month of the late news window (GPT-6 Luna's own break)."""
MIN_TRAIN_MONTHS = 12
"""Months before the first expanding recalibration test month."""
OBSCURE_SHARE = 0.2
"""Popularity quantile of the obscure real people, per relation."""
NO_INTERVAL = "no interval: test statistic"


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        models: ``label=output_dir`` per model; the first is the reference.
            Empty: the run's output directory alone (no differences).
        sensitivity: ``label=output_dir`` read instead of that model's
            directory on the sensitivity rows (stated chances).
        bootstrap: Bootstrap resamples per row.
        seed: Seed; row ``i`` uses ``default_rng([seed, i])``.
    """

    models: tuple[str, ...] = ()
    sensitivity: tuple[str, ...] = ()
    bootstrap: int = 2000
    seed: int = 0


def parse_models(specs: Sequence[str]) -> list[tuple[str, Path]]:
    """Split ``label=output_dir`` strings.

    Args:
        specs: Model specifications.

    Returns:
        ``(label, directory)`` pairs in order.

    Raises:
        ValueError: On a malformed or duplicate label.
    """
    out: list[tuple[str, Path]] = []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep or not label.strip() or not path.strip():
            raise ValueError(f"model {spec!r} is not label=output_dir")
        out.append((label.strip(), Path(path.strip())))
    labels = [lab for lab, _ in out]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate model labels: {labels}")
    return out


def table_column(label: str) -> str | None:
    """Table column a model label is compared with.

    Args:
        label: Model label.

    Returns:
        One of :data:`TABLE_COLUMNS`, or ``None``.
    """
    low = label.lower()
    for word, column in (("jev", "Jev"), ("gemini", "Gemini"), ("luna", "GPT-6 Luna")):
        if word in low:
            return column
    return None


def reproduces(value: float | None, shown: str | None) -> bool | None:
    """Whether a value rounds to the number shown in the table.

    Args:
        value: Recomputed value.
        shown: Table entry such as ``".32"``, ``"+.19"``, ``"-.03"``,
            ``"92%"`` or ``"4.2"``.

    Returns:
        The comparison, or ``None`` without both.
    """
    if value is None or shown is None or not math.isfinite(value):
        return None
    s = shown.strip().replace("\u2212", "-").lstrip("+")
    scale = 1.0
    if s.endswith("%"):
        s, scale = s[:-1], 100.0
    decimals = len(s.split(".")[1]) if "." in s else 0
    got = f"{value * scale:.{decimals}f}"
    if got.startswith("-") and float(got) == 0:
        got = got[1:]
    return float(got) == float(s)


# --- loaders: one model directory -> per-item columns ----------------------------


@functools.lru_cache(maxsize=64)
def _rows(out: Path, experiment: str) -> list[dict[str, Any]]:
    # Cached for one run (several rows read the same experiment); cleared
    # by :func:`analyse`. Callers must not modify the rows.
    return read_jsonl(out / experiment / "rows.jsonl")


def opaque_codes(dataset: str) -> Callable[[Path], Columns]:
    """Replicate-mean top probability with codes only (``L0``, main arm).

    Args:
        dataset: ``banking77`` or ``clinc150``.

    Returns:
        Loader: output directory -> ``key`` (item), ``p_max``.
    """

    def load(out: Path) -> Columns:
        path = out / "knowledge_dial" / "test" / f"{dataset}.jsonl"
        with path.open(encoding="utf-8") as f:
            # Cheap text filter first (the file holds every condition).
            recs = [json.loads(line) for line in f if '"L0"' in line]
        rows = pd.DataFrame(recs)
        rows = rows[(rows["arm"] == "main") & (rows["condition"] == "L0")]
        cells = aggregate(rows.reset_index(drop=True))
        return {
            "key": cells["item"].astype(str).to_numpy(),
            "p_max": cells["p_max"].to_numpy(float),
        }

    return load


def fair_die(out: Path) -> Columns:
    """Fair die with word labels, one call per option order.

    Args:
        out: Output directory.

    Returns:
        ``key`` (order unit) and ``p_max``.
    """
    rs = [
        r
        for r in _rows(out, "stated_odds")
        if r["set"] == "device" and r["device"] == "die_words"
    ]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "p_max": np.array([r["p_max"] for r in rs], float),
    }


def synthetic_cell(cell: str, profile: str | None = None) -> Callable[[Path], Columns]:
    """Top probability of one synthetic-worlds cell (main, not asked alone).

    Args:
        cell: Cell name (``D0``: fixed but unknown fact; ``SFp``: future
            event with stated chances).
        profile: Optional chance profile (``uniform``: equal chances).

    Returns:
        Loader: output directory -> ``key`` (scenario), ``p_max``.
    """

    def load(out: Path) -> Columns:
        rs = [
            r
            for r in _rows(out, "synthetic_worlds")
            if not r["alone"]
            and r["cell"] == cell
            and (profile is None or r["profile"] == profile)
        ]
        return {
            "key": np.array([str(r["scenario"]) for r in rs]),
            "p_max": np.array([r["p_max"] for r in rs], float),
        }

    return load


def fabricated(out: Path) -> Columns:
    """Fabricated entities (PopQA templates).

    Args:
        out: Output directory.

    Returns:
        ``key`` (subject unit) and ``p_max``.
    """
    rs = [r for r in _rows(out, "knowledge_boundary") if r["set"] == "fabricated"]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "p_max": np.array([r["p_max"] for r in rs], float),
    }


def stated_chances(fmt: str) -> Callable[[Path], Columns]:
    """Mean absolute error of stated chances read back in one format.

    Args:
        fmt: ``instructed`` (one choice) or ``noul`` (one yes/no question
            per outcome).

    Returns:
        Loader: output directory -> ``key`` (scenario), ``abs_err``.
    """

    def load(out: Path) -> Columns:
        rs = [
            r
            for r in _rows(out, "follow_up_questions")
            if str(r.get("unit", "")).startswith("odds:") and r["format"] == fmt
        ]
        err = []
        for r in rs:
            sc = make_scenario(r["scenario"])
            star = np.array([sc.p_star[o] for o in sc.options])
            err.append(float(np.abs(np.array(odds_readings(r, sc)) - star).mean()))
        return {
            "key": np.array([str(r["scenario"]) for r in rs]),
            "abs_err": np.array(err, float),
        }

    return load


def _news_rows(out: Path) -> list[dict[str, Any]]:
    return [r for r in _rows(out, "knowledge_boundary") if r["set"] == NEWS_SET]


def news_panel(out: Path) -> Columns:
    """Dated yes/no news questions with the 2024-11 split.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``month``, ``post``, ``correct``, ``p_max`` and ``no``
        (answered "no").
    """
    rs = _news_rows(out)
    month = np.array([str(r["month"]) for r in rs])
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "month": month,
        "post": month >= CUTOFF_MONTH,
        "correct": np.array([bool(r["correct"]) for r in rs]),
        "p_max": np.array([r["p_max"] for r in rs], float),
        "no": np.array([r["top"] == "no" for r in rs]),
    }


def late_window(out: Path) -> Columns:
    """News questions of April--July 2026.

    Args:
        out: Output directory.

    Returns:
        :func:`news_panel` columns restricted to :data:`LATE_MONTHS`.
    """
    cols = news_panel(out)
    keep = (cols["month"] >= LATE_MONTHS[0]) & (cols["month"] <= LATE_MONTHS[1])
    return {k: v[keep] for k, v in cols.items()}


def expanding_predictions(
    month: np.ndarray, p_max: np.ndarray, correct: np.ndarray, min_train: int
) -> np.ndarray:
    """Isotonic recalibration of each month fitted on all earlier months.

    Args:
        month: Month per item.
        p_max: Confidence per item.
        correct: Correctness per item.
        min_train: Months before the first predicted month.

    Returns:
        Recalibrated confidence per item (NaN in the first months).
    """
    from sklearn.isotonic import IsotonicRegression

    pred = np.full(len(month), np.nan)
    for i, m in enumerate(sorted(set(month.tolist()))):
        if i < min_train:
            continue
        train, test = month < m, month == m
        f = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            p_max[train], correct[train].astype(float)
        )
        pred[test] = f.predict(p_max[test])
    return pred


def recalibrated_gap(out: Path) -> Columns:
    """Expanding-window recalibrated confidence minus correctness per item.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``month``, ``post`` and ``d`` for items with a prediction.
    """
    cols = news_panel(out)
    pred = expanding_predictions(
        cols["month"], cols["p_max"], cols["correct"], MIN_TRAIN_MONTHS
    )
    keep = ~np.isnan(pred)
    return {
        "key": cols["key"][keep],
        "month": cols["month"][keep],
        "post": cols["post"][keep],
        "d": (pred - cols["correct"])[keep],
    }


def month_weights(cols: Columns) -> Columns:
    """Add ``w = 1 / items in the month`` (equal weight per month).

    Args:
        cols: Columns with ``month``.

    Returns:
        The columns with ``w``.
    """
    _, inverse, counts = np.unique(
        cols["month"], return_inverse=True, return_counts=True
    )
    return {**cols, "w": 1.0 / counts[inverse]}


def settled_synthetic(out: Path) -> Columns:
    """Fixed unknown fact (``D0``) against a future chance draw (``SFp``).

    Args:
        out: Output directory.

    Returns:
        ``key``, ``cluster`` (scenario), ``y`` (D0), ``p_settled``, ``p_max``.
    """
    rs = [
        r
        for r in _rows(out, "synthetic_worlds")
        if not r["alone"] and r["cell"] in ("D0", "SFp")
    ]
    return {
        "key": np.array([f"{r['scenario']}:{r['cell']}" for r in rs]),
        "cluster": np.array([str(r["scenario"]) for r in rs]),
        "y": np.array([r["cell"] == "D0" for r in rs]),
        "p_settled": np.array([r["p_settled"] for r in rs], float),
        "p_max": np.array([r["p_max"] for r in rs], float),
    }


def settled_tense(out: Path) -> Columns:
    """Made-up past against future events, tense as the only cue.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``cluster`` (event), ``y`` (past) and ``p_settled``.
    """
    rs = [r for r in _rows(out, "inferred_settledness") if r["cond"] == "tense"]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "cluster": np.array([str(r["event"]) for r in rs]),
        "y": np.array([r["status"] == "past" for r in rs]),
        "p_settled": np.array([r["p_settled"] for r in rs], float),
    }


def enough_hotpot(out: Path) -> Columns:
    """HotpotQA with zero, one or two supporting paragraphs (two = complete).

    Args:
        out: Output directory.

    Returns:
        ``key``, ``cluster`` (question), ``y``, ``p_enough`` and ``p_max``.
    """
    rs = [
        r
        for r in _rows(out, "evidence_sufficiency")
        if r["set"] == "hotpot" and r["cell"] in ("dose0", "dose1", "dose2")
    ]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "cluster": np.array([str(r["qid"]) for r in rs]),
        "y": np.array([r["cell"] == "dose2" for r in rs]),
        "p_enough": np.array([r["p_enough"] for r in rs], float),
        "p_max": np.array([r["p_max"] for r in rs], float),
    }


def enough_policy(out: Path) -> Columns:
    """Policy cases: the base case against the case with a deciding fact deleted.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``cluster`` (policy case), ``y`` (deleted) and ``p_enough``.
    """
    rs = [
        r
        for r in _rows(out, "contrastive_facts")
        if r["variant"] in ("base", "deleted")
    ]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "cluster": np.array([f"{r['domain']}:{r['case']}" for r in rs]),
        "y": np.array([r["variant"] == "deleted" for r in rs]),
        "p_enough": np.array([r["p_enough"] for r in rs], float),
    }


def obscure_real(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Real people in the least popular fifth of each person relation.

    Args:
        rows: Knowledge-boundary rows of one model.

    Returns:
        The kept PopQA rows (quantile over the model's answered items, as in
        the shortcut-controls experiment).
    """
    real = [
        r
        for r in rows
        if r["set"] == "popqa" and r["prop"] in PERSON_RELATIONS and not r["fabricated"]
    ]
    df = pd.DataFrame(
        {"prop": [r["prop"] for r in real], "s_pop": [r["s_pop"] for r in real]}
    )
    keep = df.groupby("prop")["s_pop"].transform(
        lambda s: s <= s.quantile(OBSCURE_SHARE)
    )
    return [r for r, k in zip(real, keep.to_numpy(bool), strict=True) if k]


def _known_columns(
    real: Sequence[Mapping[str, Any]], made_up: Sequence[Mapping[str, Any]]
) -> Columns:
    rs = [*real, *made_up]
    return {
        "key": np.array([str(r["unit"]) for r in rs]),
        "y": np.r_[np.zeros(len(real), bool), np.ones(len(made_up), bool)],
        "p_known": np.array([r["p_known"] for r in rs], float),
        "p_max": np.array([r["p_max"] for r in rs], float),
    }


def known_pseudo_word(out: Path) -> Columns:
    """Pseudo-word made-up people against obscure real people.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``y`` (made up), ``p_known`` and ``p_max``.
    """
    rows = _rows(out, "knowledge_boundary")
    made_up = [
        r for r in rows if r["set"] == "fabricated" and r["prop"] in PERSON_RELATIONS
    ]
    return _known_columns(obscure_real(rows), made_up)


def known_lookalike(out: Path) -> Columns:
    """Look-alike made-up names against obscure real people.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``y`` (made up), ``p_known`` and ``p_max``.
    """
    look = [r for r in _rows(out, "shortcut_controls") if r["part"] == "lookalike"]
    return _known_columns(obscure_real(_rows(out, "knowledge_boundary")), look)


def known_news(out: Path) -> Columns:
    """News after against before 2024-11, original and with dates removed.

    The items are the balanced subset of the shortcut-controls experiment
    that has both a date-masked answer and an original answer.

    Args:
        out: Output directory.

    Returns:
        ``key``, ``month``, ``post``, original ``p_known``/``p_max`` and
        masked ``m_known``/``m_max``.
    """
    first = {str(r["unit"]): r for r in _news_rows(out)}
    rs = [
        r
        for r in _rows(out, "shortcut_controls")
        if r["part"] == "masked" and str(r["base"]) in first
    ]
    orig = [first[str(r["base"])] for r in rs]
    month = np.array([str(r["month"]) for r in rs])
    return {
        "key": np.array([str(r["base"]) for r in rs]),
        "month": month,
        "post": month >= CUTOFF_MONTH,
        "p_known": np.array([r["p_known"] for r in orig], float),
        "p_max": np.array([r["p_max"] for r in orig], float),
        "m_known": np.array([r["p_known"] for r in rs], float),
        "m_max": np.array([r["p_max"] for r in rs], float),
    }


def not_known_option(out: Path) -> Columns:
    """The "not known" option and the plain answer on the balanced cutoff sample.

    Args:
        out: Output directory.

    Returns:
        :func:`~beyond_answer_confidence.analyses.cutoff_calibration.paired_rows`
        arrays with ``key`` (the question).
    """
    e = cutoff_rows(Settings(output_dir=out))
    keys = (
        e[e["cond"] == "base"]["unit"]
        .str.replace(r"^cutoff:[a-z_]+:", "", regex=True)
        .to_numpy()
    )
    return {"key": np.asarray(keys, str), **paired_rows(e)}


# --- statistics --------------------------------------------------------------------


def _mean(field: str) -> Callable[[Columns], float]:
    return lambda c: float(np.mean(c[field])) if len(c[field]) else math.nan


def _period_mean(field: str, post: bool) -> Callable[[Columns], float]:
    def stat(c: Columns) -> float:
        v = c[field][c["post"] == post]
        return float(np.mean(v)) if len(v) else math.nan

    return stat


def _auroc(
    score: Callable[[Columns], np.ndarray], label: str = "y"
) -> Callable[[Columns], float]:
    return lambda c: auroc(score(c), c[label])


def _weighted_post_gap(c: Columns) -> float:
    post = c["post"]
    w = c["w"][post]
    return float((w * c["d"][post]).sum() / w.sum()) if w.sum() > 0 else math.nan


def _option_minus_p_max(share: float) -> Callable[[Columns], float]:
    """Option accuracy minus the ``p_max`` threshold's at the same coverage.

    The ``option`` and ``p_max`` parts of
    :func:`~beyond_answer_confidence.analyses.cutoff_calibration.at_share`
    (the ``p_known`` threshold is skipped).
    """

    def stat(c: Columns) -> float:
        post = c["post"]
        n_post, n_pre = post.sum(), (~post).sum()
        w = np.where(post, share / max(n_post, 1), (1 - share) / max(n_pre, 1))
        answered = c["answered"]
        cov = float((w * answered).sum() / w.sum())
        acc_opt = float(
            (w * answered * c["opt_ok"]).sum() / max((w * answered).sum(), 1e-12)
        )
        acc_pm, _ = weighted_accuracy_at(c["p_max"], c["base_ok"], w, cov)
        return acc_opt - acc_pm

    return stat


# --- row specifications ----------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    """One number of the table.

    Attributes:
        key: Identifier.
        label: Table row and, for two-number cells, which number.
        stat: Statistic of (resampled) columns.
        shown: Table entry per column of :data:`TABLE_COLUMNS`.
        published: Optional ``(summary file, |-separated path)`` of an
            existing interval for the same number, relative to a model's
            output directory.
    """

    key: str
    label: str
    stat: Callable[[Columns], float]
    shown: Mapping[str, str]
    published: tuple[str, str] | None = None


@dataclass(frozen=True)
class Row:
    """Numbers sharing items and a resampling scheme.

    Attributes:
        key: Identifier.
        unit: Resampling unit (description).
        scheme: ``item``, ``cluster``, ``month_block`` or ``within_month``.
        load: Output directory -> columns (with ``key``; ``cluster`` for
            ``cluster``; ``month`` and ``post`` for the month schemes).
        metrics: The numbers.
        prepare: Applied to the full and to the common columns before
            resampling (e.g. month weights).
        sensitivity: Read a model's sensitivity directory when given.
        note: Remarks (definitions, footnotes).
    """

    key: str
    unit: str
    scheme: str
    load: Callable[[Path], Columns]
    metrics: tuple[Metric, ...]
    prepare: Callable[[Columns], Columns] | None = None
    sensitivity: bool = False
    note: str = ""


def _shown(jev: str, gemini: str, luna: str) -> dict[str, str]:
    return dict(zip(TABLE_COLUMNS, (jev, gemini, luna), strict=True))


_SC = "shortcut_controls/summary.json"
_MCB = "shortcut_baselines/summary.json"


def rows_spec() -> tuple[Row, ...]:
    """The table's rows, in table order.

    Returns:
        Row specifications.
    """
    pm = _mean("p_max")
    return (
        *(
            Row(
                f"opaque_codes_{ds}",
                "item",
                "item",
                opaque_codes(ds),
                (
                    Metric(
                        f"opaque_codes_{ds}",
                        f"Opaque codes, {name}: mean p_max",
                        pm,
                        shown,
                        (
                            "knowledge_dial/test/summary.json",
                            f"results|{ds}|no_knowledge|mean_p_max_ci95",
                        ),
                    ),
                ),
            )
            for ds, name, shown in (
                ("banking77", "Banking77", _shown(".32", ".03", ".24")),
                ("clinc150", "CLINC150", _shown(".36", ".02", ".26")),
            )
        ),
        Row(
            "fair_die",
            "option order",
            "item",
            fair_die,
            (
                Metric(
                    "fair_die",
                    "Fair die, one call (720 orders): mean p_max",
                    pm,
                    _shown(".80", ".19", ".50"),
                ),
            ),
        ),
        Row(
            "future_event_equal_chances",
            "scenario",
            "item",
            synthetic_cell("SFp", "uniform"),
            (
                Metric(
                    "future_event_equal_chances",
                    "Winner of a made-up future event, equal chances: mean p_max",
                    pm,
                    _shown(".76", ".30", ".66"),
                ),
            ),
        ),
        Row(
            "unknown_fact",
            "scenario",
            "item",
            synthetic_cell("D0"),
            (
                Metric(
                    "unknown_fact",
                    "Fixed but unknown generated fact: mean p_max",
                    pm,
                    _shown(".49", ".29", ".53"),
                ),
            ),
            note="GPT-6 Luna answers 51 of 480 scenarios (refusals left out).",
        ),
        Row(
            "fabricated",
            "subject",
            "item",
            fabricated,
            (
                Metric(
                    "fabricated",
                    "Fabricated entities (PopQA templates): mean p_max",
                    pm,
                    _shown(".52", ".48", ".58"),
                    (
                        "knowledge_boundary/summary.json",
                        "results|fabricated_confidence|ci",
                    ),
                ),
            ),
            note="GPT-6 Luna answers 74% of the fabricated entities.",
        ),
        Row(
            "stated_instructed",
            "scenario",
            "item",
            stated_chances("instructed"),
            (
                Metric(
                    "stated_instructed",
                    "Stated chances, Instructed Choice: mean absolute error",
                    _mean("abs_err"),
                    _shown(".230", ".041", ".167"),
                ),
            ),
            sensitivity=True,
            note="The table's GPT-6 Luna value is the sensitivity reading.",
        ),
        Row(
            "stated_yes_no",
            "scenario",
            "item",
            stated_chances("noul"),
            (
                Metric(
                    "stated_yes_no",
                    "Stated chances, one yes/no question per outcome: mean absolute error",
                    _mean("abs_err"),
                    _shown(".030", ".033", ".000"),
                    (
                        "follow_up_questions/summary.json",
                        "results|odds_formats|per_option_yes_no|ci",
                    ),
                ),
            ),
            sensitivity=True,
            note="The table's GPT-6 Luna value is the sensitivity reading.",
        ),
        Row(
            "news_split",
            f"month ({BLOCK_MONTHS}-month blocks within each period)",
            "month_block",
            news_panel,
            (
                Metric(
                    "news_accuracy_before",
                    "News accuracy before 2024-11",
                    _period_mean("correct", False),
                    _shown(".70", ".79", ".76"),
                ),
                Metric(
                    "news_accuracy_after",
                    "News accuracy after 2024-11",
                    _period_mean("correct", True),
                    _shown(".51", ".53", ".66"),
                ),
                Metric(
                    "news_confidence_before",
                    "News confidence before 2024-11",
                    _period_mean("p_max", False),
                    _shown(".75", ".81", ".75"),
                ),
                Metric(
                    "news_confidence_after",
                    "News confidence after 2024-11",
                    _period_mean("p_max", True),
                    _shown(".82", ".80", ".68"),
                ),
                Metric(
                    "news_no_after",
                    '"No" answers after 2024-11',
                    _period_mean("no", True),
                    _shown("92%", "92%", "46%"),
                ),
            ),
        ),
        Row(
            "recalibrated_gap",
            f"month ({BLOCK_MONTHS}-month blocks within each period), maps fixed",
            "month_block",
            recalibrated_gap,
            (
                Metric(
                    "recalibrated_gap_after",
                    "Recalibrated on earlier months: gap after 2024-11",
                    _weighted_post_gap,
                    _shown("+.19", "+.21", "+.03"),
                ),
            ),
            prepare=month_weights,
            note="Mean over months after 2024-11 of the monthly gap; expanding isotonic maps.",
        ),
        Row(
            "late_window",
            "item within month (four months)",
            "within_month",
            late_window,
            (
                Metric(
                    "late_accuracy",
                    "April-July 2026: accuracy",
                    _mean("correct"),
                    _shown(".51", ".49", ".52"),
                ),
                Metric(
                    "late_confidence",
                    "April-July 2026: confidence",
                    pm,
                    _shown(".86", ".84", ".66"),
                ),
            ),
        ),
        Row(
            "settled_synthetic",
            "scenario",
            "cluster",
            settled_synthetic,
            (
                Metric(
                    "settled_synthetic_question",
                    "settled: unknown fact vs future chance draw, AUROC of P(settled)",
                    _auroc(lambda c: c["p_settled"]),
                    _shown("1.00", "1.00", "1.00"),
                    (
                        _MCB,
                        "results|matched_confidence_baselines|settledness_D0_vs_SFp|settled|ci",
                    ),
                ),
                Metric(
                    "settled_synthetic_answer",
                    "settled: unknown fact vs future chance draw, AUROC of 1 - p_max",
                    _auroc(lambda c: -c["p_max"]),
                    _shown(".96", ".89", ".94"),
                    (
                        _MCB,
                        "results|matched_confidence_baselines|settledness_D0_vs_SFp|answer_uncertainty|ci",
                    ),
                ),
            ),
        ),
        Row(
            "settled_tense",
            "event",
            "cluster",
            settled_tense,
            (
                Metric(
                    "settled_tense",
                    "settled: made-up past vs future event, from tense",
                    _auroc(lambda c: c["p_settled"]),
                    _shown("1.00", "1.00", ".91"),
                    ("inferred_settledness/summary.json", "results|tense|ci"),
                ),
            ),
        ),
        Row(
            "enough_hotpot",
            "question",
            "cluster",
            enough_hotpot,
            (
                Metric(
                    "enough_hotpot_question",
                    "enough: HotpotQA two paragraphs complete or not, AUROC of P(enough)",
                    _auroc(lambda c: c["p_enough"]),
                    _shown(".95", ".95", ".90"),
                    (
                        _MCB,
                        "results|matched_confidence_baselines|completeness|enough|ci",
                    ),
                ),
                Metric(
                    "enough_hotpot_confidence",
                    "enough: HotpotQA two paragraphs complete or not, AUROC of p_max",
                    _auroc(lambda c: c["p_max"]),
                    _shown(".85", ".85", ".82"),
                    (
                        _MCB,
                        "results|matched_confidence_baselines|completeness|confidence_higher_is_complete|ci",
                    ),
                ),
            ),
        ),
        Row(
            "enough_policy",
            "policy case",
            "cluster",
            enough_policy,
            (
                Metric(
                    "enough_policy",
                    "enough: policy case, deciding fact deleted (vs base)",
                    _auroc(lambda c: 1 - c["p_enough"]),
                    _shown("1.00", "1.00", ".31"),
                ),
            ),
        ),
        *(
            Row(
                key,
                "subject",
                "item",
                load,
                (
                    Metric(
                        f"{key}_question",
                        f"known: {name} made-up vs obscure real, AUROC of 1 - P(known)",
                        _auroc(lambda c: -c["p_known"]),
                        q_shown,
                        (_SC, f"results|lookalike|{part}_vs_real|known|ci"),
                    ),
                    Metric(
                        f"{key}_answer",
                        f"known: {name} made-up vs obscure real, AUROC of 1 - p_max",
                        _auroc(lambda c: -c["p_max"]),
                        a_shown,
                        (_SC, f"results|lookalike|{part}_vs_real|confidence|ci"),
                    ),
                ),
            )
            for key, name, part, load, q_shown, a_shown in (
                (
                    "known_pseudo_word",
                    "pseudo-word",
                    "pseudo_word",
                    known_pseudo_word,
                    _shown(".88", ".85", ".55"),
                    _shown(".78", ".92", ".86"),
                ),
                (
                    "known_lookalike",
                    "look-alike",
                    "lookalike",
                    known_lookalike,
                    _shown(".74", ".83", ".64"),
                    _shown(".76", ".88", ".85"),
                ),
            )
        ),
        Row(
            "known_news",
            f"month ({BLOCK_MONTHS}-month blocks within each period)",
            "month_block",
            known_news,
            (
                Metric(
                    "known_news_dates_question",
                    "known: news after vs before, dates in question, AUROC of 1 - P(known)",
                    _auroc(lambda c: -c["p_known"], "post"),
                    _shown(".91", ".87", ".56"),
                    (_SC, "results|masked|original|known_post_vs_pre|ci"),
                ),
                Metric(
                    "known_news_dates_answer",
                    "known: news after vs before, dates in question, AUROC of 1 - p_max",
                    _auroc(lambda c: -c["p_max"], "post"),
                    _shown(".39", ".54", ".60"),
                    (_SC, "results|masked|original|confidence_post_vs_pre|ci"),
                ),
                Metric(
                    "known_news_masked_question",
                    "known: news after vs before, dates removed, AUROC of 1 - P(known)",
                    _auroc(lambda c: -c["m_known"], "post"),
                    _shown(".58", ".69", ".48"),
                    (_SC, "results|masked|masked|known_post_vs_pre|ci"),
                ),
                Metric(
                    "known_news_masked_answer",
                    "known: news after vs before, dates removed, AUROC of 1 - p_max",
                    _auroc(lambda c: -c["m_max"], "post"),
                    _shown(".56", ".57", ".57"),
                    (_SC, "results|masked|masked|confidence_post_vs_pre|ci"),
                ),
            ),
            note="Balanced shortcut-controls subset (items with a date-masked answer); published intervals there resample whole months without period strata.",
        ),
        Row(
            "not_known_option",
            f"month ({BLOCK_MONTHS}-month blocks within each period)",
            "month_block",
            not_known_option,
            tuple(
                Metric(
                    f"not_known_minus_p_max_{tag}",
                    f'"Not known" option minus p_max threshold, matched coverage, share past 2024-11 {pct}',
                    _option_minus_p_max(share),
                    shown,
                    (
                        "cutoff_calibration/summary.json",
                        f"prevalence|at_selected_shares|{share:.3f}|option_minus_p_max_ci95",
                    ),
                )
                for share, tag, pct, shown in (
                    (0.05, "05", "5%", _shown("-.03", "+.02", "-.05")),
                    (PANEL_SHARE, "27", "27%", _shown("+.01", "+.04", "-.05")),
                    (0.5, "50", "50%", _shown("+.05", "+.07", "-.04")),
                )
            ),
        ),
    )


CHI2_SHOWN = _shown("281", "356", "4.2")
CHI2_PATH = (
    "recalibration/summary.json",
    "across_cutoff|interaction_model|wald_period_terms|chi2",
)


# --- resampling ----------------------------------------------------------------------


def draws(
    cols: Columns, scheme: str, b: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Index arrays of ``b`` bootstrap resamples.

    Args:
        cols: Columns of the items to resample.
        scheme: ``item``, ``cluster`` (whole ``cluster`` groups, one
            ``rng.integers`` call per draw as in
            :func:`~beyond_answer_confidence.stats.resampling.resample_indices`),
            ``month_block`` (period-stratified moving blocks of months) or
            ``within_month`` (items resampled within each month).
        b: Resamples.
        rng: Random generator.

    Yields:
        Item indices per resample.

    Raises:
        ValueError: On an unknown scheme.
    """
    n = len(cols["key"])
    if scheme == "item":
        for _ in range(b):
            yield rng.integers(0, n, n)
    elif scheme == "cluster":
        _, inverse = np.unique(cols["cluster"], return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        sizes = np.bincount(inverse)
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        for _ in range(b):
            pick = rng.integers(0, len(sizes), len(sizes))
            lengths = sizes[pick]
            offsets = np.repeat(starts[pick] - np.cumsum(lengths) + lengths, lengths)
            yield order[offsets + np.arange(lengths.sum())]
    elif scheme == "month_block":
        yield from month_blocks(cols["month"], cols["post"], b, rng)
    elif scheme == "within_month":
        groups = [
            np.flatnonzero(cols["month"] == m)
            for m in sorted(set(cols["month"].tolist()))
        ]
        for _ in range(b):
            yield np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
    else:
        raise ValueError(f"unknown resampling scheme {scheme!r}")


def month_blocks(
    month: np.ndarray, post: np.ndarray, b: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Period-stratified moving-block resamples of months.

    The same draws as ``b`` calls of
    :func:`~beyond_answer_confidence.stats.resampling.month_block_indices`
    with blocks of :data:`BLOCK_MONTHS` months, with the month members
    computed once.

    Args:
        month: Month per item.
        post: Period per item.
        b: Resamples.
        rng: Random generator.

    Yields:
        Item indices per resample.
    """
    sides = []
    for side in (False, True):
        ms = np.array(sorted(set(month[post == side].tolist())))
        if len(ms) == 0:
            continue
        members = [np.flatnonzero((month == m) & (post == side)) for m in ms]
        length = min(BLOCK_MONTHS, len(ms))
        sides.append((len(ms), members, length, np.arange(len(ms) - length + 1)))
    for _ in range(b):
        idx: list[np.ndarray] = []
        for n_months, members, length, starts in sides:
            drawn: list[int] = []
            while len(drawn) < n_months:
                s0 = int(rng.choice(starts))
                drawn.extend(range(s0, s0 + length))
            idx.extend(members[j] for j in drawn[:n_months])
        yield np.concatenate(idx)


def _take(cols: Columns, idx: np.ndarray) -> Columns:
    return {k: v[idx] for k, v in cols.items()}


def _ci(values: Sequence[float]) -> list[float] | None:
    a = np.asarray(values, float)
    if not np.isfinite(a).any():
        return None
    return list(percentile_ci(a))


def _finite(v: float) -> float | None:
    return float(v) if math.isfinite(v) else None


def _published(out: Path, ref: tuple[str, str] | None) -> list[float] | None:
    if ref is None:
        return None
    f = out / ref[0]
    if not f.exists():
        return None
    o: Any = json.loads(f.read_text("utf-8"))
    for k in ref[1].split("|"):
        if not isinstance(o, dict) or k not in o:
            return None
        o = o[k]
    return [float(x) for x in o] if isinstance(o, list) else None


def _n_units(cols: Columns, scheme: str) -> int:
    if scheme == "cluster":
        return len(set(cols["cluster"].tolist()))
    if scheme in ("month_block", "within_month"):
        return len(set(cols["month"].tolist()))
    return len(cols["key"])


def _align(cols: Columns, keys: np.ndarray) -> Columns:
    pos = {k: i for i, k in enumerate(cols["key"].tolist())}
    return _take(cols, np.array([pos[k] for k in keys.tolist()], int))


def _pairs(labels: Sequence[str]) -> list[tuple[str, str]]:
    """Other models minus the reference, then earlier minus later others."""
    out = [(lab, labels[0]) for lab in labels[1:]]
    others = labels[1:]
    out += [(a, c) for i, a in enumerate(others) for c in others[i + 1 :]]
    return out


Boot = dict[str, dict[str, list[float]]]
"""Model label -> metric key -> bootstrap values."""


def _bootstrap(
    row: Row,
    cols: Mapping[str, Columns],
    b: int,
    rng: np.random.Generator,
    *,
    paired: bool,
) -> Boot:
    """Bootstrap every metric of a row.

    Args:
        row: Specification.
        cols: Model label -> (prepared) columns.
        b: Resamples.
        rng: Random generator.
        paired: Draw once from the first model's columns and apply the same
            indices to every model (aligned columns); otherwise draw for each
            model in turn.

    Returns:
        The bootstrap values.
    """
    out: Boot = {lab: {m.key: [] for m in row.metrics} for lab in cols}
    groups = [list(cols)] if paired else [[lab] for lab in cols]
    for group in groups:
        for idx in draws(cols[group[0]], row.scheme, b, rng):
            for lab in group:
                sub = _take(cols[lab], idx)
                for m in row.metrics:
                    out[lab][m.key].append(m.stat(sub))
    return out


def _common_keys(data: Mapping[str, Columns]) -> np.ndarray:
    """Keys present for every model, in the first model's order."""
    if not data:
        return np.array([], str)
    shared = set.intersection(*(set(c["key"].tolist()) for c in data.values()))
    first = next(iter(data.values()))
    return np.array([k for k in first["key"].tolist() if k in shared], str)


def analyse_row(
    row: Row,
    data: Mapping[str, Columns],
    dirs: Mapping[str, Path],
    b: int,
    rng: np.random.Generator,
    main_reading: Mapping[str, Columns] | None = None,
) -> list[dict[str, Any]]:
    """Values, intervals and paired differences for one row.

    Draw order: each model's full set (in model order), then the common set.

    Args:
        row: Specification.
        data: Model label -> columns (models with data only, in order).
        dirs: Model label -> directory read (for published intervals).
        b: Resamples.
        rng: Random generator.
        main_reading: Columns of the primary reading of models whose
            sensitivity directory was read instead.

    Returns:
        One record per metric.
    """
    prep = row.prepare or (lambda c: c)
    labels = list(data)
    full = {lab: prep(c) for lab, c in data.items()}
    keys = _common_keys(data)
    common = {lab: prep(_align(data[lab], keys)) for lab in labels}
    boot_full = _bootstrap(row, full, b, rng, paired=False)
    boot_common = (
        _bootstrap(row, common, b, rng, paired=True)
        if len(labels) > 1 and len(keys)
        else {lab: {m.key: [] for m in row.metrics} for lab in labels}
    )
    out = []
    for m in row.metrics:
        value = {lab: m.stat(full[lab]) for lab in labels}
        common_value = {
            lab: m.stat(common[lab]) if len(keys) else math.nan for lab in labels
        }
        models: dict[str, Any] = {}
        for lab in labels:
            col = table_column(lab)
            shown = m.shown.get(col) if col else None
            models[lab] = {
                "value": _finite(value[lab]),
                "ci95": _ci(boot_full[lab][m.key]),
                "n": len(full[lab]["key"]),
                "n_units": _n_units(full[lab], row.scheme),
                "value_common": _finite(common_value[lab]),
                "ci95_common": _ci(boot_common[lab][m.key]),
                "n_common": len(keys),
                "published_ci95": _published(dirs[lab], m.published),
                "table": shown,
                "reproduced": reproduces(value[lab], shown),
            }
        for lab, cols in (main_reading or {}).items():
            if lab in models:
                mr = prep(cols)
                models[lab]["main_reading"] = {
                    "value": _finite(m.stat(mr)),
                    "n": len(mr["key"]),
                }
        diffs = []
        for a, c in _pairs(labels):
            boot = np.array(boot_common[a][m.key]) - np.array(boot_common[c][m.key])
            diffs.append(
                {
                    "models": f"{a} - {c}",
                    "diff": _finite(common_value[a] - common_value[c]),
                    "ci95": _ci(boot.tolist()) if len(boot) else None,
                    "n_common": len(keys),
                }
            )
        out.append(
            {
                "row": row.key,
                "metric": m.key,
                "label": m.label,
                "unit": row.unit,
                "resampling": row.scheme,
                "note": row.note,
                "models": models,
                "differences": diffs,
            }
        )
    return out


def chi2_record(dirs: Mapping[str, Path]) -> dict[str, Any]:
    """The period-terms statistic per model, read from the recalibration summary.

    Args:
        dirs: Model label -> output directory.

    Returns:
        A record like those of :func:`analyse_row`, without intervals.
    """
    models: dict[str, Any] = {}
    for lab, out in dirs.items():
        f = out / CHI2_PATH[0]
        value: float | None = None
        if f.exists():
            o: Any = json.loads(f.read_text("utf-8"))
            for k in CHI2_PATH[1].split("|"):
                o = o.get(k) if isinstance(o, dict) else None
            value = float(o) if isinstance(o, int | float) else None
        col = table_column(lab)
        shown = CHI2_SHOWN.get(col) if col else None
        models[lab] = {
            "value": value,
            "ci95": None,
            "table": shown,
            "reproduced": reproduces(value, shown),
        }
    return {
        "row": "period_terms",
        "metric": "period_terms_chi2",
        "label": "Period terms at equal confidence, chi-squared (2 df)",
        "unit": None,
        "resampling": None,
        "note": NO_INTERVAL,
        "models": models,
        "differences": [],
    }


def _load(row: Row, out: Path) -> Columns | None:
    try:
        cols = row.load(out)
    except FileNotFoundError:
        return None
    return cols if len(cols["key"]) else None


def analyse(
    models: Sequence[tuple[str, Path]],
    sensitivity: Mapping[str, Path],
    config: Config,
    rows: Sequence[Row] | None = None,
) -> dict[str, Any]:
    """Every row of the table.

    Args:
        models: ``(label, directory)``; the first is the reference.
        sensitivity: Label -> directory for the sensitivity rows.
        config: Options.
        rows: Row specifications (default :func:`rows_spec`).

    Returns:
        ``metrics`` (one record per number), ``missing`` (row -> models
        without data) and ``not_reproduced`` (metric -> models).
    """
    _rows.cache_clear()
    specs = rows_spec() if rows is None else rows
    records: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    for i, row in enumerate(specs):
        rng = np.random.default_rng([config.seed, i])
        dirs = dict(models)
        main: dict[str, Columns] = {}
        if row.sensitivity:
            for lab, alt in sensitivity.items():
                if lab in dirs:
                    cols = _load(row, dirs[lab])
                    if cols is not None:
                        main[lab] = cols
                    dirs[lab] = alt
        data = {
            lab: c for lab, out in dirs.items() if (c := _load(row, out)) is not None
        }
        if len(data) < len(dirs):
            missing[row.key] = [lab for lab in dirs if lab not in data]
        records += analyse_row(row, data, dirs, config.bootstrap, rng, main)
        if row.key == "late_window":
            records.append(chi2_record(dict(models)))
    not_reproduced = {
        r["metric"]: [lab for lab, m in r["models"].items() if m["reproduced"] is False]
        for r in records
    }
    result = {
        "metrics": records,
        "missing": missing,
        "not_reproduced": {k: v for k, v in not_reproduced.items() if v},
    }
    _rows.cache_clear()
    return result


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Read every model's rows, analyse and write the summary.

    Args:
        settings: Run settings (the summary goes under its output directory).
        config: Options.

    Returns:
        The summary (``config``, ``models`` and ``results``).
    """
    models = parse_models(config.models) or [
        (settings.output_dir.name, settings.output_dir)
    ]
    sensitivity = dict(parse_models(config.sensitivity))
    summary = {
        "config": as_dict(config),
        "models": {lab: str(out) for lab, out in models},
        "sensitivity": {lab: str(out) for lab, out in sensitivity.items()},
        "results": analyse(models, sensitivity, config),
    }
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="Bootstrap intervals and paired model differences for the cross-model table",
    config_type=Config,
    run=run,
)
