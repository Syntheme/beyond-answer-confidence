"""SimpleQA Verified with and without the answers that state a range.

Some SimpleQA Verified answers (all numeric) carry a note such as
"(acceptable range: anything between 42.32 and 43.18 hectares)". The
multiple-choice items perturb the number but keep the note, so every
option repeats the same range and only the correct one falls inside it: the
note leaks the answer. This analysis re-reads the ``benchmarks`` rows and
splits SimpleQA into the flagged questions (the gold answer text matches
``acceptable range``, case-insensitive; the release has 88) and the clean
rest.

- **Subsets.** For all questions, the flagged and the clean ones: ``n``,
  accuracy, mean ``p_max``, SmoothECE and the error AUROC of ``p_max``
  (``p_max`` against correctness, as the benchmarks experiment reports it).
  The values for all questions reproduce the experiment's summary.
- **Intervals.** One stratified question bootstrap (flagged and clean
  questions resampled separately, so the subset sizes are fixed) gives 95 %
  intervals for the clean subset and for all minus clean. SmoothECE
  intervals for the clean subset are recentred by the bootstrap bias, as in
  :func:`~beyond_answer_confidence.stats.resampling.smece_interval`; the
  other intervals are plain percentiles.
- **Single call** (optional). The experiment averages three calls; a user
  sees one. The calls are re-read from the request cache exactly as
  :mod:`~beyond_answer_confidence.analyses.replicate_averaging` does (same
  seed, so ``single_random`` matches its values) and the subset metrics
  are reported for each single-call mode (point estimates).

Inputs: ``benchmarks`` rows under the output directory, the SimpleQA
Verified table and, for the single-call block, the benchmarks request cache.
Output: ``<output_dir>/simpleqa_clean/summary.json``.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import (
    Analysis,
    read_jsonl,
    source_rows,
    write_json,
)
from beyond_answer_confidence.metrics.calibration import smece
from beyond_answer_confidence.metrics.ranking import auroc
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import percentile_ci

NAME = "simpleqa_clean"

SET = "simpleqa"
"""Set name of the SimpleQA rows in the benchmarks experiment."""

RANGE_NOTE = re.compile(r"acceptable range", re.IGNORECASE)
"""Gold-answer text that marks a question whose options share a range note."""

METRICS = ("accuracy", "mean_p_max", "smece", "error_auroc_p_max")
"""Metrics with intervals, in output order."""

SINGLE_MODES = ("single_random", "single_r0", "single_r1", "single_r2")
"""Single-call modes reported from the request cache."""


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        bootstrap: Bootstrap resamples.
        seed: Seed of the bootstrap generator and of the random single call.
        expected_flagged: Questions expected to carry the range note in the
            SimpleQA table (0 = no check).
        single_call: Also report single-call modes from the request cache.
    """

    bootstrap: int = 1000
    seed: int = 0
    expected_flagged: int = 88
    single_call: bool = True


def flagged_units(simpleqa: pd.DataFrame) -> set[str]:
    """Units of the questions whose gold answer states an acceptable range.

    Args:
        simpleqa: SimpleQA Verified table (``original_index``, ``answer``).

    Returns:
        ``simpleqa:<original_index>`` of every flagged question.
    """
    hit = simpleqa["answer"].astype(str).map(lambda a: bool(RANGE_NOTE.search(a)))
    return {f"{SET}:{i}" for i in simpleqa.loc[hit, "original_index"]}


def metrics(conf: np.ndarray, ok: np.ndarray) -> dict[str, Any]:
    """Size, accuracy, mean confidence, SmoothECE and error AUROC.

    Args:
        conf: ``p_max`` per question.
        ok: Correctness per question.

    Returns:
        ``n`` and every metric of :data:`METRICS` (``nan`` if empty).
    """
    p, y = np.asarray(conf, float), np.asarray(ok, bool)
    if len(p) == 0:
        return {"n": 0} | dict.fromkeys(METRICS, float("nan"))
    return {
        "n": len(p),
        "accuracy": float(y.mean()),
        "mean_p_max": float(p.mean()),
        "smece": smece(p, y),
        "error_auroc_p_max": auroc(p, y),
    }


def _values(d: Mapping[str, Any]) -> np.ndarray:
    return np.array([d[k] for k in METRICS], float)


def subsets(df: pd.DataFrame, flagged: set[str]) -> dict[str, dict[str, Any]]:
    """Point estimates for all, flagged and clean questions.

    Args:
        df: SimpleQA rows (``unit``, ``p_max``, ``correct``).
        flagged: Flagged units.

    Returns:
        ``all``, ``flagged`` and ``clean`` metrics.
    """
    hit = df["unit"].isin(list(flagged)).to_numpy()
    p, ok = df["p_max"].to_numpy(float), df["correct"].to_numpy(bool)
    return {
        "all": metrics(p, ok),
        "flagged": metrics(p[hit], ok[hit]),
        "clean": metrics(p[~hit], ok[~hit]),
    }


def bootstrap_block(
    df: pd.DataFrame, flagged: set[str], b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Point estimates and stratified-bootstrap intervals.

    Draw order: per resample, one ``rng.integers`` call over the flagged
    questions, then one over the clean questions.

    Args:
        df: SimpleQA rows (``unit``, ``p_max``, ``correct``).
        flagged: Flagged units.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        The subsets of :func:`subsets`, 95 % intervals for the clean subset
        and the difference all minus clean with its 95 % interval.
    """
    point = subsets(df, flagged)
    hit = df["unit"].isin(list(flagged)).to_numpy()
    p, ok = df["p_max"].to_numpy(float), df["correct"].to_numpy(bool)
    fi, ci = np.flatnonzero(hit), np.flatnonzero(~hit)
    clean_boot, diff_boot = [], []
    for _ in range(b):
        f = fi[rng.integers(0, len(fi), len(fi))] if len(fi) else fi
        c = ci[rng.integers(0, len(ci), len(ci))]
        both = np.r_[f, c]
        vc = _values(metrics(p[c], ok[c]))
        clean_boot.append(vc)
        diff_boot.append(_values(metrics(p[both], ok[both])) - vc)
    cb, db = np.array(clean_boot), np.array(diff_boot)
    est_clean = _values(point["clean"])
    est_diff = _values(point["all"]) - est_clean
    clean_ci: dict[str, list[float]] = {}
    diff: dict[str, Any] = {}
    for j, k in enumerate(METRICS):
        col = cb[:, j]
        if k == "smece":
            col = col - (np.nanmean(col) - est_clean[j])
        clean_ci[k] = list(percentile_ci(col))
        diff[k] = {"diff": float(est_diff[j]), "ci95": list(percentile_ci(db[:, j]))}
    return {
        **point,
        "clean_ci95": clean_ci,
        "all_minus_clean": diff,
        "resamples": b,
    }


def describe_flagged(df: pd.DataFrame, flagged: set[str]) -> dict[str, Any]:
    """Who the flagged questions are.

    Args:
        df: SimpleQA rows (``unit``, ``answer_type``, ``perturbed``).
        flagged: Flagged units.

    Returns:
        Flagged questions among the rows, by answer type, and the share
        with perturbed distractors.
    """
    g = df[df["unit"].isin(list(flagged))]
    out: dict[str, Any] = {"in_rows": len(g)}
    if "answer_type" in g:
        out["by_answer_type"] = {
            str(k): int(v) for k, v in g["answer_type"].value_counts().items()
        }
    if "perturbed" in g and len(g):
        out["share_perturbed"] = float(g["perturbed"].astype(bool).mean())
    return out


def single_call_frames(settings: Settings, seed: int) -> dict[str, pd.DataFrame]:
    """SimpleQA rows of each single-call mode, from the request cache only.

    Rebuilds every benchmarks item (so the random call of each question is
    drawn exactly as in the replicate-averaging analysis) and scores them
    from the cache; no request is made.

    Args:
        settings: Run settings (data directory, model and caches).
        seed: Seed of the random single call.

    Returns:
        Mode of :data:`SINGLE_MODES` -> SimpleQA rows.
    """
    from beyond_answer_confidence.analyses.replicate_averaging import per_call_rows
    from beyond_answer_confidence.experiments import benchmarks as exp

    raw = per_call_rows(
        exp.build_items(settings, exp.Config()),
        settings.cache_file(exp.NAME),
        settings.model,
        NAME,
        seed,
    )
    out = {}
    for mode in SINGLE_MODES:
        d = pd.DataFrame(raw[mode][0])
        out[mode] = d[d["set"] == SET].reset_index(drop=True)
    return out


def analyse(
    df: pd.DataFrame,
    flagged: set[str],
    config: Config,
    single: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Subset metrics, intervals and (optionally) single-call modes.

    Args:
        df: SimpleQA rows of the benchmarks experiment.
        flagged: Flagged units (from the whole table).
        config: Options.
        single: Mode -> SimpleQA rows of that single-call mode, or ``None``.

    Returns:
        The flagged-question description, the averaged-call block and the
        single-call modes.
    """
    rng = np.random.default_rng(config.seed)
    out: dict[str, Any] = {
        "flagged_in_table": len(flagged),
        "flagged": describe_flagged(df, flagged),
        "averaged_calls": bootstrap_block(df, flagged, config.bootstrap, rng),
    }
    if single is not None:
        out["single_call"] = {
            mode: subsets(d.dropna(subset=["p_max"]), flagged)
            for mode, d in single.items()
        }
    return out


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Read the SimpleQA rows and table, analyse and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config`` and ``results``).

    Raises:
        ValueError: If the number of flagged questions in the table is not
            ``expected_flagged``.
    """
    from beyond_answer_confidence.data import loaders

    rows = pd.DataFrame(read_jsonl(source_rows(settings, "benchmarks")))
    df = rows[rows["set"] == SET].reset_index(drop=True)
    flagged = flagged_units(loaders.load_simpleqa(settings.data_dir))
    if config.expected_flagged and len(flagged) != config.expected_flagged:
        raise ValueError(
            f"{len(flagged)} SimpleQA answers state a range; "
            f"expected {config.expected_flagged}"
        )
    single = single_call_frames(settings, config.seed) if config.single_call else None
    summary = {
        "config": as_dict(config),
        "results": analyse(df, flagged, config, single),
    }
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="SimpleQA Verified without the answers whose range note leaks the answer",
    config_type=Config,
    run=run,
)
