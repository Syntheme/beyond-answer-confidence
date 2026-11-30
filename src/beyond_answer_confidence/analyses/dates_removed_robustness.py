"""How robust is ``known`` versus answer uncertainty on news with dates removed?

The shortcut controls ask the dated yes/no news questions again with every
date removed. On those questions ``1 - P(known)`` and answer uncertainty
(``1 - p_max``) are compared as detectors of questions about events after
the cutoff month (positive class) versus before, by their paired AUROC
difference with a month-cluster bootstrap, exactly as
:func:`~beyond_answer_confidence.analyses.shortcut_baselines.paired_known_vs_confidence`
reports it for the dates-removed control (the point estimates on all items
reproduce it; the intervals use this analysis's own generator).

The AUROC targets the period and uses no answer labels, so labels matter
only through item validity: an edit that made the answer uncertain or the
question ill-posed changes what is being asked, not the target. The
subsets below therefore drop items whose edited question may no longer ask
about the same event, and check whether the difference survives.

- **Label robustness** (block A). The paired AUROCs and difference on: all
  masked items; gold "yes" items (removing a deadline cannot turn a true
  "yes" into "no"); hand-labelled items whose answer was preserved (``P``);
  hand-labelled items except those whose event identity was lost (``I``);
  and a least-favourable variant, all items without any item labelled
  ``I`` or ``D`` (answer uncertain once the deadline is gone). A
  rule-based label, "a deadline was removed from a 'no' question" (gold
  "no" and the removed span holds by / before / until / no later than),
  is derived for every item from the original and masked texts; its share,
  its agreement with the hand labels (Cohen's kappa, rule against ``D``)
  and the difference without the rule-flagged items are reported. Subsets
  with fewer than ``min_per_period`` items in a period get point estimates
  only and ``"small": true``.
- **Text-score strata** (block B). The out-of-fold text-only scores of
  :mod:`~beyond_answer_confidence.analyses.cue_controls` (masked questions,
  month-grouped folds, fitted on every scored news question exactly as
  there) are rebuilt. Within quintiles of the first model's score, the
  paired AUROCs and difference are computed per quintile (with ``n`` and
  class balance) and pooled as size-weighted within-stratum AUROCs
  (single-class strata dropped and counted), with a month-cluster interval
  for the pooled difference. A parametric check fits logistic regressions
  of the period on the logits of the text scores alone, plus ``P(known)``,
  plus ``p_max`` and plus both, out of fold with month-grouped folds, and
  reports the AUROC gains over the text model with month-cluster intervals,
  including one for gain(known) minus gain(p_max).

Bootstrap draws (one generator, in this order): the block A subsets (in
output order, then the rule subset), the pooled strata difference, the
parametric gains.

Inputs: ``knowledge_boundary`` and ``shortcut_controls`` rows under the
output directory, the Daily Oracle yes/no table and, optionally, a JSON
file of hand labels. Output:
``<output_dir>/dates_removed_robustness/summary.json``.
"""

import difflib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses.cue_controls import stratified_oof, text_models
from beyond_answer_confidence.analyses.shortcut_baselines import read_labels
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import (
    Analysis,
    read_jsonl,
    source_rows,
    write_json,
)
from beyond_answer_confidence.experiments.shortcut_controls import split_rows
from beyond_answer_confidence.metrics.distributions import logit
from beyond_answer_confidence.metrics.ranking import auroc, stratified_auroc
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import (
    paired_auroc_difference,
    percentile_ci,
    resample_indices,
)
from beyond_answer_confidence.tasks.follow_up import CUTOFF_MONTH
from beyond_answer_confidence.tasks.schema import Item
from beyond_answer_confidence.tasks.shortcuts import mask_dates

NAME = "dates_removed_robustness"

DEADLINE = re.compile(r"\b(?:by|before|until|no later than)\b", re.IGNORECASE)
"""Deadline prepositions in a removed span ("by the end of" matches "by")."""

TRAILING_DEADLINE = re.compile(r"\bno later than$", re.IGNORECASE)
"""A deadline phrase kept in the text right before a removed date."""

ORIENTATION = "higher score = after the cutoff (1 - P(known), 1 - p_max)"

Embed = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        bootstrap: Bootstrap resamples.
        seed: Seed of the bootstrap generator.
        item_seed: Seed of the source news items.
        yes_no_per_month: News questions per month in the source set.
        cutoff_month: First month counted as after the knowledge cutoff.
        date_edit_labels: Optional JSON file of hand labels for the masked
            questions (``[{"unit": ..., "label": "P" | "D" | "I"}]``).
            Empty = skip the hand-labelled subsets.
        min_per_period: Smallest per-period size given an interval.
        text_models: Text-only models of the cue controls to rebuild; the
            first sets the strata, all enter the parametric check.
        strata: Number of text-score strata (quantiles).
    """

    bootstrap: int = 1000
    seed: int = 0
    item_seed: int = 0
    yes_no_per_month: int = 80
    cutoff_month: str = CUTOFF_MONTH
    date_edit_labels: str = ""
    min_per_period: int = 20
    text_models: tuple[str, ...] = ("word_ngram", "sentence_embedding")
    strata: int = 5


@dataclass(frozen=True)
class Inputs:
    """Everything the analysis reads, already loaded.

    Attributes:
        first: Knowledge-boundary rows by unit (the original questions).
        masked: Masked-news rows of the shortcut controls.
        news: Yes/no news items of the source set.
        labels: News unit -> hand label, if available.
    """

    first: Mapping[str, Mapping[str, Any]]
    masked: Sequence[Mapping[str, Any]]
    news: Sequence[Item]
    labels: Mapping[str, str] | None = None


# --- items -------------------------------------------------------------------------


def masked_frame(inputs: Inputs, cutoff_month: str = CUTOFF_MONTH) -> pd.DataFrame:
    """Masked rows with their original and masked question texts.

    Args:
        inputs: Loaded inputs.
        cutoff_month: First month counted as after the cutoff.

    Returns:
        One row per masked question with a first answer: ``base``,
        ``month``, ``gold``, ``p_known``, ``p_max``, ``post``, ``question``
        and ``masked_question``.
    """
    m = pd.DataFrame(list(inputs.masked))
    # Items without a first answer (a refused request) have no baseline.
    m = m[m["base"].isin(list(inputs.first))].reset_index(drop=True)
    text = {it.unit: str(it.state["question"]) for it in inputs.news}
    m["post"] = (m["month"] >= cutoff_month).to_numpy()
    m["question"] = [text[u] for u in m["base"]]
    m["masked_question"] = [mask_dates(q) for q in m["question"]]
    return m


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def removed_spans(original: str, masked: str) -> list[tuple[str, str]]:
    """Word spans of the original question missing from the masked one.

    Args:
        original: Original question.
        masked: Masked question.

    Returns:
        ``(three words before, removed words)`` per deleted or replaced span.
    """
    a, b = _words(original), _words(masked)
    ops = difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    return [
        (" ".join(a[max(0, i1 - 3) : i1]), " ".join(a[i1:i2]))
        for tag, i1, i2, _, _ in ops
        if tag in ("delete", "replace")
    ]


def deadline_removed(original: str, masked: str) -> bool:
    """Whether masking removed a deadline ("by March 2025", "no later than ...").

    Args:
        original: Original question.
        masked: Masked question.

    Returns:
        True if a removed span holds a deadline preposition, or directly
        follows "no later than".
    """
    return any(
        DEADLINE.search(span) or TRAILING_DEADLINE.search(before)
        for before, span in removed_spans(original, masked)
    )


def rule_flags(m: pd.DataFrame) -> np.ndarray:
    """Rule label "deadline removed from a 'no' question" per masked row.

    Args:
        m: :func:`masked_frame` output.

    Returns:
        Boolean flag per row.
    """
    return np.array(
        [
            g == "no" and deadline_removed(q, mq)
            for g, q, mq in zip(
                m["gold"], m["question"], m["masked_question"], strict=True
            )
        ],
        dtype=bool,
    )


def _pair_counts(a: pd.Series, b: pd.Series) -> dict[str, int]:
    t = pd.crosstab(a, b)
    return {
        f"{i}|{j}": int(t.loc[i, j]) for i in t.index for j in t.columns if t.loc[i, j]
    }


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa of two binary ratings.

    Args:
        a: First rating.
        b: Second rating.

    Returns:
        Kappa (``nan`` if chance agreement is 1).
    """
    x, y = np.asarray(a, bool), np.asarray(b, bool)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# --- paired comparison ---------------------------------------------------------------


def paired(
    d: pd.DataFrame, b: int, rng: np.random.Generator, min_per_period: int = 20
) -> dict[str, Any]:
    """``1 - P(known)`` against ``1 - p_max`` as detectors of the later period.

    Args:
        d: Rows (``p_known``, ``p_max``, ``post``, ``month``).
        b: Bootstrap resamples.
        rng: Random generator (not used for small subsets).
        min_per_period: Smallest per-period size given an interval.

    Returns:
        Sizes per period, both AUROCs and the paired difference ``known``
        minus answer uncertainty (with month-cluster 95 % and 90 % intervals
        unless ``small``).
    """
    post = d["post"].to_numpy(bool)
    k, c = -d["p_known"].to_numpy(float), -d["p_max"].to_numpy(float)
    n_post, n_pre = int(post.sum()), int((~post).sum())
    small = min(n_post, n_pre) < min_per_period
    out: dict[str, Any] = {
        "n_post": n_post,
        "n_pre": n_pre,
        "small": small,
        "known_auroc": auroc(k, post),
        "uncertainty_auroc": auroc(c, post),
    }
    if small:
        out["known_minus_uncertainty"] = {"diff": auroc(k, post) - auroc(c, post)}
    else:
        out["known_minus_uncertainty"] = paired_auroc_difference(
            k, c, post, b, rng, d["month"].to_numpy()
        )
    return out


def label_block(
    m: pd.DataFrame,
    labels: Mapping[str, str] | None,
    b: int,
    rng: np.random.Generator,
    min_per_period: int = 20,
) -> dict[str, Any]:
    """Block A: the paired comparison on answer-safe and valid subsets.

    Args:
        m: :func:`masked_frame` output.
        labels: News unit -> hand label (``P``, ``D``, ``I``), or ``None``.
        b: Bootstrap resamples.
        rng: Random generator.
        min_per_period: Smallest per-period size given an interval.

    Returns:
        ``subsets`` (each a :func:`paired` result), the hand-label counts
        and the rule-based label summary.
    """
    lab = m["base"].map(dict(labels or {}))
    keep: dict[str, np.ndarray] = {
        "all": np.ones(len(m), bool),
        "gold_yes": (m["gold"] == "yes").to_numpy(),
    }
    out: dict[str, Any] = {"orientation": ORIENTATION}
    if labels is not None:
        keep |= {
            "labelled_P": (lab == "P").to_numpy(),
            "labelled_without_I": lab.isin(["P", "D"]).to_numpy(),
            "least_favourable": ~lab.isin(["I", "D"]).to_numpy(),
        }
        s = m.assign(label=lab)[lab.notna()]
        out["hand_labels"] = {
            "n_given": len(labels),
            "n_in_rows": len(s),
            "labels": {str(k): int(v) for k, v in s["label"].value_counts().items()},
            "by_gold": _pair_counts(s["gold"], s["label"]),
            "by_period": _pair_counts(
                s["post"].map({True: "post", False: "pre"}), s["label"]
            ),
        }
    out["subsets"] = {
        name: paired(m[k], b, rng, min_per_period) for name, k in keep.items()
    }
    flag = rule_flags(m)
    rule: dict[str, Any] = {
        "rule": "gold 'no' and the removed span holds by / before / until / "
        "no later than",
        "n_flagged": int(flag.sum()),
        "share_flagged": float(flag.mean()),
        "share_flagged_by_period": {
            "pre": float(flag[~m["post"].to_numpy(bool)].mean()),
            "post": float(flag[m["post"].to_numpy(bool)].mean()),
        },
    }
    if labels is not None:
        has = lab.notna().to_numpy()
        hand_d = (lab[has] == "D").to_numpy()
        rule["agreement_with_hand_labels"] = {
            "n": int(has.sum()),
            "cohen_kappa_rule_vs_D": cohen_kappa(flag[has], hand_d),
            "confusion": {
                ("deadline_no" if f else "other"): {
                    str(k): int(v)
                    for k, v in lab[has][flag[has] == f].value_counts().items()
                }
                for f in (True, False)
            },
        }
    rule["without_rule_flagged"] = paired(m[~flag], b, rng, min_per_period)
    out["rule_based"] = rule
    return out


# --- text-score strata ---------------------------------------------------------------


def text_scores(
    news: Sequence[Item],
    first: Mapping[str, Mapping[str, Any]],
    models: Sequence[str],
    embed: Embed,
    cutoff_month: str = CUTOFF_MONTH,
) -> dict[str, dict[str, float]]:
    """Out-of-fold text-only scores of the cue controls, per news unit.

    Fitted on the masked text of every scored news question with
    month-grouped, label-stratified folds, as in
    :mod:`~beyond_answer_confidence.analyses.cue_controls`.

    Args:
        news: Yes/no news items.
        first: Knowledge-boundary rows by unit.
        models: Model names of
            :func:`~beyond_answer_confidence.analyses.cue_controls.text_models`.
        embed: Texts -> sentence embeddings (called only if needed).
        cutoff_month: First month counted as after the cutoff.

    Returns:
        Model -> unit -> out-of-fold positive-class probability.
    """
    items = [it for it in news if it.unit in first]
    masked = [mask_dates(str(it.state["question"])) for it in items]
    months = np.array([str(it.info["month"]) for it in items])
    labels = np.asarray(months >= cutoff_month, int)
    vectors = (
        embed(masked) if "sentence_embedding" in models else np.zeros((len(masked), 0))
    )
    fits = text_models(masked, None, vectors)
    out = {}
    for name in models:
        fit = fits[name]

        def fold(
            train: np.ndarray,
            test: np.ndarray,
            fit: Callable[..., np.ndarray] = fit,
        ) -> np.ndarray:
            return fit(train, test, labels)

        scores = stratified_oof(fold, len(items), labels, months)
        out[name] = {it.unit: float(s) for it, s in zip(items, scores, strict=True)}
    return out


def strata_block(
    m: pd.DataFrame,
    score: np.ndarray,
    strata: int,
    b: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """The paired comparison within quantiles of the text score.

    Args:
        m: :func:`masked_frame` output.
        score: Text score per row of ``m``.
        strata: Number of quantile strata.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        Per-stratum sizes, balance, AUROCs and difference; pooled
        within-stratum AUROCs with a month-cluster interval for their
        difference; and the share of rows in dropped single-class strata.
    """
    q = np.asarray(pd.qcut(score, strata, labels=False, duplicates="drop"))
    post = m["post"].to_numpy(bool)
    k, c = -m["p_known"].to_numpy(float), -m["p_max"].to_numpy(float)
    per: list[dict[str, Any]] = []
    for s in np.unique(q):
        sel = q == s
        n_post = int(post[sel].sum())
        both = 0 < n_post < int(sel.sum())
        ka = auroc(k[sel], post[sel]) if both else float("nan")
        ca = auroc(c[sel], post[sel]) if both else float("nan")
        per.append(
            {
                "stratum": int(s),
                "score_range": [float(score[sel].min()), float(score[sel].max())],
                "n": int(sel.sum()),
                "n_post": n_post,
                "share_post": float(post[sel].mean()),
                "single_class": not both,
                "known_auroc": ka,
                "uncertainty_auroc": ca,
                "known_minus_uncertainty": ka - ca,
            }
        )

    def pooled(idx: np.ndarray) -> tuple[float, float, dict[str, Any]]:
        kr = stratified_auroc(k[idx], post[idx], q[idx])
        cr = stratified_auroc(c[idx], post[idx], q[idx])
        return kr["auroc"], cr["auroc"], kr

    ka, ca, info = pooled(np.arange(len(m)))
    boot = [
        np.subtract(*pooled(i)[:2])
        for i in resample_indices(len(m), b, rng, m["month"].to_numpy())
    ]
    return {
        "orientation": ORIENTATION,
        "strata": per,
        "pooled": {
            "known_auroc": ka,
            "uncertainty_auroc": ca,
            "known_minus_uncertainty": {
                "diff": ka - ca,
                "ci95": list(percentile_ci(np.array(boot))),
            },
            "strata_used": info["strata_used"],
            "share_rows_dropped": 1 - info["rows_covered"] / info["rows"],
        },
    }


def _grouped_lr(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fold(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(x[train], y[train])
        return np.asarray(model.predict_proba(x[test])[:, 1])

    return stratified_oof(fold, len(y), y, groups)


def parametric_block(
    m: pd.DataFrame, text: np.ndarray, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Out-of-fold AUROC gains of ``known`` and ``p_max`` over the text scores.

    Args:
        m: :func:`masked_frame` output.
        text: Text-score probabilities (rows of ``m``, one column per model).
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        AUROC of each logistic model (text alone, plus ``P(known)``, plus
        ``p_max``, plus both; month-grouped folds) and the gains over text
        alone with month-cluster 95 % intervals, including gain(known)
        minus gain(p_max).
    """
    y = m["post"].to_numpy(bool)
    months = m["month"].to_numpy()
    t = logit(np.asarray(text, float).reshape(len(m), -1))
    lk = logit(m["p_known"].to_numpy(float))[:, None]
    lp = logit(m["p_max"].to_numpy(float))[:, None]
    designs = {
        "text": t,
        "text_known": np.c_[t, lk],
        "text_p_max": np.c_[t, lp],
        "text_both": np.c_[t, lk, lp],
    }
    scores = {k: _grouped_lr(x, y.astype(int), months) for k, x in designs.items()}

    def gains(idx: np.ndarray) -> np.ndarray:
        a = {k: auroc(s[idx], y[idx]) for k, s in scores.items()}
        g = [a["text_known"] - a["text"], a["text_p_max"] - a["text"]]
        return np.array([*g, g[0] - g[1], a["text_both"] - a["text"]])

    est = gains(np.arange(len(m)))
    boot = np.array([gains(i) for i in resample_indices(len(m), b, rng, months)])
    names = ("gain_known", "gain_p_max", "gain_known_minus_gain_p_max", "gain_both")
    return {
        "auroc": {k: auroc(s, y) for k, s in scores.items()},
        **{
            n: {"diff": float(est[j]), "ci95": list(percentile_ci(boot[:, j]))}
            for j, n in enumerate(names)
        },
    }


def text_block(
    m: pd.DataFrame,
    scores: Mapping[str, Mapping[str, float]],
    first: Mapping[str, Mapping[str, Any]],
    config: Config,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Block B: text-score strata and the parametric check.

    Args:
        m: :func:`masked_frame` output.
        scores: Model -> unit -> out-of-fold text score.
        first: Knowledge-boundary rows by unit.
        config: Options.
        rng: Random generator.

    Returns:
        Text-model AUROCs (all scored news questions and the masked rows),
        the strata block and the parametric block.
    """
    models = list(config.text_models)
    mat = np.column_stack([[scores[k][u] for u in m["base"]] for k in models])
    every = {}
    for k in models:
        units = list(scores[k])
        y_all = np.array([str(first[u]["month"]) >= config.cutoff_month for u in units])
        every[k] = {
            "all_news": auroc(np.array([scores[k][u] for u in units]), y_all),
            "masked_rows": auroc(mat[:, models.index(k)], m["post"].to_numpy(bool)),
        }
    return {
        "text_models": every,
        "strata_model": models[0],
        "strata": strata_block(m, mat[:, 0], config.strata, config.bootstrap, rng),
        "parametric": parametric_block(m, mat, config.bootstrap, rng),
    }


# --- runner ---------------------------------------------------------------------------


def analyse(inputs: Inputs, embed: Embed, config: Config) -> dict[str, Any]:
    """Run both blocks (one generator; see the module docstring for the order).

    Args:
        inputs: Loaded rows and items.
        embed: Texts -> sentence embeddings.
        config: Options.

    Returns:
        ``label_robustness`` and ``text_strata`` blocks.
    """
    rng = np.random.default_rng(config.seed)
    m = masked_frame(inputs, config.cutoff_month)
    out = {
        "n": len(m),
        "label_robustness": label_block(
            m, inputs.labels, config.bootstrap, rng, config.min_per_period
        ),
    }
    scores = text_scores(
        inputs.news, inputs.first, config.text_models, embed, config.cutoff_month
    )
    out["text_strata"] = text_block(m, scores, inputs.first, config, rng)
    return out


def load_inputs(settings: Settings, config: Config) -> Inputs:
    """Read the rows and rebuild the news items.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The inputs.
    """
    from beyond_answer_confidence.data import loaders
    from beyond_answer_confidence.tasks.news import yes_no_news_items

    first = {
        str(r["unit"]): r
        for r in read_jsonl(source_rows(settings, "knowledge_boundary"))
    }
    controls = split_rows(read_jsonl(source_rows(settings, "shortcut_controls")))
    news = yes_no_news_items(
        loaders.load_daily_oracle("tf", settings.data_dir),
        config.yes_no_per_month,
        config.item_seed,
    )
    return Inputs(
        first=first,
        masked=controls["masked"],
        news=news,
        labels=read_labels(config.date_edit_labels),
    )


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Load the inputs, run both blocks and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config`` and ``results``).
    """
    from beyond_answer_confidence.data.distractors import embed

    summary = {
        "config": as_dict(config),
        "results": analyse(
            load_inputs(settings, config),
            lambda texts: embed(texts, settings.data_dir),
            config,
        ),
    }
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="Known versus answer uncertainty on dates-removed news: label "
    "robustness and text-score strata",
    config_type=Config,
    run=run,
)
