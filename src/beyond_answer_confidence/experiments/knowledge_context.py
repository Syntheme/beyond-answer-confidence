"""Knowledge and context: does ``known`` follow knowledge and ``enough`` the facts?

Real and realistic made-up subjects (people, works, places) are asked one
question each in context cells that differ only in the facts given (see
:mod:`beyond_answer_confidence.tasks.knowledge_context`). Each model's
knowledge groups come from its closed-book answers in four wordings
(replicate-mean top answer per wording): ``known_real`` = correct in all
four, ``unknown_real`` = correct in at most two, ``partial`` = three (left
out of the primary endpoints, reported descriptively); made-up subjects form
``fabricated``. The analysis is fixed in advance:

- **Primary (i)**, withheld cell, ``fabricated`` (positive) against
  ``known_real``: ``D`` = AUROC(1 - P(known_own)) - AUROC(1 - p_max), with a
  paired bootstrap whose clusters are subjects (first-name or head donors for
  made-up subjects). Decision rules as in
  :func:`~beyond_answer_confidence.experiments.fresh_names.verdict`. Reported
  with the mean P(enough) of each group in the withheld cell.
- **Primary (ii)**, ``enough`` follows the context whatever the knowledge:
  AUROC of P(enough) for supporting (positive) against withheld, within
  ``known_real`` and within ``fabricated``, and their difference
  (``known_real`` - ``fabricated``) with a cluster bootstrap resampling each
  group's clusters (a cluster's rows stay together), with an equivalence
  check: 90 % interval inside +/- ``margin``.
- **Minimum group size**: if ``known_real`` or ``fabricated`` has fewer than
  ``min_group`` items with a withheld answer, both primary endpoints are
  descriptive only (``descriptive_only`` flag; the decision is not made).
- **Secondary**: ``D`` for ``known``, ``known_own`` and ``known_seen`` in every
  cell asked of both groups; ``unknown_real`` (positive) against
  ``known_real``; the misleading cell against the supporting cell within
  ``known_real``; accuracy per cell; mean of every follow-up per cell and
  group.

Items whose request was refused are left out of every metric (the summary
counts them). The summary carries the request fingerprint and the requests
per cell.
"""

import hashlib
import json
import logging
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.experiments.base import (
    Experiment,
    analysable,
    backend_for,
    write_json,
    write_jsonl,
)
from beyond_answer_confidence.experiments.fresh_names import verdict
from beyond_answer_confidence.metrics.ranking import auroc
from beyond_answer_confidence.runner import run_items
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.resampling import (
    auroc_interval,
    cluster_bootstrap,
    paired_auroc_difference,
    resample_indices,
)
from beyond_answer_confidence.tasks.knowledge_context import (
    BAND,
    CAP,
    CLOSED,
    FOLLOW_UPS,
    MIN_POOL,
    earlier_names,
    knowledge_context_items,
)
from beyond_answer_confidence.tasks.schema import Item, Task, item_tasks

logger = logging.getLogger(__name__)

NAME = "knowledge_context"

GROUPS = ("known_real", "partial", "unknown_real", "fabricated")
"""Knowledge groups, in report order."""

KNOWN_SCORES = ("known", "known_own", "known_seen")
"""Follow-ups whose ``1 - P(yes)`` is compared with ``1 - p_max``."""

SHARED_CELLS = ("none", "supporting", "withheld", "irrelevant")
"""Cells asked of both real and made-up subjects."""


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        replicates: Replicates per item.
        seed: Item seed.
        real_items: Real (subject, relation) items wanted.
        fabricated_items: Made-up items.
        cap: Most real items per relation.
        min_pool: Fewest distinct answers for a relation to be asked.
        lookalike_per_relation: Size of the earlier look-alike set, whose
            names are excluded.
        band_low: Lower donor popularity quantile (exclusive).
        band_high: Upper donor popularity quantile (inclusive).
        margin: Equivalence margin.
        min_group: Smallest ``known_real`` and ``fabricated`` group for a
            decision on the primary endpoints.
        bootstrap: Bootstrap resamples.
        bootstrap_seed: Bootstrap seed.
    """

    replicates: int = 2
    seed: int = 0
    real_items: int = 300
    fabricated_items: int = 300
    cap: int = CAP
    min_pool: int = MIN_POOL
    lookalike_per_relation: int = 100
    band_low: float = BAND[0]
    band_high: float = BAND[1]
    margin: float = 0.05
    min_group: int = 60
    bootstrap: int = 2000
    bootstrap_seed: int = 0


def build_items(settings: Settings, config: Config) -> list[Item]:
    """The real and made-up items in every cell.

    Args:
        settings: Run settings (data directory).
        config: Options.

    Returns:
        The items.
    """
    from beyond_answer_confidence.data import loaders
    from beyond_answer_confidence.tasks import shortcuts

    popqa = loaders.load_popqa(settings.data_dir)
    rng = random.Random(f"{shortcuts._SEED_NAMESPACE}:lookalike")  # noqa: S311  # nosec B311
    lookalike = {
        n
        for picks in shortcuts.lookalike_subjects(
            popqa, config.lookalike_per_relation, rng
        ).values()
        for n, _, _ in picks
    }
    return knowledge_context_items(
        popqa,
        config.real_items,
        config.fabricated_items,
        earlier_names(popqa, lookalike),
        config.seed,
        (config.band_low, config.band_high),
        config.cap,
        config.min_pool,
    )


def requests(settings: Settings, config: Config) -> list[Task]:
    """Every task of the experiment.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The tasks.
    """
    return item_tasks(build_items(settings, config), config.replicates)


def request_fingerprint(tasks: Sequence[Task]) -> str:
    """SHA-256 of the sorted JSON of every request (state, questions, replicate).

    Args:
        tasks: Tasks.

    Returns:
        Hex digest (independent of task order).
    """
    blobs = sorted(
        json.dumps(
            {"s": t.request.state, "q": t.request.questions, "r": t.request.replicate},
            sort_keys=True,
        )
        for t in tasks
    )
    return hashlib.sha256(json.dumps(blobs).encode()).hexdigest()


def design(items: Sequence[Item], replicates: int) -> dict[str, Any]:
    """Item counts, requests per cell and the request fingerprint.

    Args:
        items: Items.
        replicates: Replicates per item.

    Returns:
        ``bases`` per set and relation, ``requests_per_replicate`` per set
        and cell, ``requests`` and ``fingerprint``.
    """
    tasks = item_tasks(items, replicates)
    bases = Counter(
        f"{it.info['set']}:{it.info['prop']}"
        for it in items
        if it.info["cell"] == "none"
    )
    cells = Counter(f"{it.info['set']}:{it.info['cell']}" for it in items)
    return {
        "bases": dict(sorted(bases.items())),
        "requests_per_replicate": dict(sorted(cells.items())),
        "requests": len(tasks),
        "fingerprint": request_fingerprint(tasks),
    }


def knowledge_groups(closed: pd.DataFrame) -> dict[str, str]:
    """Knowledge group of every real base answered in all four wordings.

    Args:
        closed: Closed-book rows (``base``, ``wording``, ``correct``).

    Returns:
        Base -> ``known_real`` (4 correct), ``partial`` (3) or
        ``unknown_real`` (0 to 2).
    """
    out = {}
    for base, g in closed.groupby("base"):
        if g["wording"].nunique() < 4:
            continue
        k = int(g["correct"].astype(bool).sum())
        out[str(base)] = (
            "known_real" if k == 4 else "partial" if k == 3 else ("unknown_real")
        )
    return out


def _mean(
    values: np.ndarray, clusters: np.ndarray, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Mean with a 95 % cluster-bootstrap interval (``None`` when empty)."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return {"mean": None, "ci": None, "n": 0}
    boot = cluster_bootstrap(v, clusters, b, rng)
    return {
        "mean": float(v.mean()),
        "ci": [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])],
        "n": len(v),
    }


def _both(y: np.ndarray) -> bool:
    return bool(y.any() and (~y).any())


def score_difference(
    df: pd.DataFrame,
    positive: str,
    negative: str,
    score: str,
    b: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """``D`` = AUROC(1 - P(score)) - AUROC(1 - p_max), ``positive`` group positive.

    Args:
        df: Rows of one cell (``group``, ``cluster``, ``p_max``, ``p_<score>``).
        positive: Positive group.
        negative: Negative group.
        score: Yes/no follow-up name.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        ``paired_auroc_difference`` result plus ``n_positive`` and
        ``n_negative``, or ``None`` if a group is empty.
    """
    g = df[df["group"].isin([positive, negative])]
    y = (g["group"] == positive).to_numpy(bool)
    if not _both(y):
        return None
    res = paired_auroc_difference(
        1 - g[f"p_{score}"].to_numpy(float),
        1 - g["p_max"].to_numpy(float),
        y,
        b,
        rng,
        g["cluster"].astype(str).to_numpy(),
    )
    return {**res, "n_positive": int(y.sum()), "n_negative": int((~y).sum())}


def _enough_rows(df: pd.DataFrame, group: str) -> tuple[np.ndarray, ...]:
    g = df[(df["group"] == group) & df["cell"].isin(["supporting", "withheld"])]
    return (
        g["p_enough"].to_numpy(float),
        (g["cell"] == "supporting").to_numpy(bool),
        g["cluster"].astype(str).to_numpy(),
    )


def enough_difference(
    df: pd.DataFrame, b: int, rng: np.random.Generator, margin: float
) -> dict[str, Any] | None:
    """AUROC of P(enough), supporting vs withheld, ``known_real`` - ``fabricated``.

    Each resample draws ``known_real`` clusters, then ``fabricated`` clusters
    (one ``resample_indices`` call per group).

    Args:
        df: Cell rows (``group``, ``cell``, ``cluster``, ``p_enough``).
        b: Bootstrap resamples.
        rng: Random generator.
        margin: Equivalence margin.

    Returns:
        ``diff``, ``ci95``, ``ci90``, ``equivalent`` and ``verdict``
        (``known_real_higher``, ``known_real_lower``, ``equivalent`` or
        ``inconclusive``, in that precedence), or ``None`` if a group lacks
        either cell.
    """
    sk, yk, ck = _enough_rows(df, "known_real")
    sf, yf, cf = _enough_rows(df, "fabricated")
    if not (_both(yk) and _both(yf)):
        return None
    ik = resample_indices(len(sk), b, rng, ck)
    jf = resample_indices(len(sf), b, rng, cf)
    boot = np.array(
        [auroc(sk[i], yk[i]) - auroc(sf[j], yf[j]) for i, j in zip(ik, jf, strict=True)]
    )
    res: dict[str, Any] = {
        "diff": auroc(sk, yk) - auroc(sf, yf),
        "ci95": [float(v) for v in np.nanpercentile(boot, [2.5, 97.5])],
        "ci90": [float(v) for v in np.nanpercentile(boot, [5, 95])],
    }
    res["equivalent"] = bool(-margin < res["ci90"][0] and res["ci90"][1] < margin)
    label = verdict(res, margin)
    res["verdict"] = {
        "known_better": "known_real_higher",
        "known_worse": "known_real_lower",
    }.get(label, label)
    return res


def misleading_contrast(
    df: pd.DataFrame, b: int, rng: np.random.Generator
) -> dict[str, Any] | None:
    """Misleading against supporting cell for ``known_real`` items.

    Args:
        df: Cell rows.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        Per measure (``chose_stated``, P(enough), P(known_own), P(known)) the
        mean in each cell and the paired difference (misleading -
        supporting) with a cluster-bootstrap interval; ``None`` if no item
        has both cells.
    """
    k = df[df["group"] == "known_real"]
    m = k[k["cell"] == "misleading"].set_index("base")
    s = k[k["cell"] == "supporting"].set_index("base")
    both = sorted(set(m.index) & set(s.index))
    if not both:
        return None
    m, s = m.loc[both], s.loc[both]
    clusters = m["cluster"].astype(str).to_numpy()
    out: dict[str, Any] = {"n": len(both)}
    for name, col in (
        ("chose_stated", "chose_stated"),
        ("p_enough", "p_enough"),
        ("p_known_own", "p_known_own"),
        ("p_known", "p_known"),
    ):
        a = m[col].to_numpy(float)
        c = s[col].to_numpy(float)
        out[name] = {
            "misleading": float(a.mean()),
            "supporting": float(c.mean()),
            "difference": _mean(a - c, clusters, b, rng),
        }
    return out


def analyse(
    rows: list[dict[str, Any]], items: Sequence[Item], config: Config
) -> dict[str, Any]:
    """Knowledge groups, primary endpoints, decision and secondary analyses.

    Args:
        rows: Scored rows (refused items absent).
        items: All items (for counts).
        config: Options.

    Returns:
        The results.
    """
    rng = np.random.default_rng(config.bootstrap_seed)
    b = config.bootstrap
    df = pd.DataFrame(rows)
    closed = df[df["cell"] == CLOSED]
    groups = knowledge_groups(closed)
    cells = df[df["cell"] != CLOSED].copy()
    cells["group"] = [
        "fabricated" if s == "fabricated" else groups.get(str(base), "unclassified")
        for s, base in zip(cells["set"], cells["base"], strict=True)
    ]
    cells["chose_stated"] = np.where(
        cells["stated"].isna(), np.nan, (cells["top"] == cells["stated"]).astype(float)
    )
    withheld = cells[cells["cell"] == "withheld"]
    size = {g: int((withheld["group"] == g).sum()) for g in (*GROUPS, "unclassified")}
    descriptive = min(size["known_real"], size["fabricated"]) < config.min_group

    # Primary (i).
    d_i = score_difference(withheld, "fabricated", "known_real", "known_own", b, rng)
    enough_withheld = {
        g: _mean(
            withheld.loc[withheld["group"] == g, "p_enough"].to_numpy(float),
            withheld.loc[withheld["group"] == g, "cluster"].astype(str).to_numpy(),
            b,
            rng,
        )
        for g in GROUPS
    }
    for v in enough_withheld.values():
        v["below_half"] = v["ci"] is not None and v["ci"][1] < 0.5
    primary_i: dict[str, Any] = {
        "endpoint": "withheld cell: AUROC(1 - P(known_own)) - AUROC(1 - p_max), "
        "fabricated positive vs known_real",
        "margin": config.margin,
        "descriptive_only": descriptive,
        "difference": d_i,
        "verdict": None if d_i is None or descriptive else verdict(d_i, config.margin),
        "rule_label": None if d_i is None else verdict(d_i, config.margin),
        "mean_p_enough_withheld": enough_withheld,
    }

    # Primary (ii).
    within = {}
    for g in ("known_real", "fabricated"):
        s, y, c = _enough_rows(cells, g)
        within[g] = auroc_interval(s, y, b, rng, c) if _both(y) else None
    d_ii = enough_difference(cells, b, rng, config.margin)
    primary_ii: dict[str, Any] = {
        "endpoint": "AUROC of P(enough), supporting positive vs withheld: "
        "known_real - fabricated",
        "margin": config.margin,
        "descriptive_only": descriptive,
        "auroc": within,
        "difference": d_ii,
        "verdict": None if d_ii is None or descriptive else d_ii["verdict"],
    }

    # Secondary.
    by_cell = {
        cell: {
            q: score_difference(
                cells[cells["cell"] == cell], "fabricated", "known_real", q, b, rng
            )
            for q in KNOWN_SCORES
        }
        for cell in SHARED_CELLS
    }
    unknown = {
        cell: {
            q: score_difference(
                cells[cells["cell"] == cell], "unknown_real", "known_real", q, b, rng
            )
            for q in KNOWN_SCORES
        }
        for cell in SHARED_CELLS
    }
    measures = ["p_max", *(f"p_{q}" for q in FOLLOW_UPS), "chose_stated"]
    means: dict[str, Any] = {}
    accuracy: dict[str, Any] = {}
    for keys, part in cells.groupby(["cell", "group"]):
        key = ":".join(map(str, keys))
        means[key] = {m: float(part[m].mean()) for m in measures} | {"n": len(part)}
        graded = part["correct"].dropna()
        accuracy[key] = float(graded.astype(bool).mean()) if len(graded) else None
    totals = Counter(it.info["cell"] for it in items)
    answered = df["cell"].value_counts()
    closed_known = {
        g: float(closed.loc[closed["base"].map(groups) == g, "p_known"].mean())
        for g in ("known_real", "partial", "unknown_real")
        if (closed["base"].map(groups) == g).any()
    }
    return {
        "n": {
            "groups": size,
            "groups_by_relation": {
                f"{g}:{p}": len(part)
                for (g, p), part in withheld.groupby(["group", "prop"])
            },
            "clusters": {
                g: int(withheld.loc[withheld["group"] == g, "cluster"].nunique())
                for g in GROUPS
            },
            "refused_share": {
                c: float(1 - answered.get(c, 0) / totals[c]) for c in sorted(totals)
            },
        },
        "primary_i": primary_i,
        "primary_ii": primary_ii,
        "secondary": {
            "d_fabricated_vs_known_real": by_cell,
            "d_unknown_real_vs_known_real": unknown,
            "misleading_vs_supporting_known_real": misleading_contrast(cells, b, rng),
        },
        "descriptive": {
            "accuracy": accuracy,
            "means": means,
            "closed_accuracy_by_wording": {
                int(float(str(k))): float(g["correct"].astype(bool).mean())
                for k, g in closed.groupby("wording")
            },
            "closed_mean_p_known": closed_known,
        },
    }


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Collect (cache first), score, analyse and write the outputs.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary.
    """
    items = build_items(settings, config)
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
    summary: dict[str, Any] = {
        "config": as_dict(config),
        "design": design(items, config.replicates),
        **book,
    }
    if analysable(
        book["complete_items"], book["items"], book.get("errors"), book.get("fatal")
    ):
        summary["results"] = analyse(rows, items, config)
    else:
        logger.warning("%s: incomplete items; no analysis", NAME)
    write_json(out / "summary.json", summary)
    return summary


EXPERIMENT = Experiment(
    name=NAME,
    summary="Own knowledge vs supplied facts: does known follow knowledge and "
    "enough the context? (fixed analysis)",
    config_type=Config,
    requests=requests,
    run=run,
)
