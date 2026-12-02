"""Settled yes/no prediction-market questions (KalshiBench v2).

KalshiBench v2 (Nel 2025, arXiv 2512.16030; Hugging Face
``2084Collective/kalshibench-v2``) holds 1,531 Kalshi markets that closed
between 2021-09 and 2025-11, each with its outcome. The dataset declares no
licence: it is evaluated locally, read at a pinned revision (see
:func:`beyond_answer_confidence.data.loaders.load_kalshibench`) and never
redistributed; no question text is written anywhere but the local request
cache and rows.

Each market becomes one item in the Daily Oracle yes/no format of
:mod:`beyond_answer_confidence.tasks.news`: the market title is the question,
its resolution rule (the ``description``, kept whole because it defines what
"yes" means) is given as facts, the options are ``yes`` and ``no`` and the
``known`` question asks whether the model knows how it turned out.
"""

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.backends.base import estimate_tokens
from beyond_answer_confidence.data.loaders import table_rows
from beyond_answer_confidence.tasks.news import (
    NEWS_INSTRUCTIONS,
    NEWS_KNOWN_QUESTION,
    parse_yes_no,
)
from beyond_answer_confidence.tasks.schema import Item, Task

KALSHI_SET = "kalshi"
"""``set`` of every item and the unit prefix."""


def clean_table(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalise the outcome, add the close month and drop unusable rows.

    Rows are dropped, in this order, for an outcome that is not yes/no, an
    empty question or description, and a repeated (question, description)
    pair (the first is kept; the published repeats carry the same outcome).

    Args:
        df: Table as returned by
            :func:`beyond_answer_confidence.data.loaders.load_kalshibench`.

    Returns:
        The kept rows with ``row`` (position in the published table),
        ``gold`` and ``month`` (``YYYY-MM`` of ``close_time``), and the
        number of rows dropped per reason.
    """
    t = df.reset_index(drop=True).rename_axis("row").reset_index()
    t["gold"] = t["ground_truth"].astype(str).map(parse_yes_no)
    t["question"] = t["question"].astype(str).str.strip()
    t["description"] = t["description"].astype(str).str.strip()
    t["month"] = t["close_time"].astype(str).str[:7]
    dropped: dict[str, int] = {}
    bad = t["gold"].isna()
    dropped["outcome_not_yes_no"] = int(bad.sum())
    t = t[~bad]
    empty = (t["question"] == "") | (t["description"] == "")
    dropped["empty_text"] = int(empty.sum())
    t = t[~empty]
    dup = t.duplicated(["question", "description"])
    dropped["repeated_market"] = int(dup.sum())
    return t[~dup].reset_index(drop=True), dropped


def market_facts(description: str) -> list[str]:
    """The resolution rule as facts, one per non-empty line.

    Args:
        description: Market description.

    Returns:
        Its stripped, non-empty lines.
    """
    return [s.strip() for s in description.splitlines() if s.strip()]


def kalshi_items(table: pd.DataFrame, max_items: int = 0, seed: int = 0) -> list[Item]:
    """One yes/no item per market.

    Args:
        table: Cleaned table (:func:`clean_table`).
        max_items: Keep a seeded sample of this many markets (0: all), in
            table order.
        seed: ``random_state`` of the sample.

    Returns:
        Items with options ``("yes", "no")``, units ``kalshi:<row>`` and info
        ``set``, ``month``, ``close_time``, ``category``, ``event`` (the
        published ``id``, shared by up to two markets) and ``series``.
    """
    if 0 < max_items < len(table):
        table = table.sample(max_items, random_state=seed).sort_index()
    return [
        Item(
            unit=f"{KALSHI_SET}:{row.row}",
            state={"question": row.question, "facts": market_facts(row.description)},
            options=("yes", "no"),
            gold=str(row.gold),
            instructions=NEWS_INSTRUCTIONS,
            nouls={"known": NEWS_KNOWN_QUESTION},
            info={
                "set": KALSHI_SET,
                "month": row.month,
                "close_time": str(row.close_time),
                "category": str(row.category),
                "event": str(row.id),
                "series": str(row.series_ticker),
            },
        )
        for row in table_rows(table)
    ]


def request_fingerprint(tasks: Sequence[Task]) -> str:
    """SHA-256 of every request, independent of order.

    The same method as the dated-events experiment: each request's
    ``{"state", "questions", "replicate"}`` is written as compact JSON with
    sorted keys; the strings are sorted, joined with newlines and hashed.

    Args:
        tasks: Tasks.

    Returns:
        A hex digest.
    """
    blobs = sorted(
        json.dumps(
            {
                "state": t.request.state,
                "questions": t.request.questions,
                "replicate": t.request.replicate,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for t in tasks
    )
    return hashlib.sha256("\n".join(blobs).encode()).hexdigest()


def token_stats(tasks: Sequence[Task]) -> dict[str, Any]:
    """Offline input-token estimates per request (``estimate_tokens``).

    Args:
        tasks: Tasks.

    Returns:
        ``total``, ``min``, ``median``, ``mean``, ``p95`` and ``max``
        (all ``0`` without tasks).
    """
    est = np.array([estimate_tokens(t.request) for t in tasks], float)
    if len(est) == 0:
        return dict.fromkeys(("total", "min", "median", "mean", "p95", "max"), 0)
    return {
        "total": int(est.sum()),
        "min": int(est.min()),
        "median": float(np.median(est)),
        "mean": float(est.mean()),
        "p95": float(np.percentile(est, 95)),
        "max": int(est.max()),
    }
