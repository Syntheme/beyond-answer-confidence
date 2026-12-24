"""``enough`` beyond lexical and entity overlap (offline; reads saved rows).

:mod:`shortcut_baselines` shows that ``enough`` on the two-paragraph
HotpotQA conditions (``dose0``/``dose1``/``dose2``: none, one or both
supporting paragraphs among the two shown; complete = ``dose2`` = positive)
is not explained by text length. This analysis asks whether it is explained
by overlap between the question and the paragraphs shown.

Two caveats shape the design:

- HotpotQA's distractor paragraphs were retrieved by TF-IDF overlap with the
  question, so overlap need not separate the conditions at all (it can be
  flat or even inverted). Each overlap feature's own AUROC is therefore
  reported first; a feature that does not separate the conditions cannot
  explain ``enough``.
- For comparison questions, showing a paragraph for each of the two compared
  entities *is* the sufficiency rule, not a shortcut. Results are reported
  per HotpotQA question type (``bridge`` / ``comparison``, from the
  dataset's ``type`` field; the evidence items are built from comparison
  questions only, so the bridge entries record an empty group), and
  comparison results matched on compared-entity coverage are labelled
  rule-consistent. Comparison questions are also split by answer kind
  (yes/no or one of the two entities).

Features per row use the question text only, never the options (for
comparison questions the options are the compared entities):

- ``tfidf_min``/``tfidf_max``/``tfidf_mean``: word TF-IDF cosine between the
  question and each shown paragraph (IDF fitted on the distinct paragraphs
  of the panel; no labels are involved, so there is no fold leak).
- ``bm25_min``/``bm25_max``: Okapi BM25 score of each paragraph for the
  question (``k1`` = 1.5, ``b`` = 0.75, IDF and mean length from the same
  distinct paragraphs; each distinct query word counted once).
- ``entity_coverage``: share of the question's entities found (case
  insensitive, whole words) in the shown text. Entities are the maximal
  runs of capitalised words of the question (lower-case connectors such as
  "of" or "the" allowed inside a run; a leading question word such as
  "Which" or "Were" dropped), plus the supporting paragraph titles whose
  name occurs in the question; entities contained in a longer entity are
  dropped. A question without entities has coverage 1 (nothing missing).
  For comparison questions the compared entities are usually among these,
  so this feature partly carries the sufficiency rule as well.
- ``compared_covered``: how many of the two compared entities (0, 1 or 2)
  are named, case insensitive and as whole words, somewhere in the shown
  text (paragraph titles included, as the model sees them). The compared
  entities are the two supporting-fact titles of the question, with any
  parenthesised disambiguation removed; the options are never used. A
  complete set always covers both; an incomplete set covers both only when
  a distractor paragraph names the missing entity. This is the sufficiency
  rule's proxy, so results that use it are rule-consistent for comparison
  questions.
- The length features of ``enough_length`` (total words, its log, shorter
  and longer paragraph, question words).

Blocks (one bootstrap generator, used in this order, groups in the order
pooled, bridge, comparison, comparison yes/no, comparison entity):

1. ``feature_aurocs``: each feature's own AUROC (higher = complete), with
   question-cluster intervals, for ``dose2`` against the other two cells and
   against ``dose1``; mean feature value per cell; ``enough`` and answer
   confidence (``p_max``) on the same rows.
2. ``stratified``: ``enough`` and answer confidence within equal-frequency
   strata (``quantiles``) of each continuous overlap feature and within the
   value strata of the coverage features: pooled stratified AUROC, every
   stratum's AUROCs with its size and class balance, and the share of rows
   in single-class strata.
3. ``within_question_pairs``: each question's ``dose1`` and ``dose2`` sets
   (both two paragraphs): share of pairs with higher ``enough`` for the
   complete set (ties half), with an interval; for each overlap feature its
   own share and ``enough``'s share where the feature does or does not
   favour the complete set; within equal-frequency bins of the pair
   difference of the best lexical feature (highest ``dose2``-vs-``dose1``
   AUROC in block 1, chosen in sample, which favours overlap).
4. ``models``: out-of-fold gradient boosting (the fixed hyperparameters and
   question-grouped folds of ``enough_length``) on length, length + lexical
   overlap and length + lexical overlap + compared-entity coverage, each
   with and without ``enough``; AUROCs and paired differences with
   question-cluster intervals.

Inputs: rows of ``evidence_sufficiency`` under the output directory and the
HotpotQA dataset. Output: ``<output_dir>/enough_overlap/summary.json``.
"""

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from beyond_answer_confidence.analyses.shortcut_baselines import hotpot_frame
from beyond_answer_confidence.config import as_dict
from beyond_answer_confidence.data import loaders
from beyond_answer_confidence.experiments.base import (
    Analysis,
    read_jsonl,
    source_rows,
    write_json,
)
from beyond_answer_confidence.metrics.distributions import logit
from beyond_answer_confidence.metrics.ranking import auroc, stratified_auroc
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.stats.crossfit import FOLDS, grouped_oof
from beyond_answer_confidence.stats.resampling import (
    auroc_interval,
    bootstrap_means,
    paired_auroc_difference,
    percentile_ci,
)
from beyond_answer_confidence.tasks.evidence import hotpot_items
from beyond_answer_confidence.tasks.schema import Item

NAME = "enough_overlap"

CELLS = ("dose0", "dose1", "dose2")
"""The two-paragraph HotpotQA cells."""

CONTINUOUS = ("tfidf_min", "tfidf_max", "tfidf_mean", "bm25_min", "bm25_max")
"""Overlap features stratified by equal-frequency bins."""

LEXICAL = (*CONTINUOUS, "entity_coverage")
"""Overlap features that are not the comparison sufficiency rule."""

RULE = "compared_covered"
"""Compared-entity coverage (the comparison sufficiency rule's proxy)."""

OVERLAP = (*LEXICAL, RULE)
"""Every overlap feature."""

COVERAGE = ("entity_coverage", RULE)
"""Overlap features stratified by their values."""

LENGTH = ("words", "log_words", "shorter_paragraph", "longer_paragraph", "q_words")
"""Length features of ``enough_length``, in its column order."""

RULE_CONSISTENT = (
    "rule-consistent: covering both compared entities is what makes the "
    "evidence sufficient for comparison questions"
)
NOT_RULE = "coverage is not the sufficiency rule for bridge questions"
MIXED = "mixed: rule-consistent for the comparison questions only"
EMPTY = "no questions of this type among the evidence items"

CONNECTORS = frozenset(
    {"of", "the", "de", "la", "le", "du", "von", "van", "der", "del", "da", "di"}
)
"""Lower-case words allowed inside a capitalised entity run."""

QUESTION_WORDS = frozenset(
    {
        "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
        "is", "are", "was", "were", "do", "does", "did", "has", "have", "had",
        "can", "could", "will", "would", "in", "on", "at", "of", "for", "by",
        "from", "to", "the", "a", "an", "between", "both", "and", "or",
    }
)  # fmt: skip
"""Capitalised words dropped from the start of an entity run."""

_TOKEN = re.compile(r"[\w'\u2019.&-]+|[^\w\s]")
_WORD = re.compile(r"\w+")
_PAREN = re.compile(r"\s*\([^)]*\)\s*$")


@dataclass(frozen=True)
class Config:
    """Options.

    Attributes:
        bootstrap: Bootstrap resamples.
        seed: Seed (one generator, used in the order of the module docstring).
        item_seed: Seed of the HotpotQA item set.
        quantiles: Equal-frequency strata per continuous feature (and bins
            of the pair differences).
        k1: BM25 term-frequency saturation.
        bm25_b: BM25 length normalisation.
    """

    bootstrap: int = 1000
    seed: int = 0
    item_seed: int = 0
    quantiles: int = 5
    k1: float = 1.5
    bm25_b: float = 0.75


@dataclass(frozen=True)
class Question:
    """What the analysis needs from a HotpotQA question.

    Attributes:
        type: HotpotQA ``type`` (``bridge`` or ``comparison``).
        titles: Supporting-fact titles, in order of first mention.
    """

    type: str
    titles: tuple[str, ...]


# --- text features -------------------------------------------------------------


def words(text: str) -> list[str]:
    """Lower-case word tokens.

    Args:
        text: Text.

    Returns:
        The words.
    """
    return _WORD.findall(text.lower())


def mentions(text: str, name: str) -> bool:
    """Whether ``name`` occurs in ``text`` as whole words, ignoring case.

    Args:
        text: Text searched.
        name: Name.

    Returns:
        True if found (an empty name is never found).
    """
    if not name.strip():
        return False
    pattern = r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)"
    return re.search(pattern, text.lower()) is not None


def entity_name(title: str) -> str:
    """A paragraph title without its parenthesised disambiguation.

    Args:
        title: e.g. ``"Doctor Strange (2016 film)"``.

    Returns:
        e.g. ``"Doctor Strange"``.
    """
    return _PAREN.sub("", title).strip()


def capitalised_spans(question: str) -> list[str]:
    """Maximal runs of capitalised words (see the module docstring).

    Args:
        question: Question text.

    Returns:
        The runs, in order.
    """
    tokens = _TOKEN.findall(question)
    spans: list[str] = []
    run: list[str] = []
    for i, tok in enumerate(tokens):
        # keep the period of initials and short abbreviations ("R.", "Jr.")
        word = tok.rstrip(".") if len(tok.rstrip(".")) > 3 else tok
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if word[:1].isupper():
            if not run and word.rstrip(".").lower() in QUESTION_WORDS:
                continue
            run.append(word)
        elif run and word in CONNECTORS and nxt[:1].isupper():
            run.append(word)
        elif run:
            spans.append(" ".join(run))
            run = []
    if run:
        spans.append(" ".join(run))
    return spans


def question_entities(question: str, titles: Sequence[str]) -> list[str]:
    """Entities of a question: capitalised runs and titles named in it.

    Args:
        question: Question text.
        titles: Supporting-fact titles.

    Returns:
        Distinct entities (case insensitive), none contained in another.
    """
    found = capitalised_spans(question) + [
        n for n in map(entity_name, titles) if mentions(question, n)
    ]
    distinct = list(dict.fromkeys(e.lower() for e in found))
    return [e for e in distinct if not any(e != o and mentions(o, e) for o in distinct)]


def bm25_index(docs: Sequence[Sequence[str]]) -> tuple[dict[str, float], float]:
    """BM25 IDF (non-negative variant) and mean document length.

    Args:
        docs: Tokenised documents (each counted once).

    Returns:
        Word -> IDF, and the mean length.
    """
    n = len(docs)
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    idf = {w: math.log((n - k + 0.5) / (k + 0.5) + 1) for w, k in df.items()}
    return idf, float(np.mean([len(d) for d in docs]))


def bm25(
    query: Sequence[str],
    doc: Sequence[str],
    idf: Mapping[str, float],
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Okapi BM25 score of a document for a query (distinct query words).

    Args:
        query: Query words.
        doc: Document words.
        idf: Word -> IDF.
        avgdl: Mean document length.
        k1: Term-frequency saturation.
        b: Length normalisation.

    Returns:
        The score.
    """
    tf = Counter(doc)
    norm = k1 * (1 - b + b * len(doc) / avgdl)
    return float(
        sum(
            idf.get(w, 0.0) * tf[w] * (k1 + 1) / (tf[w] + norm)
            for w in set(query)
            if tf[w]
        )
    )


def overlap_frame(
    evidence: Sequence[Mapping[str, Any]],
    hotpot: Sequence[Item],
    questions: Mapping[str, Question],
    k1: float = 1.5,
    b: float = 0.75,
) -> pd.DataFrame:
    """Two-paragraph HotpotQA rows with their length and overlap features.

    Args:
        evidence: Evidence-sufficiency rows.
        hotpot: HotpotQA items.
        questions: Question id -> type and supporting titles.
        k1: BM25 term-frequency saturation.
        b: BM25 length normalisation.

    Returns:
        :func:`shortcut_baselines.hotpot_frame` rows of the cells in
        :data:`CELLS` (same order) with ``type``, :data:`LENGTH` and
        :data:`OVERLAP` columns.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    items = {it.unit: it for it in hotpot}
    df = hotpot_frame(evidence, hotpot, CELLS)
    paras = [[str(p) for p in items[u].state["paragraphs"]] for u in df["unit"]]
    qs = [str(items[u].state["question"]) for u in df["unit"]]
    meta = [questions[str(q)] for q in df["qid"]]
    df["type"] = [m.type for m in meta]
    df["p1"] = [len(p[0].split()) for p in paras]
    df["p2"] = [len(p[1].split()) for p in paras]
    df["q_words"] = [len(q.split()) for q in qs]
    df["log_words"] = np.log(df["words"])
    df["shorter_paragraph"] = np.minimum(df["p1"], df["p2"])
    df["longer_paragraph"] = np.maximum(df["p1"], df["p2"])
    corpus = sorted({p for ps in paras for p in ps})
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit(corpus)  # noqa: S106  # nosec B106 (a word regex, not a password)
    qv = vec.transform(qs)
    # both sides are L2-normalised, so the row-wise dot product is the cosine
    cos = np.column_stack(
        [
            np.asarray(qv.multiply(vec.transform([p[j] for p in paras])).sum(axis=1))
            for j in (0, 1)
        ]
    ).reshape(len(df), 2)
    df["tfidf_min"], df["tfidf_max"] = cos.min(axis=1), cos.max(axis=1)
    df["tfidf_mean"] = cos.mean(axis=1)
    idf, avgdl = bm25_index([words(p) for p in corpus])
    scores = np.array(
        [
            [bm25(words(q), words(p), idf, avgdl, k1, b) for p in ps]
            for q, ps in zip(qs, paras, strict=True)
        ]
    )
    df["bm25_min"], df["bm25_max"] = scores.min(axis=1), scores.max(axis=1)
    cover, compared = [], []
    for q, ps, m in zip(qs, paras, meta, strict=True):
        text = "\n".join(ps)
        ents = question_entities(q, m.titles)
        cover.append(sum(mentions(text, e) for e in ents) / len(ents) if ents else 1.0)
        compared.append(sum(mentions(text, entity_name(t)) for t in m.titles[:2]))
    df["entity_coverage"], df[RULE] = cover, compared
    return df


# --- groups ----------------------------------------------------------------------


def groups(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Rows of each reporting group (possibly empty), in docstring order.

    Args:
        df: :func:`overlap_frame` rows.

    Returns:
        Group name -> rows (index reset).
    """
    comp = df["type"] == "comparison"
    masks = {
        "pooled": np.ones(len(df), bool),
        "bridge": (df["type"] == "bridge").to_numpy(),
        "comparison": comp.to_numpy(),
        "comparison_yes_no": (comp & (df["kind"] == "yes_no")).to_numpy(),
        "comparison_entity": (comp & (df["kind"] == "entity")).to_numpy(),
    }
    return {k: df[m].reset_index(drop=True) for k, m in masks.items()}


def interpretation(g: pd.DataFrame) -> str:
    """How compared-entity coverage reads for a group's question types.

    Args:
        g: Group rows.

    Returns:
        Rule-consistent, not the rule, or mixed.
    """
    types = set(g["type"])
    if types == {"comparison"}:
        return RULE_CONSISTENT
    return NOT_RULE if "comparison" not in types else MIXED


def _empty(g: pd.DataFrame) -> dict[str, Any] | None:
    if g.empty:
        return {"n": 0, "note": EMPTY}
    if g["qid"].nunique() < FOLDS:
        return {"n": len(g), "note": f"fewer than {FOLDS} questions"}
    return None


# --- 1. each feature's own AUROC -----------------------------------------------------


def feature_aurocs(g: pd.DataFrame, b: int, rng: np.random.Generator) -> dict[str, Any]:
    """Each feature's own AUROC for the complete set, by contrast.

    Args:
        g: Group rows.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        Per contrast (``dose2_vs_rest``, ``dose2_vs_dose1``): AUROCs of the
        overlap and length features, ``enough`` and confidence; and the
        mean of each feature per cell.
    """
    out: dict[str, Any] = {
        "n": len(g),
        "questions": int(g["qid"].nunique()),
        "orientation": "higher feature = complete (dose2); below 0.5 = inverted",
        "mean_by_cell": {
            f: {str(c): float(v) for c, v in g.groupby("cell")[f].mean().items()}
            for f in (*OVERLAP, *LENGTH)
        },
    }
    for name, cells in (("dose2_vs_rest", CELLS), ("dose2_vs_dose1", CELLS[1:])):
        d = g[g["cell"].isin(cells)]
        y = (d["cell"] == "dose2").to_numpy()
        qid = d["qid"].to_numpy()
        out[name] = {
            f: auroc_interval(d[f].to_numpy(float), y, b, rng, qid)
            for f in (*OVERLAP, *LENGTH, "p_enough", "p_max")
        }
    return out


def best_lexical(block: Mapping[str, Any]) -> str:
    """The lexical feature with the highest ``dose2``-vs-``dose1`` AUROC.

    Args:
        block: :func:`feature_aurocs` output.

    Returns:
        Feature name (first in :data:`LEXICAL` order on ties or NaN).
    """
    vals = {f: block["dose2_vs_dose1"][f]["auroc"] for f in LEXICAL}
    return max(LEXICAL, key=lambda f: -1.0 if math.isnan(vals[f]) else vals[f])


# --- 2. enough within overlap strata -------------------------------------------------


def equal_frequency(x: np.ndarray, q: int) -> np.ndarray:
    """Equal-frequency bin of each value (ties broken by row order).

    Args:
        x: Values.
        q: Bins.

    Returns:
        Bin index per row, ``0..q-1``.
    """
    ranks = pd.Series(x).rank(method="first").to_numpy()
    bins: np.ndarray = np.minimum(((ranks - 1) * q // len(x)).astype(int), q - 1)
    return bins


def strata_table(g: pd.DataFrame, feature: str, strata: np.ndarray) -> dict[str, Any]:
    """``enough`` and confidence within the strata of one feature.

    Args:
        g: Group rows.
        feature: Stratifying feature.
        strata: Stratum per row.

    Returns:
        Stratified AUROCs, share of rows in single-class strata and every
        stratum's range, size, class balance and AUROCs.
    """
    y = (g["cell"] == "dose2").to_numpy()
    enough, conf = g["p_enough"].to_numpy(float), g["p_max"].to_numpy(float)
    x = g[feature].to_numpy(float)
    e = stratified_auroc(enough, y, strata)
    per = []
    for k in np.unique(strata):
        m = strata == k
        per.append(
            {
                "stratum": int(k) if feature in CONTINUOUS else float(x[m][0]),
                "range": [float(x[m].min()), float(x[m].max())],
                "n": int(m.sum()),
                "n_positive": int(y[m].sum()),
                "positive_share": float(y[m].mean()),
                "enough": auroc(enough[m], y[m]),
                "confidence": auroc(conf[m], y[m]),
            }
        )
    return {
        "enough": e,
        "confidence": stratified_auroc(conf, y, strata),
        "single_class_share": 1 - e["rows_covered"] / e["rows"],
        "strata": per,
    }


def stratified(g: pd.DataFrame, quantiles: int) -> dict[str, Any]:
    """``enough`` and confidence within the strata of each overlap feature.

    Args:
        g: Group rows.
        quantiles: Equal-frequency strata per continuous feature.

    Returns:
        Unstratified AUROCs, then one :func:`strata_table` per feature; the
        coverage tables carry their interpretation.
    """
    y = (g["cell"] == "dose2").to_numpy()
    out: dict[str, Any] = {
        "n": len(g),
        "enough": auroc(g["p_enough"].to_numpy(float), y),
        "confidence": auroc(g["p_max"].to_numpy(float), y),
    }
    for f in CONTINUOUS:
        out[f"{f}_quantiles"] = strata_table(
            g, f, equal_frequency(g[f].to_numpy(float), quantiles)
        )
    for f in COVERAGE:
        table = strata_table(g, f, np.round(g[f].to_numpy(float), 6))
        if f == RULE:
            table["interpretation"] = interpretation(g)
        out[f"{f}_values"] = table
    return out


# --- 3. within-question pairs --------------------------------------------------------


def _wins(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    wins: np.ndarray = (a > c).astype(float) + 0.5 * (a == c)
    return wins


def _share(w: np.ndarray, b: int, rng: np.random.Generator) -> dict[str, Any]:
    if not len(w):
        return {"pairs": 0, "share": None, "ci": None}
    return {
        "pairs": len(w),
        "share": float(w.mean()),
        "ci": list(percentile_ci(bootstrap_means(w, b, rng))),
    }


def within_question_pairs(
    g: pd.DataFrame, best: str, quantiles: int, b: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Complete against one-paragraph sets of the same question.

    Args:
        g: Group rows.
        best: Lexical feature for the binned comparison.
        quantiles: Bins of the pair difference.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        ``enough``'s share of pairs ranking the complete set higher; per
        overlap feature its own share and ``enough``'s share where the
        feature does or does not favour the complete set; and both shares
        within bins of the best feature's difference (complete minus
        incomplete).
    """
    cols = ["p_enough", *OVERLAP]
    wide = g[g["cell"].isin(CELLS[1:])].pivot_table(
        index="qid", columns="cell", values=cols
    )
    wide = wide.dropna()
    e1, e2 = (
        wide[("p_enough", "dose1")].to_numpy(),
        wide[("p_enough", "dose2")].to_numpy(),
    )
    win = _wins(e2, e1)
    out: dict[str, Any] = {
        "enough": _share(win, b, rng),
        "best_lexical_feature": best,
        "features": {},
    }
    for f in OVERLAP:
        diff = (wide[(f, "dose2")] - wide[(f, "dose1")]).to_numpy()
        favours = diff > 0
        out["features"][f] = {
            "feature_ranks_complete_higher": _share(
                _wins(diff, np.zeros_like(diff)), b, rng
            ),
            "enough_where_feature_favours_complete": _share(win[favours], b, rng),
            "enough_where_feature_does_not": _share(win[~favours], b, rng),
        }
        if f == RULE:
            out["features"][f]["interpretation"] = interpretation(g)
    diff = (wide[(best, "dose2")] - wide[(best, "dose1")]).to_numpy()
    bins = equal_frequency(diff, min(quantiles, len(diff)))
    out["best_feature_difference_bins"] = [
        {
            "bin": int(k),
            "difference_range": [
                float(diff[bins == k].min()),
                float(diff[bins == k].max()),
            ],
            "pairs": int((bins == k).sum()),
            "enough_ranks_complete_higher": float(win[bins == k].mean()),
            "feature_ranks_complete_higher": float(
                _wins(diff[bins == k], np.zeros(int((bins == k).sum()))).mean()
            ),
        }
        for k in np.unique(bins)
    ]
    return out


# --- 4. out-of-fold models -------------------------------------------------------------


def models(g: pd.DataFrame, b: int, rng: np.random.Generator) -> dict[str, Any]:
    """Question-grouped out-of-fold models with and without ``enough``.

    Args:
        g: Group rows.
        b: Bootstrap resamples.
        rng: Random generator.

    Returns:
        Per feature set (length; length + lexical; length + lexical +
        compared-entity coverage): AUROCs without and with ``enough`` and
        their paired difference.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    def gbm() -> Any:
        return HistGradientBoostingClassifier(max_iter=200, random_state=0)

    y = (g["cell"] == "dose2").to_numpy()
    qid = g["qid"].to_numpy()
    enough = logit(g["p_enough"].to_numpy())
    sets = {
        "length": LENGTH,
        "length_lexical": (*LENGTH, *LEXICAL),
        "length_lexical_coverage": (*LENGTH, *OVERLAP),
    }
    out: dict[str, Any] = {"n": len(g)}
    for name, cols in sets.items():
        x = g[list(cols)].to_numpy(float)
        base = grouped_oof(gbm, x, y, qid)
        both = grouped_oof(gbm, np.column_stack([x, enough]), y, qid)
        out[name] = {
            "features": list(cols),
            "without_enough": auroc_interval(base, y, b, rng, qid),
            "with_enough": auroc_interval(both, y, b, rng, qid),
            "with_minus_without": paired_auroc_difference(both, base, y, b, rng, qid),
        }
        if name == "length_lexical_coverage":
            out[name]["interpretation"] = interpretation(g)
    return out


# --- runner ---------------------------------------------------------------------------


def analyse(df: pd.DataFrame, config: Config) -> dict[str, Any]:
    """Run the four blocks on every group (one generator, docstring order).

    Args:
        df: :func:`overlap_frame` rows.
        config: Options.

    Returns:
        Block name -> group name -> results.
    """
    rng = np.random.default_rng(config.seed)
    b = config.bootstrap
    parts = groups(df)
    y = (df["cell"] == "dose2").to_numpy()
    out: dict[str, Any] = {
        "n": len(df),
        "questions_by_type": {
            str(k): int(v) for k, v in df.groupby("type")["qid"].nunique().items()
        },
        "pooled_enough_auroc": auroc(df["p_enough"].to_numpy(float), y),
        "pooled_confidence_auroc": auroc(df["p_max"].to_numpy(float), y),
        "feature_aurocs": {},
        "stratified": {},
        "within_question_pairs": {},
        "models": {},
    }
    live = {k: g for k, g in parts.items() if _empty(g) is None}
    for k, g in parts.items():
        skip = _empty(g)
        for block in (
            "feature_aurocs",
            "stratified",
            "within_question_pairs",
            "models",
        ):
            if skip is not None:
                out[block][k] = skip
    for k, g in live.items():
        out["feature_aurocs"][k] = feature_aurocs(g, b, rng)
    for k, g in live.items():
        out["stratified"][k] = stratified(g, config.quantiles)
    for k, g in live.items():
        best = best_lexical(out["feature_aurocs"][k])
        out["within_question_pairs"][k] = within_question_pairs(
            g, best, config.quantiles, b, rng
        )
    for k, g in live.items():
        out["models"][k] = models(g, b, rng)
    for block in ("feature_aurocs", "stratified", "within_question_pairs", "models"):
        out[block] = {k: out[block][k] for k in parts}
    return out


def question_meta(table: pd.DataFrame) -> dict[str, Question]:
    """Type and supporting titles of every HotpotQA question.

    Args:
        table: HotpotQA table (``id``, ``type``, ``supporting_facts``).

    Returns:
        Question id -> :class:`Question`.
    """
    return {
        str(i): Question(str(t), tuple(dict.fromkeys(str(x) for x in sf["title"])))
        for i, t, sf in zip(
            table["id"], table["type"], table["supporting_facts"], strict=True
        )
    }


def run(settings: Settings, config: Config) -> dict[str, Any]:
    """Read the evidence rows and HotpotQA, analyse and write the summary.

    Args:
        settings: Run settings.
        config: Options.

    Returns:
        The summary (``config`` and ``results``).
    """
    table = loaders.load_hotpot_validation(settings.data_dir)
    df = overlap_frame(
        read_jsonl(source_rows(settings, "evidence_sufficiency")),
        hotpot_items(table, config.item_seed),
        question_meta(table),
        config.k1,
        config.bm25_b,
    )
    summary = {"config": as_dict(config), "results": analyse(df, config)}
    write_json(settings.out(NAME) / "summary.json", summary)
    return summary


ANALYSIS = Analysis(
    name=NAME,
    summary="enough against question-paragraph overlap on HotpotQA",
    config_type=Config,
    run=run,
)
