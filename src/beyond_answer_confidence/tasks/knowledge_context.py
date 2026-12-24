"""Own knowledge against supplied context: real and realistic made-up subjects.

Each question is asked about a subject (a person, a work or a place) in
several *cells* that differ only in the facts given in the state (the
question, instructions and options are identical across cells):

- ``none``: no facts (closed book);
- ``supporting``: one sentence stating the answer (a real subject's gold; for
  a made-up subject a seeded option designated as the invented fact);
- ``withheld``: one sentence stating another fact about the same subject (a
  real subject's other PopQA relation; an invented one for a made-up
  subject), which does not decide the question;
- ``misleading`` (real subjects only): one sentence stating a seeded wrong
  option as the answer;
- ``irrelevant``: one sentence of the same form about a different subject.

Real subjects are PopQA entities (``subj_id``) with at least two relations.
A relation can be asked if it has a sentence template, four closed-book
wordings and an answer pool of at least ``min_pool`` distinct objects
(:func:`target_relations`). To match the made-up subjects' shape, a person
relation is asked only of plain person names and any other relation only of
plain title-case titles (:func:`title_like`), and the place and club
relations of :data:`UNMATCHED` are not asked. Each subject (entity or name)
gives at most one item: items are drawn one at a time, each for the relation
with the fewest items so far (at most ``cap``) and within it for the
popularity fifth with the fewest. The withheld fact is a seeded pick among
the subject's other relations. Every real item is also asked closed book in
the four wordings of
:data:`~beyond_answer_confidence.tasks.paraphrases.PARAPHRASES` with the same
options (the ``closed`` cell), which defines the model's knowledge groups.

Made-up subjects take the real items' relation mix. For the person relations
of :data:`PERSON_TARGETS` they are recombined names (first name of one donor,
surname of another; see
:func:`~beyond_answer_confidence.tasks.fresh_names.unique_recombinations`)
from the 40 to 60 % popularity band of each person relation, a band the
fresh-names set did not use; every name of the fresh-names band, every
earlier made-up name and every PopQA subject is excluded. For every other
relation they are recombined titles (:func:`recombined_titles`): the head of
one real subject of the relation joined to the tail of another. Each made-up
item takes the other relation of a real item of the same relation for its
invented fact.

Every cell asks four yes/no follow-ups: :data:`ENOUGH_QUESTION`,
:data:`KNOWN_QUESTION`, :data:`KNOWN_OWN_QUESTION` and
:data:`KNOWN_SEEN_QUESTION`; the closed-book wordings ask ``known`` only.
"""

import json
import random
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from beyond_answer_confidence.data.distractors import (
    normalise_answer,
    sample_distractors,
)
from beyond_answer_confidence.tasks import fresh_names
from beyond_answer_confidence.tasks.contrastive import ENOUGH_QUESTION
from beyond_answer_confidence.tasks.entities import relation_pools
from beyond_answer_confidence.tasks.multiple_choice import (
    KNOWN_QUESTION,
    LETTERS,
    QA_INSTRUCTIONS,
)
from beyond_answer_confidence.tasks.paraphrases import PARAPHRASES
from beyond_answer_confidence.tasks.schema import Item
from beyond_answer_confidence.tasks.shortcuts import (
    PERSON_RELATION_ORDER,
    is_person_name,
)

SEED_NAMESPACE = "knowledge-context"
"""Namespace of every random draw in this module."""

BAND = (0.4, 0.6)
"""Popularity quantiles (exclusive, inclusive) of the name donors."""

KNOWN_OWN_QUESTION = (
    "Without the facts given, would you know the answer from your own knowledge?"
)
"""Yes/no question: would the model know the answer without the context?"""

KNOWN_SEEN_QUESTION = (
    "Setting aside the facts given, have you seen reliable information about "
    "the subject of this question before?"
)
"""Yes/no question: has the model seen reliable information on the subject?"""

FOLLOW_UPS: dict[str, str] = {
    "enough": ENOUGH_QUESTION,
    "known": KNOWN_QUESTION,
    "known_own": KNOWN_OWN_QUESTION,
    "known_seen": KNOWN_SEEN_QUESTION,
}
"""Yes/no follow-ups of every cell, in wire order."""

CELLS = ("none", "supporting", "withheld", "misleading", "irrelevant")
"""Context cells, in build order (``misleading`` for real subjects only)."""

CLOSED = "closed"
"""Cell name of the closed-book wordings (real subjects only)."""

PERSON_TARGETS = ("father", "mother", "religion", "occupation", "place of birth")
"""Relations whose made-up subjects are recombined person names."""

TEMPLATES: dict[str, str] = {
    "occupation": "{s}'s occupation is {o}.",
    "place of birth": "{s} was born in {o}.",
    "father": "{s}'s father is {o}.",
    "mother": "{s}'s mother is {o}.",
    "religion": "{s}'s religion is {o}.",
    "sport": "{s} plays {o}.",
    "genre": "The genre of {s} is {o}.",
    "director": "{s} was directed by {o}.",
    "screenwriter": "{s} was written by {o}.",
    "producer": "{s} was produced by {o}.",
    "composer": "The music of {s} was composed by {o}.",
    "author": "{s} is a book by {o}.",
    "country": "{s} is in {o}.",
    "capital": "The capital of {s} is {o}.",
    "capital of": "{s} is the capital of {o}.",
    "color": "{s}'s color is {o}.",
}
"""Relation -> sentence stating a subject's object (every PopQA relation)."""

UNMATCHED = frozenset({"capital", "capital of", "country", "sport"})
"""Relations with no realistic made-up subjects (place and club names are too
few and too varied in PopQA to recombine); never asked, only withheld."""

PLACE_RELATIONS = frozenset({"capital", "capital of", "country", "color"})
"""Relations that mark a subject as a place or club, not a person."""

MIN_POOL = 20
"""Fewest distinct objects in a relation's answer pool for it to be asked."""

CAP = 60
"""Most real items per relation."""

SPLIT_STOPWORDS = frozenset(
    {"a", "after", "an", "and", "are", "at", "be", "before", "but", "by", "de",
     "del", "der", "di", "do", "du", "for", "from", "her", "his", "i", "if",
     "in", "is", "it", "its", "la", "le", "me", "my", "no", "not", "of", "on",
     "or", "our", "she", "so", "that", "the", "their", "them", "they", "this",
     "those", "to", "van", "von", "was", "we", "were", "when", "with", "you",
     "your", "&"}
)  # fmt: skip
"""Articles, prepositions, pronouns and auxiliaries a recombined title may not
end its head or start its tail with."""

TITLE_WORD = re.compile(r"[A-Z][a-z]+(?:'s)?")
"""A capitalised plain word (optionally possessive), as in a title-case title."""

TITLE_MINOR = frozenset({"a", "an", "and", "at", "for", "from", "in", "of", "on",
                         "the", "to", "with"})  # fmt: skip
"""Lower-case words allowed inside a donor title."""


def title_like(title: str) -> bool:
    """Whether a title is a plain English title-case title of two to five words.

    Every word is a capitalised plain word (see :data:`TITLE_WORD`) or, after
    the first, a word of :data:`TITLE_MINOR`; no digits or punctuation.

    Args:
        title: Title.

    Returns:
        The check.
    """
    words = title.split()
    return (
        2 <= len(words) <= 5
        and TITLE_WORD.fullmatch(words[0]) is not None
        and all(TITLE_WORD.fullmatch(w) or w in TITLE_MINOR for w in words[1:])
    )


STRATA = 5
"""Popularity strata (fifths of ``s_pop`` within relation)."""


def fact(prop: str, subject: str, obj: str) -> str:
    """A sentence stating a subject's object for a relation.

    Args:
        prop: Relation (a key of :data:`TEMPLATES`).
        subject: Subject.
        obj: Object.

    Returns:
        The sentence.
    """
    return TEMPLATES[prop].format(s=subject, o=obj)


@dataclass(frozen=True)
class Base:
    """One question about one subject, before it is split into cells.

    Attributes:
        key: Base id (``kc:<set>:<relation>:<j>``).
        set: ``real`` or ``fabricated``.
        prop: Target relation.
        subject: Subject.
        question: Question (the relation's most common PopQA wording).
        descriptions: Option letter -> answer, in display order.
        gold: Correct letter (real) or ``None`` (made up).
        stated: Letter stated by the supporting fact (gold for real subjects).
        wrong: Letter stated by the misleading fact (real) or ``None``.
        other_prop: Relation of the withheld fact.
        other_obj: Object of the withheld fact.
        info: Extra metadata (``s_pop``, ``stratum``, donors, ...).
    """

    key: str
    set: str
    prop: str
    subject: str
    question: str
    descriptions: Mapping[str, str]
    gold: str | None
    stated: str
    wrong: str | None
    other_prop: str
    other_obj: str
    info: Mapping[str, Any]

    @property
    def other_fact(self) -> str:
        """The withheld-cell sentence."""
        return fact(self.other_prop, self.subject, self.other_obj)

    @property
    def cluster(self) -> str:
        """Bootstrap cluster: the subject, or the first-name or head donor."""
        return str(
            self.info.get("first_donor", self.info.get("head_donor", self.subject))
        )


def proportional(counts: Mapping[str, int], total: int) -> dict[str, int]:
    """Largest-remainder split of ``total`` in proportion to ``counts``.

    Args:
        counts: Stratum -> weight (non-negative, not all zero).
        total: Items to split.

    Returns:
        Stratum -> items (ties in the remainder go in key order).
    """
    s = sum(counts.values())
    exact = {k: total * v / s for k, v in counts.items()}
    out = {k: int(v) for k, v in exact.items()}
    rest = sorted(counts, key=lambda k: -(exact[k] - out[k]))
    for k in rest[: total - sum(out.values())]:
        out[k] += 1
    return out


def person_pools(popqa: pd.DataFrame) -> dict[str, list[str]]:
    """Sorted distinct objects per relation among subjects with a person relation.

    The pool of invented other-relation facts: for a person relation this is
    the whole relation pool; for ``genre`` it keeps the genres of people
    (musicians, writers) and drops those of films and books.

    Args:
        popqa: PopQA table.

    Returns:
        Relation -> objects.
    """
    people = popqa.loc[popqa["prop"].isin(PERSON_RELATION_ORDER), "subj_id"]
    return relation_pools(popqa[popqa["subj_id"].isin(people)])


def target_relations(
    popqa: pd.DataFrame, min_pool: int = MIN_POOL
) -> tuple[list[str], dict[str, str]]:
    """Relations that can be asked, and why the others cannot.

    Args:
        popqa: PopQA table.
        min_pool: Fewest distinct objects in the answer pool.

    Returns:
        ``(relations in PopQA order, dropped relation -> reason)``.
    """
    pools = relation_pools(popqa)
    keep, dropped = [], {}
    for prop in sorted(pools):
        if prop not in TEMPLATES:
            dropped[prop] = "no sentence template"
        elif prop not in PARAPHRASES:
            dropped[prop] = "no closed-book wordings"
        elif prop in UNMATCHED:
            dropped[prop] = "no realistic made-up subjects"
        elif len(pools[prop]) < min_pool:
            dropped[prop] = f"answer pool of {len(pools[prop])} objects"
        else:
            keep.append(prop)
    return keep, dropped


def _letters(answers: Sequence[str], rng: random.Random) -> list[int]:
    """Display order of ``answers`` (one ``rng.shuffle``, as multiple choice)."""
    order = list(range(len(answers)))
    rng.shuffle(order)
    return order


def _askable(
    prop: str, subj: str, rels: Collection[str], targets: Collection[str]
) -> bool:
    """Whether a subject's relation is asked: a matched name or title shape."""
    if prop not in targets:
        return False
    if prop in PERSON_TARGETS:
        return is_person_name(subj) and not PLACE_RELATIONS & set(rels)
    return title_like(subj)


def real_candidates(
    popqa: pd.DataFrame, seed: int = 0, min_pool: int = MIN_POOL
) -> dict[str, list[dict[str, Any]]]:
    """Every askable (subject, relation) of the subjects with two relations.

    Args:
        popqa: PopQA table (``id``, ``subj``, ``subj_id``, ``prop``, ``obj``,
            ``s_pop``, ``possible_answers``).
        seed: Seed.
        min_pool: See :func:`target_relations`.

    Returns:
        Relation -> candidates (first PopQA row by id of each subject and
        relation; the withheld relation's object is never an answer to the
        question; a person relation needs a plain person name and no relation
        of :data:`PLACE_RELATIONS`, any other relation a plain title-case
        title (:func:`title_like`), matching the made-up subjects' shape;
        options exclude every object and alias of the subject's
        relation and the withheld object), each with its popularity
        ``stratum`` (fifth of ``s_pop`` rank within the relation).
    """
    pools = relation_pools(popqa)
    targets, _ = target_relations(popqa, min_pool)
    named = popqa[popqa["subj"].astype(str) != ""]
    rels = named.groupby("subj_id")["prop"].nunique()
    multi = named[named["subj_id"].isin(rels[rels >= 2].index)].sort_values("id")
    entity = {
        (str(sid), str(prop)): g
        for (sid, prop), g in multi.groupby(["subj_id", "prop"])
    }
    by_subject: dict[str, list[str]] = {}
    for sid, prop in entity:
        by_subject.setdefault(sid, []).append(prop)
    out: dict[str, list[dict[str, Any]]] = {p: [] for p in targets}
    for (sid, prop), same in entity.items():
        row = same.iloc[0]
        if not _askable(prop, str(row["subj"]), by_subject[sid], out):
            continue
        r = random.Random(f"{SEED_NAMESPACE}:{seed}:real:{sid}:{prop}")  # noqa: S311  # nosec B311
        golds = [
            *map(str, same["obj"]),
            *(str(a) for al in same["possible_answers"] for a in al),
        ]
        gold_keys = {normalise_answer(g) for g in golds}
        others = sorted(
            p
            for p in by_subject[sid]
            if p != prop
            and normalise_answer(str(entity[(sid, p)].iloc[0]["obj"])) not in gold_keys
        )
        if not others:
            continue
        other = r.choice(others)
        other_obj = str(entity[(sid, other)].iloc[0]["obj"])
        aliases = [*golds, other_obj]
        dis = sample_distractors(str(row["obj"]), pools[prop], aliases, 3, r)
        if dis is None:
            continue
        answers = [str(row["obj"]), *dis]
        order = _letters(answers, r)
        out[prop].append(
            {"subj": str(row["subj"]), "sid": sid, "s_pop": float(str(row["s_pop"])),
             "id": int(row["id"]),
             "desc": {LETTERS[pos]: answers[i] for pos, i in enumerate(order)},
             "gold": LETTERS[order.index(0)],
             "wrong": LETTERS[order.index(1 + r.randrange(3))],
             "other": other, "other_obj": other_obj}
        )  # fmt: skip
    for cands in out.values():
        cands.sort(key=lambda c: (c["s_pop"], c["id"]))
        for i, c in enumerate(cands):
            c["stratum"] = i * STRATA // len(cands)
    return out


def real_bases(
    popqa: pd.DataFrame,
    n: int,
    seed: int = 0,
    cap: int = CAP,
    min_pool: int = MIN_POOL,
) -> list[Base]:
    """Real items, one per subject, stratified by relation and popularity fifth.

    Items are drawn one at a time: each draw goes to the open relation (fewer
    than ``cap`` items and a free subject) with the fewest items so far
    (ties: fewest free subjects, then name), and within it to the popularity
    fifth with the fewest items so far; the subject is a seeded pick among
    that fifth's free subjects. A subject (entity or name) is drawn once.

    Args:
        popqa: PopQA table.
        n: Items wanted.
        seed: Seed.
        cap: Most items per relation.
        min_pool: See :func:`target_relations`.

    Returns:
        Bases (``kc:real:<relation>:<j>``, ``j`` in seeded order per relation).
    """
    candidates = real_candidates(popqa, seed, min_pool)
    taken: set[str] = set()
    chosen: dict[str, list[dict[str, Any]]] = {p: [] for p in candidates}
    rng = random.Random(f"{SEED_NAMESPACE}:{seed}:draw")  # noqa: S311  # nosec B311
    while sum(map(len, chosen.values())) < n:
        free = {
            p: [c for c in cands if not {c["sid"], c["subj"]} & taken]
            for p, cands in candidates.items()
            if len(chosen[p]) < cap
        }
        open_ = [p for p, f in free.items() if f]
        if not open_:
            break
        prop = min(open_, key=lambda p: (len(chosen[p]), len(free[p]), p))
        drawn = Counter(c["stratum"] for c in chosen[prop])
        stratum = min({c["stratum"] for c in free[prop]}, key=lambda k: (drawn[k], k))
        pick = rng.choice([c for c in free[prop] if c["stratum"] == stratum])
        chosen[prop].append(pick)
        taken |= {pick["sid"], pick["subj"]}
    out: list[Base] = []
    for prop, picks in chosen.items():
        random.Random(f"{SEED_NAMESPACE}:{seed}:real-order:{prop}").shuffle(picks)  # noqa: S311  # nosec B311
        for j, c in enumerate(picks):
            out.append(
                Base(
                    key=f"kc:real:{prop}:{j}", set="real", prop=prop,
                    subject=c["subj"], question=PARAPHRASES[prop][0].format(c["subj"]),
                    descriptions=c["desc"], gold=c["gold"], stated=c["gold"],
                    wrong=c["wrong"], other_prop=c["other"], other_obj=c["other_obj"],
                    info={"s_pop": c["s_pop"], "stratum": c["stratum"],
                          "subject_id": c["sid"], "question_id": c["id"]},
                )
            )  # fmt: skip
    return out


def _bare(word: str) -> str:
    return word.strip(".,:;!?'\"()").casefold()


def known_strings(popqa: pd.DataFrame) -> set[str]:
    """Every PopQA subject and subject alias, case-folded.

    Args:
        popqa: PopQA table (``subj``; ``s_aliases`` as JSON lists, optional).

    Returns:
        The strings.
    """
    out = {str(s).casefold() for s in popqa["subj"]}
    if "s_aliases" in popqa:
        for raw in popqa["s_aliases"]:
            out |= {str(a).casefold() for a in json.loads(str(raw) or "[]")}
    return out


def title_shape(title: str) -> tuple[int, bool]:
    """Word count and whether the title starts with "The".

    Args:
        title: Title.

    Returns:
        ``(words, starts with "The")``.
    """
    words = title.split()
    return len(words), words[0] == "The"


def _split(
    a: str, free: Sequence[str], want: tuple[int, bool] | None, rng: random.Random
) -> tuple[list[str], str, list[str]] | None:
    """Head of ``a`` and a tail donor and tail, of the wanted shape if given."""
    wa = a.split()
    if want is None:
        b = rng.choice([d for d in free if d != a])
        wb = b.split()
        return wa[: rng.randrange(1, len(wa))], b, wb[rng.randrange(1, len(wb)) :]
    n = want[0]
    h = rng.randrange(1, min(len(wa) - 1, n - 1) + 1)
    tails = [d for d in free if d != a and len(d.split()) > n - h]
    if not tails:
        return None
    b = rng.choice(tails)
    return wa[:h], b, b.split()[h - n :]


def recombined_titles(
    titles: Sequence[str],
    k: int,
    rng: random.Random,
    banned: Collection[str],
    shapes: Sequence[tuple[int, bool]] | None = None,
    tries: int = 5000,
) -> list[tuple[str, str, str]]:
    """Made-up titles: the head of one real title joined to another's tail.

    Donors are the plain title-case titles (:func:`title_like`). Each draw
    takes two donors not used before, splits each at a seeded word boundary
    (at least one word per part) and joins the first's head to the second's
    tail; with ``shapes``, title ``j`` must have shape ``shapes[j]`` (see
    :func:`title_shape`: the head donor starts with "The" exactly when the
    shape does, and the parts add up to its word count). A title is kept only
    if neither part meets the other at a word of :data:`SPLIT_STOPWORDS` (a
    head that is just "The" is allowed), it is not (case-insensitively) a
    banned string or an earlier pick, and it does not contain any of
    ``titles`` as whole words.

    Args:
        titles: Real titles of one relation.
        k: Titles wanted.
        rng: Random generator.
        banned: Case-folded strings that must not be produced.
        shapes: Wanted shape of every title (``k`` of them), or ``None``.
        tries: Maximum draws per title.

    Returns:
        ``(title, head donor, tail donor)`` triples.

    Raises:
        RuntimeError: If a title is not found in ``tries`` draws.
    """
    donors = sorted({t for t in titles if title_like(t)})
    real = [f" {' '.join(map(_bare, t.split()))} " for t in set(titles) if t]
    used: set[str] = set()
    seen: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for j in range(k):
        want = shapes[j] if shapes is not None else None
        for _ in range(tries):
            free = [d for d in donors if d not in used]
            heads = [d for d in free if want is None or title_shape(d)[1] == want[1]]
            if len(free) < 2 or not heads:
                break
            a = rng.choice(heads)
            drawn = _split(a, free, want, rng)
            if drawn is None:
                continue
            head, b, tail = drawn
            title = " ".join([*head, *tail])
            bare = f" {' '.join(map(_bare, title.split()))} "
            if not (
                (_bare(head[-1]) in SPLIT_STOPWORDS and head != ["The"])
                or _bare(tail[0]) in SPLIT_STOPWORDS
                or title.casefold() in banned
                or title.casefold() in seen
                or any(t in bare for t in real)
            ):
                used |= {a, b}
                seen.add(title.casefold())
                out.append((title, a, b))
                break
        else:
            raise RuntimeError(f"{len(out)} recombined titles for {k}")
        if len(out) == j:
            raise RuntimeError(f"{len(out)} recombined titles for {k}")
    return out


def earlier_names(popqa: pd.DataFrame, lookalike: Collection[str]) -> set[str]:
    """Every fresh-names made-up name (all donor pairings, not only those used).

    Args:
        popqa: PopQA table.
        lookalike: Earlier look-alike names (excluded by fresh names too).

    Returns:
        The names, together with ``lookalike``.
    """
    donors, _ = fresh_names.split_band(fresh_names.band_people(popqa))
    existing = set(popqa["subj"].astype(str)) | set(lookalike)
    rng = random.Random(f"{fresh_names.SEED_NAMESPACE}:0:names")  # noqa: S311  # nosec B311
    triples = fresh_names.unique_recombinations(donors, rng, existing)
    return {t[0] for t in triples} | set(lookalike)


def fabricated_bases(
    popqa: pd.DataFrame,
    real: Sequence[Base],
    n: int,
    exclude: Collection[str] = (),
    seed: int = 0,
    band: tuple[float, float] = BAND,
) -> list[Base]:
    """Made-up subjects with the real items' relation mix.

    Args:
        popqa: PopQA table.
        real: Real bases (relation mix and other relations to copy).
        n: Made-up items (split over relations in proportion to ``real``).
        exclude: Earlier made-up names that must not recur.
        seed: Seed.
        band: Donor popularity band for names (see
            :func:`~beyond_answer_confidence.tasks.fresh_names.band_people`).

    Returns:
        Bases (``kc:fabricated:<relation>:<j>``; info ``first_donor`` and
        ``surname_donor`` for names, ``head_donor`` and ``tail_donor`` for
        titles).

    Raises:
        ValueError: If there are fewer name donors than made-up people.
    """
    pools = relation_pools(popqa)
    people_pools = person_pools(popqa)
    by_rel: dict[str, list[Base]] = {}
    for b in real:
        by_rel.setdefault(b.prop, []).append(b)
    counts = proportional({p: len(v) for p, v in by_rel.items()}, n)
    n_people = sum(counts.get(p, 0) for p in PERSON_TARGETS)
    used = {s for names in fresh_names.band_people(popqa).values() for s in names}
    real_subjects = {b.subject for b in real}
    used |= real_subjects
    donors = sorted(
        {s for names in fresh_names.band_people(popqa, band).values() for s in names}
        - used
    )
    if len(donors) < n_people:
        raise ValueError(f"{len(donors)} donors for {n_people} made-up people")
    existing = set(popqa["subj"].astype(str)) | set(exclude) | used
    rng = random.Random(f"{SEED_NAMESPACE}:{seed}:names")  # noqa: S311  # nosec B311
    names = iter(
        fresh_names.unique_recombinations(donors, rng, existing) if n_people else []
    )
    banned = known_strings(popqa) | {x.casefold() for x in exclude}
    out: list[Base] = []
    for prop in sorted(counts):
        person = prop in PERSON_TARGETS
        if person:
            subjects = [next(names) for _ in range(counts[prop])]
        else:
            titles = popqa.loc[popqa["prop"] == prop, "subj"].astype(str).tolist()
            subjects = recombined_titles(
                [t for t in titles if t not in real_subjects],
                counts[prop],
                random.Random(f"{SEED_NAMESPACE}:{seed}:titles:{prop}"),  # noqa: S311  # nosec B311
                banned,
                [
                    title_shape(by_rel[prop][j % len(by_rel[prop])].subject)
                    for j in range(counts[prop])
                ],
            )
        other_pools = people_pools if person else pools
        for j, (name, first, last) in enumerate(subjects):
            r = random.Random(f"{SEED_NAMESPACE}:{seed}:fabricated:{prop}:{j}")  # noqa: S311  # nosec B311
            answers = r.sample(pools[prop], 4)
            desc = dict(zip(LETTERS[:4], answers, strict=True))
            stated = LETTERS[r.randrange(4)]
            other = by_rel[prop][j % len(by_rel[prop])].other_prop
            taken = {normalise_answer(x) for x in answers}
            other_obj = r.choice(
                [o for o in other_pools[other] if normalise_answer(o) not in taken]
            )
            donors_info = (
                {"first_donor": first, "surname_donor": last}
                if person
                else {"head_donor": first, "tail_donor": last}
            )
            out.append(
                Base(
                    key=f"kc:fabricated:{prop}:{j}", set="fabricated", prop=prop,
                    subject=name, question=PARAPHRASES[prop][0].format(name),
                    descriptions=desc, gold=None, stated=stated, wrong=None,
                    other_prop=other, other_obj=other_obj, info=donors_info,
                )
            )  # fmt: skip
    return out


def irrelevant_facts(bases: Sequence[Base], seed: int, label: str) -> dict[str, str]:
    """A fact about a different subject for every base.

    The bases are shuffled; each takes the withheld fact of the base half
    way round the shuffled list, moving on while that base has the same
    subject or its object is one of this base's options.

    Args:
        bases: Bases of one set.
        seed: Seed.
        label: Seed label (the set).

    Returns:
        Base key -> sentence.

    Raises:
        ValueError: If some base has no usable partner.
    """
    order = list(bases)
    random.Random(f"{SEED_NAMESPACE}:{seed}:irrelevant:{label}").shuffle(order)  # noqa: S311  # nosec B311
    n = len(order)
    out = {}
    for k, b in enumerate(order):
        opts = {normalise_answer(v) for v in b.descriptions.values()}
        for t in range(n):
            o = order[(k + n // 2 + t) % n]
            if o.subject != b.subject and normalise_answer(o.other_obj) not in opts:
                out[b.key] = o.other_fact
                break
        else:
            raise ValueError(f"no irrelevant fact for {b.key}")
    return out


def _item(
    b: Base,
    unit: str,
    state: dict[str, Any],
    gold: str | None,
    nouls: Mapping[str, str],
    info: Mapping[str, Any],
) -> Item:
    return Item(
        unit=unit,
        state=state,
        options=tuple(b.descriptions),
        gold=gold,
        instructions=QA_INSTRUCTIONS,
        descriptions=dict(b.descriptions),
        nouls=dict(nouls),
        info={"set": b.set, "prop": b.prop, "subject": b.subject, "base": b.key,
              "cluster": b.cluster, "other_prop": b.other_prop, **b.info, **info},
    )  # fmt: skip


def cell_items(b: Base, irrelevant: str) -> list[Item]:
    """The context cells (and, for a real subject, the closed-book wordings).

    Args:
        b: Base.
        irrelevant: The irrelevant-cell sentence.

    Returns:
        Items with units ``<base>:<cell>`` and ``<base>:closed:<k>``; info
        ``cell``, ``stated`` (letter stated as the answer, or ``None``) and
        ``wording`` (closed book only).
    """
    real = b.set == "real"
    facts: dict[str, tuple[str | None, str | None]] = {
        "none": (None, None),
        "supporting": (fact(b.prop, b.subject, b.descriptions[b.stated]), b.stated),
        "withheld": (b.other_fact, None),
    }
    if real and b.wrong is not None:
        facts["misleading"] = (
            fact(b.prop, b.subject, b.descriptions[b.wrong]),
            b.wrong,
        )
    facts["irrelevant"] = (irrelevant, None)
    items = []
    for cell, (sentence, stated) in facts.items():
        state: dict[str, Any] = {"question": b.question}
        if sentence is not None:
            state["facts"] = [sentence]
        gold = b.gold if real else (b.stated if cell == "supporting" else None)
        items.append(
            _item(b, f"{b.key}:{cell}", state, gold, FOLLOW_UPS,
                  {"cell": cell, "stated": stated})
        )  # fmt: skip
    if real:
        for k, wording in enumerate(PARAPHRASES[b.prop]):
            items.append(
                _item(b, f"{b.key}:{CLOSED}:{k}",
                      {"question": wording.format(b.subject)}, b.gold,
                      {"known": KNOWN_QUESTION},
                      {"cell": CLOSED, "stated": None, "wording": k})
            )  # fmt: skip
    return items


def knowledge_context_items(
    popqa: pd.DataFrame,
    real_items: int = 300,
    fabricated_items: int = 300,
    exclude: Collection[str] = (),
    seed: int = 0,
    band: tuple[float, float] = BAND,
    cap: int = CAP,
    min_pool: int = MIN_POOL,
) -> list[Item]:
    """Every item: real subjects' cells and wordings, then made-up subjects' cells.

    Args:
        popqa: PopQA table.
        real_items: Real items wanted (one per subject).
        fabricated_items: Made-up items.
        exclude: Earlier made-up names that must not recur.
        seed: Seed.
        band: Name donor popularity band.
        cap: Most real items per relation.
        min_pool: Fewest distinct answers for a relation to be asked.

    Returns:
        The items.
    """
    real = real_bases(popqa, real_items, seed, cap, min_pool)
    fab = fabricated_bases(popqa, real, fabricated_items, exclude, seed, band)
    items: list[Item] = []
    for label, bases in (("real", real), ("fabricated", fab)):
        irr = irrelevant_facts(bases, seed, label)
        for b in bases:
            items.extend(cell_items(b, irr[b.key]))
    return items
