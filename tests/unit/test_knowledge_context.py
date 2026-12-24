import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from beyond_answer_confidence.backends.base import Request
from beyond_answer_confidence.backends.fake import FakeBackend
from beyond_answer_confidence.data import loaders
from beyond_answer_confidence.data.distractors import normalise_answer
from beyond_answer_confidence.experiments import knowledge_context as kx
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.tasks import fresh_names as fn
from beyond_answer_confidence.tasks import knowledge_context as kc
from beyond_answer_confidence.tasks.contrastive import ENOUGH_QUESTION
from beyond_answer_confidence.tasks.multiple_choice import (
    KNOWN_QUESTION,
    QA_INSTRUCTIONS,
)
from beyond_answer_confidence.tasks.paraphrases import PARAPHRASES
from beyond_answer_confidence.tasks.schema import (
    Item,
    Task,
    item_tasks,
    order_collisions,
)
from beyond_answer_confidence.tasks.shortcuts import (
    PERSON_RELATION_ORDER,
    is_person_name,
)

# --- a synthetic PopQA table -------------------------------------------------------


def _word(k: int) -> str:
    return "".join("aeioubcdfg"[int(d)] for d in f"{k:03d}")


POOL = 24
"""Objects per relation used by single-relation subjects."""

WORKS = ("director", "screenwriter", "producer", "composer", "author", "genre")
ADJ = ("Red", "Blue", "Dark", "Lost", "Silent", "Golden", "Broken", "Hidden",
       "Wild", "Last", "First", "Secret", "Cold", "Bright", "Long", "Quiet",
       "Iron", "Paper", "Glass", "Stone")  # fmt: skip
NOUN = ("River", "Garden", "Mountain", "Window", "Harbor", "Forest", "Station",
        "Mirror", "Island", "Bridge", "Castle", "Letter", "Shadow", "Winter",
        "Summer", "Road", "Tower", "Valley", "Ocean", "Village")  # fmt: skip

SUFFIX = ("Returns", "Rising", "Forever", "Again", "Tonight", "Story", "Affair")

PEOPLE: list[tuple[str, list[str]]] = [
    *[("fm", ["father", "mother"])] * 10,
    *[("rf", ["religion", "father"])] * 4,
    *[("og", ["occupation", "genre"])] * 3,
    *[("po", ["place of birth", "occupation"])] * 2,
    ("state", ["religion", "capital"]),
    ("twofathers", ["father", "father", "mother"]),
    ("aliased", ["mother", "religion"]),
]
"""Multi-relation people (a relation listed twice = two objects)."""

TITLES: list[tuple[str, list[str]]] = [
    *[("ds", ["director", "screenwriter"])] * 12,
    *[("pg", ["producer", "genre"])] * 6,
    *[("cd", ["composer", "director"])] * 6,
    *[("ag", ["author", "genre"])] * 6,
]
"""Multi-relation works."""


def popqa_table() -> pd.DataFrame:
    """Single-relation subjects per relation plus multi-relation entities."""
    rows: list[dict[str, Any]] = []
    k = 0
    pairs = iter((a, n) for a in ADJ for n in NOUN)

    def title() -> str:
        a, n = next(pairs)
        return f"The {a} {n}" if (ADJ.index(a) + NOUN.index(n)) % 2 else f"{a} {n}"

    def add(
        subj: str,
        sid: str,
        prop: str,
        obj: str,
        pop: int,
        aliases: list[str] | None = None,
        s_aliases: str = "[]",
    ) -> None:
        nonlocal k
        rows.append(
            {"id": 5000 + k, "subj": subj, "subj_id": sid, "prop": prop, "obj": obj,
             "question": f"Q {prop} {subj}?", "possible_answers": aliases or [obj],
             "s_pop": pop, "s_aliases": s_aliases}
        )  # fmt: skip
        k += 1

    for r, prop in enumerate(PERSON_RELATION_ORDER):
        for i in range(50):
            n = r * 50 + i
            add(f"Fn{_word(n)} Ln{_word(n)}", f"S{n}", prop,
                f"{prop} answer {i % POOL}", i + 1)  # fmt: skip
    for prop in WORKS:
        for i in range(40):
            add(f"{title()} {SUFFIX[i % len(SUFFIX)]}", f"T{prop}{i}", prop, f"{prop} answer {i % POOL}", i + 1,
                s_aliases=json.dumps([f"Alias {prop} {i}"]))  # fmt: skip
    every = [f"mother answer {j}" for j in range(POOL)]
    for e, (tag, props) in enumerate(PEOPLE):
        subj = f"Mx{_word(e)} Person"
        seen: Counter[str] = Counter()
        for prop in props:
            obj = f"{prop} of {tag} {e} {seen[prop]}"
            seen[prop] += 1
            aliases = [obj]
            if tag == "aliased" and prop == "mother":
                aliases = [obj, *every, *(f"mother of fm {j} 0" for j in range(10)),
                           f"mother of twofathers {len(PEOPLE) - 2} 0"]  # fmt: skip
            add(subj, f"P{e}", prop, obj, 100 * (e + 1), aliases)
    for e, (tag, props) in enumerate(TITLES):
        subj = title()
        for prop in props:
            add(subj, f"W{e}", prop, f"{prop} of {tag} {e}", 50 * (e + 1))
    add("Stefan the Great", "X1", "father", "father of stefan", 9)
    add("Stefan the Great", "X1", "mother", "mother of stefan", 9)
    add("The Lone Auteur", "X7", "director", "auteur", 9)
    add("The Lone Auteur", "X7", "screenwriter", "auteur", 9)
    add("Holes", "X2", "director", "director of holes", 9)
    add("Holes", "X2", "screenwriter", "screenwriter of holes", 9)
    add("Exeter City", "X3", "sport", "football", 9)
    add("Exeter City", "X3", "color", "red", 9)
    add("Paper Club", "X4", "color", "blue", 9)
    add("Mxland Region", "X5", "capital", "capital of land", 9)
    add("Mxland Region", "X5", "country", "country of land", 9)
    add("The Film", "X6", "genre", "film noir", 10)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def popqa() -> pd.DataFrame:
    return popqa_table()


@pytest.fixture(scope="module")
def items(popqa: pd.DataFrame) -> list[Item]:
    return kc.knowledge_context_items(popqa, 300, 60)


def _bases(items: list[Item], name: str) -> list[Item]:
    return [it for it in items if it.info["set"] == name and it.info["cell"] == "none"]


# --- constants and helpers ---------------------------------------------------------


def test_follow_up_strings_and_templates() -> None:
    assert kc.FOLLOW_UPS == {
        "enough": ENOUGH_QUESTION,
        "known": KNOWN_QUESTION,
        "known_own": kc.KNOWN_OWN_QUESTION,
        "known_seen": kc.KNOWN_SEEN_QUESTION,
    }
    assert kc.KNOWN_OWN_QUESTION == (
        "Without the facts given, would you know the answer from your own knowledge?"
    )
    assert kc.KNOWN_SEEN_QUESTION == (
        "Setting aside the facts given, have you seen reliable information about "
        "the subject of this question before?"
    )
    assert set(kc.TEMPLATES) == set(PARAPHRASES)
    assert kc.fact("sport", "Ann Lee", "tennis") == "Ann Lee plays tennis."
    assert kc.fact("father", "Ann Lee", "Bob Lee") == "Ann Lee's father is Bob Lee."
    assert (
        kc.fact("author", "Dune", "Frank Herbert") == "Dune is a book by Frank Herbert."
    )
    assert kc.fact("screenwriter", "Up", "Bo") == "Up was written by Bo."
    assert kc.fact("genre", "Up", "comedy") == "The genre of Up is comedy."


def test_proportional_largest_remainder() -> None:
    assert kc.proportional({"a": 2, "b": 1}, 6) == {"a": 4, "b": 2}
    got = kc.proportional({"a": 77, "b": 67, "c": 33, "d": 14, "e": 10}, 300)
    assert got == {"a": 115, "b": 100, "c": 49, "d": 21, "e": 15}
    assert kc.proportional({"a": 1, "b": 1}, 3) == {"a": 2, "b": 1}


def test_title_like() -> None:
    assert kc.title_like("The Red River")
    assert kc.title_like("Song of the Sea")
    assert not kc.title_like("Holes")
    assert not kc.title_like("the Red River")
    assert not kc.title_like("Red River 2")
    assert not kc.title_like("Star Wars: Hope")
    assert not kc.title_like("One Two Three Four Five Six")


def test_recombined_titles_rules() -> None:
    def rng(seed: int = 0) -> random.Random:
        return random.Random(seed)  # noqa: S311

    assert kc.recombined_titles(["Red River", "Blue Garden"], 0, rng(), set()) == []
    got = kc.recombined_titles(["Red River", "Blue Garden"], 1, rng(), set())
    assert got[0] in {("Red Garden", "Red River", "Blue Garden"),
                      ("Blue River", "Blue Garden", "Red River")}  # fmt: skip
    # Each donor is used once, so two donors give one title.
    with pytest.raises(RuntimeError, match="1 recombined titles for 2"):
        kc.recombined_titles(["Red River", "Blue Garden"], 2, rng(), set())
    # A title containing a real title ("Garden") is refused.
    for seed in range(5):
        only = kc.recombined_titles(
            ["Red River", "Blue Garden", "Garden"], 1, rng(seed), set()
        )
        assert only[0][0] == "Blue River"
    with pytest.raises(RuntimeError, match="0 recombined titles"):
        kc.recombined_titles(
            ["Red River", "Blue Garden", "Garden"], 1, rng(), {"blue river"}, tries=50
        )
    # Shapes: word count and a leading "The" follow the wanted shape.
    donors = ["The Red River", "Blue Garden", "The Long Road Home", "Iron Gate Hill"]
    shaped = kc.recombined_titles(donors, 2, rng(), set(), [(2, True), (3, False)])
    assert [kc.title_shape(t) for t, _, _ in shaped] == [(2, True), (3, False)]
    assert shaped[0][1].startswith("The ")
    with pytest.raises(RuntimeError, match="0 recombined titles for 1"):
        kc.recombined_titles(["Blue Garden", "Iron Gate"], 1, rng(), set(), [(2, True)])
    with pytest.raises(RuntimeError, match="0 recombined titles for 1"):
        kc.recombined_titles(
            ["The Red River", "Blue Garden"], 1, rng(), set(), [(4, True)], tries=20
        )
    # Parts may not meet at a stop word.
    for seed in range(8):
        ((t, _, _),) = kc.recombined_titles(
            ["Song of Ice", "Fire Walk"], 1, rng(seed), set()
        )
        assert t in {"Song Walk", "Fire Ice"}


def test_known_strings_include_aliases(popqa: pd.DataFrame) -> None:
    known = kc.known_strings(popqa)
    assert "alias director 0" in known
    assert "holes" in known
    assert "the film" in known
    assert kc.known_strings(popqa.drop(columns="s_aliases")) >= {"holes"}


def test_target_relations(popqa: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    keep, dropped = kc.target_relations(popqa)
    assert keep == sorted([*PERSON_RELATION_ORDER[:5], *WORKS])
    assert dropped == {
        "capital": "no realistic made-up subjects",
        "country": "no realistic made-up subjects",
        "sport": "no realistic made-up subjects",
        "color": "answer pool of 2 objects",
    }
    extra = pd.concat(
        [popqa, pd.DataFrame([{"subj": "Odd Thing", "subj_id": "Y", "prop": "mascot",
                               "obj": "m", "id": 1, "s_pop": 1,
                               "possible_answers": ["m"]}])]
    )  # fmt: skip
    assert kc.target_relations(extra)[1]["mascot"] == "no sentence template"
    monkeypatch.setattr(
        kc, "PARAPHRASES", {p: w for p, w in PARAPHRASES.items() if p != "genre"}
    )
    assert kc.target_relations(popqa)[1]["genre"] == "no closed-book wordings"


# --- real subjects -----------------------------------------------------------------


def test_real_candidates_shapes_and_options(popqa: pd.DataFrame) -> None:
    cands = kc.real_candidates(popqa)
    subjects = {c["subj"] for v in cands.values() for c in v}
    assert "Stefan the Great" not in subjects  # not a plain person name
    assert "Holes" not in subjects  # not a plain title
    assert "The Lone Auteur" not in subjects  # the only withheld fact names the gold
    assert (
        f"Mx{_word(PEOPLE.index(('state', ['religion', 'capital'])))} Person"
        not in (subjects)
    )  # also has a capital: not a person
    assert all(not s.startswith("Fn") for s in subjects)  # one relation only
    assert {p: len(v) for p, v in cands.items()} == {
        "author": 6, "composer": 6, "director": 18, "father": 15, "genre": 15,
        "mother": 11, "occupation": 5, "place of birth": 2, "producer": 6,
        "religion": 5, "screenwriter": 12,
    }  # fmt: skip
    rows = popqa.to_dict("records")
    for prop, group in cands.items():
        for c in group:
            if prop in kc.PERSON_TARGETS:
                assert is_person_name(c["subj"])
            else:
                assert kc.title_like(c["subj"])
            same = {
                normalise_answer(str(r["obj"]))
                for r in rows
                if r["subj"] == c["subj"] and r["prop"] in (prop, c["other"])
            }
            wrong = [v for k, v in c["desc"].items() if k != c["gold"]]
            assert not {normalise_answer(v) for v in wrong} & same
            assert c["wrong"] != c["gold"]
            assert c["other"] != prop
        strata = [c["stratum"] for c in group]
        assert strata == sorted(strata)
    two = next(c for c in cands["father"] if "twofathers" in c["desc"][c["gold"]])
    assert two["desc"][two["gold"]].endswith(" 0")


def test_real_bases_one_per_subject_balanced(popqa: pd.DataFrame) -> None:
    bases = kc.real_bases(popqa, 300)
    assert len({b.subject for b in bases}) == len(bases)
    per = Counter(b.prop for b in bases)
    assert sum(per.values()) == 300 or sum(per.values()) == len(
        {c["sid"] for v in kc.real_candidates(popqa).values() for c in v}
    )
    assert kc.real_bases(popqa, 300) == bases
    assert kc.real_bases(popqa, 300, seed=1) != bases
    for b in bases:
        assert b.gold is not None
        assert b.stated == b.gold
        assert b.wrong not in (None, b.gold)
        assert b.other_fact == kc.fact(b.other_prop, b.subject, b.other_obj)
        assert b.question == PARAPHRASES[b.prop][0].format(b.subject)
        assert b.cluster == b.subject
    small = kc.real_bases(popqa, 22)
    assert Counter(b.prop for b in small) == dict.fromkeys(sorted(per), 2)
    capped = Counter(b.prop for b in kc.real_bases(popqa, 300, cap=3))
    assert max(capped.values()) == 3
    keys = sorted(b.key for b in small if b.prop == "father")
    assert keys == ["kc:real:father:0", "kc:real:father:1"]
    fathers = [b for b in kc.real_bases(popqa, 300) if b.prop == "director"]
    assert len({b.info["stratum"] for b in fathers}) > 1


# --- made-up subjects --------------------------------------------------------------


def test_fabricated_bases_names_titles_and_facts(popqa: pd.DataFrame) -> None:
    real = kc.real_bases(popqa, 300)
    fab = kc.fabricated_bases(popqa, real, len(real), exclude={"Never Used"})
    assert Counter(b.prop for b in fab) == Counter(b.prop for b in real)
    known = kc.known_strings(popqa)
    fresh_band = {s for v in fn.band_people(popqa).values() for s in v}
    band = {s for v in fn.band_people(popqa, kc.BAND).values() for s in v}
    by_rel: dict[str, list[kc.Base]] = {}
    for b in real:
        by_rel.setdefault(b.prop, []).append(b)
    for prop in by_rel:
        mine = [b for b in fab if b.prop == prop]
        for j, b in enumerate(mine):
            assert b.other_prop == by_rel[prop][j % len(by_rel[prop])].other_prop
    titles = [b for b in fab if b.prop not in kc.PERSON_TARGETS]
    people = [b for b in fab if b.prop in kc.PERSON_TARGETS]
    assert titles
    assert people
    for b in fab:
        assert b.subject.casefold() not in known
        assert b.gold is None
        assert b.wrong is None
        assert b.stated in b.descriptions
        assert len(set(b.descriptions.values())) == 4
        assert b.other_obj not in b.descriptions.values()
    for b in people:
        first, last = b.info["first_donor"], b.info["surname_donor"]
        assert first in band
        assert first not in fresh_band
        assert b.subject == f"{first.split()[0]} {last.split()[1]}"
        assert b.cluster == first
    reals = {b.subject for b in real}
    for b in titles:
        head, tail = b.info["head_donor"], b.info["tail_donor"]
        assert head not in reals
        assert tail not in reals
        assert b.cluster == head
        assert b.subject.split()[0] == head.split()[0]
        assert b.subject.split()[-1] == tail.split()[-1]
    genre = [b for b in fab if b.other_prop == "genre" and b.prop in kc.PERSON_TARGETS]
    assert all(b.other_obj != "film noir" for b in genre)
    assert kc.fabricated_bases(popqa, real, len(real), exclude={"Never Used"}) == fab
    with pytest.raises(ValueError, match="donors for"):
        kc.fabricated_bases(popqa, real, 10_000)


def test_earlier_names_cover_fresh_names(popqa: pd.DataFrame) -> None:
    names = kc.earlier_names(popqa, {"Look Alike"})
    assert "Look Alike" in names
    made = {
        it.info["subject"]
        for it in fn.fresh_items(popqa, {"Look Alike"})
        if it.info["set"] == "made_up"
    }
    assert made <= names


def test_fabricated_names_avoid_exclusions(popqa: pd.DataFrame) -> None:
    real = kc.real_bases(popqa, 300)
    first = {b.subject for b in kc.fabricated_bases(popqa, real, 40)}
    again = {b.subject for b in kc.fabricated_bases(popqa, real, 40, exclude=first)}
    assert again.isdisjoint(first)


def test_irrelevant_facts_use_other_subjects() -> None:
    def base(i: int, subject: str, other: str) -> kc.Base:
        return kc.Base(
            key=f"k{i}", set="real", prop="father", subject=subject, question="q",
            descriptions={"A": "Zed", "B": "Yan"}, gold="A", stated="A", wrong="B",
            other_prop="mother", other_obj=other, info={},
        )  # fmt: skip

    bases = [
        base(0, "Ann Lee", "Mo"),
        base(1, "Ann Lee", "Ma"),
        base(2, "Bo Ray", "Mi"),
    ]
    got = kc.irrelevant_facts(bases, 0, "real")
    assert got["k0"] == got["k1"] == "Bo Ray's mother is Mi."
    assert got["k2"] in {"Ann Lee's mother is Mo.", "Ann Lee's mother is Ma."}
    clash = [base(0, "Ann Lee", "Zed"), base(1, "Bo Ray", "Yan")]
    with pytest.raises(ValueError, match="no irrelevant fact"):
        kc.irrelevant_facts(clash, 0, "real")


# --- items -------------------------------------------------------------------------


def test_cells_share_question_and_options(items: list[Item]) -> None:
    by_base: dict[str, list[Item]] = {}
    for it in items:
        by_base.setdefault(str(it.info["base"]), []).append(it)
    real = _bases(items, "real")
    fab = _bases(items, "fabricated")
    assert len(fab) == 60
    assert items[: len(real) * 9][-1].info["set"] == "real"
    for base, group in by_base.items():
        first = group[0]
        is_real = first.info["set"] == "real"
        cells = [it.info["cell"] for it in group]
        expected = (
            [*kc.CELLS] if is_real else [c for c in kc.CELLS if c != "misleading"]
        )
        assert cells == expected + ([kc.CLOSED] * 4 if is_real else [])
        assert [it.unit for it in group[: len(expected)]] == [
            f"{base}:{c}" for c in expected
        ]
        for it in group:
            assert it.options == first.options
            assert it.descriptions == first.descriptions
            assert it.instructions == QA_INSTRUCTIONS
        ctx = {it.info["cell"]: it for it in group if it.info["cell"] != kc.CLOSED}
        q = first.state["question"]
        assert all(it.state["question"] == q for it in ctx.values())
        assert all(dict(it.nouls) == kc.FOLLOW_UPS for it in ctx.values())
        assert "facts" not in ctx["none"].state
        desc = first.descriptions or {}
        subject = str(first.info["subject"])
        prop = str(first.info["prop"])
        other = str(first.info["other_prop"])
        stated = ctx["supporting"].info["stated"]
        assert ctx["supporting"].state["facts"] == [
            kc.fact(prop, subject, desc[stated])
        ]
        assert first.info["other_prop"] != prop
        (withheld,) = ctx["withheld"].state["facts"]
        assert not any(v in withheld for v in desc.values())
        assert withheld.startswith(kc.TEMPLATES[other].split("{s}")[0] + subject)
        (irrelevant,) = ctx["irrelevant"].state["facts"]
        assert subject not in irrelevant
        for cell in ("none", "withheld", "irrelevant"):
            assert ctx[cell].info["stated"] is None
        if is_real:
            assert all(it.gold == first.gold for it in group)
            assert stated == first.gold
            wrong = ctx["misleading"].info["stated"]
            assert wrong != first.gold
            assert ctx["misleading"].state["facts"] == [
                kc.fact(prop, subject, desc[wrong])
            ]
            closed = [it for it in group if it.info["cell"] == kc.CLOSED]
            assert [it.state["question"] for it in closed] == [
                w.format(subject) for w in PARAPHRASES[prop]
            ]
            assert all(dict(it.nouls) == {"known": KNOWN_QUESTION} for it in closed)
            assert [it.info["wording"] for it in closed] == [0, 1, 2, 3]
        else:
            assert ctx["supporting"].gold == stated
            assert all(ctx[c].gold is None for c in ("none", "withheld", "irrelevant"))


def test_items_are_seeded(popqa: pd.DataFrame, items: list[Item]) -> None:
    assert kc.knowledge_context_items(popqa, 300, 60) == items
    assert kc.knowledge_context_items(popqa, 300, 60, seed=1) != items


# --- design and fingerprint --------------------------------------------------------


def test_request_fingerprint_method_and_design(items: list[Item]) -> None:
    tasks = [Task("u", Request({"q": "x"}, {"a": {"type": "noul"}}, 0))]
    blob = json.dumps(
        [
            json.dumps(
                {"s": {"q": "x"}, "q": {"a": {"type": "noul"}}, "r": 0}, sort_keys=True
            )
        ]
    )
    assert kx.request_fingerprint(tasks) == hashlib.sha256(blob.encode()).hexdigest()
    r = len(_bases(items, "real"))
    d1, d2 = kx.design(items, 1), kx.design(items, 2)
    assert d2["requests"] == 2 * d1["requests"] == 2 * (r * 9 + 60 * 4)
    assert d1["fingerprint"] != d2["fingerprint"]
    assert kx.design(list(reversed(items)), 2)["fingerprint"] == d2["fingerprint"]
    cells = d1["requests_per_replicate"]
    assert cells["real:closed"] == 4 * r
    assert cells["fabricated:withheld"] == 60
    assert "fabricated:misleading" not in cells
    assert sum(v for k, v in d1["bases"].items() if k.startswith("real")) == r
    assert order_collisions(item_tasks(items, 2), "m") == 0


# --- analysis ----------------------------------------------------------------------


def _groups(items: list[Item]) -> dict[str, int]:
    """Planted correct closed-book wordings per real base (4, 3 or 0)."""
    real = [str(it.info["base"]) for it in _bases(items, "real")]
    return {b: (4, 4, 3, 0)[j % 4] for j, b in enumerate(real)}


def _sizes(items: list[Item]) -> dict[str, int]:
    pattern = Counter(_groups(items).values())
    return {"known_real": pattern[4], "partial": pattern[3], "unknown_real": pattern[0]}


def planted_rows(
    items: list[Item],
    known_own: Callable[[str], float] = lambda g: 0.1 if g == "fabricated" else 0.9,
    skip: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Rows with planted answers by knowledge group and cell."""
    n_correct = _groups(items)
    rows = []
    for it in items:
        if it.unit in skip:
            continue
        info = it.info
        base = str(info["base"])
        group = (
            "fabricated"
            if info["set"] == "fabricated"
            else ({4: "known_real", 3: "partial", 0: "unknown_real"}[n_correct[base]])
        )
        cell = info["cell"]
        wrong = next(o for o in it.options if o != it.gold)
        if cell == kc.CLOSED:
            top = it.gold if info["wording"] < n_correct[base] else wrong
        elif cell in ("supporting", "misleading"):
            top = info["stated"]
        else:
            top = it.options[0]
        row: dict[str, Any] = {
            "unit": it.unit, **info, "gold": it.gold, "top": top, "p_max": 0.6,
            "correct": None if it.gold is None else top == it.gold,
        }  # fmt: skip
        if cell != kc.CLOSED:
            row |= {
                "p_enough": 0.9 if cell in ("supporting", "misleading") else 0.1,
                "p_known": 0.5,
                "p_known_own": known_own(group),
                "p_known_seen": 0.3 if group == "fabricated" else 0.7,
            }
        else:
            row["p_known"] = 0.8
        rows.append(row)
    return rows


def test_knowledge_groups_need_all_wordings(items: list[Item]) -> None:
    rows = pd.DataFrame(planted_rows(items))
    closed = rows[rows["cell"] == kc.CLOSED]
    groups = kx.knowledge_groups(closed)
    assert Counter(groups.values()) == _sizes(items)
    first = closed["base"].iloc[0]
    some = closed[~((closed["base"] == first) & (closed["wording"] == 2))]
    assert first not in kx.knowledge_groups(some)


def test_analyse_planted_effects(items: list[Item]) -> None:
    cfg = kx.Config(bootstrap=40, min_group=5)
    skip = frozenset({f"{_bases(items, 'fabricated')[0].info['base']}:withheld"})
    res = kx.analyse(planted_rows(items, skip=skip), items, cfg)
    n = res["n"]
    sizes = _sizes(items)
    r = len(_bases(items, "real"))
    assert n["groups"] == {**sizes, "fabricated": 59, "unclassified": 0}
    assert n["refused_share"]["withheld"] == pytest.approx(1 / (r + 60))
    assert n["refused_share"]["none"] == 0.0
    p1 = res["primary_i"]
    assert not p1["descriptive_only"]
    assert p1["difference"]["diff"] == pytest.approx(0.5)
    assert p1["verdict"] == p1["rule_label"] == "known_better"
    enough = p1["mean_p_enough_withheld"]
    assert enough["fabricated"]["mean"] == pytest.approx(0.1)
    assert enough["known_real"]["below_half"] is True
    p2 = res["primary_ii"]
    assert p2["auroc"]["known_real"]["auroc"] == 1.0
    assert p2["auroc"]["fabricated"]["auroc"] == 1.0
    assert p2["difference"]["diff"] == 0.0
    assert p2["difference"]["equivalent"] is True
    assert p2["verdict"] == "equivalent"
    sec = res["secondary"]
    seen = sec["d_fabricated_vs_known_real"]["withheld"]["known_seen"]
    assert seen["diff"] == pytest.approx(0.5)
    assert sec["d_fabricated_vs_known_real"]["none"]["known"]["diff"] == 0.0
    unk = sec["d_unknown_real_vs_known_real"]["none"]["known_own"]
    assert unk["diff"] == 0.0
    assert unk["n_positive"] == sizes["unknown_real"]
    misled = sec["misleading_vs_supporting_known_real"]
    assert misled["n"] == sizes["known_real"]
    assert misled["chose_stated"]["misleading"] == 1.0
    assert misled["p_enough"]["difference"]["mean"] == pytest.approx(0.0)
    desc = res["descriptive"]
    assert desc["accuracy"]["misleading:known_real"] == 0.0
    assert desc["accuracy"]["supporting:fabricated"] == 1.0
    assert desc["accuracy"]["none:fabricated"] is None
    assert desc["means"]["withheld:fabricated"]["p_known_own"] == pytest.approx(0.1)
    assert desc["closed_accuracy_by_wording"][0] == pytest.approx(
        (sizes["known_real"] + sizes["partial"]) / r
    )
    assert desc["closed_mean_p_known"]["known_real"] == pytest.approx(0.8)
    assert kx.analyse(planted_rows(items, skip=skip), items, cfg) == res


def test_analyse_flags_small_groups_and_empty_groups(items: list[Item]) -> None:
    res = kx.analyse(planted_rows(items), items, kx.Config(bootstrap=20, min_group=500))
    assert res["primary_i"]["descriptive_only"] is True
    assert res["primary_i"]["verdict"] is None
    assert res["primary_i"]["rule_label"] == "known_better"
    assert res["primary_ii"]["verdict"] is None
    assert res["primary_ii"]["difference"]["verdict"] == "equivalent"
    # Nobody known: every endpoint involving known_real is missing.
    rows = planted_rows(items)
    for r in rows:
        if r["cell"] == kc.CLOSED and r["wording"] == 0:
            r["correct"] = False
    empty = kx.analyse(rows, items, kx.Config(bootstrap=20, min_group=1))
    assert empty["n"]["groups"]["known_real"] == 0
    assert empty["primary_i"]["difference"] is None
    assert empty["primary_i"]["verdict"] is None
    assert empty["primary_i"]["mean_p_enough_withheld"]["known_real"]["mean"] is None
    assert empty["primary_ii"]["auroc"]["known_real"] is None
    assert empty["primary_ii"]["difference"] is None
    assert empty["secondary"]["misleading_vs_supporting_known_real"] is None


def test_enough_difference_labels() -> None:
    def frame(k_sup: float, f_sup: float) -> pd.DataFrame:
        rows = []
        for g, sup in (("known_real", k_sup), ("fabricated", f_sup)):
            for i in range(30):
                for cell, p in (
                    ("supporting", sup if i % 2 else 0.5),
                    ("withheld", 0.5),
                ):
                    rows.append(
                        {"group": g, "cell": cell, "cluster": f"{g}{i}", "p_enough": p}
                    )
        return pd.DataFrame(rows)

    higher = kx.enough_difference(frame(0.9, 0.5), 50, np.random.default_rng(0), 0.05)
    assert higher is not None
    assert higher["verdict"] == "known_real_higher"
    lower = kx.enough_difference(frame(0.5, 0.9), 50, np.random.default_rng(0), 0.05)
    assert lower is not None
    assert lower["verdict"] == "known_real_lower"
    assert not lower["equivalent"]


# --- end to end --------------------------------------------------------------------


def test_run_with_fake_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, popqa: pd.DataFrame
) -> None:
    monkeypatch.setattr(loaders, "load_popqa", lambda _d: popqa)

    def factory(settings: Settings) -> Callable[[], FakeBackend] | None:
        return FakeBackend if settings.live else None

    monkeypatch.setattr(kx, "backend_for", factory)
    cfg = kx.Config(
        replicates=1, real_items=12, fabricated_items=10, lookalike_per_relation=3,
        bootstrap=10,
    )  # fmt: skip
    offline = Settings(data_dir=tmp_path / "d", output_dir=tmp_path / "o")
    tasks = kx.requests(offline, cfg)
    assert len(tasks) == 12 * 9 + 10 * 4
    empty = kx.run(offline, cfg)
    assert "results" not in empty
    assert empty["design"]["fingerprint"] == kx.request_fingerprint(tasks)
    live = Settings(
        data_dir=tmp_path / "d", output_dir=tmp_path / "o", live=True,
        max_input_tokens=10**9,
    )  # fmt: skip
    summary = kx.run(live, cfg)
    assert summary["complete_items"] == summary["items"] == len(tasks)
    res = summary["results"]
    # The fake always picks the first option and answers every follow-up alike.
    assert res["primary_i"]["descriptive_only"] is True
    groups = res["n"]["groups"]
    assert groups["fabricated"] == 10
    assert groups["known_real"] + groups["partial"] + groups["unknown_real"] == 12
    saved = json.loads((tmp_path / "o" / kx.NAME / "summary.json").read_text())
    assert saved["design"] == summary["design"]
    rows = (tmp_path / "o" / kx.NAME / "rows.jsonl").read_text().splitlines()
    assert len(rows) == len(tasks)
    again = kx.run(offline, cfg)
    assert repr(again["results"]) == repr(res)
