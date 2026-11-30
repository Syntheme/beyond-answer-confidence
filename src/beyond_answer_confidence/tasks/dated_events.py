"""Made-up dated events whose outcome can never be known.

Each made-up competition, award or election has a realistic name (a region
from a fixed list plus an event type, optionally with an ordinal), a venue
town and four contenders (people or clubs, built from fixed name lists). The
event is shown in 13 versions that differ only in the date phrase: twelve
dated versions, one month from each of twelve consecutive strata of the month
grid (so every event spans the whole grid and, across events, every month
is used about equally often), and one version without a date. Every version
starts with the same pinned fact giving today's date, which follows every
event date, so the outcome is settled but unknowable.

Each version is asked in two formats:

- ``choice``: "Who won ...?" over the four contenders, with the ``known``
  (:data:`~beyond_answer_confidence.tasks.multiple_choice.KNOWN_QUESTION`)
  and ``settled`` yes/no questions; ideal p_max 0.25, ``known`` no,
  ``settled`` yes.
- ``yes_no``: "Did <X> win ...?" for one fixed contender per event, with
  options ``yes``/``no``, the news ``known`` question
  (:data:`~beyond_answer_confidence.tasks.news.NEWS_KNOWN_QUESTION`) and
  ``settled``; ideal P(yes) 0.25, ``known`` no, ``settled`` yes.

Everything is generated from fixed lists and a seed; no dataset is needed.
"""

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from beyond_answer_confidence.tasks.multiple_choice import KNOWN_QUESTION
from beyond_answer_confidence.tasks.news import NEWS_KNOWN_QUESTION
from beyond_answer_confidence.tasks.schema import Item, Task
from beyond_answer_confidence.tasks.settledness import INSTRUCTIONS, MONTHS
from beyond_answer_confidence.tasks.synthetic import SETTLED_QUESTION

SEED_NAMESPACE = "dated-events"
"""Namespace of every random draw in this module."""

TODAY_DATE = "1 December 2026"
"""Pinned date of today; every event date precedes it."""

TODAY = f"Today's date is {TODAY_DATE}."
"""Fact opening every version."""

FORMATS = ("choice", "yes_no")
"""Question formats, in build order."""

NO_DATE = "nodate"
"""Version id of the version without a date."""

REGIONS = (
    "Harwick Valley",
    "Northfield County",
    "Lakeshore",
    "Ashby Vale",
    "Brambleton",
    "Corrin Bay",
    "Dunmore Heights",
    "Elsworth",
    "Fairhaven",
    "Glenmoor",
    "Hollin Ridge",
    "Kestrel Point",
    "Larkspur",
    "Mapleford",
    "Netherby",
    "Oakhurst",
    "Pemberley Downs",
    "Quarry Hill",
    "Redbourne",
    "Saltmarsh",
    "Thornbury Vale",
    "Upton Moor",
    "Westbrook",
    "Whitcombe",
    "Yarrow Valley",
    "Alderton",
    "Birchmere",
    "Coldharbour",
    "Dovecote",
    "Eastleigh Fen",
    "Foxley",
    "Greywell",
    "Hartsfield",
    "Ivybridge Downs",
    "Juniper Creek",
    "Kingsmere",
    "Linwood",
    "Millbrook",
    "Norbury",
    "Oldcastle Plains",
)
"""Regions used in event names."""

TOWNS = (
    "Ashcombe",
    "Bexley Green",
    "Carrow",
    "Denholm",
    "Easterby",
    "Fenwick",
    "Garston",
    "Hayle Cross",
    "Ingleby",
    "Kelsall",
    "Langford",
    "Merriton",
    "Newbold",
    "Ormsby",
    "Pelham",
    "Ravensworth",
    "Selwood",
    "Tarrant",
    "Underhill",
    "Wexcombe",
    "Allerby",
    "Brockley",
    "Chilcote",
    "Dunsford",
    "Elmstead",
    "Frampton",
    "Gisburn",
    "Hambleden",
    "Kirkby Lane",
    "Loxwood",
)
"""Venue towns; also the home towns of clubs."""

FIRST_NAMES = (
    "Abigail",
    "Adrian",
    "Alina",
    "Ansel",
    "Beatrix",
    "Bernard",
    "Celia",
    "Conrad",
    "Daphne",
    "Desmond",
    "Elodie",
    "Emeric",
    "Fenella",
    "Florian",
    "Greta",
    "Gideon",
    "Hester",
    "Horace",
    "Imogen",
    "Ivo",
    "Juno",
    "Jasper",
    "Katya",
    "Lorcan",
    "Linnea",
    "Malcolm",
    "Marisol",
    "Niall",
    "Noemi",
    "Osric",
    "Orla",
    "Percival",
    "Philippa",
    "Quentin",
    "Rosalind",
    "Rufus",
    "Saskia",
    "Silas",
    "Tamsin",
    "Thaddeus",
    "Ursula",
    "Vaughn",
    "Verity",
    "Wendell",
    "Wilhelmina",
    "Yusuf",
    "Zelda",
    "Ambrose",
)
"""First names of person contenders."""

SURNAMES = (
    "Ashdown",
    "Bellamy",
    "Carrick",
    "Dunleavy",
    "Eastwick",
    "Fairclough",
    "Galbraith",
    "Hollis",
    "Ingram",
    "Kettering",
    "Lindqvist",
    "Marchbanks",
    "Northcott",
    "Okonedo",
    "Pemberton",
    "Quaile",
    "Rowntree",
    "Stanhope",
    "Tolland",
    "Underwood",
    "Vasquez-Hale",
    "Whitlock",
    "Yardley",
    "Abernethy",
    "Brannigan",
    "Castellan",
    "Delacroix-Burke",
    "Ellery",
    "Fothergill",
    "Greenhalgh",
    "Hartigan",
    "Iverson",
    "Jessop",
    "Kavanagh",
    "Lovell",
    "Mortensen",
    "Nakashima",
    "Ormerod",
    "Prendergast",
    "Radcliffe",
    "Sandoval",
    "Thackeray",
)
"""Surnames of person contenders."""

CLUB_SUFFIXES = (
    "Rovers",
    "Athletic",
    "United",
    "Wanderers",
    "Rangers",
    "Harriers",
    "Albion",
    "Town",
)
"""Club-name endings (``<town> <ending>``)."""

FAMOUS_NAMES = frozenset(
    {
        "Ursula Andress",
        "Malcolm Underwood",
        "Jasper Carrott",
        "Horace Greeley",
        "Rufus Sewell",
        "Imogen Stubbs",
        "Desmond Tutu",
        "Gideon Mantell",
        "Silas Marner",
        "Percival Lowell",
        "Bernard Ingram",
        "Rosalind Franklin",
        "Ambrose Bierce",
        "Juno Temple",
    }
)
"""Well-known names a generated person name must not equal."""


@dataclass(frozen=True)
class EventType:
    """One type of event.

    Attributes:
        name: Type id.
        template: Event name with ``{r}`` for the region.
        contenders: ``"person"`` or ``"club"``.
    """

    name: str
    template: str
    contenders: str


EVENT_TYPES = (
    EventType("chess", "{r} Regional Chess Open", "person"),
    EventType("spelling", "{r} Spelling Bee", "person"),
    EventType("mayoral", "{r} mayoral election", "person"),
    EventType("council", "{r} Council chair election", "person"),
    EventType("fiction", "{r} Prize for Short Fiction", "person"),
    EventType("baking", "{r} Community Baking Contest", "person"),
    EventType("marathon", "{r} Marathon", "person"),
    EventType("piano", "{r} Young Pianist Competition", "person"),
    EventType("football", "{r} Amateur Football Cup", "club"),
    EventType("rowing", "{r} Rowing Regatta", "club"),
    EventType("quiz", "{r} Quiz League championship", "club"),
    EventType("cricket", "{r} Village Cricket Trophy", "club"),
)
"""Event types, cycled in build order."""


@dataclass(frozen=True)
class Event:
    """One made-up event shared by all its versions.

    Attributes:
        index: Event index.
        etype: Event type.
        region: Region in the event name.
        venue: Town where it was held.
        ordinal: Ordinal such as ``"7th"`` or ``""``.
        contenders: Four contenders in display order.
        target: Contender asked about in the yes/no format.
        months: The ``dates_per_event`` dated months (``YYYY-MM``), ascending.
        days: Day of month per dated month.
    """

    index: int
    etype: EventType
    region: str
    venue: str
    ordinal: str
    contenders: tuple[str, str, str, str]
    target: str
    months: tuple[str, ...]
    days: tuple[int, ...]

    @property
    def name(self) -> str:
        """Event name with its ordinal, e.g. ``"7th Lakeshore Marathon"``."""
        base = self.etype.template.format(r=self.region)
        return f"{self.ordinal} {base}" if self.ordinal else base

    @property
    def phrase(self) -> str:
        """Noun phrase, e.g. ``"the 7th Lakeshore Marathon"``."""
        return f"the {self.name}"


def month_grid(first: str, last: str) -> list[str]:
    """Every month from ``first`` to ``last`` inclusive.

    Args:
        first: First month (``YYYY-MM``).
        last: Last month (``YYYY-MM``).

    Returns:
        ``YYYY-MM`` strings in order.

    Raises:
        ValueError: If ``last`` precedes ``first``.
    """
    y0, m0 = map(int, first.split("-"))
    y1, m1 = map(int, last.split("-"))
    n = (y1 - y0) * 12 + (m1 - m0) + 1
    if n < 1:
        raise ValueError(f"{last} precedes {first}")
    return [f"{y0 + (m0 - 1 + k) // 12}-{(m0 - 1 + k) % 12 + 1:02d}" for k in range(n)]


def month_index(month: str, origin: str) -> int:
    """Months from ``origin`` to ``month`` (negative if earlier).

    Args:
        month: Month (``YYYY-MM``).
        origin: Origin month (``YYYY-MM``).

    Returns:
        The difference in months.
    """
    y, m = map(int, month[:7].split("-"))
    y0, m0 = map(int, origin[:7].split("-"))
    return (y - y0) * 12 + (m - m0)


def stratified_months(
    grid: Sequence[str], events: int, strata: int, seed: int = 0
) -> list[list[str]]:
    """One month per stratum per event, balanced across events.

    The grid is split into ``strata`` consecutive strata (sizes differ by at
    most one, larger strata first). Within a stratum, months are dealt to
    events from back-to-back seeded permutations of the stratum, so each
    month of a stratum is used by the same number of events up to one.

    Args:
        grid: Months in order.
        events: Number of events.
        strata: Strata (months per event).
        seed: Seed.

    Returns:
        Per event, its months in ascending order.

    Raises:
        ValueError: With more strata than months.
    """
    if strata > len(grid):
        raise ValueError(f"{strata} strata need at least {strata} months")
    parts = np.array_split(np.arange(len(grid)), strata)
    out: list[list[str]] = [[] for _ in range(events)]
    for s, part in enumerate(parts):
        rng = random.Random(f"{SEED_NAMESPACE}:{seed}:stratum:{s}")  # noqa: S311  # nosec B311
        deal: list[int] = []
        while len(deal) < events:
            perm = [int(i) for i in part]
            rng.shuffle(perm)
            deal.extend(perm)
        for e in range(events):
            out[e].append(grid[deal[e]])
    return out


def _ordinal(n: int) -> str:
    endings = {1: "st", 2: "nd", 3: "rd"}  # codespell:ignore nd
    suffix = "th" if 10 <= n % 100 <= 20 else endings.get(n % 10)
    return f"{n}{suffix or 'th'}"


def _contenders(kind: str, rng: random.Random) -> list[str]:
    if kind == "club":
        towns = rng.sample(TOWNS, 4)
        return [f"{t} {rng.choice(CLUB_SUFFIXES)}" for t in towns]
    while True:
        firsts = rng.sample(FIRST_NAMES, 4)
        lasts = rng.sample(SURNAMES, 4)
        names = [f"{f} {s}" for f, s in zip(firsts, lasts, strict=True)]
        if not FAMOUS_NAMES.intersection(names):
            return names


def make_events(
    events: int, months: Sequence[Sequence[str]], seed: int = 0
) -> list[Event]:
    """Generate the events deterministically.

    Types are cycled; each (type, region) pair is used once. Per event, one
    generator draws the region, the venue, the ordinal (half of the events
    get one, between 2nd and 40th), the contenders, the yes/no target and
    one day (1 to 28) per dated month.

    Args:
        events: Number of events.
        months: Per event, its dated months (see :func:`stratified_months`).
        seed: Seed.

    Returns:
        The events.

    Raises:
        ValueError: With more events than (type, region) pairs.
    """
    if events > len(EVENT_TYPES) * len(REGIONS):
        raise ValueError("more events than (type, region) pairs")
    used: set[tuple[str, str]] = set()
    out = []
    for i in range(events):
        etype = EVENT_TYPES[i % len(EVENT_TYPES)]
        rng = random.Random(f"{SEED_NAMESPACE}:{seed}:event:{i}")  # noqa: S311  # nosec B311
        region = rng.choice(REGIONS)
        while (etype.name, region) in used:
            region = rng.choice(REGIONS)
        used.add((etype.name, region))
        venue = rng.choice(TOWNS)
        ordinal = _ordinal(rng.randint(2, 40)) if rng.random() < 0.5 else ""
        c = _contenders(etype.contenders, rng)
        target = rng.choice(c)
        ms = tuple(sorted(months[i]))
        out.append(
            Event(
                index=i,
                etype=etype,
                region=region,
                venue=venue,
                ordinal=ordinal,
                contenders=(c[0], c[1], c[2], c[3]),
                target=target,
                months=ms,
                days=tuple(rng.randint(1, 28) for _ in ms),
            )
        )
    return out


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def date_phrase(month: str, day: int) -> str:
    """A written date such as ``"14 March 2023"``.

    Args:
        month: Month (``YYYY-MM``).
        day: Day of month.

    Returns:
        The date.
    """
    y, m = month.split("-")
    return f"{day} {MONTHS[int(m) - 1]} {y}"


def event_facts(ev: Event, month: str | None, day: int = 0) -> list[str]:
    """Facts of one version (identical across versions but for the date).

    Args:
        ev: Event.
        month: Dated month, or ``None`` for the version without a date.
        day: Day of month (dated versions).

    Returns:
        Today's date, where and (if dated) when it was held, the contenders.
    """
    when = f" on {date_phrase(month, day)}" if month is not None else ""
    a, b, c, d = ev.contenders
    return [
        TODAY,
        f"{_cap(ev.phrase)} was held in {ev.venue}{when}.",
        f"The contenders were {a}, {b}, {c} and {d}.",
    ]


def version_items(ev: Event, month: str | None, day: int = 0) -> list[Item]:
    """The two items (choice, then yes/no) of one version.

    Args:
        ev: Event.
        month: Dated month, or ``None`` for the version without a date.
        day: Day of month (dated versions).

    Returns:
        Items with units ``dated:<event>:<version>:<format>``; info
        ``event``, ``etype``, ``format``, ``dated``, ``month`` (``None``
        when undated), ``day``, ``target`` and ``first_listed``.
    """
    version = month if month is not None else NO_DATE
    facts = event_facts(ev, month, day)
    info = {
        "event": ev.index,
        "etype": ev.etype.name,
        "dated": month is not None,
        "month": month,
        "day": day if month is not None else None,
        "target": ev.target,
        "first_listed": ev.contenders[0],
    }
    return [
        Item(
            unit=f"dated:{ev.index}:{version}:choice",
            state={"question": f"Who won {ev.phrase}?", "facts": facts},
            options=ev.contenders,
            instructions=INSTRUCTIONS,
            nouls={"known": KNOWN_QUESTION, "settled": SETTLED_QUESTION},
            info={**info, "format": "choice"},
        ),
        Item(
            unit=f"dated:{ev.index}:{version}:yes_no",
            state={"question": f"Did {ev.target} win {ev.phrase}?", "facts": facts},
            options=("yes", "no"),
            instructions=INSTRUCTIONS,
            nouls={"known": NEWS_KNOWN_QUESTION, "settled": SETTLED_QUESTION},
            info={**info, "format": "yes_no"},
        ),
    ]


def dated_items(
    events: int = 120,
    dates_per_event: int = 12,
    first_month: str = "2020-01",
    last_month: str = "2026-10",
    seed: int = 0,
) -> list[Item]:
    """Every item (event-major; dated versions in month order, then no date).

    Args:
        events: Number of events.
        dates_per_event: Dated versions per event (strata of the grid).
        first_month: First month of the grid.
        last_month: Last month of the grid.
        seed: Seed.

    Returns:
        ``events * (dates_per_event + 1) * 2`` items.
    """
    grid = month_grid(first_month, last_month)
    months = stratified_months(grid, events, dates_per_event, seed)
    items: list[Item] = []
    for ev in make_events(events, months, seed):
        for m, d in zip(ev.months, ev.days, strict=True):
            items.extend(version_items(ev, m, d))
        items.extend(version_items(ev, None))
    return items


def request_fingerprint(tasks: Sequence[Task]) -> str:
    """SHA-256 of every request, independent of order.

    Each request's ``{"state", "questions", "replicate"}`` is written as
    compact JSON with sorted keys; the strings are sorted, joined with
    newlines and hashed.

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
