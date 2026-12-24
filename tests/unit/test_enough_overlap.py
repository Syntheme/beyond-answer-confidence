"""Overlap features and the blocks of the ``enough_overlap`` analysis."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from beyond_answer_confidence.analyses import enough_overlap as eo
from beyond_answer_confidence.settings import Settings
from beyond_answer_confidence.tasks.schema import Item

CELLS = ("dose0", "dose1", "dose2")


def _question(i: int) -> tuple[str, str, str]:
    a, b = f"Alpha{i} Stone", f"Beta{i} River"
    return f"Were {a} and {b} founded in the same year?", a, b


def _panel(
    n_comp: int = 24, n_bridge: int = 8, seed: int = 0
) -> tuple[list[dict[str, Any]], list[Item], dict[str, eo.Question]]:
    """Two-paragraph cells; ``enough`` tracks completeness, not overlap."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    items: list[Item] = []
    meta: dict[str, eo.Question] = {}
    for i in range(n_comp + n_bridge):
        q, a, b = _question(i)
        qid = f"q{i}"
        kind = "yes_no" if i % 2 else "entity"
        meta[qid] = eo.Question("comparison" if i < n_comp else "bridge", (a, b))
        pa = f"{a}: {a} was founded in {1900 + i} by settlers near a hill."
        pb = f"{b}: {b} was founded in {1950 + i} close to the old coast road."
        filler = " ".join(["word"] * int(rng.integers(0, 6)))
        d1 = f"Gamma{i}: A town founded the same year {filler} with a market."
        d2 = f"Delta{i}: An unrelated village known for apples and {filler}."
        if i % 3 == 0:  # a distractor naming the missing entity
            d1 = f"Gamma{i}: Near {b} lies a town with a market."
        paras = {"dose0": [d1, d2], "dose1": [pa, d1], "dose2": [pa, pb]}
        for cell in CELLS:
            unit = f"hotpot:{qid}:{cell}"
            items.append(
                Item(unit=unit, state={"question": q, "paragraphs": paras[cell]})
            )
            complete = cell == "dose2"
            rows.append(
                {
                    "unit": unit,
                    "set": "hotpot",
                    "qid": qid,
                    "cell": cell,
                    "kind": kind,
                    "p_enough": float(
                        np.clip(0.7 * complete + 0.3 * rng.random(), 0, 1)
                    ),
                    "p_max": float(0.5 + 0.2 * complete + 0.3 * rng.random()),
                }
            )
    rows.append({"unit": "hotpot:q0:closed", "set": "hotpot", "cell": "closed"})
    return rows, items, meta


def _fast_models(monkeypatch: pytest.MonkeyPatch) -> None:
    import sklearn.ensemble

    monkeypatch.setattr(
        sklearn.ensemble,
        "HistGradientBoostingClassifier",
        lambda **_: LogisticRegression(max_iter=200),
    )


def test_text_helpers() -> None:
    assert eo.words("Ed Wood's 2 films!") == ["ed", "wood", "s", "2", "films"]
    assert eo.mentions("Directed by Scott Derrickson.", "scott derrickson")
    assert not eo.mentions("Scotty Derricksons", "Scott Derrickson")
    assert not eo.mentions("anything", " ")
    assert eo.entity_name("Doctor Strange (2016 film)") == "Doctor Strange"
    assert eo.entity_name("Ed Wood") == "Ed Wood"


def test_capitalised_spans_drop_question_words_and_keep_connectors() -> None:
    spans = eo.capitalised_spans(
        "Which is older, the Bank of England or Gerald R. Ford Airport?"
    )
    assert spans == ["Bank of England", "Gerald R. Ford Airport"]
    assert eo.capitalised_spans("Were Scott Derrickson and Ed Wood both American") == [
        "Scott Derrickson",
        "Ed Wood",
        "American",
    ]
    assert eo.capitalised_spans("is it of note") == []


def test_question_entities_add_titles_and_drop_contained() -> None:
    ents = eo.question_entities(
        "Is the drink Gibson older than Zurracapote Wine?",
        ("Gibson (cocktail)", "Zurracapote", "Absent Title"),
    )
    # "zurracapote" is contained in "zurracapote wine"; the absent title is
    # not named in the question
    assert ents == ["gibson", "zurracapote wine"]


def test_bm25_matches_the_formula() -> None:
    docs = [["red", "apple"], ["green", "pear", "pear"], ["red", "car"]]
    idf, avgdl = eo.bm25_index(docs)
    assert avgdl == pytest.approx(7 / 3)
    assert idf["red"] == pytest.approx(math.log((3 - 2 + 0.5) / 2.5 + 1))
    tf_norm = 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl)
    expected = idf["pear"] * 2 * 2.5 / (2 + tf_norm)
    assert eo.bm25(["pear", "pear"], docs[1], idf, avgdl) == pytest.approx(expected)
    assert eo.bm25(["unseen"], docs[0], idf, avgdl) == 0.0


def test_overlap_frame_features() -> None:
    rows, items, meta = _panel()
    df = eo.overlap_frame(rows, items, meta)
    assert len(df) == 3 * len(meta)
    assert set(df["cell"]) == set(CELLS)
    by = df.groupby("cell")
    assert (by.get_group("dose2")[eo.RULE] == 2).all()
    assert (by.get_group("dose1")[eo.RULE] >= 1).all()
    assert by["tfidf_mean"].mean()["dose2"] > by["tfidf_mean"].mean()["dose0"]
    assert by["bm25_max"].mean()["dose2"] > by["bm25_max"].mean()["dose0"]
    assert (by.get_group("dose2")["entity_coverage"] == 1).all()
    assert (
        (df["tfidf_min"] <= df["tfidf_mean"]) & (df["tfidf_mean"] <= df["tfidf_max"])
    ).all()
    assert (df["tfidf_max"] <= 1 + 1e-9).all()
    # length features as in enough_length
    assert (df["shorter_paragraph"] <= df["longer_paragraph"]).all()
    assert np.allclose(df["log_words"], np.log(df["words"]))


def test_entity_coverage_without_entities_is_one() -> None:
    items = [
        Item(
            unit=f"hotpot:z:{c}",
            state={"question": "is it old?", "paragraphs": ["a b", "c d"]},
        )
        for c in CELLS
    ]
    rows = [
        {"unit": f"hotpot:z:{c}", "set": "hotpot", "qid": "z", "cell": c} for c in CELLS
    ]
    df = eo.overlap_frame(rows, items, {"z": eo.Question("bridge", ())})
    assert (df["entity_coverage"] == 1).all()
    assert (df[eo.RULE] == 0).all()


def test_groups_and_interpretation() -> None:
    rows, items, meta = _panel()
    df = eo.overlap_frame(rows, items, meta)
    parts = eo.groups(df)
    assert list(parts) == [
        "pooled",
        "bridge",
        "comparison",
        "comparison_yes_no",
        "comparison_entity",
    ]
    assert len(parts["comparison_yes_no"]) + len(parts["comparison_entity"]) == len(
        parts["comparison"]
    )
    assert eo.interpretation(parts["comparison"]) == eo.RULE_CONSISTENT
    assert eo.interpretation(parts["bridge"]) == eo.NOT_RULE
    assert eo.interpretation(parts["pooled"]) == eo.MIXED


def test_equal_frequency_bins() -> None:
    bins = eo.equal_frequency(
        np.array([3.0, 1.0, 1.0, 2.0, 5.0, 4.0, 0.0, 9.0, 8.0, 7.0]), 5
    )
    assert sorted(np.bincount(bins)) == [2] * 5
    assert bins[6] == 0
    assert bins[7] == 4


def test_feature_aurocs_and_best_feature() -> None:
    rows, items, meta = _panel()
    g = eo.groups(eo.overlap_frame(rows, items, meta))["comparison"]
    res = eo.feature_aurocs(g, 20, np.random.default_rng(0))
    assert res["dose2_vs_rest"][eo.RULE]["auroc"] > 0.8
    assert res["dose2_vs_rest"]["p_enough"]["auroc"] == 1.0
    assert res["dose2_vs_dose1"]["p_enough"]["n"] == 2 * g["qid"].nunique()
    assert res["mean_by_cell"][eo.RULE]["dose2"] == 2.0
    assert eo.best_lexical(res) in eo.LEXICAL
    fake = {"dose2_vs_dose1": {f: {"auroc": float("nan")} for f in eo.LEXICAL}}
    fake["dose2_vs_dose1"]["bm25_min"] = {"auroc": 0.6}
    assert eo.best_lexical(fake) == "bm25_min"


def test_stratified_reports_strata_and_single_class_share() -> None:
    rows, items, meta = _panel()
    g = eo.groups(eo.overlap_frame(rows, items, meta))["comparison"]
    res = eo.stratified(g, 4)
    assert res["enough"] == 1.0
    q = res["tfidf_mean_quantiles"]
    assert len(q["strata"]) == 4
    assert sum(s["n"] for s in q["strata"]) == len(g)
    assert 0 <= q["single_class_share"] <= 1
    cov = res[f"{eo.RULE}_values"]
    assert cov["interpretation"] == eo.RULE_CONSISTENT
    # every row of strata 0 and 1 is incomplete
    assert {s["stratum"] for s in cov["strata"]} <= {0.0, 1.0, 2.0}
    lone = [s for s in cov["strata"] if s["positive_share"] in (0.0, 1.0)]
    assert cov["single_class_share"] == pytest.approx(
        sum(s["n"] for s in lone) / len(g)
    )
    assert cov["enough"]["auroc"] == 1.0


def test_within_question_pairs() -> None:
    rows, items, meta = _panel()
    g = eo.groups(eo.overlap_frame(rows, items, meta))["comparison"]
    res = eo.within_question_pairs(g, "tfidf_mean", 3, 20, np.random.default_rng(0))
    assert res["enough"]["pairs"] == g["qid"].nunique()
    assert res["enough"]["share"] == 1.0
    rule = res["features"][eo.RULE]
    # the distractor names the missing entity for every third question, so
    # coverage ties there
    assert rule["enough_where_feature_does_not"]["pairs"] == 8
    assert rule["interpretation"] == eo.RULE_CONSISTENT
    assert sum(b["pairs"] for b in res["best_feature_difference_bins"]) == 24
    empty = eo._share(np.array([]), 5, np.random.default_rng(0))
    assert empty == {"pairs": 0, "share": None, "ci": None}


def test_models_reproduce_and_compare() -> None:
    rows, items, meta = _panel(n_comp=20, n_bridge=0)
    g = eo.groups(eo.overlap_frame(rows, items, meta))["comparison"]
    res = eo.models(g, 20, np.random.default_rng(0))
    assert list(res) == ["n", "length", "length_lexical", "length_lexical_coverage"]
    assert res["length_lexical_coverage"]["with_enough"]["auroc"] > 0.9
    assert res["length_lexical_coverage"]["interpretation"] == eo.RULE_CONSISTENT
    assert "interpretation" not in res["length"]
    assert set(res["length"]["with_minus_without"]) == {"diff", "ci95", "ci90"}


def test_analyse_marks_empty_and_small_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    _fast_models(monkeypatch)
    rows, items, meta = _panel(n_comp=24, n_bridge=3)
    df = eo.overlap_frame(rows, items, meta)
    res = eo.analyse(df, eo.Config(bootstrap=10, quantiles=3))
    assert res["questions_by_type"] == {"bridge": 3, "comparison": 24}
    assert res["pooled_enough_auroc"] == 1.0
    assert res["models"]["bridge"]["note"].startswith("fewer than")
    assert list(res["stratified"]) == list(eo.groups(df))
    assert res["stratified"]["comparison"][f"{eo.RULE}_values"]["interpretation"] == (
        eo.RULE_CONSISTENT
    )
    no_bridge = df[df["type"] == "comparison"]
    res = eo.analyse(no_bridge, eo.Config(bootstrap=10, quantiles=3))
    assert res["feature_aurocs"]["bridge"] == {"n": 0, "note": eo.EMPTY}
    assert res["models"]["pooled"]["length"]["without_enough"]["n"] == len(no_bridge)


def _table(n: int) -> pd.DataFrame:
    recs = []
    for i in range(n):
        q, a, b = _question(i)
        titles = [a, b, f"Gamma{i}", f"Delta{i}"]
        sents = [
            [f"{a} was founded in {1900 + i}."],
            [f"{b} was founded in {1950 + i}."],
            [f"Gamma{i} is a town with a market."],
            [f"Delta{i} is known for apples."],
        ]
        recs.append(
            {
                "id": f"q{i}",
                "question": q,
                "answer": "no" if i % 2 else a,
                "type": "comparison",
                "level": "easy",
                "supporting_facts": {
                    "title": np.array([a, b, a]),
                    "sent_id": [0, 0, 1],
                },
                "context": {"title": np.array(titles), "sentences": sents},
            }
        )
    recs.append({**recs[0], "id": "b0", "type": "bridge"})
    return pd.DataFrame(recs)


def test_question_meta() -> None:
    meta = eo.question_meta(_table(2))
    assert meta["q1"] == eo.Question("comparison", ("Alpha1 Stone", "Beta1 River"))
    assert meta["b0"].type == "bridge"


def test_run_writes_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fast_models(monkeypatch)
    from beyond_answer_confidence.data import loaders
    from beyond_answer_confidence.tasks.evidence import hotpot_items

    table = _table(12)
    monkeypatch.setattr(loaders, "load_hotpot_validation", lambda _: table)
    rng = np.random.default_rng(0)
    rows = [
        {
            **it.info,
            "unit": it.unit,
            "p_enough": float(0.6 * (it.info["cell"] == "dose2") + 0.4 * rng.random()),
            "p_max": float(rng.random()),
        }
        for it in hotpot_items(table)
    ]
    src = tmp_path / "evidence_sufficiency" / "rows.jsonl"
    src.parent.mkdir()
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    settings = Settings(data_dir=tmp_path, output_dir=tmp_path)
    summary = eo.run(settings, eo.Config(bootstrap=5, quantiles=2))
    written = json.loads((tmp_path / eo.NAME / "summary.json").read_text("utf-8"))
    assert written["config"]["bootstrap"] == 5
    assert summary["results"]["n"] == 36
    assert summary["results"]["pooled_enough_auroc"] == 1.0
    assert written["results"]["feature_aurocs"]["bridge"]["n"] == 0
    assert eo.ANALYSIS.name == eo.NAME
