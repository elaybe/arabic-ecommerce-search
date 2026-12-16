import pytest

from src.train.rerank_mining import (MiningConfig, build_mined_groups, dedupe_candidates, groups_to_rows,
                                     hybrid_fusion, load_jsonl, normalize_text, rows_to_groups, save_jsonl)


def record(n=12, positive_rank=3, qkey="q1"):
    """Candidates c1..cn with texts t1..tn; the positive 'p' sits at `positive_rank` (None = absent)."""
    cands = [[f"c{i}", f"t{i}"] for i in range(1, n + 1)]
    if positive_rank:
        cands.insert(positive_rank - 1, ["p", "POS text"])
    return {"qkey": qkey, "query": "query", "pos_keys": ["p"], "pos_texts": ["POS text"],
            "dataset_neg_texts": ["data neg 1", "data neg 2", "data neg 3"], "candidates": cands}


# ---- fusion ----------------------------------------------------------------------------------

def test_hybrid_fusion_protects_lexical_head_and_orders_rest_by_fused_score():
    dense = [("d1", 0.9), ("l3", 0.8), ("d2", 0.7)]
    lexical = [("l1", 1.0), ("l2", 0.9), ("l3", 0.5)]
    out = hybrid_fusion(dense, lexical, k=10, alpha=0.5, protect=2)
    assert out[:2] == ["l1", "l2"]
    # fused: d1 = 0.5*1.0 = 0.50, l3 = 0.5*0.5 + 0.5*0.0 = 0.25, d2 = 0.0
    assert out[2:] == ["d1", "l3", "d2"]
    assert set(out) == {"l1", "l2", "l3", "d1", "d2"} and len(out) == len(set(out))


def test_hybrid_fusion_handles_empty_lexical_and_validates_alpha():
    assert hybrid_fusion([("d1", 0.5), ("d2", 0.4)], [], k=5) == ["d1", "d2"]
    with pytest.raises(ValueError):
        hybrid_fusion([], [], alpha=1.5)


# ---- dedupe ----------------------------------------------------------------------------------

def test_dedupe_keeps_first_and_drops_positive_duplicates():
    cands = [["a", "Phone  Case"], ["b", "phone case"], ["c", "POS text"], ["d", "other"]]
    out = dedupe_candidates(cands, {normalize_text("pos text")})
    assert out == [("a", "Phone  Case"), ("d", "other")]


# ---- selection -------------------------------------------------------------------------------

def test_group_shape_positive_first_and_never_a_positive_as_negative():
    groups, stats = build_mined_groups([record()], MiningConfig(n_negatives=5, strategy="top"))
    assert len(groups) == 1 and stats["positive_in_list"] == 1
    docs = groups[0]["docs"]
    assert docs[0] == "POS text" and len(docs) == 6 and len(set(docs)) == 6
    assert "POS text" not in docs[1:]
    assert docs[1:] == ["t1", "t2", "t3", "t4", "t5"]       # the positive 'p' was removed from the ranks


def test_skip_top_ignores_leading_ranks():
    groups, _ = build_mined_groups([record()], MiningConfig(n_negatives=3, strategy="top", skip_top=2))
    assert groups[0]["docs"][1:] == ["t3", "t4", "t5"]


def test_random_is_deterministic_for_a_seed_and_differs_across_seeds():
    cfg = MiningConfig(n_negatives=4, strategy="random", seed=1)
    a, _ = build_mined_groups([record()], cfg)
    b, _ = build_mined_groups([record()], cfg)
    c, _ = build_mined_groups([record()], MiningConfig(n_negatives=4, strategy="random", seed=2))
    assert a == b
    assert a != c


def test_mix_takes_the_hardest_half_in_rank_order():
    groups, _ = build_mined_groups([record(n=20)], MiningConfig(n_negatives=6, strategy="mix"))
    negs = groups[0]["docs"][1:]
    assert negs[:3] == ["t1", "t2", "t3"] and len(negs) == 6 and len(set(negs)) == 6


def test_missing_positive_inject_vs_skip():
    rec = record(positive_rank=None)
    g_inject, s_inject = build_mined_groups([rec], MiningConfig(n_negatives=3, strategy="top"))
    g_skip, s_skip = build_mined_groups([rec], MiningConfig(n_negatives=3, strategy="top",
                                                            missing_positive="skip"))
    assert len(g_inject) == 1 and s_inject["positive_missing"] == 1
    assert g_skip == [] and s_skip["skipped_missing_positive"] == 1


def test_dataset_negatives_come_first_when_allowed():
    groups, _ = build_mined_groups([record()], MiningConfig(n_negatives=4, strategy="top",
                                                            max_dataset_negatives=2))
    assert groups[0]["docs"][1:3] == ["data neg 1", "data neg 2"]
    assert groups[0]["docs"][3:] == ["t1", "t2"]


def test_short_lists_are_dropped_unless_filler_is_given():
    short = record(n=2)
    cfg = MiningConfig(n_negatives=5, strategy="top")
    g, s = build_mined_groups([short], cfg)
    assert g == [] and s["dropped_short"] == 1
    g, s = build_mined_groups([short], cfg, filler_texts=[f"f{i}" for i in range(30)])
    assert len(g) == 1 and len(g[0]["docs"]) == 6 and s["filled"] == 3


def test_one_group_per_positive():
    rec = record()
    rec["pos_keys"], rec["pos_texts"] = ["p", "p2"], ["POS text", "second positive"]
    groups, _ = build_mined_groups([rec], MiningConfig(n_negatives=3, strategy="top"))
    assert sorted(g["docs"][0] for g in groups) == ["POS text", "second positive"]
    for g in groups:
        assert not ({"POS text", "second positive"} & set(g["docs"][1:]))


def test_config_validation():
    for bad in (dict(n_negatives=0), dict(strategy="x"), dict(missing_positive="x"), dict(skip_top=-1),
                dict(n_negatives=3, max_dataset_negatives=4)):
        with pytest.raises(ValueError):
            MiningConfig(**bad).validate()


# ---- files -----------------------------------------------------------------------------------

def test_rows_round_trip_and_jsonl(tmp_path):
    groups, _ = build_mined_groups([record(), record(qkey="q2")], MiningConfig(n_negatives=3, strategy="top"))
    rows = groups_to_rows(groups)
    assert sum(r["label"] for r in rows) == len(groups) and len(rows) == 4 * len(groups)
    assert rows_to_groups(rows) == groups
    path = save_jsonl(rows, tmp_path / "rows.jsonl.gz")
    assert load_jsonl(path) == rows
    with pytest.raises(ValueError):
        rows_to_groups([{"query": "q", "product_text": "x", "label": 0}])
