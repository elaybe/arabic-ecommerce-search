import numpy as np
import pandas as pd
import pytest

from src.train.rerank import (RerankConfig, build_groups, format_pair, product_pool, train_query_table)


def frame():
    return pd.DataFrame({
        "user_query":            ["q1", "q1", "q2", "q3"],
        "positive_product_name": ["A", "B", "C", "D"],
        "negative_product_name": ["X", None, "A", "Y"],
        "qkey": ["q1", "q1", "q2", "q3"],
        "pkey": ["a", "b", "c", "d"],
        "nkey": ["x", "", "a", "y"],
    })


def test_query_table_groups_positives_and_drops_excluded():
    t = train_query_table(frame(), exclude_qkeys={"q3"})
    assert list(t["qkey"]) == ["q1", "q2"]
    q1 = t[t["qkey"] == "q1"].iloc[0]
    assert sorted(q1["pos_keys"]) == ["a", "b"] and q1["neg_keys"] == ["x"]


def test_pool_is_unique_products():
    pool = product_pool(frame())
    assert sorted(pool["pkey"]) == ["a", "b", "c", "d", "x", "y"]


def test_groups_never_use_a_positive_as_negative():
    f = frame()
    t = train_query_table(f)
    pool = product_pool(f)
    mined = np.tile(np.arange(len(pool)), (len(t), 1))       # every pool row, positives included
    groups = build_groups(t, pool, mined, n_negatives=3, max_dataset_negatives=1, seed=0)
    pos_by_query = {"q1": {"A", "B"}, "q2": {"C"}, "q3": {"D"}}
    assert len(groups) == 4                                   # one group per (query, positive)
    for g in groups:
        assert len(g["docs"]) == 4 and len(set(g["docs"])) == 4
        assert not (set(g["docs"][1:]) & pos_by_query[g["query"]])


def test_groups_are_deterministic():
    f = frame(); t = train_query_table(f); pool = product_pool(f)
    a = build_groups(t, pool, None, 3, 1, seed=7)
    b = build_groups(t, pool, None, 3, 1, seed=7)
    assert a == b


def test_format_pair_contains_query_and_doc():
    s = format_pair("حذاء", "حذاء رياضي")
    assert "<Query>: حذاء\n<Document>: حذاء رياضي" in s and s.endswith("</think>\n\n")


def test_config_validation():
    with pytest.raises(ValueError):
        RerankConfig(name="x", max_dataset_negatives=9, n_negatives=7).validate()
    assert RerankConfig(name="x").hash() == RerankConfig(name="x", notes="other").hash()
