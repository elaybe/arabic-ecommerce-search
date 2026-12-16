"""Tests for the Meilisearch lexical stage and for Lab.run(retriever=...).

No server and no network: a fake client records what the searcher sends and answers with a simple
token-overlap ranking, which is enough to check batching, settings, waiting on tasks, and the
contract Lab.run expects from a retriever.

Run: pytest tests/test_lexical.py
"""

import json

import pandas as pd
import pytest

from src.lab.lexical import (
    ADD_BATCH, SEARCH_BATCH, SETTINGS, SETTINGS_BASELINE, MeiliError, MeiliSearcher, MeiliServer,
    SEARCH_CUTOFF_MS, _free_port, lexical_run)

from tests.test_sealed_benchmark import (  # noqa: F401  (fixtures)
    N_QUERIES, STUB_EVALUATE, FakeEncoder, bench, lab, make_lab, registry)


class FakeClient:
    """Stands in for MeiliClient: ranks by shared tokens, newest document wins ties."""

    def __init__(self):
        self.docs: dict[str, str] = {}
        self.applied: dict = {}
        self.batches: list[int] = []
        self.search_calls = 0
        self.waited: list = []

    def settings(self, index, settings):
        self.applied = settings
        return {"taskUid": len(self.waited)}

    def add_documents(self, index, docs, primary_key="item_id"):
        self.batches.append(len(docs))
        for d in docs:
            self.docs[d["item_id"]] = d["name"]
        return {"taskUid": len(self.waited)}

    url = "http://fake"

    def index_stats(self, index):
        return {"numberOfDocuments": len(self.docs), "isIndexing": False} if self.docs else {}

    def wait(self, task, **kw):
        self.waited.append(task)
        return {"status": "succeeded"}

    def multi_search(self, queries):
        self.search_calls += 1
        results = []
        for q in queries:
            tokens = set(str(q["q"]).split())
            scored = [(len(tokens & set(name.split())), item)
                      for item, name in self.docs.items()]
            scored = [s for s in scored if s[0] > 0]
            scored.sort(key=lambda s: (-s[0], s[1]))
            results.append({"hits": [{"item_id": i} for _, i in scored[:q["limit"]]]})
        return {"results": results}


@pytest.fixture
def corpus():
    return pd.DataFrame({"item_id": [f"P{i}" for i in range(60)],
                         "name": [f"أداة {i}" for i in range(60)]})


# -- building the index --------------------------------------------------------


def test_build_applies_settings_and_uploads_every_document(corpus):
    client = FakeClient()
    MeiliSearcher.build(client, corpus, SETTINGS_BASELINE)

    assert client.applied == SETTINGS_BASELINE["index"]
    assert len(client.docs) == len(corpus)
    assert client.docs["P7"] == "أداة 7"
    # one wait for the settings task and one per document batch, so nothing is searched
    # before indexing finished
    assert len(client.waited) == 1 + len(client.batches)


def test_build_batches_large_catalogues(corpus):
    big = pd.DataFrame({"item_id": [f"P{i}" for i in range(ADD_BATCH + 25)],
                        "name": [f"أداة {i}" for i in range(ADD_BATCH + 25)]})
    client = FakeClient()
    MeiliSearcher.build(client, big, SETTINGS_BASELINE)

    assert client.batches == [ADD_BATCH, 25]
    assert len(client.docs) == ADD_BATCH + 25


def test_build_can_preprocess_document_text(corpus):
    client = FakeClient()
    MeiliSearcher.build(client, corpus, SETTINGS_BASELINE, preprocess=lambda t: t.replace("أ", "ا"))

    assert client.docs["P3"] == "اداة 3"


def test_named_settings_are_distinct():
    assert set(SETTINGS) == {"baseline", "no_typo", "fast"}
    assert SETTINGS["no_typo"]["index"]["typoTolerance"] == {"enabled": False}
    assert all(v["index"]["searchCutoffMs"] == SEARCH_CUTOFF_MS for v in SETTINGS.values())
    assert "typo" in SETTINGS["baseline"]["index"]["rankingRules"]
    assert "typo" not in SETTINGS["no_typo"]["index"]["rankingRules"]
    assert SETTINGS["baseline"]["search"]["matchingStrategy"] == "last"
    assert SETTINGS["fast"]["search"]["matchingStrategy"] == "all"


# -- searching -----------------------------------------------------------------


def test_searcher_returns_one_ranked_list_per_query(corpus):
    client = FakeClient()
    searcher = MeiliSearcher.build(client, corpus, SETTINGS_BASELINE)

    out = searcher(["أداة 3", "أداة 11"], k=5)

    assert len(out) == 2
    assert out[0][0] == "P3" and out[1][0] == "P11"
    assert all(len(row) <= 5 for row in out)


def test_searcher_batches_requests(corpus):
    client = FakeClient()
    searcher = MeiliSearcher.build(client, corpus, SETTINGS_BASELINE)

    searcher([f"أداة {i % 60}" for i in range(SEARCH_BATCH * 2 + 3)], k=10)

    assert client.search_calls == 3


def test_searcher_raises_when_the_server_drops_a_query(corpus):
    client = FakeClient()
    searcher = MeiliSearcher.build(client, corpus, SETTINGS_BASELINE)
    client.multi_search = lambda queries: {"results": [{"hits": []}]}

    with pytest.raises(MeiliError, match="asked for 2 searches"):
        searcher(["أداة 1", "أداة 2"], k=5)


def test_a_query_with_no_lexical_match_returns_an_empty_list(corpus):
    client = FakeClient()
    searcher = MeiliSearcher.build(client, corpus, SETTINGS_BASELINE)

    assert searcher(["كلمة غائبة"], k=10) == [[]]


# -- the server wrapper --------------------------------------------------------


def test_server_refuses_a_missing_binary(tmp_path):
    with pytest.raises(MeiliError, match="no Meilisearch binary"):
        MeiliServer(str(tmp_path / "meilisearch"), data_dir=str(tmp_path / "db")).start()


# -- Lab.run(retriever=...) ----------------------------------------------------


def test_lab_run_scores_a_lexical_retriever_through_the_same_path(lab):
    """A lexical run produces the same files and record as a dense one."""
    client = FakeClient()
    searcher = MeiliSearcher.build(client, lab.corpus, SETTINGS_BASELINE)
    before = lab.encoder.calls

    report = lab.run("lexical-baseline", retriever=searcher, per_query=True, k=20,
                     cutoffs=(10, 20), ratios={"train": 0.0, "dev": 1.0, "test": 0.0})

    assert lab.encoder.calls == before, "a lexical run must not encode anything"
    assert report["metadata"]["queries_evaluated"] == N_QUERIES
    run_dir = lab.out_dir / "lexical-baseline"
    assert (run_dir / "per_query.json").exists()
    first = json.loads((run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["retrieved"], "the stub corpus shares tokens with every query"
    assert len(first["retrieved"]) <= 20


def test_lab_run_rejects_a_retriever_that_invents_item_ids(lab):
    with pytest.raises(ValueError, match="not in the corpus"):
        lab.run("bad-ids", retriever=lambda texts, k: [["NOT_A_PRODUCT"] for _ in texts])


def test_lab_run_rejects_a_retriever_that_drops_queries(lab):
    with pytest.raises(ValueError, match="result lists"):
        lab.run("short", retriever=lambda texts, k: [[] for _ in texts[:-1]])


def test_build_reports_progress(corpus, capsys):
    MeiliSearcher.build(FakeClient(), corpus, SETTINGS_BASELINE, progress=True)
    out = capsys.readouterr().out
    assert "indexing:" in out and "indexed 60 products" in out


def test_build_is_silent_when_progress_is_off(corpus, capsys):
    MeiliSearcher.build(FakeClient(), corpus, SETTINGS_BASELINE, progress=False)
    assert capsys.readouterr().out == ""


def test_searcher_retries_one_by_one_after_a_timeout(corpus):
    """A slow batch must not lose the run: the queries are retried singly."""
    client = FakeClient()
    searcher = MeiliSearcher.build(client, corpus, SETTINGS_BASELINE, progress=False)
    batched = client.multi_search
    calls = {"n": 0}

    def flaky(queries, **kw):
        calls["n"] += 1
        if len(queries) > 1:
            raise TimeoutError("timed out")
        return batched(queries)

    client.multi_search = flaky
    out = searcher(["أداة 3", "أداة 11"], k=5, progress=False)

    assert out[0][0] == "P3" and out[1][0] == "P11"
    assert calls["n"] == 3, "one failed batch, then one request per query"


# -- the server owns its port --------------------------------------------------


def test_each_server_gets_its_own_free_port(tmp_path):
    a, b = _free_port(), _free_port()
    assert isinstance(a, int) and 1024 < a < 65536
    server = MeiliServer(str(tmp_path / "meilisearch"), data_dir=str(tmp_path / "db"))
    with pytest.raises(MeiliError, match="no port yet"):
        _ = server.url


def test_an_explicit_busy_port_is_refused(tmp_path, monkeypatch):
    binary = tmp_path / "meilisearch"
    binary.write_text("#!/bin/sh\n")
    server = MeiliServer(str(binary), data_dir=str(tmp_path / "db"), port=7700)
    monkeypatch.setattr(MeiliServer, "is_up", lambda self, timeout=2.0: True)

    with pytest.raises(MeiliError, match="already serving"):
        server.start()
    assert server.process is None


# -- the build proves the index really holds the catalogue ---------------------


def test_build_raises_when_the_index_does_not_hold_every_document(corpus):
    client = FakeClient()
    real_add = client.add_documents
    client.add_documents = lambda index, docs, primary_key="item_id": real_add(index, docs[:10])

    with pytest.raises(MeiliError, match="after uploading"):
        MeiliSearcher.build(client, corpus, SETTINGS_BASELINE, progress=False)


def test_attach_reuses_a_built_index(corpus):
    client = FakeClient()
    MeiliSearcher.build(client, corpus, SETTINGS_BASELINE, progress=False)
    before = len(client.batches)

    searcher = MeiliSearcher.attach(client, corpus)

    assert len(client.batches) == before, "attaching must not re-index"
    assert searcher(["أداة 3"], k=3, progress=False)[0][0] == "P3"


def test_attach_refuses_an_index_with_the_wrong_catalogue(corpus):
    client = FakeClient()
    MeiliSearcher.build(client, corpus, SETTINGS_BASELINE, progress=False)

    with pytest.raises(MeiliError, match="rebuild it"):
        MeiliSearcher.attach(client, corpus.iloc[:5])


def test_attach_refuses_a_missing_index(corpus):
    with pytest.raises(MeiliError, match="does not exist"):
        MeiliSearcher.attach(FakeClient(), corpus)


# -- lexical_run ---------------------------------------------------------------


def test_lexical_run_builds_scores_and_reuses(lab, monkeypatch):
    """One call does server, index, retrieval and scoring; a second call reuses the index."""
    client = FakeClient()
    monkeypatch.setattr("src.lab.lexical.serve", lambda *a, **kw: client)

    report, searcher = lexical_run(lab, "lex-1", "unused", settings="baseline", per_query=True,
                                   progress=False, ratios={"train": 0.0, "dev": 1.0, "test": 0.0})
    built = len(client.batches)
    assert report["metadata"]["queries_evaluated"] == N_QUERIES
    assert searcher.settings_name == "baseline"

    lexical_run(lab, "lex-2", "unused", settings="baseline", progress=False,
                ratios={"train": 0.0, "dev": 1.0, "test": 0.0})
    assert len(client.batches) == built, "the second run must reuse the index"


def test_lexical_run_rejects_an_unknown_settings_name(lab):
    with pytest.raises(ValueError, match="unknown settings"):
        lexical_run(lab, "lex-bad", "unused", settings="does-not-exist")


def test_a_query_that_never_answers_is_scored_empty_and_recorded(corpus, capsys):
    """One pathological query must cost that query, not the whole run."""
    client = FakeClient()
    searcher = MeiliSearcher.build(client, corpus, SETTINGS_BASELINE, progress=False)
    batched = client.multi_search

    def flaky(queries, **kw):
        if len(queries) > 1 or queries[0]["q"] == "slow":
            raise TimeoutError("timed out")
        return batched(queries)

    client.multi_search = flaky
    out = searcher(["أداة 3", "slow", "أداة 11"], k=5, progress=True)

    assert out[0][0] == "P3" and out[1] == [] and out[2][0] == "P11"
    assert searcher.timed_out == ["slow"]
    assert "1 queries timed out" in capsys.readouterr().out


def test_search_parameters_travel_with_the_configuration(corpus):
    """matchingStrategy is a search parameter, not an index setting: it must reach every query."""
    client = FakeClient()
    sent = []
    real = client.multi_search
    client.multi_search = lambda queries, **kw: (sent.extend(queries), real(queries))[1]

    searcher = MeiliSearcher.build(client, corpus, SETTINGS["fast"], settings_name="fast",
                                   progress=False)
    searcher(["أداة 3"], k=5, progress=False)

    assert client.applied["proximityPrecision"] == "byAttribute"
    assert "matchingStrategy" not in client.applied, "a search parameter must not be sent as a setting"
    assert sent[0]["matchingStrategy"] == "all"


def test_attach_carries_the_search_parameters_too(corpus):
    client = FakeClient()
    MeiliSearcher.build(client, corpus, SETTINGS["fast"], settings_name="fast", progress=False)

    searcher = MeiliSearcher.attach(client, corpus, settings_name="fast",
                                    search_params=SETTINGS["fast"]["search"])

    assert searcher.search_params == {"matchingStrategy": "all"}
