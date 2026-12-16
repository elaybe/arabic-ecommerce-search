"""Lexical retrieval with Meilisearch, as a first-class stage next to the dense one.

Why this exists: the dataset publishes a full-corpus Meilisearch baseline (nDCG@10 = 0.6241) that
is higher than either dense model measured here, and an earlier hybrid of a dense model with
Meilisearch did not beat that baseline. Neither number was produced by this lab, so the lexical
stage has to be measured here, under the same protocol and the same scorer, before anything is
concluded about combining the two.

What it is: a thin client. Meilisearch itself is a server binary, launched as a subprocess
(`MeiliServer`), loaded with the product catalogue (`build_index`) and queried in batches
(`MeiliSearcher`). The searcher is callable with the signature `Lab.run(retriever=...)` expects,
so a lexical run is recorded and scored by exactly the same path as a dense run.

Typical use (Kaggle, internet on) - one call per experiment:

    from src.lab.lexical import lexical_run

    report, _ = lexical_run(lab, "lexical-meili-baseline", "/kaggle/working/meilisearch",
                            settings="baseline", per_query=True)

`lexical_run` starts the server (or reuses the one it started before), indexes the catalogue with
the Lab's own preprocessor, searches, scores and records. Each settings name gets its own index, so
configurations never overwrite one another, and a run that finds a complete index reuses it. Pass
`fresh=True` to stop stray servers and start from an empty database. `MeiliServer`, `MeiliSearcher`
and `MeiliClient` are the pieces underneath, for anything the one call does not cover.

Settings are an experiment, not a detail: `SETTINGS_*` below are named, frozen dictionaries so a
run can name the exact configuration it used. Tune them on the internal Dev split, never on the
benchmark (PES R17).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_URL = f"http://{DEFAULT_HOST}:7700"   # only for a client that attaches to a known server
DEFAULT_INDEX = "products"
HEALTH_TIMEOUT = 60.0
TASK_TIMEOUT = 1800.0
ADD_BATCH = 10_000
# A healthy query answers in a few milliseconds, so these limits are generous already. They are
# small on purpose: a handful of queries in this catalogue (a rare word next to a very common one,
# such as "جونسون 750") can occupy the server for minutes, and the cost of hitting one is
# SEARCH_TIMEOUT + SEARCH_BATCH * SINGLE_TIMEOUT. With a batch of 20 at 60s/20s that was 460s per
# bad query, four hours over the Dev split; at these values it is at most 35s.
SEARCH_BATCH = 5
SEARCH_TIMEOUT = 10.0      # a whole batch
SINGLE_TIMEOUT = 5.0       # one query, retried after a batch timed out
# Meilisearch's own guard: it stops ranking after this many milliseconds and returns what it has.
# Without it a single pathological query (very many words, each expanded by typo tolerance) can
# occupy the server for minutes. It is part of the named settings because it can change results.
SEARCH_CUTOFF_MS = 5000

# Named lexical configurations. Meilisearch's default ranking rules, in order, are
# words, typo, proximity, attribute, sort, exactness.
SETTINGS_BASELINE = {
    "index": {
        "searchableAttributes": ["name"],
        "rankingRules": ["words", "typo", "proximity", "attribute", "sort", "exactness"],
        "searchCutoffMs": SEARCH_CUTOFF_MS,
    },
    "search": {"matchingStrategy": "last"},
}
# Arabic is written with and without diacritics and with several spellings of the same letter, so
# typo tolerance carries more weight here than in English; this variant turns it off to measure how
# much of the lexical score depends on it.
SETTINGS_NO_TYPO = {
    "index": {
        "searchableAttributes": ["name"],
        "rankingRules": ["words", "proximity", "attribute", "sort", "exactness"],
        "typoTolerance": {"enabled": False},
        "searchCutoffMs": SEARCH_CUTOFF_MS,
    },
    "search": {"matchingStrategy": "last"},
}
# The cheapest configuration: every word must match (no progressive dropping of the last words),
# no typo expansion, and proximity measured per attribute rather than per word. On a long query the
# default "last" strategy retries the query with fewer and fewer words, and each retry is expanded
# again by typo tolerance, which is what makes some queries cost seconds instead of milliseconds.
SETTINGS_FAST = {
    "index": {
        "searchableAttributes": ["name"],
        "rankingRules": ["words", "proximity", "attribute", "sort", "exactness"],
        "typoTolerance": {"enabled": False},
        "proximityPrecision": "byAttribute",
        "searchCutoffMs": SEARCH_CUTOFF_MS,
    },
    "search": {"matchingStrategy": "all"},
}
SETTINGS = {"baseline": SETTINGS_BASELINE, "no_typo": SETTINGS_NO_TYPO,
            "fast": SETTINGS_FAST}


def _progress(label: str, done: int, total: int, t0: float) -> None:
    """One rewritten line: share done, elapsed seconds and a linear estimate of what is left."""
    elapsed = time.time() - t0
    left = elapsed / done * (total - done) if done else 0.0
    print(f"\r{label}: {done:,}/{total:,} ({done / total:5.1%}) | {elapsed:5.0f}s elapsed | "
          f"~{left:4.0f}s left", end="", flush=True)


class MeiliError(RuntimeError):
    """The server refused a request, failed a task, or never became healthy."""


def _free_port(host: str = DEFAULT_HOST) -> int:
    """An unused TCP port. Each server gets its own, so a stray one can never be mistaken for it."""
    import socket

    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def stop_strays() -> int:
    """Terminates Meilisearch processes left by an earlier cell. Returns how many were signalled."""
    found = subprocess.run(["pgrep", "-f", "meilisearch"], capture_output=True, text=True)
    pids = [p for p in found.stdout.split() if p.strip()]
    if pids:
        subprocess.run(["pkill", "-f", "meilisearch"], capture_output=True)
        time.sleep(2)
    return len(pids)


def _request(url: str, method: str = "GET", body=None, key: str | None = None, timeout=120.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise MeiliError(f"{method} {url} -> {exc.code}: {exc.read()[:400].decode('utf-8', 'replace')}")
    return json.loads(raw) if raw else {}


@dataclass
class MeiliServer:
    """Runs the Meilisearch binary as a subprocess for the lifetime of a `with` block.

    Args:
        binary: path to the `meilisearch` executable (downloaded once; see the notebook).
        data_dir: where the index is stored. A fresh directory per experiment keeps runs isolated.
        url: address to bind and to query.
        master_key: optional key; the client sends it on every request.
    """

    binary: str
    data_dir: str = "meili_data"
    port: int | None = None            # None -> a free port, so two servers never collide
    host: str = DEFAULT_HOST
    master_key: str | None = None
    process: subprocess.Popen | None = field(default=None, init=False)

    @property
    def url(self) -> str:
        if self.port is None:
            raise MeiliError("the server has no port yet; call start()")
        return f"http://{self.host}:{self.port}"

    def start(self) -> "MeiliServer":
        """Starts the server, refusing to attach to one that is already on this address.

        A server left running from an earlier cell keeps the port, so a new process fails to bind
        and exits while the health check still answers - from the OLD server, with its own database.
        The index then appears to vanish between cells. Rather than guess, this refuses to start.
        """
        if self.process is not None:
            return self
        if not Path(self.binary).exists():
            raise MeiliError(f"no Meilisearch binary at {self.binary!r}; download it first")
        if self.port is None:
            self.port = _free_port(self.host)
        elif self.is_up():
            raise MeiliError(
                f"something is already serving {self.url}, and it is not this object, so its "
                f"database is unknown. Leave `port` unset to get a free one, or call stop_strays().")
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        cmd = [str(self.binary), "--http-addr", f"{self.host}:{self.port}",
               "--db-path", str(self.data_dir), "--no-analytics"]
        if self.master_key:
            cmd += ["--master-key", self.master_key]
        self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.wait_healthy()
        return self

    def is_up(self, timeout: float = 2.0) -> bool:
        """True when something answers /health on this address, whoever started it."""
        try:
            return _request(f"{self.url}/health", key=self.master_key,
                            timeout=timeout).get("status") == "available"
        except (MeiliError, OSError):
            return False

    def wait_healthy(self, timeout: float = HEALTH_TIMEOUT) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process is not None and self.process.poll() is not None:
                err = self.process.stderr.read().decode("utf-8", "replace")[-800:]
                raise MeiliError(f"Meilisearch exited at startup:\n{err}")
            try:
                if _request(f"{self.url}/health", key=self.master_key, timeout=3).get("status") == "available":
                    return
            except (MeiliError, OSError):
                time.sleep(0.4)
        raise MeiliError(f"Meilisearch was not healthy within {timeout:.0f}s")

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.process = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


class MeiliClient:
    """The few endpoints this lab needs. Separated from the process so tests can replace it."""

    def __init__(self, url: str = DEFAULT_URL, master_key: str | None = None):
        self.url = url.rstrip("/")
        self.key = master_key

    def settings(self, index: str, settings: dict) -> dict:
        return _request(f"{self.url}/indexes/{index}/settings", "PATCH", settings, self.key)

    def add_documents(self, index: str, docs: list[dict], primary_key: str = "item_id") -> dict:
        return _request(f"{self.url}/indexes/{index}/documents?primaryKey={primary_key}",
                        "POST", docs, self.key)

    def task(self, uid) -> dict:
        return _request(f"{self.url}/tasks/{uid}", key=self.key)

    def index_stats(self, index: str) -> dict:
        """{'numberOfDocuments': n, 'isIndexing': bool, ...}, or {} when the index does not exist."""
        try:
            return _request(f"{self.url}/indexes/{index}/stats", key=self.key)
        except MeiliError:
            return {}

    def multi_search(self, queries: list[dict], timeout: float = SEARCH_TIMEOUT) -> dict:
        return _request(f"{self.url}/multi-search", "POST", {"queries": queries}, self.key,
                        timeout=timeout)

    def wait(self, task: dict, timeout: float = TASK_TIMEOUT, poll: float = 0.3) -> dict:
        """Blocks until an enqueued task succeeds; raises on failure (Meilisearch indexes async)."""
        uid = task.get("taskUid", task.get("uid"))
        if uid is None:
            return task
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = self.task(uid)
            status = state.get("status")
            if status == "succeeded":
                return state
            if status in ("failed", "canceled"):
                raise MeiliError(f"task {uid} {status}: {state.get('error')}")
            time.sleep(poll)
        raise MeiliError(f"task {uid} did not finish within {timeout:.0f}s")


class MeiliSearcher:
    """Callable retriever: `searcher(query_texts, k) -> [[item_id, ...], ...]`.

    Built by `MeiliSearcher.build`, which loads the catalogue and applies one named settings
    dictionary. Document text goes in unchanged except for the preprocessing the Lab already
    applied to the queries, so both stages see the same normalization.
    """

    def __init__(self, client: MeiliClient, index: str = DEFAULT_INDEX,
                 settings_name: str = "baseline", search_params: dict | None = None):
        self.client = client
        self.index = index
        self.settings_name = settings_name
        # Search-time parameters (matchingStrategy and friends) are part of the configuration just
        # as index settings are: they change both what is returned and how long it takes.
        self.search_params = dict(search_params or {})
        # Queries the server could not answer in time. They are scored as "found nothing", which is
        # what the user would see, and counted here so a run is never silently thinned out.
        self.timed_out: list[str] = []

    @classmethod
    def build(cls, server_or_client, corpus, settings: dict = SETTINGS_BASELINE,
              settings_name: str = "baseline", index: str = DEFAULT_INDEX,
              preprocess=None, progress: bool = True) -> "MeiliSearcher":
        """Creates the index, applies `settings`, and uploads the catalogue in batches.

        Args:
            server_or_client: a `MeiliServer` (its url and key are used) or a `MeiliClient`.
            corpus: the Lab's corpus frame, with `item_id` and `name`.
            preprocess: optional text function applied to product names, so the documents can be
                normalized exactly like the queries.
            progress: print one line per batch with the elapsed time and an estimate of what is
                left. Indexing a full catalogue takes minutes, so silence looks like a hang.
        """
        client = (MeiliClient(server_or_client.url, server_or_client.master_key)
                  if isinstance(server_or_client, MeiliServer) else server_or_client)
        index_settings = settings.get("index", settings)
        client.wait(client.settings(index, index_settings))
        ids = corpus["item_id"].astype(str).tolist()
        names = corpus["name"].astype(str).tolist()
        if preprocess is not None:
            names = [preprocess(t) for t in names]
        docs = [{"item_id": i, "name": n} for i, n in zip(ids, names)]
        total = len(docs)
        t0 = time.time()
        for n_done, start in enumerate(range(0, total, ADD_BATCH), start=1):
            client.wait(client.add_documents(index, docs[start:start + ADD_BATCH]))
            if progress:
                done = min(start + ADD_BATCH, total)
                _progress("indexing", done, total, t0)
        if progress and total:
            print(f"\nindexed {total:,} products in {time.time() - t0:.0f}s")
        stats = client.index_stats(index)
        if stats.get("numberOfDocuments") != total:
            raise MeiliError(
                f"index {index!r} holds {stats.get('numberOfDocuments')} documents after uploading "
                f"{total}. Either the upload failed, or this client is talking to a different "
                f"server than the one that was built.")
        return cls(client, index, settings_name, settings.get("search"))

    @classmethod
    def attach(cls, server_or_client, corpus=None, index: str = DEFAULT_INDEX,
               settings_name: str = "unknown", search_params: dict | None = None) -> "MeiliSearcher":
        """Reuses an index that is already built, checking that it holds the expected catalogue.

        Raises if the index is missing or has a different number of documents, which is what a
        stray server on the same port looks like.
        """
        client = (MeiliClient(server_or_client.url, server_or_client.master_key)
                  if isinstance(server_or_client, MeiliServer) else server_or_client)
        stats = client.index_stats(index)
        if not stats:
            raise MeiliError(f"index {index!r} does not exist on this server; build it first")
        if corpus is not None and stats.get("numberOfDocuments") != len(corpus):
            raise MeiliError(
                f"index {index!r} holds {stats.get('numberOfDocuments')} documents, the catalogue "
                f"has {len(corpus)}; rebuild it")
        return cls(client, index, settings_name, search_params)

    def __call__(self, query_texts, k: int = 50, progress: bool = True) -> list[list[str]]:
        out: list[list[str]] = []
        t0 = time.time()
        for start in range(0, len(query_texts), SEARCH_BATCH):
            chunk = query_texts[start:start + SEARCH_BATCH]
            payload = [{"indexUid": self.index, "q": q, "limit": k,
                        "attributesToRetrieve": ["item_id"], **self.search_params} for q in chunk]
            try:
                results = self.client.multi_search(payload).get("results", [])
            except (TimeoutError, OSError):
                # One pathological query must not stall the run. Retry the batch one query at a
                # time with a short timeout; whatever still does not answer is recorded as empty.
                results = []
                for q in payload:
                    try:
                        results.extend(
                            self.client.multi_search([q], timeout=SINGLE_TIMEOUT).get("results", []))
                    except (TimeoutError, OSError):
                        self.timed_out.append(q["q"])
                        results.append({"hits": []})
            if len(results) != len(chunk):
                raise MeiliError(f"asked for {len(chunk)} searches, got {len(results)} results")
            for res in results:
                out.append([str(hit["item_id"]) for hit in res.get("hits", [])])
            if progress:
                _progress("searching", len(out), len(query_texts), t0)
        if progress and query_texts:
            print(f"\nsearched {len(query_texts):,} queries in {time.time() - t0:.0f}s")
        if self.timed_out:
            print(f"warning: {len(self.timed_out)} queries timed out and were scored as empty, "
                  f"for example {self.timed_out[:2]}")
        return out


# -------------------------------------------------------------------------------------------------
# One call per lexical experiment
# -------------------------------------------------------------------------------------------------

_SERVERS: dict[str, MeiliServer] = {}


def serve(binary: str, data_dir: str = "meili_data", fresh: bool = False,
          master_key: str | None = None) -> MeiliServer:
    """Returns a running server for `data_dir`, starting one only if needed.

    Repeated calls in a notebook return the same server instead of spawning a second one that
    cannot bind, and `fresh=True` stops strays and deletes the database before starting, which is
    the clean way out of a half-built index.
    """
    key = str(Path(data_dir).resolve())
    server = _SERVERS.get(key)
    if server is not None and server.process is not None and server.process.poll() is None:
        if fresh:
            server.stop()
        else:
            return server
    if fresh:
        stop_strays()
        shutil.rmtree(data_dir, ignore_errors=True)
    server = MeiliServer(binary, data_dir=data_dir, master_key=master_key).start()
    _SERVERS[key] = server
    return server


def lexical_run(lab, name: str, binary: str, settings: str = "baseline",
                data_dir: str = "meili_data", rebuild: bool = False, fresh: bool = False,
                preprocess: str | None = None, progress: bool = True, **run_kwargs):
    """Runs one lexical experiment end to end: server, index, retrieval, scoring, record.

    Everything the notebook used to do by hand lives here, so a stray server, a half-built index or
    a forgotten preprocessor cannot quietly change a result.

    Args:
        lab: the `Lab` whose corpus is indexed and whose queries are searched.
        name: run name, as for `lab.run`.
        binary: path to the Meilisearch executable.
        settings: a key of `SETTINGS` ("baseline", "no_typo", ...). Naming the configuration is how
            a run stays identifiable later.
        data_dir: the server's database directory.
        rebuild: index again even when an index with the right document count is already there.
        fresh: stop stray servers and delete the database first.
        preprocess: name of the text preprocessor applied to product names; defaults to the Lab's
            own (`lab.base.preprocess`), so documents and queries are normalized identically.

    Returns:
        (report, searcher) - the official report and the searcher, ready for another run.
    """
    from src.preprocessing import get_preprocessor

    if settings not in SETTINGS:
        raise ValueError(f"unknown settings {settings!r}; available: {sorted(SETTINGS)}")
    server = serve(binary, data_dir=data_dir, fresh=fresh)
    pre = get_preprocessor(preprocess or lab.base.preprocess)
    index = f"{DEFAULT_INDEX}_{settings}"          # one index per configuration, never overwritten

    searcher = None
    if not rebuild and not fresh:
        try:
            searcher = MeiliSearcher.attach(server, lab.corpus, index=index, settings_name=settings,
                                            search_params=SETTINGS[settings].get("search"))
            if progress:
                print(f"reusing index {index!r} ({len(lab.corpus):,} products)")
        except MeiliError:
            searcher = None
    if searcher is None:
        searcher = MeiliSearcher.build(server, lab.corpus, SETTINGS[settings],
                                       settings_name=settings, index=index, preprocess=pre,
                                       progress=progress)
    report = lab.run(name, retriever=searcher, **run_kwargs)
    return report, searcher


def probe(lab, binary: str, settings_names=("baseline", "fast"), n_queries: int = 40,
          offset: int = 1500, data_dir: str = "meili_data", **serve_kwargs):
    """Times a few real queries under each configuration before committing to a full run.

    A full Dev pass is 14,613 queries, so a configuration that needs a second per query costs four
    hours. This runs `n_queries` taken from `offset` (the slow region of the Dev split is around
    1,500) under each named configuration and reports queries per second and the slowest query.

    Returns:
        A DataFrame: settings | queries/s | median s | slowest s | estimated minutes for `lab`'s
        evaluation queries | the slowest query text.
    """
    import pandas as pd

    from src.preprocessing import get_preprocessor

    server = serve(binary, data_dir=data_dir, **serve_kwargs)
    pre = get_preprocessor(lab.base.preprocess)
    texts = [pre(t) for t in lab.eval_queries(lab.base)["query"].astype(str).tolist()]
    sample = texts[offset:offset + n_queries]
    if not sample:
        raise ValueError(f"offset {offset} is past the {len(texts)} evaluation queries")

    rows = []
    for name in settings_names:
        index = f"{DEFAULT_INDEX}_{name}"
        try:
            searcher = MeiliSearcher.attach(server, lab.corpus, index=index, settings_name=name,
                                            search_params=SETTINGS[name].get("search"))
        except MeiliError:
            searcher = MeiliSearcher.build(server, lab.corpus, SETTINGS[name], settings_name=name,
                                           index=index, preprocess=pre, progress=True)
        times = []
        for q in sample:
            t0 = time.time()
            searcher([q], k=lab.base.k, progress=False)
            times.append(time.time() - t0)
        worst = int(max(range(len(times)), key=times.__getitem__))
        rate = len(times) / sum(times)
        rows.append({"settings": name, "queries/s": round(rate, 1),
                     "median s": round(sorted(times)[len(times) // 2], 3),
                     "slowest s": round(times[worst], 2),
                     "est. minutes": round(len(texts) / rate / 60, 1),
                     "slowest query": sample[worst][:60]})
    return pd.DataFrame(rows)
