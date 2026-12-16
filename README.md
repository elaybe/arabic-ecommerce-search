# Arabic E-Commerce Search: a retrieval pipeline, built and measured

Given a short, noisy Arabic shopping query, find the right products in a catalog of 107,041 items.
This repo holds my research code and full experiment log for a learned retrieval pipeline, built and measured on
the data of the PrestoAI Arabic E-Commerce Search Challenge. Separately, I finished 6th of 48 on the challenge
leaderboard.

**Ahmed** · machine learning engineer, graduating January 2027, open to roles (remote or relocation) ·
[LinkedIn](https://www.linkedin.com/in/ahmed-alaeb-076124433) · [GitHub](https://github.com/elaybe)

![The task](figures/task.png)

## Results

Measured with the official `evaluate.py` on the full benchmark (29,014 queries), ranking quality as nDCG@10.

- **Final pipeline:** about 7.5% better than the organizers' published baseline, and about 55% better than the
  zero-shot embedding model.
- **kero-embed** (my LoRA fine-tune of Qwen3-Embedding-0.6B): 8.4% better than the organizers' own fine-tuned model.
- **Query cleaning** (removing filler words): +3.5% on top of the hybrid, with no extra model.
- **Cross-encoder reranker:** +0.3% at best, so it was dropped.
- **Training data:** going from 25% to 50% of the queries helped (+3%); going from 50% to 100% did not.

Every run, with the full numbers, is in [`docs/experiment-log.md`](docs/experiment-log.md).

![Results](figures/results.png)

## Limitations

- Some system choices (fusion weight, how many keyword results to keep) were tuned on the benchmark itself, so
  the benchmark gains are optimistic.
- Several fine-tuning results come from a single seed. PES asks for three seeds before a decision, and the
  experiment log marks which results are single-seed screens.
- The error analysis (where relevant products are lost) was measured on an earlier version of the hybrid.
- The fine-tuned model and the training data are not public, so the full pipeline cannot be rerun end to end.
  What can be rerun is listed under "Data and models" below.

## The pipeline: Kero Hybrid

Query cleaning, then keyword search (Meilisearch) and dense search (kero-embed) in parallel, fused with CombSUM
(alpha 0.5, keyword top 5 kept). It finds about 3% more of the right products in its top 50 than keyword search alone.

![Pipeline](figures/pipeline.png)

## What I learned

- A well-tuned keyword baseline is very hard to beat on short, noisy queries.
- Measure before you build: a reranker could reach at most 22 of every 100 relevant products, because the rest
  were already in the top 10 or never reached the top 50.
- Check the labels by hand: in 200 automatically mined "wrong answers", 44% were actually right. A simple
  word-overlap filter brought that to 13%.
- Writing the experiment rules down first (PES, below) kept every result comparable.

![Lessons](figures/lessons.png)
![Where relevant products are lost](figures/lost.png)
![Label check](figures/labels.png)

## Compute: built on free GPUs

- The final model trained in 2 h 50 min on one free Kaggle T4 (15 GB). A chunked loss
  (CachedMultipleNegativesRankingLoss) kept peak memory at 5.6 GB; the plain loss ran out of memory.
- Reranker scoring of 183,047 query-product pairs was split across Kaggle's two T4 GPUs and took 28 min.
- Dense results and reranker scores were cached once and reused, so each fusion experiment ran in 1 to 4 minutes
  on CPU.
- Rented GPUs (Vast.ai) were used only for long runs. An AI agent managed every pod: it launched it, ran the job
  under a hard time limit, uploaded results as they finished, reported the cost and destroyed the pod.

![Compute](figures/compute.png)

## PES - Presto Experiment Standard

Every experiment follows **PES**: rules R1-R15 in [`docs/PES.md`](docs/PES.md), each mapped to the code that
enforces it. In short: an experiment is a config file; every run leaves a record (config, data fingerprint,
git commit, official report); only runs on the same data can be compared; the test split is touched once, at
the end; notebooks only call the library. Code or files that predate these rules are called "pre-PES".

```bash
python run_experiment.py run configs/baseline_qwen3_level0.yaml
python run_experiment.py run configs/baseline_qwen3_level0.yaml --name level1 --set preprocess=level1
python run_experiment.py compare base_qwen3_level0 level1
python run_experiment.py results
```

Save and publish a model's embeddings to your own Hugging Face dataset repo (needs a write token in `HF_TOKEN`):

```python
folder = lab.embeddings(push=True)      # -> <you>/qwen3-embedding-0.6b-level0-bench-embeddings
```

Load them later without re-encoding: `from src.lab.hub import load_embeddings`.

On Kaggle use `notebooks/kaggle_run.ipynb` (GPU T4, Internet On).

## Project layout

```
data/
├── raw/            # original data, never modified
├── interim/        # intermediate output of each cleaning stage (01_, 02_, 03_ ...)
├── processed/      # final data ready for embedding/training
└── external/       # external sources (spelling dictionaries, pretrained embeddings)

src/
├── cleaning/       # pre-PES text cleaning (Arabic normalization, dedup, metadata extraction)
├── preprocessing/  # swappable preprocessing layer (raw, level0, level1, ...), applied to all splits
├── data/           # deterministic Train/Dev/Test query split (PES R4)
├── lab/            # experiment runner: config, benchmark, official evaluation, records, comparison (R8-R15)
├── features/       # feature engineering
├── models/         # fast ablation harness and metrics with bootstrap confidence intervals
└── visualization/  # plots and reports

configs/            # one YAML file per experiment (PES R8)
experiments/        # <name>/{config.yaml, record.json, report.json} + index.csv, tracked in Git (PES R9)
notebooks/          # thin Kaggle notebook that only calls the library (PES R12)
docs/
├── PES.md          # the standard: rules R1-R15
└── experiment-log.md  # experiment log: hypothesis -> change -> result -> decision
tests/              # tests for everything in src/ (no GPU or network needed)
run_experiment.py   # CLI: run | compare | results | splits
run_ablation.py     # CLI for the fast preprocessing ablation
run_pipeline.py     # CLI for the pre-PES cleaning pipeline
models/, checkpoints/  # trained models and checkpoints (kept out of Git)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-lab.txt   # only to run with a real model (GPU machine / Kaggle); leaves numpy/pandas alone
pytest -q
```

## Swappable preprocessing layer

`src/preprocessing/` is a standalone text layer (standard library only). Every level has a name and is
selected by name in any experiment.

| Name | Description |
|---|---|
| `raw` | no change (the baseline for every comparison) |
| `level0` | NFKC, remove tatweel and diacritics, Arabic-Indic digits to 0-9, collapse whitespace |
| `level1` | `level0` + alef unification (أإآٱ to ا), ى/ی to ي, ک to ك. Lossy, so it is kept only if the ablation shows a clear gain |

`level0` does not touch hamza forms or ta marbuta; those are left to later levels.

```python
from src.preprocessing import get_preprocessor, preprocess_many

pre = get_preprocessor("level0")
pre("  عِطْـــر   ٥٠٠ مل ")          # -> "عطر 500 مل"
clean_queries = preprocess_many(raw_queries, "level0")
```

Adding a level without touching existing ones:

```python
from src.preprocessing import compose, register_preprocessor, LEVEL0_STEPS

register_preprocessor("level2", compose(*LEVEL0_STEPS, my_new_step))
```

Rules for every level: pure function, idempotent, applied identically to training data, dev/test queries and
the catalog, and never used to drop rows from dev or test.

## Ablation: does a preprocessing change help before any training?

`src/models/ablation.py` runs the same retriever over the Dev queries under several preprocessing levels and
compares each with the baseline using paired bootstrap confidence intervals. No training is needed.

```bash
python run_ablation.py \
    --catalog path/to/product_catalog.csv \
    --queries path/to/dev_queries.csv \
    --query-col query --query-id-col product_id \
    --variants raw level0 --retriever tfidf --lenient
```

- `--retriever tfidf`: no model, runs in seconds (character n-grams). `--retriever qwen3`: zero-shot
  embeddings; needs `sentence-transformers` and a GPU, and is not covered by automatic tests because it
  downloads a model.
- Every text is encoded once across variants (cached), so comparing levels is much faster than re-encoding.
- The `verdict` column: `better` means the whole 95% interval of the difference (variant minus baseline) is
  above zero.
- `q_chg%` and `name_chg%` show the share of queries and product names a variant actually changed.
- The dev file is read as is; repeated rows of the same query are merged into one query.

From Python (for example inside a notebook):

```python
from src.models.ablation import run_ablation, format_ablation_table, make_tfidf_retriever

results = run_ablation(queries, names, product_ids, relevant_sets,
                       retriever=make_tfidf_retriever(), variants=("raw", "level0"))
print(format_ablation_table(results))
```

## Cleaning pipeline (pre-PES)

```bash
python run_pipeline.py
```

Each stage saves its output in `data/interim/` with a sequential number; the final result is
`data/processed/products_clean_final.csv`.

| Stage | File | Description |
|---|---|---|
| 01 | `01_deduped.csv` | remove fully identical duplicate rows |
| 02 | `02_normalized.csv` | alef/ta marbuta normalization, whitespace unification |
| 03 | `03_structured.csv` | split weight/quantity and model code into metadata columns |

## Data and models

- The competition data is not included. The benchmark is on Hugging Face at
  [`prestoai/arabic-ecom-search-bench`](https://huggingface.co/datasets/prestoai/arabic-ecom-search-bench); the
  training data (`prestoai/arabic-ecom-data`) is gated. Use both under their own terms.
- The fine-tuned model and the result caches named in some scripts and configs are not public, so those scripts
  need your own copies. Some log entries mention run scripts for rented GPUs that are not part of this copy.
- What you can rerun: the zero-shot embedding baseline and the experiment workflow on the public benchmark
  (`run_experiment.py`, see PES above), and the tests. With access to the gated training data, the training
  configs in `configs/train/` run the fine-tuning recipe.

## Run the tests

```bash
pip install -r requirements.txt
pytest -q
```

## License

MIT, see [LICENSE](LICENSE).
