# PES - Presto Experiment Standard

PES is the set of rules that every experiment in this repo follows. "pre-PES" means anything
written before it (the early scripts and notebooks). When we say "this is PES-compliant" we mean
it obeys all rules below; each rule names the code that enforces it, so it is a check and not a wish.

Sources behind the rules: TIREx / ir_datasets / ir_measures (standardized, blind, reproducible IR
evaluation), MTEB (no single benchmark or model suffices), Hydra-style config-driven runs, and
Kaggle grandmaster practice (simple baseline first, fast loop, robust validation, save intermediates).

## Rules

| # | Rule | Enforced by |
|---|------|-------------|
| R1 | The preprocessing layer is part of the pipeline, not of the data; raw files are never modified | `src/preprocessing`, `.gitignore` of `data/` |
| R2 | The same preprocessor is applied to queries and catalog (symmetric) | `Lab.run` applies one `get_preprocessor(cfg.preprocess)` to both |
| R3 | Dev/Test rows are never filtered, deduplicated or relabeled; row cleaning is Train only | convention + review |
| R4 | Queries are split by raw query text, before preprocessing: Train / Dev / Test; training data is checked for overlap with evaluation queries | `src/data/splits.py` (hash of seed + text), `src/data/leakage.py`, both reports in every record |
| R5 | Decisions are made on Dev. Test is touched once, at the very end | `TestSplitLockError`: needs `final=True`, once per run name |
| R6 | Every preprocessing level is compared with `raw`, one change at a time, with paired bootstrap CIs | `run_ablation.py`, `src/models/metrics.py` |
| R7 | New preprocessing rules come from Train queries, not from Dev/Test labels | convention + review |
| R8 | An experiment is a config file; a run is that file plus optional overrides | `configs/*.yaml`, `ExperimentConfig` (validated, hashed) |
| R9 | Every run leaves a record: config, data fingerprint, git commit + dirty flag, official report | `experiments/<name>/`, `experiments/index.csv` (`src/lab/record.py`) |
| R10 | Reported numbers come from the benchmark's official `evaluate.py`; our own metrics and CIs are for fast decisions | `src/lab/official_eval.py` |
| R11 | Anything stochastic (training) runs with at least 3 seeds fixed in advance; report mean and std; never tune the seed | `cfg.seed` recorded; seed loop arrives with training |
| R12 | Notebooks only call the library; logic lives in `src/` and has tests | `notebooks/kaggle_run.ipynb`, `tests/` |
| R13 | Compare only like with like: same split, seed, ratios and n_queries; the changed fields are shown | `ComparabilityError`, caption of `Lab.compare` |
| R14 | A change that is not clearly better (CI above zero) is not kept; the simpler pipeline wins | `docs/experiment-log.md` decisions |
| R15 | Expensive steps are cached by content and results are never silently overwritten (a run name cannot be reused for a different experiment); finished embeddings can be published (private) with a descriptive name | embedding cache in `.cache_lab/`, `Lab.embeddings` and `src/lab/hub.py` |
| R16 | Respect the data-use rules of the task. When the competition forbids benchmark data for training, hyperparameter selection or model development, every development decision uses a validation set built from the training data only (`src/data/internal_split.py`: Train/Dev/Test/Test2, Dev and Test isolated by query and product). The benchmark is a sealed final exam: at most one run per frozen config, never used to choose anything | `src/data/internal_split.py`, `configs/data/internal_split.yaml`, rules of the Presto Kaggle challenge (4b) |
| R17 | Two sealed yardsticks with two jobs. Dev is for development and for choosing among our own models. The internal Test confirms the chosen own model, once, and is never used to compare with models from outside (its products overlap the training data of models trained on the official train). The benchmark is the external yardstick for comparing with models outside this lab: the least biased option available, not proven neutral. Both are looked at once per frozen config: `freeze` registers the config first, `open_seal` logs each look before it starts, and the ledger is committed | `src/lab/seal.py`, `InternalLab.freeze`, `experiments_sealed/` |

## Defaults decided before any result (change them only before the first number is seen)

- SUPERSEDED by R16 for development decisions: Train/Dev/Test/Test2 now come from the training dataset
  (`configs/data/internal_split.yaml`, D003; the D001 layout is in `configs/data/internal_split_d001.yaml`). The earlier 0/50/50 split over the benchmark's 29,014 queries (seed 42)
  stays only as the sealed final exam, and nothing may be chosen with it (competition rule 4b).
- Evaluation queries come from the benchmark (not from the project's earlier `dev_queries.csv`), so
  the official scorer can be used.
- Training data and benchmark share one catalog and are both LLM-generated, so every run of a
  fine-tuned model sets `train_data`, and it then (zero-shot runs have no training data and skip this) records how many evaluated queries also occur in the training queries
  (`train_leakage` in `record.json`, exact and after preprocessing).
- Model input: `max_seq_length=128`, `padding_side="left"`, fp16 on GPU (Qwen3 last-token pooling).
  Not yet verified against the pre-PES encoder in `src/models/ablation.py`.

## Layout

```
configs/             one YAML per experiment (R8)
src/data/            splits (R4)
src/preprocessing/   named, swappable preprocessors (R1, R2)
src/lab/             config, benchmark, official evaluation, records, Lab, CLI (R8-R10, R13, R15)
src/models/          fast ablation harness and metrics with bootstrap CIs (R6)
experiments/         <name>/{config.yaml, record.json, report.json} + index.csv (R9); run.jsonl is ignored
notebooks/           thin Kaggle notebook (R12)
docs/                this file and the experiment log
tests/               every module, no GPU or network needed
run_experiment.py    CLI entry: run | compare | results | splits
```

## Verify before trusting (first run on any new machine or benchmark version)

1. `lab.sanity()` - an oracle run (judged positives, best grade first) must score nDCG@10 = 1.0 and every
   query must be evaluated; a random run must score near 0. Proves the run-file format and the call to
   `evaluate.py` are correct.
2. Eyeball ~10 queries: print the top-5 product names of a real run and read them.
3. fp16 vs fp32 on ~1,000 queries: the difference should be tiny (the reference model was trained in fp32).
4. Compare with published numbers only when the setup is the same (same corpus and queries); otherwise
   treat them as a rough sanity range, not a target.

## How to run an experiment

```bash
python run_experiment.py run configs/baseline_qwen3_level0.yaml
python run_experiment.py run configs/baseline_qwen3_level0.yaml --name level1 --set preprocess=level1
python run_experiment.py compare base_qwen3_level0 level1
```

On Kaggle use `notebooks/kaggle_run.ipynb` (GPU T4, Internet On).

## Checklist for a new experiment

1. Write the hypothesis in `docs/experiment-log.md` before running.
2. Copy the baseline config and change one field.
3. Name runs after what they are, e.g. `zs_level0`, `ft_level0` (model + change), never just `base`/`raw`: a name can only be re-run with an identical config. Run, compare with the baseline, commit `experiments/<name>/` together with the code.
4. Record the decision (R14).
5. On Kaggle, `lab.export()` zips the records for download; send or commit them (the session folder is temporary).
