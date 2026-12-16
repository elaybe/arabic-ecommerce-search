# Experiment log

One entry per experiment, newest at the bottom. Write the hypothesis BEFORE running,
fill in results right after, and always record the decision and why.

The rules below are now part of PES (`docs/PES.md`, R1-R7 keep their numbers; R8-R15 add
config-driven runs, records, official scoring, seeds, comparability and caching).

## Ground rules (decided 2026-10-12)

1. The preprocessing layer (`src/preprocessing`) is part of the pipeline, not of the data.
   Raw files on disk are never modified.
2. The same preprocessor is applied to queries and to the product catalog (symmetric).
3. Rows of Dev and Test are never filtered, deduplicated or relabeled. Row-level cleaning
   is allowed on Train only.
4. Queries are split by query text (so the same query never appears in two splits)
   BEFORE any preprocessing: Train / Dev / Test.
5. All decisions are made on Dev. Test is touched once, at the very end.
6. Every preprocessing level is compared with the `raw` baseline, one change at a time,
   using paired bootstrap confidence intervals (`run_ablation.py`).
7. Rules for new preprocessing levels come from Train queries, not from Dev or Test labels.

## Entry template

```
### E00X - <short title>
- Date:
- Status: planned | running | done
- Hypothesis: <what should improve, by roughly how much, and why>
- Change: <exactly what differs from the baseline>
- Setup: <data split + seed, retriever, command>
- Result: <table or key numbers, with confidence intervals>
- Decision: <keep | drop | investigate> - <why>
- Refs: <citation keys, only if a paper motivated this>
```

## Entries

> **Correction (2026-10-17).** The Presto competition rules (4b) forbid using benchmark data for
> hyperparameter selection or model development. E002-E004 compared preprocessing choices on the
> benchmark dev split, so they are EXPLORATORY: they measured pretrained models, no decision was taken
> from them, and no choice may be based on them from now on (PES R16). Development decisions move to
> the internal validation set built from the training dataset.

### E001 - level0 preprocessing vs raw
- Date: 2026-10-12
- Status: planned
- Hypothesis: `level0` (NFKC, tatweel and diacritics removal, Arabic-Indic digits to ASCII,
  whitespace collapse) improves nDCG@10 over `raw`. Expected effect is small, because it only
  removes noise and touches few queries (check `q_chg%` first).
- Change: `raw` -> `level0` applied to both queries and catalog. Hamza forms and ta marbuta
  are intentionally untouched.
- Setup: Dev split of the labeled queries (split by query text, seed 42), TF-IDF char n-gram
  retriever first, then zero-shot Qwen3-Embedding on a small sample.
  Command: `python run_ablation.py --catalog <catalog> --queries <dev> --variants raw level0 --retriever tfidf --lenient`
- Result: not run yet.
- Decision: pending. Keep `level0` only if the 95% paired interval of the nDCG@10 difference
  is above zero; if `no clear difference`, keep the simpler pipeline.
- Refs: none

### E002 - official baseline: Qwen3-Embedding-0.6B zero-shot, level0 vs raw
- Date: 2026-10-16
- Status: done
- Hypothesis: `level0` is at least as good as `raw` on nDCG@10; the gap is small (Qwen3's tokenizer
  already applies NFC, and level0 only removes noise).
- Change: `raw` -> `level0` (runs `zs_raw` vs `zs_level0`; configs `qwen3_raw.yaml` vs `baseline_qwen3_level0.yaml`).
- Setup: PES defaults (benchmark queries, 0/50/50 Dev/Test split by query text, seed 42, dev split =
  14,613 queries), full catalog (107,041 products), official `evaluate.py`, Kaggle GPU T4, commit
  `c70f756` (clean), data fingerprint `0a2edbc4d8c2`. Records: `experiments/zs_raw`, `experiments/zs_level0`.
  The official report lists 14,401 queries as missing: those are the Test queries, correctly not evaluated.
- Result (zero-shot, dev split):

  | Metric | zs_raw | zs_level0 | Δ | Relative |
  |---|---|---|---|---|
  | nDCG@10 | 0.4343 | 0.4333 | -0.0010 | -0.2% |
  | Recall@10 | 0.3721 | 0.3715 | -0.0006 | -0.2% |
  | MRR@10 | 0.5394 | 0.5366 | -0.0028 | -0.5% |
  | Success@10 | 0.7295 | 0.7270 | -0.0025 | -0.3% |
  | Precision@10 | 0.2005 | 0.2003 | -0.0002 | -0.1% |
  | nDCG@50 | 0.5007 | 0.4999 | -0.0008 | -0.2% |
  | Recall@50 | 0.5741 | 0.5745 | +0.0004 | +0.1% |

  Sanity check passed first (oracle nDCG@10 = 1.0, random = 0.0).
  No confidence interval yet: the official report has only aggregate scores, so a paired bootstrap needs
  the per-query scores computed from `run.jsonl` (not exported).
- Decision: investigate. All differences are tiny (|Δ| <= 0.0028) and `level0` is not better on any main
  metric, so there is no evidence that it helps on this benchmark (hypothesis "at least as good" not
  confirmed; "small gap" confirmed). Likely reason: benchmark texts are clean. Open: share of texts that
  `level0` changes, and a paired CI. Under R14 the simpler pipeline (`raw`) wins unless a clear gain appears.
  Note: after `level0`, 44 query texts (88 queries, 0.3%) occur in both Dev and Test (they differ only by
  spacing or similar in raw text); irrelevant for an evaluation-only benchmark, but it would matter if we
  trained on Dev.
- Refs: none

### E003 - Presto's published fine-tune vs zero-shot
- Date: 2026-10-16
- Status: done (leakage unknown)
- Hypothesis: the published fine-tune improves every metric by roughly 7-11% relative, as its model card
  reports on its own subset; absolute values are lower here because the full catalog is harder.
- Change: model `Qwen/Qwen3-Embedding-0.6B` -> `prestoai/qwen3-embedding-0.6b-arabic-ecom`
  (runs `zs_level0` vs `presto-ft_level0`; `level0` in both).
- Setup: identical to E002 (same data fingerprint, same 14,613 dev queries). Record: `experiments/presto-ft_level0`.
- Result:

  | Metric | zs_level0 | presto-ft_level0 | Δ | Relative |
  |---|---|---|---|---|
  | nDCG@10 | 0.4333 | 0.4720 | +0.0387 | +8.9% |
  | Recall@10 | 0.3715 | 0.4108 | +0.0393 | +10.6% |
  | MRR@10 | 0.5366 | 0.5836 | +0.0470 | +8.8% |
  | Success@10 | 0.7270 | 0.7777 | +0.0507 | +7.0% |
  | Precision@10 | 0.2003 | 0.2200 | +0.0197 | +9.8% |
  | nDCG@50 | 0.4999 | 0.5423 | +0.0424 | +8.5% |
  | Recall@50 | 0.5745 | 0.6249 | +0.0504 | +8.8% |

  Model-card gains (their subset): nDCG@10 +11.4%, Recall@10 +10.1%, MRR@10 +9.9%, Success@10 +7.2%,
  Precision@10 +10.0%, nDCG@50 +9.7%, Recall@50 +7.2%. Our gains fall in the same 7-11% range.
  Leakage check: UNKNOWN. `prestoai/arabic-ecom-data` is gated and was not accessible, so `train_leakage`
  holds an error in the record. An earlier, unrecorded `raw` vs `level0` run of this model also showed
  |Δ| <= 0.0007 (pasted table only, no saved record).
- Decision: keep as the external reference point, with the caveat that leakage is unknown. The consistency
  of the gains with the published ones is evidence that our pipeline reproduces their effect, but is not
  proof of no leakage. To do: get access to the gated dataset and rerun the check.
- Refs: model card of `prestoai/qwen3-embedding-0.6b-arabic-ecom`

### E004 - Does `level1` (alef/yeh/kaf unification) help beyond `level0`?
- Date: 2026-10-17
- Status: done (indicative, no CI yet)
- Hypothesis: written AFTER the results were seen, so it is not a pre-registered test. Letter unification
  could help because users spell alef/yeh/kaf inconsistently; expected effect is small.
- Change: `level0` -> `level1` (= `level0` + `unify_alef`, `unify_yeh`, `unify_kaf`) on both models
  (runs `zs_level1`, `presto-ft_level1`).
- Setup: identical to E002/E003 (same data fingerprint `0a2edbc4d8c2`, 14,613 dev queries, commit `d0b4adc`,
  clean). Records: `experiments/zs_level1`, `experiments/presto-ft_level1`.
  `presto-ft_level1` leakage check: UNKNOWN (gated dataset), as in E003.
- Result, zero-shot (`zs_level0` -> `zs_level1`):

  | Metric | zs_level0 | zs_level1 | Δ | Relative |
  |---|---|---|---|---|
  | nDCG@10 | 0.4333 | 0.4364 | +0.0031 | +0.7% |
  | Recall@10 | 0.3715 | 0.3736 | +0.0021 | +0.6% |
  | MRR@10 | 0.5366 | 0.5397 | +0.0031 | +0.6% |
  | Success@10 | 0.7270 | 0.7302 | +0.0032 | +0.4% |
  | Precision@10 | 0.2003 | 0.2015 | +0.0012 | +0.6% |
  | nDCG@50 | 0.4999 | 0.5032 | +0.0033 | +0.7% |
  | Recall@50 | 0.5745 | 0.5772 | +0.0027 | +0.5% |

  Versus `zs_raw`: nDCG@10 +0.0021 (+0.5%), all 7 metrics positive (+0.1% to +0.5%).
- Result, Presto fine-tune (`presto-ft_level0` -> `presto-ft_level1`):

  | Metric | presto-ft_level0 | presto-ft_level1 | Δ | Relative |
  |---|---|---|---|---|
  | nDCG@10 | 0.4720 | 0.4743 | +0.0023 | +0.5% |
  | Recall@10 | 0.4108 | 0.4122 | +0.0014 | +0.3% |
  | MRR@10 | 0.5836 | 0.5862 | +0.0026 | +0.4% |
  | Success@10 | 0.7777 | 0.7794 | +0.0017 | +0.2% |
  | Precision@10 | 0.2200 | 0.2207 | +0.0007 | +0.3% |
  | nDCG@50 | 0.5423 | 0.5448 | +0.0025 | +0.5% |
  | Recall@50 | 0.6249 | 0.6272 | +0.0023 | +0.4% |

  Training uplift is stable across normalization: `zs_level1` -> `presto-ft_level1` gives nDCG@10 +8.7%
  (E003 with `level0`: +8.9%).
- Decision: investigate. `level1` is higher on all 7 metrics for both models, but by under 1% relative
  (<= 0.0033 absolute), so this is indicative, not established. Under R14 the simpler pipeline (`raw`) stays
  the default until a paired bootstrap CI is clearly above zero. Open: build the CI tool (needs per-query
  scores from `run.jsonl`), and measure the share of texts that `level0`/`level1` change.
- Refs: none

### D001 - Internal split of the training dataset (data decision, no model result involved)
- Date: 2026-10-17
- Status: decided
- Why: competition rule 4b forbids benchmark data for hyperparameter selection and model development,
  so Dev/Test must come from `prestoai/arabic-ecom-data` itself (PES R16).
- Source: revision `83b5a943fcf72176b4ec0382e4bc088acc9a9aa4` (pinned); 683,770 official-train rows and
  39,700 official-test rows (both subsets stacked).
- Decision (from row counts only): `test_disjoint = query_and_product`, `dev_query_frac = dev_product_frac = 0.20`,
  seed 42, grouping keys on `level1`-normalized text. Config `configs/data/internal_split.yaml`,
  config hash `662288e4b9`, fingerprint `67ada3ce3413`.
- Counts:

  | Part | Rows | Queries | Products | Rows with hard negative |
  |---|---|---|---|---|
  | train | 237,014 | 142,335 | 40,067 | 25,657 |
  | dev | 16,044 | 9,896 | 7,431 | 2,829 |
  | test (locked) | 18,802 | 8,255 | 12,721 | 4,572 |
  | test2 (spare) | 15,559 | 8,293 | 11,278 | 2,963 |

  Discarded 436,051 rows: 209,670 share a product with the official test, 127,594 sit on one side of the
  Dev holdout only, 97,183 are duplicates (the two subsets overlap heavily), 1,604 share a query with the test.
  Hard negatives removed from Train rows: 19,690 point to a held-out product, 3,036 equal their positive.
- Alternatives considered: `test_disjoint = query` keeps 399k Train rows but the official test shares
  many products with Train, so Test would measure warm products only (easier than the real task);
  dev fractions 0.15 (Dev 5.7k queries, too small) and 0.25 (Dev 15.3k queries, Train 207k).
- Known follow-up: a (query, positive) pair can appear twice in Train, once with and once without a hard
  negative; the training-set builder keeps the row with the hard negative.
- Refs: competition rules 4b; `src/data/internal_split.py`

### E005 - Tier-1 screening: LoRA fine-tune on 5% of Train queries vs zero-shot (internal Dev exam)
- Date: 2026-10-17
- Status: done (hypothesis written BEFORE the run; result added after)
- Hypothesis (thresholds are a-priori guesses, not taken from data): fine-tuning on 5% of Train queries raises
  nDCG@10 on the realistic Dev exam by at least 5% relative over zero-shot, with a paired-bootstrap CI above
  zero. The gain on the easy view is expected to be larger than on the realistic view, and `seen_share@10`
  is expected to be higher after fine-tuning (preference for products seen in training). A gain below 2%
  or a CI containing zero is first investigated (label noise, recipe), not read as "fine-tuning does not help".
- Change: base `Qwen/Qwen3-Embedding-0.6B` -> same model + LoRA adapter trained on the sample.
- Setup: data split D001 (fingerprint `67ada3ce3413`); exam = Dev queries vs Dev products (easy) and
  Dev + 30k Train distractors (realistic); recipe in `configs/train/screen_5pct.yaml` (LoRA r=16/alpha=32,
  lr 1e-4, batch 32, 1 epoch, max_seq_length 64, in-batch negatives plus hard negatives where present,
  no duplicate query inside a batch); seed 42, single seed (screening only: R11 needs 3 seeds for any
  decision). The benchmark, Test and Test2 are not used.
- Result (single seed 42; exam = 9,896 Dev queries, corpus 33,426 = 7,431 Dev + 25,995 Train distractors,
  exam fingerprint `7835639da2a4`; trained on 12,417 rows from 7,280 queries, 389 steps; paired bootstrap on queries):

  | View | Metric | Zero-shot | LoRA 5% | Delta | Relative | CI95 |
  |---|---|---|---|---|---|---|
  | realistic | nDCG@10 | 0.5188 | 0.5841 | +0.0653 | +12.6% | 0.0598 to 0.0706 |
  | realistic | Recall@10 | 0.6351 | 0.7172 | +0.0821 | +12.9% | 0.0753 to 0.0889 |
  | realistic | MRR@10 | 0.4869 | 0.5465 | +0.0597 | +12.3% | 0.0536 to 0.0653 |
  | realistic | Recall@50 | 0.7576 | 0.8387 | +0.0812 | +10.7% | 0.0752 to 0.0873 |
  | easy | nDCG@10 | 0.6365 | 0.7115 | +0.0750 | +11.8% | 0.0698 to 0.0800 |
  | easy | Recall@10 | 0.7431 | 0.8214 | +0.0784 | +10.5% | 0.0725 to 0.0845 |
  | easy | MRR@10 | 0.6082 | 0.6809 | +0.0727 | +12.0% | 0.0669 to 0.0785 |
  | easy | Recall@50 | 0.8463 | 0.9167 | +0.0704 | +8.3% | 0.0651 to 0.0760 |

  `seen_share@10` (share of top-10 slots taken by Train products; chance level with this corpus is 0.78):
  zero-shot 0.695, fine-tuned 0.677.
- Against the hypothesis:
  - nDCG@10 gain >= 5% relative with CI above zero on the realistic view: met (+12.6%).
  - "Easy-view gain larger than realistic": not decidable as written, because the hypothesis did not say
    absolute or relative. Absolute nDCG@10 gain is larger on easy (+0.0750 vs +0.0653); relative gain is
    slightly smaller (+11.8% vs +12.6%). Reported both; no reading is preferred after the fact.
  - `seen_share@10` higher after fine-tuning: not met (0.695 -> 0.677, slightly lower). Caveat: the share also
    falls when the model gets better, because more Dev products enter the top 10, so this number does not
    isolate a seen-product bias. No sign of such a bias in the metrics themselves (the realistic gain is not
    smaller than the easy gain in relative terms).
- Deviation from the recipe above: the loss was computed with `CachedMultipleNegativesRankingLoss`
  (`loss_mini_batch_size: 16`): same objective and batch of 32, evaluated in chunks of 16. Two earlier
  attempts with the plain loss ran out of GPU memory (15 GB T4) on batches of long texts. Peak GPU memory
  with the chunked loss: 5.59 GiB. The plain-loss result was never obtained, so the two are not compared.
- Limits: one seed (R11 needs 3 for a decision); Dev comes from the same dataset as Train, so the gain
  may be larger than on external data; the near-duplicate (paraphrase) audit between Train and Dev queries
  is not built yet; the relevance labels are binary and incomplete, so only relative changes are meaningful.
- Decision: none yet. This is a screening result, not an adoption. Owner chose to go to tier 2 (E006) next
  and to defer the near-duplicate audit (still open, see Limits).
- Refs: reference recipe from the model card of `prestoai/qwen3-embedding-0.6b-arabic-ecom`

### E006 - Tier-2 confirmation: LoRA on 25% of Train queries, 3 seeds (internal Dev exam)
- Date: 2026-10-17
- Status: first run done (seed 42); seeds 43 and 44 pending (hypothesis written BEFORE the run)
- Hypothesis (thresholds are a-priori guesses, not taken from data): with 5x more data (25% of Train queries)
  the mean realistic nDCG@10 gain over zero-shot is larger than the 5% gain of E005 (+12.6%); a 25% run beats
  the 5% run by at least 3% relative nDCG@10 with a paired-bootstrap CI above zero; the three seeds
  agree: the spread (max minus min) of nDCG@10 across seeds is at most 0.01 absolute. If the gain does not grow
  or the seeds disagree by more than 0.01, we look at saturation, label noise and recipe before concluding
  anything.
- Change: LoRA trained on about 25% of Train queries instead of 5%; everything else as in E005
  (`configs/train/screen_5pct.yaml` with `sample_frac=0.25`, chunked loss of 16, batch 32, 1 epoch).
- Setup: same data split (D001), same exam (fingerprint `7835639da2a4`), same zero-shot baseline run
  `qwen06-base`. Seeds 42, 43, 44; seed 42 uses the same query hash as E005, so its 25% sample contains the
  5% sample (nested). Runs: `qwen06-lora-25pct-s42`, `-s43`, `-s44`. The benchmark, Test and Test2 are not
  used. Tables: `lab.compare("qwen06-base", run)` and `lab.compare("qwen06-lora-5pct-s42", run)`.
- Pre-declaration (written while the first 25% run was still training, before any 25% number was seen):
  the first run `qwen06-lora-25pct-s42` does not save weights, so it cannot be evaluated again later. The
  final candidate is the same recipe re-run with weights saved; R15 forbids reusing the name
  `qwen06-lora-25pct-s42`, so the re-run is named `qwen06-lora-25pct-s42-r2` (name approved by the owner). Only run names
  are used for models: no informal aliases in the log or in the code. The first run is kept as a replicate;
  the 3-seed mean uses the re-run (seed 42), `s43` and `s44`. The pair (first run, re-run) also shows how
  much GPU nondeterminism alone moves the numbers. The 5% vs 25% comparison is made with the first run
  (`lab.compare("qwen06-lora-5pct-s42", "qwen06-lora-25pct-s42")`).
- Known limits before the run: Dev comes from the same dataset as Train; the near-duplicate (paraphrase)
  audit between Train and Dev queries is deferred by the owner; a seed changes both the training and, through
  the query hash, which 25% of queries is used, so the seed spread mixes the two sources.
- Result, first run `qwen06-lora-25pct-s42` (seed 42, 53,923 rows from 35,626 queries, 4.3x the rows of the
  5% run, not 5x; same exam `7835639da2a4`; weights not saved):

  | View | Metric | Zero-shot | 25% | Delta | Relative | CI95 |
  |---|---|---|---|---|---|---|
  | realistic | nDCG@10 | 0.5188 | 0.6166 | +0.0979 | +18.9% | 0.0920 to 0.1040 |
  | realistic | Recall@10 | 0.6351 | 0.7497 | +0.1146 | +18.0% | 0.1076 to 0.1220 |
  | realistic | MRR@10 | 0.4869 | 0.5790 | +0.0921 | +18.9% | 0.0855 to 0.0986 |
  | realistic | Recall@50 | 0.7576 | 0.8713 | +0.1137 | +15.0% | 0.1072 to 0.1206 |
  | easy | nDCG@10 | 0.6365 | 0.7438 | +0.1072 | +16.8% | 0.1017 to 0.1130 |
  | easy | Recall@10 | 0.7431 | 0.8543 | +0.1112 | +15.0% | 0.1049 to 0.1181 |
  | easy | MRR@10 | 0.6082 | 0.7130 | +0.1048 | +17.2% | 0.0984 to 0.1111 |
  | easy | Recall@50 | 0.8463 | 0.9401 | +0.0938 | +11.1% | 0.0881 to 0.0998 |

  25% vs the 5% run (`qwen06-lora-5pct-s42`), realistic view, paired bootstrap:

  | Metric | 5% | 25% | Delta | Relative | CI95 |
  |---|---|---|---|---|---|
  | nDCG@10 | 0.5841 | 0.6166 | +0.0326 | +5.6% | 0.0287 to 0.0366 |
  | Recall@10 | 0.7172 | 0.7497 | +0.0324 | +4.5% | 0.0275 to 0.0377 |
  | MRR@10 | 0.5465 | 0.5790 | +0.0325 | +5.9% | 0.0281 to 0.0371 |
  | Recall@50 | 0.8387 | 0.8713 | +0.0325 | +3.9% | 0.0282 to 0.0372 |
- Against the hypothesis (single seed so far):
  - Gain over zero-shot larger than the 5% gain (+12.6%): met by this run (+18.9%); the hypothesis is about
    the 3-seed mean, so it is not settled yet.
  - 25% beats 5% by at least 3% relative nDCG@10 with CI above zero: met (+5.6%; the lower CI bound, 0.0287,
    is about +4.9% of the 5% score).
  - Seed spread of nDCG@10 at most 0.01: pending (needs the other seeds).
  - Same pattern as E005 between views: the absolute gain is larger on the easy view, the relative gain is
    slightly larger on the realistic view. `seen_share@10`: zero-shot 0.695, 5% run 0.677, 25% run 0.676 (chance level 0.78): it did not rise with more training data.
- Still open: seeds 43 and 44 (and the re-run with weights saved); the near-duplicate audit; the gain was
  measured on Dev, which comes from the same dataset as Train.
- Decision: none yet.

- Incident (2026-10-18, before the re-run): `verify_saved("smoke-save")` failed. The saved model reloaded with
  the LoRA B matrices at zero, so it scored 0.5188 (the zero-shot value) instead of the recorded 0.5600. Cause on
  Kaggle not established (a reproduction on tiny Qwen3 with sentence-transformers 6.1.0, peft 0.21.2 and
  transformers 5.20.1 reloaded the adapter correctly, so it depends on the installed versions). Fix, independent of
  the adapter format: the trained weights are merged into a fresh copy of the base model (`merge_lora_into_fresh`)
  and that plain model is saved and pushed; `model_merged` is recorded in the run record; `verify_saved` remains
  the check. The smoke repo `smoke-save` on the Hub holds the faulty copy and should be deleted. No 25% run has
  been trained with the faulty save.

### D002 - Evaluation policy: which yardstick answers which question (decision, no model result involved)
- Date: 2026-10-17
- Status: decided by the owner
- Decision: Dev chooses among our own models; the internal Test confirms the chosen own model, once; the
  benchmark is the external yardstick for comparing with any model from outside this lab, once per frozen config.
  Test (internal or official) is never used to compare with Presto's model.
- Why: 209,670 official-train rows share a product with the official test and 1,604 share a query (see D001),
  so a model trained on the official train has seen products of any Test drawn from it, while our Train excludes
  them. Such a comparison favours the model that trained on the overlap. The benchmark is a separate source,
  the least biased option available; it is not proven neutral (its overlap with Presto's training data is unknown).
- Mechanism: `src/lab/seal.py` (`freeze`, `open_seal`, append-only ledger in `experiments_sealed/`), R17 in
  `docs/PES.md`. Limits: the guard knows only what is committed to the registry folder; freezing records the
  recipe (config hash, commit), not weights, so a trained adapter still has to be saved before a sealed look.
- Alternatives considered: one look at the benchmark now as a direction check (rejected by the owner: it
  would turn the final exam into a development tool, rule 4b); comparing on internal Test (rejected: biased).


### E007 - External yardstick: our 25% LoRA model vs Presto's published fine-tune on the benchmark
- Date: 2026-10-18 (pre-registered BEFORE any look; nothing below has been run)
- Status: done (single seed; sealed looks taken 2026-10-18)
- Question: where does our model stand against a model from outside this lab, on the same pipeline and the
  same scorer that the other competitors use? (D002: the benchmark compares, it never chooses.)
- Models (one sealed look each, one frozen name each):
  - ours: `qwen06-lora-25pct-s42-r2` (seed 42, 25% of Train queries). Its weights are pushed to the private
    Hub repo and frozen as `qwen06-lora-25pct-s42-r2-hub` with `freeze_external`, which pins the exact Hub
    revision (this name is distinct from any later freeze of the same run for the internal Test);
  - Presto: `prestoai/qwen3-embedding-0.6b-arabic-ecom`, frozen with `freeze_external` (revision pinned if
    the Hub shows one, otherwise recorded as "not pinned").
- Protocol (approved by the owner on 2026-10-18; the same code path for both, `src/lab/sealed_benchmark.py`):
  - queries: ALL judged benchmark queries (29,014), not the 50/50 dev/test halves. The dev half was already
    scored for zero-shot and Presto in E002-E004 (exploratory, no decision taken); no result of ours was seen.
  - text: `level0`, `max_seq_length` 128, left padding, top 50, cutoffs 10/20/50. Our model was trained with
    length 64; this small difference is accepted so that both models see identical conditions.
  - scorer: the benchmark's own `evaluate.py` with `--per-query` (R10); comparison by paired bootstrap on queries
    (`paired_compare`, 2,000 resamples, seed 42) for nDCG@10, Recall@10, MRR@10, Recall@50.
  - rehearsal before the look: the zero-shot base model on 300 queries, run name `rehearsal-*`, no seal, only
    to check the wiring. It is never reported as a result of ours.
  - the seal opens after encoding and searching, right before scoring: a crash while encoding does not burn
    the look; a crash after scoring started does.
- Forecast (my estimate, written before any look; NOT a pass/fail threshold): gain of our model over
  zero-shot between +4% and +12% relative nDCG@10 (about 0.45 to 0.485 if zero-shot stays near 0.43), most
  likely +8% to +10%; Presto +8.9% was measured on the dev half in E003. Reason: our internal gain (+18.9%)
  comes from Dev, which shares its source with Train, so a smaller gain on an outside source is expected.
- How the result will be read (fixed now):
  - if the paired 95% interval of the difference excludes 0, one model is reliably better on this benchmark;
    if it includes 0, the report says "no reliable difference" and nothing more;
  - the benchmark is not used to pick a seed, a checkpoint or a setting. Seeds 43 and 44 get their own looks
    later (different configs); the report gives the mean and the spread of all three, never the best one;
  - one seed only, so the spread of our model is unknown at the time of the first look.
- Known limits: leakage of the benchmark into Presto's training data is unknown; the gated training data
  overlap with benchmark queries is recorded as a diagnostic in each run record (`train_leakage`) and is not
  used to change anything; GPU nondeterminism and the fp16 vs fp32+autocast difference between a model loaded
  by name and our adapter model are not measured here.
- Result (all 29,014 judged queries, 107,041 products, official `evaluate.py`; paired bootstrap on queries,
  2,000 resamples; Delta = ours minus Presto):

  | Metric | Presto fine-tune | `qwen06-lora-25pct-s42-r2` | Delta | Relative | CI95 |
  |---|---|---|---|---|---|
  | nDCG@10 | 0.4697 | 0.4944 | +0.0247 | +5.3% | +0.0220 to +0.0274 |
  | Recall@10 | 0.4081 | 0.4315 | +0.0234 | +5.7% | +0.0205 to +0.0261 |
  | MRR@10 | 0.5807 | 0.6000 | +0.0194 | +3.3% | +0.0157 to +0.0231 |
  | Recall@50 | 0.6239 | 0.6568 | +0.0329 | +5.3% | +0.0298 to +0.0359 |

  Presto's nDCG@10 on the full set (0.4697) is close to its dev-half value in E003 (0.4720), so the pipeline
  reproduces the earlier measurement. The forecast above (+4% to +12% over zero-shot) cannot be checked exactly
  because zero-shot was not scored on the full set under this protocol; against the dev-half zero-shot value
  (0.4333) our 0.4944 would be about +14%, above the forecast range, i.e. the forecast was too low.
- Limits of this result: one training seed (the intervals cover query sampling, not seed variance; seeds 43 and
  44 are still to be looked at); both models are scored on the benchmark queries once, but the benchmark's overlap
  with the training data of either model is unknown (see `train_leakage` in the run records); this is one model per
  side, not a statement about the other competitors, whose scores and pipelines are not known here.
- Decision: none (the benchmark never decides). The result is recorded as a position, not as a choice.


### E008 - Doubling the training data: 50% of Train queries, on the benchmark
- Date: 2026-11-16
- Status: done (single seed; one sealed look, taken 2026-11-16 09:52 UTC)
- Question: how much does doubling the training sample (25% -> 50% of Train queries) move the external
  yardstick, and against Presto's published fine-tune? (D002: the benchmark compares, it never chooses.)
- Model: `qwen06-lora-50pct-s42` (seed 42, 50% of Train queries), Hub repo `elaybe/qwen06-lora-50pct-s42`,
  revision `342c4afd5e996e15704a7f6c1b509e784f5445ed`, frozen as `qwen06-lora-50pct-s42-hub`
  (frozen config hash `f740e85432`). Naming: from this entry on, runs carry the lab name, not the base
  model (`qwen06-lora-<sample>-s<seed>`); the base model lives in the model card. Earlier names are kept
  as they were, because the seal binds a frozen name to the look that was taken under it.
- Protocol: identical to E007 (`src/lab/sealed_benchmark.py`, protocol hash `8c646210d6`): all 29,014
  judged queries, 107,041 products, level0, max_seq_length 128, left padding, top 50, cutoffs 10/20/50,
  scored by the benchmark's own `evaluate.py` with `--per-query`. Run record `bcfdf7a4cc`, git `e975b14`,
  104 s. Taken with the new `run_benchmark` one-call path, which only fills in the bookkeeping (revision
  lookup, run name, dirty-tree check, freeze, export); the computation is the same code as E007.
- Rehearsal before the look: `rehearsal-qwen06-lora-50pct-s42`, 300 queries, unsealed, only to confirm that
  the Hub weights load and are trained (the October failure mode was a silently untrained reload). Its
  numbers are not a result and are not reported.
- Result A (Delta = 50% minus Presto; paired bootstrap on queries, 2,000 resamples, seed 42):

  | Metric | Presto fine-tune | `qwen06-lora-50pct-s42` | Delta | Relative | CI95 |
  |---|---|---|---|---|---|
  | nDCG@10 | 0.4697 | 0.5092 | +0.0395 | +8.4% | +0.0366 to +0.0423 |
  | Recall@10 | 0.4081 | 0.4419 | +0.0338 | +8.3% | +0.0308 to +0.0366 |
  | MRR@10 | 0.5807 | 0.6178 | +0.0372 | +6.4% | +0.0332 to +0.0410 |
  | Recall@50 | 0.6239 | 0.6630 | +0.0390 | +6.3% | +0.0360 to +0.0422 |

- Result B (Delta = 50% minus our own 25% run `qwen06-lora-25pct-s42-r2`, same queries):

  | Metric | 25% | 50% | Delta | Relative | CI95 |
  |---|---|---|---|---|---|
  | nDCG@10 | 0.4944 | 0.5092 | +0.0148 | +3.0% | +0.0127 to +0.0168 |
  | Recall@10 | 0.4315 | 0.4419 | +0.0104 | +2.4% | +0.0083 to +0.0125 |
  | MRR@10 | 0.6000 | 0.6178 | +0.0178 | +3.0% | +0.0149 to +0.0208 |
  | Recall@50 | 0.6568 | 0.6630 | +0.0061 | +0.9% | +0.0040 to +0.0083 |

  Every interval excludes 0, so both differences are reliable at this sample size.
- Reading (diminishing returns): 5% -> 25% gave +5.6% relative nDCG@10 (E006, on Dev); 25% -> 50% gives
  +3.0% here. The gain shrinks as the sample doubles. Recall@50 moves least (+0.9%), i.e. the extra data
  improved ranking, not retrieval: the candidate ceiling stays near 0.66, which bounds any reranker placed
  on top of these candidates. No forecast was pre-registered for this run, so nothing here is scored
  against one; an unregistered estimate of about 0.517 for a 100% run is noted as an estimate only.
- Limits: one training seed (the intervals cover query sampling, not seed variance); 13.6% of the benchmark
  queries also occur in `prestoai/arabic-ecom-data` (3,844 exact, 3,958 after preprocessing, recorded as
  `train_leakage` in the run record), which both models may have trained on, so the comparison with Presto
  is not neutral on that slice; a stratified comparison on the remaining 86.4% has not been run; the model
  was trained at length 64 and scored at 128, as in E007.
- Known defect in the record, not in the result: `git.dirty` is `true` for every sealed look (E007 and this
  one) because `freeze_external` writes into `experiments_sealed/` inside the repo between the clean-tree
  check and the writing of the record. The commit itself (`e975b14`) is correct. Fixed on 2026-11-16 (after
  this look): the git state is now read before anything is written into the repository and passed down to
  the run record, so `dirty` again means "uncommitted code". The `true` in the E007 and E008 records is a
  false alarm and stays as it was recorded.
- Decision: none. The benchmark records a position; it does not pick a model, a seed or a setting.


### E009 - Doubling again: 100% of Train queries, on the benchmark
- Date: 2026-11-18
- Status: done (single seed; one sealed look, taken 2026-11-18 12:40 UTC)
- Question: E008 showed the gain per doubling shrinking. Does the last doubling (50% -> 100% of Train
  queries) still move the external yardstick?
- Model: `qwen06-lora-100pct-s42` (seed 42, all 142,335 Train queries, 211,607 rows), Hub repo
  `elaybe/qwen06-lora-100pct-s42`, revision `ac065460627a7798414175336ae2179aa03b209c`, frozen as
  `qwen06-lora-100pct-s42-hub`. Trained 6,613 steps in about 2 h 50 min on one T4.
- Protocol: identical to E007 and E008 (protocol hash `8c646210d6`): all 29,014 judged queries,
  107,041 products, level0, max_seq_length 128, left padding, top 50, cutoffs 10/20/50, scored by the
  benchmark's own `evaluate.py --per-query`. Run record `078d2b0f85`, git `0023a55`, tree clean (the
  false `dirty: true` of E007/E008 is fixed).
- Result (Delta = 100% minus 50%, paired bootstrap on queries, 2,000 resamples, seed 42):

  | Metric | 50% | 100% | Delta | Relative | CI95 |
  |---|---|---|---|---|---|
  | nDCG@10 | 0.5092 | 0.5090 | -0.0003 | -0.1% | -0.0022 to +0.0018 |
  | Recall@10 | 0.4419 | 0.4423 | +0.0003 | +0.1% | -0.0017 to +0.0024 |
  | MRR@10 | 0.6178 | 0.6179 | +0.0000 | +0.0% | -0.0028 to +0.0030 |
  | Success@10 | 0.7989 | 0.8011 | +0.0022 | +0.3% | -0.0010 to +0.0053 |
  | nDCG@50 | 0.5791 | 0.5794 | +0.0003 | +0.1% | -0.0014 to +0.0021 |
  | Recall@50 | 0.6630 | 0.6659 | +0.0030 | +0.4% | +0.0007 to +0.0052 |

  Five of the six intervals contain 0. Only Recall@50 is distinguishable from no change, by +0.4%.
- Against the forecast: a power-law fit over the earlier points predicted about +0.013 nDCG@10 for
  this doubling (alpha ~ 0.043-0.051, fitted with c = 0). The measured value is -0.0003. The fit was
  wrong, and it was wrong in the optimistic direction, which is what a two-point fit with the floor
  term set to zero does. Recorded here so the next forecast is not trusted more than this one was.
- Also vs the external reference (Delta = 100% minus Presto): nDCG@10 +0.0392 (+8.4%, CI +0.0364 to
  +0.0421), Recall@50 +0.0420 (+6.7%, CI +0.0388 to +0.0451). Essentially the same lead the 50% run
  already had.
- Reading: this recipe is saturated on this data. The dev curve during training said the same thing
  by step 1,500 of 6,613 - from there the gain per 500 steps fell below the curve's own noise - so
  roughly a quarter of the data carried almost all of the learnable signal. Recall@50 moved least
  across every doubling, which is the shape of a retrieval ceiling rather than a ranking problem:
  the candidate set stays near 0.66, and no amount of the same data raises it.
- What this does NOT establish: that the task is saturated. Untested: LoRA capacity (r=16 throughout),
  sequence length (trained at 64, scored at 128), epochs (1), the loss, and any lexical or hybrid
  first stage. The cheapest of these to justify is the length mismatch, which is a known defect
  rather than a speculative improvement.
- Limits: one training seed, so a difference of -0.0003 is far below any plausible seed spread and
  the two runs cannot be separated on this evidence; the 13.6% train/benchmark query overlap of E008
  applies unchanged; the 5% and 25% points of the scaling curve were measured on the internal split
  and the 25%/50%/100% points on the benchmark, so the curve mixes two evaluation sets.
- Decision: none from the benchmark. Recorded as a negative result: more training data of this kind
  is not the lever.

### D003 - Official test becomes Dev; D001 Dev returns to Train; benchmark is the locked final test
- Date: 2026-11-27
- Status: decided and implemented in `src/data/internal_split.py` + `configs/data/internal_split.yaml`
  (Eyeball share and expected fingerprint still open). The D001 layout moved to
  `src/data/internal_split_d001.py` + `configs/data/internal_split_d001.yaml`; D001-era code paths
  (screening, internal lab, CE Rerank 25% script) point there so old results stay reproducible.
- Supersedes: D001 (split layout). D002 still holds.
- Why: competition rules 4a/4b allow the official test split of `prestoai/arabic-ecom-data` (it is training
  data, not benchmark data). The D001 Dev did not resemble the benchmark: 33,426 vs 107,041 products in the
  corpus, mostly 3+ word queries vs mostly 1-2 word queries, 1 positive vs about 6 graded positives per query.
- Decision:
  - All official-train rows go to Train, including the D001 Dev and the rows D001 discarded for sitting on
    one side of the Dev holdout.
  - The whole official test becomes Dev (no test/test2 parts). Dev is evaluated on the full catalog
    (107,041 products) and is split into an Eyeball part and a Blackbox part (seed 42) for error analysis
    (MLY ch. 17-19).
  - The benchmark is the locked final test: it compares, it never chooses (D002).
  - A training-dev set will be carved from the merged Train later (MLY ch. 36-43), in its own decision entry.
- Still enforced: decontamination, so no Dev query or product leaks into Train.
- Refs: D001, D002; competition rules 4a/4b; Machine Learning Yearning ch. 5-6, 17-19, 36-43

### D004 - Corpus of the D003 Dev exam
- Date: 2026-11-27
- Status: decided
- Why: most Dev (official test) products are not in the benchmark catalog, and `product_catalog.csv` belongs to
  the benchmark files (rule 4b), so the Dev cannot be scored on the 107,041-product catalog.
- Decision: Dev corpus = every Dev product + every Train product as distractors (no sampling), which is the
  largest corpus the allowed data gives (expected about 70k products, smaller than the benchmark's 107,041;
  matching the benchmark size is not a goal). Built with `build_dev_exam(frame, n_distractors=all)`.
- First use: `scripts/vast/run_dev_baseline_d003.py` measures Hybrid Fusion on this exam (the new baseline).
- Refs: D003; competition rule 4b

### D005 - Eyeball / Blackbox split of the D003 Dev and the error definition (preliminary)
- Date: 2026-11-27
- Status: decided (preliminary, accepted by the owner to keep moving; revisit after the first review)
- Baseline it is sized from (Hybrid Fusion on the D003 Dev, D004 corpus of 70,609 products, 16,548 queries,
  split fingerprint `62396a650007`, exam fingerprint `6ed3a9dbea34`):
  nDCG@10 0.5650, MRR@10 0.5239, Recall@10 0.7207, Recall@20 0.7844, Recall@50 0.8492.
  For reference on the same exam: qwen06-lora alone nDCG@10 0.6208, Meilisearch alone 0.4137. These system
  rankings are the reverse of the benchmark (E009: qwen06-lora 0.5090; Meilisearch baseline 0.6241), which is
  the Dev/benchmark distribution mismatch measured directly. The Dev is therefore NOT used to choose the
  first stage; Hybrid Fusion stays the first stage.
- Error definition: the first relevant product sits at rank 11..50 of Hybrid Fusion (the part a reranker can
  fix). Queries with no relevant product in the top 50 are a retrieval problem and are out of scope here.
- Size: error rate ~ 0.8492 - 0.7207 = 0.1285, so ~100 errors need ~778 queries; `eyeball_query_frac = 0.05`
  (about 827 queries). Assigned per query by the seeded hash in `src/data/internal_split.py`
  (seed 42, salt 4). The rest of the Dev is the Blackbox: never inspected by eye.
- Review sheet: `scripts/eyeball/build_eyeball_sheet.py` (columns error_category, mislabeled, comments are
  filled by the owner).
- Refs: D003, D004; Machine Learning Yearning ch. 14-19

### D006 - The benchmark replaces the internal Dev for decisions (withdrawn)
- Date: 2026-11-29
- Status: withdrawn by the owner the same day (2026-11-29). The rule stands again: Dev for decisions, the
  benchmark is the final test only. Kept here as a record.
- Context: the D003 Dev and the benchmark disagree. D005 already showed reversed first-stage rankings (qwen06-lora
  vs Meilisearch). EX01 repeated it for the reranker: estimated Dev Recall@10 +0.021 over Hybrid Fusion, benchmark
  -0.036 (29,014 queries).
- Options: (a) keep the Dev for decisions and the benchmark as final test; (b) decide on the benchmark directly.
- Trade-off: (b) measures what the challenge measures; it leaves no untouched final test, so repeated choices on
  the benchmark can overfit it.
- Reason (owner): the competition's data gives no clean test distribution to strengthen a model against; the
  goal is a strong benchmark result, so the "benchmark is final test only" rule is broken on purpose.
- Choice: (b). The internal Dev is no longer used; every experiment is compared with the current best on the
  benchmark. Train stays as it is.
- Refs: D003, D005, EX01

### EX01 - CE Rerank training data: Hybrid Fusion negatives vs Presto data as-is
- Date: 2026-11-28
- Status: done (Arm A, Kaggle T4, 2026-11-28). Arm B dropped by the owner on 2026-11-28 (see Decision).
- Hypothesis (owner): a reranker trained on negatives mined from Hybrid Fusion outputs, cleaned with
  bge-reranker-v2-m3, ranks the correct product higher than one trained on the provided data as-is.
- Change: training data source only. Arm A = Hybrid Fusion top 50, identical texts once per query, negatives the
  teacher scores at or above the positive removed, at most 7 (hardest first). Arm B = the dataset's
  (query, positive, hard negative) rows as-is (one negative per row; rows without a negative give no signal).
  The amount of training signal differs between the arms by design: the owner treats the single negative per
  row as a property of the provided data, so it is part of what is compared.
- Setup: D003 split, the same 5% of Train queries (seeded hash, benchmark queries removed), Qwen3-Reranker-0.6B
  + LoRA, seed 42, `configs/experiments/ex01.yaml`, `scripts/vast/run_ex01.py` on 1x RTX 4090.
  Eval: Dev Blackbox queries whose first relevant product is at Hybrid Fusion rank 11..50 (D005 error), scored
  with Recall@10, nDCG@10, MRR@10; paired bootstrap CI of the difference and exact McNemar on hit@10.
- Owner choices (2026-11-28): 5% of Train (fast experiment), same base model for both arms with bge as the
  filter only, ranks 11..50 only, Vast.ai 4090, Presto data as-is, cap 15 negatives, then cap 7 (2026-11-28, to halve the training time).
- Result (run `ce-rerank-ex01a-5pct-s42`, Kaggle T4, 936 steps, 14,966 groups, 152 min training, final loss
  0.598, no skipped steps). Dev, 1,866 fix queries (Hybrid rank 11..50) and an equal seeded sample of keep queries
  (Hybrid rank 1..10), paired bootstrap 95% CI of the difference:

  | Subset | Metric | Hybrid Fusion | CE Rerank | Diff (95% CI) |
  |---|---|---|---|---|
  | fix | Recall@10 | 0.000 | 0.5398 | +0.540 (0.517, 0.561) |
  | fix | nDCG@10 | 0.000 | 0.3433 | +0.343 (0.326, 0.359) |
  | keep | Recall@10 | 0.9689 | 0.9113 | -0.058 (-0.069, -0.047) |
  | keep | nDCG@10 | 0.7564 | 0.7850 | +0.029 (0.014, 0.043) |
  | keep | MRR@10 | 0.6993 | 0.7515 | +0.052 |

  Weighted full-Dev Recall@10 estimate (fix ~11.9%, keep ~74% of the 16,548 Dev queries; the rest is unchanged):
  ~0.742 vs 0.7207 (+0.021, about +0.010 to +0.032). An estimate, not a full-Dev run.
  Live curve (300 + 300 queries): fix R@10 0.478 / 0.528 / 0.534 / 0.539 / 0.556 / 0.542 at steps 1 / 200 / 400 /
  600 / 800 / 936. Adapter: Kaggle notebook output `ce-rerank-ex01`; the in-run HF upload failed
  (stdout Tee had no `isatty`; fixed), copied by `notebooks/kaggle_ex01_push.ipynb`.
- Benchmark (all 29,014 queries, `notebooks/kaggle_bench_ex01.ipynb`, 2x T4 sharded, 2026-11-29; paired bootstrap 95% CI vs Hybrid Fusion):

  | System | Recall@10 | nDCG@10 | MRR@10 |
  |---|---|---|---|
  | Hybrid Fusion | 0.5189 | 0.6240 | 0.7477 |
  | EX01 rerank alone | 0.4826 (-0.0363, -0.039..-0.033) | 0.5717 | 0.6962 |
  | 25% rerank alone (earlier) | 0.4694 (-0.0495) | 0.5586 | 0.6787 |
  | EX01 fusion w0.5 with Hybrid rank | 0.5250 (+0.0061, +0.005..+0.008) | 0.6191 (-0.0049) | 0.7462 |
  | 25% fusion w0.5 | 0.5196 (+0.0007, n.s.) | 0.6186 | 0.7472 |

  EX01 data beats the earlier 25% reranker data (+0.013 Recall@10 alone, +0.005 in fusion) with 5x fewer queries.
  The reranker alone still loses to Hybrid Fusion on the benchmark although the Dev estimate was positive: Dev and the
  benchmark disagree. Only fusion beats Hybrid on Recall@10, by a small margin, and loses a little nDCG@10.
- Decision: pending (owner).
- Follow-up (owner idea, 2026-11-30): cap identical product names (normalized) at 3 in the top 10, cap fixed in
  advance, one benchmark look, no labels used. Hybrid 0.5189 -> 0.5006 Recall@10 (-0.018, CI -0.019..-0.017);
  EX01 fusion 0.5250 -> 0.5053. 10,945 queries changed. Duplicates are usually all labeled relevant, so the cap
  removes hits. Dropped.
- Fusion weight sweep (owner request, 2026-11-30), EX01 score weight w vs Hybrid rank, on the benchmark itself
  (so the best value is optimistic; chosen on the test): w 0 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 / 0.7 / 1.0 ->
  Recall@10 0.5189 / 0.5210 / 0.5254 / 0.5276 / 0.5275 / 0.5250 / 0.5129 / 0.4821;
  nDCG@10 0.6240 / 0.6296 / 0.6335 / 0.6303 / 0.6252 / 0.6191 / 0.6033 / 0.5713.
  w 0.2 improves both (+0.0065 R@10, +0.0095 nDCG@10); w 0.3 is best on R@10 (+0.0087).
- Decision (owner, 2026-11-28, before any run): drop Arm B. Only 12.5% of Train rows (47,347 of 377,032) carry a
  hard negative and each carries one, so most of the provided data gives no reranker training signal. EX01
  continues with Arm A only, compared against Hybrid Fusion on the same Dev subset (paired bootstrap).

### E010 - Official Meilisearch keyword-only baseline, reproduced on the benchmark
- Date: 2026-11-30
- Hypothesis: none (measurement). Our Meilisearch stage scores nDCG@10 0.600 on the benchmark against the
  published 0.6241; the published scripts default to a hybrid mode (GATE-AraBert, semanticRatio 0.3,
  rankingScoreThreshold 0.59), so the question was what Meilisearch alone gives under the official setup.
- Setup: the benchmark's own `examples/meilisearch/` scripts, unmodified, `--mode keyword` (no embedder; index
  stats show 0 embeddings); raw corpus and raw queries (no preprocessing); index settings
  searchable=[name], filterable=[item_id], everything else Meilisearch defaults; Meilisearch v1.15.2; top 50.
  Entry point: `scripts/bench/run_meili_official_keyword.py`.
- Result (official `evaluate.py`, 29,014 queries): nDCG@10 0.6458, Recall@10 0.5169, MRR@10 0.7706,
  Recall@50 0.7031. Reproduced twice with identical numbers. Scorer check: the saved Hybrid Fusion top 10
  scores nDCG@10 0.6240 with the same scorer, matching the known value.
- Leakage: the run reads only the corpus and the queries; qrels are read only by `evaluate.py`. No training,
  no tuning, no settings chosen from benchmark results.
- Reading: raw Meilisearch beats our tuned Meilisearch (0.600) and Hybrid Fusion (0.624). Recall@10 is about
  the same as Hybrid Fusion (0.517 vs 0.519); the gain is ordering (MRR@10 0.771 vs 0.748). The cause of the drop
  in our setup (preprocessing, searchCutoffMs, or Meilisearch version) is not yet measured.
- Decision: kept as the Meilisearch reference for the benchmark (owner, 2026-11-30). Run file and report are
  not on HF yet (the session token is read-only).

### E011 - Hybrid Fusion with the official keyword-only Meilisearch, on the benchmark
- Date: 2026-11-30
- Change (one): the lexical half of Hybrid Fusion is the E010 Meilisearch (raw text, defaults, v1.15.2) instead
  of the `baseline` settings on level0 text. Dense lists (qwen06-lora-100pct-s42) are the saved ones from the
  bench_all_s42 run, reused unchanged; fusion unchanged (CombSUM alpha 0.5, lexical top 5 kept, depth 50).
- Check: recomputing Hybrid Fusion from the saved raw lists reproduces the saved run exactly (29,014 / 29,014);
  the new lexical lists equal the E010 run exactly (29,014 / 29,014).
- Result (official `evaluate.py`, 29,014 queries):

  | System | nDCG@10 | Recall@10 | MRR@10 | Recall@50 |
  |---|---|---|---|---|
  | Hybrid Fusion (old Meilisearch) | 0.6240 | 0.5189 | 0.7477 | - |
  | Meilisearch alone (E010) | 0.6458 | 0.5169 | 0.7706 | 0.7031 |
  | Hybrid Fusion (new Meilisearch) | 0.6485 | 0.5282 | 0.7742 | 0.7372 |

- Entry point: `scripts/bench/run_hybrid_fusion_official_meili.py`. Benchmark is the final test; this was not
  decided on Dev. Decision: pending (owner).
- Alpha sweep (asked by the owner, 2026-11-30; on the benchmark, so it describes rather than tunes;
  lexical top 5 kept throughout; alpha = dense weight):

  | alpha | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | nDCG@10 | 0.6459 | 0.6466 | 0.6467 | 0.6468 | 0.6474 | **0.6485** | 0.6472 | 0.6453 | 0.6432 | 0.6415 | 0.6397 |
  | Recall@10 | 0.5163 | 0.5237 | 0.5248 | 0.5256 | 0.5269 | **0.5282** | 0.5258 | 0.5224 | 0.5186 | 0.5155 | 0.5122 |
  | MRR@10 | 0.7711 | 0.7721 | 0.7722 | 0.7724 | 0.7729 | 0.7742 | 0.7744 | 0.7742 | 0.7740 | 0.7738 | 0.7736 |
  | Recall@50 | 0.7263 | 0.7378 | 0.7378 | 0.7376 | 0.7372 | 0.7372 | 0.7379 | 0.7366 | 0.7337 | 0.7262 | 0.6991 |

  The current alpha 0.5 is already the best on nDCG@10 and Recall@10; the curve is flat (0.640-0.649).

### E012 - EX01 reranker fused with Hybrid Fusion on the official Meilisearch, on the benchmark
- Date: 2026-11-30
- Change (one): candidates are the E011 Hybrid Fusion top 50; EX01 (ce-rerank-ex01a-5pct-s42) scores fused with the
  hybrid rank (min-max reranker score, linear rank score). Saved EX01 scores reused; 183,047 new pairs scored on
  Kaggle T4 x2 (28 min). Entry point: `scripts/bench/run_ex01_fusion_official_meili.py`.
- Result (official `evaluate.py`, 29,014 queries; weights describe, they do not tune):

  | EX01 weight | nDCG@10 | Recall@10 | MRR@10 |
  |---|---|---|---|
  | 0.0 | 0.6485 | 0.5282 | 0.7742 |
  | 0.1 | 0.6504 | 0.5299 | 0.7809 |
  | 0.2 | 0.6498 | 0.5325 | 0.7850 |
  | 0.3 | 0.6436 | 0.5339 | 0.7757 |
  | 0.5 | 0.6293 | 0.5316 | 0.7552 |

- Reading: w=0 reproduces E011. EX01 adds at most +0.002 nDCG@10; higher weights raise Recall@10 but lower nDCG@10.
- Decision: pending (owner).

### E013 - EX01 reranker on Hybrid Fusion's top 10 only, on the benchmark
- Date: 2026-12-01
- Change (one): rerank depth 10 instead of 50; ranks 11-50 keep the Hybrid Fusion order. Same candidates and saved
  EX01 scores as E012 (no GPU). Entry point: `scripts/bench/run_ex01_rerank_top10.py`, config
  `configs/bench/ex01-rerank-top10.yaml`, Kaggle notebook e013-ex01-rerank-top10 (CPU, ~1 min).
- Result (official `evaluate.py`, 29,014 queries; weights describe, they do not tune):

  | EX01 weight (inside top 10) | nDCG@10 | Recall@10 | MRR@10 |
  |---|---|---|---|
  | 0.0 (Hybrid Fusion) | 0.6485 | 0.5282 | 0.7742 |
  | 0.1 | 0.6486 | 0.5282 | 0.7750 |
  | 0.2 | 0.6480 | 0.5282 | 0.7768 |
  | 0.3 | 0.6470 | 0.5282 | 0.7790 |
  | 0.5 | 0.6413 | 0.5282 | 0.7745 |
  | 1.0 (pure rerank) | 0.6129 | 0.5282 | 0.7296 |

- Reading: Recall@10 cannot change (same set). Reordering inside the top 10 does not raise nDCG@10; pure reranker
  order loses 0.036. The small E012 gain (0.6504) came from items pulled in from ranks 11-50, not from reordering.
- Decision: pending (owner).

### E014 - EX01 reranker fused with the Meilisearch score over Hybrid Fusion's top 50, on the benchmark
- Date: 2026-12-01
- Change (one): in E012's fusion, the hybrid rank is replaced by the Meilisearch ranking score of each candidate
  (official keyword setup, filter on the candidate ids; 1,019,646 of 1,450,700 candidates matched, the rest get 0).
  Fused = w * minmax(EX01) + (1 - w) * minmax(Meilisearch). Entry point `scripts/bench/run_ex01_meili_fusion.py`,
  config `configs/bench/ex01-meili-fusion.yaml`, Kaggle CPU ~4 min. Weights describe, they do not tune.

  | EX01 weight | nDCG@10 | Recall@10 | MRR@10 |
  |---|---|---|---|
  | 0.0 (Meilisearch order of the 50) | 0.6457 | 0.5210 | 0.7716 |
  | 0.1 | 0.6155 | 0.5085 | 0.7370 |
  | 0.2 | 0.6127 | 0.5086 | 0.7338 |
  | 0.3 | 0.6104 | 0.5085 | 0.7316 |
  | 0.5 | 0.6064 | 0.5108 | 0.7256 |
  | 0.7 | 0.6072 | 0.5112 | 0.7316 |
  | 1.0 (EX01 only) | 0.5743 | 0.4842 | 0.6988 |

- Reading: every weight is below Hybrid Fusion (0.6485) and E012 (0.6504). Meilisearch scores bunch near the top, so
  after min-max a small reranker weight already reorders most lists. The hybrid rank (E012) remains the better partner.
- Decision: pending (owner).

### E015 - Hybrid Fusion top 5 kept, EX01 reranks ranks 6-50, on the benchmark
- Date: 2026-12-01
- Change (one): as E012, but the Hybrid Fusion top 5 is frozen; fusion (min-max EX01 + linear hybrid rank) only
  reorders ranks 6-50. Entry point `scripts/bench/run_ex01_freeze_top5.py`, config `configs/bench/ex01-freeze-top5.yaml`.
  Kaggle CPU ~1 min. Weights describe, they do not tune.

  | EX01 weight (ranks 6-50) | nDCG@10 | Recall@10 | MRR@10 |
  |---|---|---|---|
  | 0.0 (Hybrid Fusion) | 0.6485 | 0.5282 | 0.7742 |
  | 0.1 | 0.6492 | 0.5299 | 0.7746 |
  | 0.2 | 0.6501 | 0.5318 | 0.7749 |
  | 0.3 | 0.6503 | 0.5326 | 0.7751 |
  | 0.5 | 0.6501 | 0.5313 | 0.7755 |
  | 0.7 | 0.6484 | 0.5277 | 0.7754 |
  | 1.0 | 0.6444 | 0.5186 | 0.7749 |

- Reading: same best nDCG@10 as E012 (0.6503 vs 0.6504) with slightly higher Recall@10 (0.5326 vs 0.5299), and a
  flat, stable curve from 0.2 to 0.5. Gain over Hybrid Fusion stays small (+0.002 nDCG@10, +0.004 Recall@10).
- Decision: pending (owner).

### EX02 - Query cleaning (filler words, spelling) on the official Meilisearch and Hybrid Fusion
- Date: 2026-12-01
- Hypothesis: about 20% of query tokens appear in no product name (filler words such as للدار, أبي, عطيني, and
  spellings such as نساييه/نسائية); removing or mapping them helps the lexical search.
- Changes, measured one at a time on the E010 Meilisearch (official keyword setup, v1.15.2):
  1. spelling: an out-of-catalog query token is replaced by its most frequent catalog form with the same letters
     after normalizing أ/إ/آ, ة/ه, ى/ي, ئ/ي, ؤ/و (2,875 queries changed);
  2. filler words: the words in `configs/bench/filler_words.txt` are removed; a query made only of filler words
     is kept (4,919 queries changed, 17%). The list was written from frequent out-of-catalog query tokens; qrels
     were not used.
- Result (official `evaluate.py`, 29,014 queries; benchmark, so this describes, it does not confirm on Dev):

  | System | nDCG@10 | Recall@10 | MRR@10 | Recall@50 |
  |---|---|---|---|---|
  | Meilisearch, original queries (E010) | 0.6458 | 0.5169 | 0.7706 | 0.7031 |
  | Meilisearch, spelling | 0.6458 | 0.5169 | 0.7706 | 0.7031 |
  | Meilisearch, filler removed | 0.6729 | 0.5421 | 0.8018 | 0.7393 |
  | Meilisearch, both | 0.6729 | 0.5421 | 0.8018 | 0.7393 |
  | qwen06-lora alone, original | 0.5090 | 0.4423 | 0.6179 | 0.6659 |
  | qwen06-lora alone, filler removed | 0.5140 | 0.4479 | 0.6241 | 0.6764 |
  | Hybrid Fusion, both original (E011) | 0.6485 | 0.5283 | 0.7742 | 0.7371 |
  | Hybrid Fusion, dense cleaned only | 0.6493 | 0.5298 | 0.7748 | 0.7421 |
  | Hybrid Fusion, Meilisearch cleaned only | 0.6709 | 0.5459 | 0.8027 | 0.7580 |
  | Hybrid Fusion, both cleaned | 0.6711 | 0.5466 | 0.8029 | 0.7601 |

- Reading: spelling mapping changes nothing (Meilisearch already normalizes these letters). Filler removal gives
  +0.027 nDCG@10 to Meilisearch and +0.005 to qwen06-lora. In Hybrid Fusion nearly all of the gain comes from the
  lexical side: the dense gain shrinks to +0.0002 nDCG@10 because the lexical top 5 is kept and Meilisearch is
  much stronger than qwen06-lora on the benchmark.
- Check: the recomputed original-query dense lists give the same Hybrid Fusion scores as the saved ones (0.6485).
- Entry points: `scripts/bench/run_dense_cleaned_queries.py` (Kaggle T4, dense lists pushed to
  `bench_dense_cleaned/` on the cache repo); Meilisearch runs and fusion on CPU with the official scripts.
- Decision: logged at the owner's request (2026-12-01); EX01 fusion on the cleaned Hybrid Fusion follows.
