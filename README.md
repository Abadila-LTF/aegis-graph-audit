# Does Graph Structure Improve AI-Generated Text Detection? (Release Package)

Companion release for:

> *Does Graph Structure Improve AI-Generated Text Detection?
> A Controlled Audit with Tuned Baselines.*
> Under revision at the International Journal of Machine Learning and Cybernetics.

This package contains the code and derived results for the revised
manuscript: the detector and baseline implementations, every revision
experiment (`rev_*`), and the per-run / per-item results from which all
tables, confidence intervals, and figures in the paper are computed.

## Layout

| Path | Contents |
|---|---|
| `code/` | Detector training (`train_specialist.py`), frozen-embedding probe (`meanpool_baseline.py`), and all revision experiments: edge ablations and their clustered-bootstrap statistics, per-item scoring from archived checkpoints, paired statistics (bootstrap / DeLong / TOST), probe C-sensitivity, length audit and length-stratified sensitivity, transfer residuals and leave-one-family-out aggregation, MLP/SVM heads, reference-scorer zero-shot evaluation (Modal) and its analysis, tuned fine-tuned RoBERTa (Modal), second embedding family (Modal), GloVe+GCN regime test (Modal), MAGE external replication, operating-point metrics, inference-cost benchmark, DIPPER paraphrase attack |
| `results/` | One JSON per experiment, plus per-item probability files (`rev_per_item/`, `rev_per_item_ablations/`) sufficient to recompute every interval in the paper |
| `configs/` | Generator identifiers and verbatim prompt templates |

## Reproducing the paper's numbers

- Every table value and confidence interval derives from the JSONs in
  `results/`; the scripts that produced them are in `code/` and are
  deterministic given the recorded seeds (42 / 123 / 2024).
- Scripts named `*_modal.py` ran on Modal (GPU); all others run locally.
- `data/rewrites/` contains every generated rewrite (both prompting
  conditions, all generators) keyed by `original_index`; `data/manifests/`
  maps each train/val/test row of every split to its `original_index`
  and label (all rows matched); `data/exclusions/` holds the near-copy
  exclusion lists. The human source abstracts are arXiv texts and are
  not redistributed here; they and the archived model checkpoints are
  available from the authors.

## Statistics conventions

- Clusters = source abstracts (`original_index`); a human text and all
  rewrites derived from it resample together (10,000 resamples, 95% CIs).
- AEGIS scores aggregate three training seeds by mean probability.
- TOST equivalence margin: ±0.005 AUROC, prespecified (paper §4.6).
