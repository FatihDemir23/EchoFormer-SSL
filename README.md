# EchoFormer-SSL

Research implementation accompanying **EchoFormer-SSL: Multiscale Self-Supervised Learning for Label-Efficient Echocardiographic Phenotype Prediction from 12-Lead ECGs**.

This package contains source code for the main Scratch / EchoFormer-SSL / ECG-adapted BYOL comparisons, component ablations, independent pre-training-seed sensitivity analysis, locked-test evaluation, paired patient-clustered bootstrap, and data-integrity checks. It is research software, not a clinically validated screening system.

## Data access and privacy

Obtain **EchoNext v1.1.1** directly from PhysioNet: <https://doi.org/10.13026/7cfw-d091> (<https://physionet.org/content/echonext/1.1.1/>). Access is subject to registration and the dataset's applicable Data Use Agreement. This repository does not redistribute the dataset, patient-level labels, recording identifiers, predictions, split indices, or model checkpoints. Keep all such files in access-controlled local storage. In particular, do not commit the generated CSVs, NPY files, or trained checkpoints. The supplied .gitignore defaults to ignoring generated folders and data files; check staged files before publication.

The original data files are expected in a directory external to this repository:

```text
echonext-data/
  EchoNext_metadata_100k.csv
  EchoNext_train_waveforms.npy
  EchoNext_val_waveforms.npy
  EchoNext_test_waveforms.npy
  EchoNext_no_split_waveforms.npy
  EchoNext_train_tabular_features.npy
  EchoNext_val_tabular_features.npy
  EchoNext_test_tabular_features.npy
  EchoNext_no_split_tabular_features.npy
```

The optional no_split and tabular arrays are needed for the comprehensive data audit, not to train the models. The original waveforms are (N, 1, 2500, 12), ten seconds at 250 Hz. Dataset loaders cast to float32 and transpose to (12, 2500), checking for non-finite values. No additional waveform filtering or amplitude normalization is performed. Preserve official within-split row order; independently verify provenance and alignment before confirming it. Heart-rate checks support, but do not prove, row-level identity. Use the original filenames; on case-sensitive systems, the legacy evaluate_step15.py also expects a local lowercase alias, echonext_metadata_100k.csv, to the same metadata file (no change to its bytes/order). The stage-2 audit expects the uppercase spelling in the layout above.

## Software

Reported environment: Python 3.10.11, PyTorch 2.5.1+cu121 (CUDA 12.1), NumPy 1.23.5, pandas 2.3.3, scikit-learn 1.2.2, Matplotlib 3.7.1. The historical SciPy version was not recorded; the requirements file specifies a proposed compatible range for the alignment-audit dependency. Training used NVIDIA RTX 4090 and, for additional BYOL pre-training, RTX 3080 Ti Laptop GPU. The run scripts select CUDA if available. Full experiments are computationally intensive.

Create a Python 3.10 environment; for example on Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

On Linux/macOS, activate with `source .venv/bin/activate`. For systems without CUDA, install the corresponding compatible PyTorch CPU distribution instead; CPU runs are not the historical GPU runs. Record actual installed versions, hardware and run configurations. Do not infer exact bitwise reproducibility across software, hardware, or GPU kernels.

## Original source map

| Script | Function |
|---|---|
| prepare_patient_split.py | Patient-level internal SSL optimization/monitoring partition |
| pretrain_multiscale.py | Shared model and ECGDataset |
| pretrain_step7.py | Full morphology-aware multiscale SSL pre-training (including the step8_full output configuration) |
| pretrain_byol.py | Encoder-matched ECG-adapted BYOL |
| finetune_step11.py | Shared classifier, loading and training utilities |
| finetune_step13.py | Patient-level label-budget training of Scratch, SSL and BYOL-initialized models |
| pretrain_ablation.py / finetune_ablation.py | Component ablation pre-training / downstream optimization |
| evaluate_step15.py | Validation/test summary of the original Scratch and SSL grid |
| evaluate_ablation_test.py | Locked-test evaluation of each full or ablation downstream checkpoint; writes metrics and private predictions |
| patient_clustered_bootstrap.py / bootstrap_byol_comparison.py | Paired bootstrap comparisons, multiplicity adjustment, input audit and forest plots |
| audit_reviewer2_comment2_stage1.py / audit_reviewer2_comment2_stage2.py | Partition integrity and historical checkpoint/index/prediction checks |
| reproduce.py / summarize_runs.py | Added convenience drivers for the supplied scripts and aggregate table summaries |

The fourteen historical Python files are retained byte-for-byte from the authors' supplied source archive. See SOURCE_MANIFEST.md. Several legacy script names, log messages and defaults originate from pilot stages; the explicit full-run parameters matter. No reimplementation of the historical objectives is substituted.

## Experiment protocol

- Official train / validation / test: 72,475 / 4,626 / 5,442 ECG recordings. Exclude no_split from training and evaluation. Train partition has 26,218 unique patients. SSL uses only the official train waveform files, split internally at the patient level (5% monitoring patients, split seed 42; observed 68,878 optimization and 3,597 monitoring ECGs, from 24,907 and 1,311 patients, respectively). Training and internal monitoring loaders for the full SSL script use drop_last=True, so a final incomplete minibatch is dropped. Checkpoint selection depends on monitoring reconstruction, not official validation/test labels.
- Full model: temporal patches 25/50/100, 175 tokens, 256-dimensional embeddings, six Transformer layers, eight attention heads, FFN width 1024, dropout .1, mask .5, morphology strength .5. Project pooled visible tokens to 128 dimensions and normalize. Total loss = reconstruction + 0.1 * (alignment + 0.1 * variance); variance target 1, epsilon 1e-4, population variance, zero variance loss for a singleton batch.
- Full SSL: AdamW, LR 1e-4, weight decay .01, batch 16, up to 100 epochs, full epoch (max-steps-per-epoch 0, val-steps 0), ReduceLROnPlateau factor .5 / patience 3, global norm clipping 1, early stopping patience 10. Primary seed 42; observed best epoch 98 (monitoring reconstruction ~0.072792). Checkpoints for additional seeds 123 and 2026 were selected using the same monitoring rule (observed epochs 100 and 96). Do not force those epoch numbers on a new run.
- BYOL: same train/monitor indices and multiscale encoder, two ECG views (crop min .5, time-out max .5), EMA base .996, hidden dimension 512, projection dimension 128. Pre-training seed 42, batch 16, LR 1e-4, max 100 epochs, patience 10, select minimum internal monitoring objective (observed epoch 1, stopped at 11); objective and realized compute differ from reconstruction-based SSL. A single BYOL pre-training seed was used.
- Main downstream design: Scratch (random), SSL (pre-trained seed 42) and BYOL (pre-trained seed 42) at 1%, 5%, 10%, 100% budgets with paired downstream/subset seeds 42, 123, 2026 (36 runs). Rarity-aware nested patient subsets; match patient IDs and ECG indices within each budget-seed. AdamW weight decay .01, batch 16, backbone LR 1e-5, head LR 1e-4, two-epoch warm-up, cosine schedule minimum factor .01, clip norm 1; up to 25 epochs, patience 6, select maximum validation mean AP across all 12 targets. AP is reported as AUPRC. Disease macro excludes composite SHD.
- Ablations at 1% with downstream/subset seed 42: full (reuse primary), reconstruction only, no cross-scale alignment, no variance regularization, single scale 50. All pre-trained with seed 42. Single-scale cannot use cross-scale alignment.
- Sensitivity: independently pre-train seeds 123 and 2026, fine-tune at 1%, 10%, 100% with both downstream seed and subset seed fixed at 42; compare to the corresponding primary pre-training seed 42 runs. Sample SD across the three pre-training seeds is separate from the main downstream-seed SD.
- Test set is locked; do not use it to select hyperparameters or checkpoints. The original evaluator's output names replace periods with "p", including the extension (predictionspcsv). The bootstrap scripts support that legacy suffix as well as predictions.csv. BYOL test summaries may use the legacy label "full"; directory name, checkpoint path, subset information and prediction audits distinguish it from EchoFormer-SSL.
- Bootstrap: 5,000 patient-cluster replicates, seed 2026, same resampled patients across matched methods and downstream seeds, averaged per-seed differences; pointwise percentile 95% CIs, centered approximate two-sided p-values, Holm adjustment across four budgets per aggregate endpoint/metric and 12 targets per budget/metric. Conditional on fitted models; not joint pre-training/downstream variability. Rare-target invalid replicates and valid-replicate counts are handled by the supplied analysis scripts.

## Run the experiments

The optional `reproduce.py` driver prints commands **without running them by default**. Add `--execute` after checking the commands. It uses the code directory as its working directory and refuses to overwrite populated output folders. On a fresh copy of the repository, set the path to your own authorized data; below is a Windows CMD example.

```cmd
set "DATA_DIR=D:\echonext"
python reproduce.py --data-dir "%DATA_DIR%" --stage audit1
python reproduce.py --data-dir "%DATA_DIR%" --stage split
```

If the above commands are correct, run each stage individually. The first audit reads the released files, and the split stage requires explicit row-order confirmation after reviewing that audit and the source provenance; do not confirm solely because array lengths match.

```cmd
python reproduce.py --data-dir "%DATA_DIR%" --stage audit1 --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage split --confirm-row-order --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage pretrain --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage main-train --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage ablation-train --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage sensitivity-train --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage validation --execute
```

After the protocol, all model settings and each validation-selected checkpoint have been finalized, run the separate held-out evaluation stages:

```cmd
python reproduce.py --data-dir "%DATA_DIR%" --stage main-test --confirm-final-test --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage ablation-test --confirm-final-test --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage sensitivity-test --confirm-final-test --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage audit2 --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage bootstrap --execute
python reproduce.py --data-dir "%DATA_DIR%" --stage summarize --execute
```

On POSIX shells, use `DATA_DIR=/path/to/authorized/data` and `"$DATA_DIR"` instead of the CMD variable. For a nonstandard metadata filename, pass `--metadata` to stages that accept it; stage2 and the legacy validation evaluator still require the local filenames documented above.

To run an individual command, use the driver's dry-run output rather than executing an entire stage. If you interrupt a stage, preserve existing output folders and run only the missing commands in fresh output directories; for supported pre-training scripts, consult --resume and its safety checks. Do not overwrite or merge independent experiment outputs. Only load your own or otherwise trusted checkpoint files: some legacy loading paths use unrestricted pickle deserialization.

### Outputs (all private unless explicitly reviewed)

| Output | Contents |
|---|---|
| patient_split_step6/ | SSL split indices, counts and private partition metadata |
| checkpoints_step8_full*, checkpoints_byol_seed42, ablation_*_seed42/ | SSL checkpoints and monitoring logs |
| step13_*, ablation_ft_*, independent_ssl_pre* | Fine-tuning best checkpoints, histories and private subset manifests |
| step15_val_evaluation/ | Validation aggregate results for original Scratch/SSL grid |
| bootstrap_predictions/, byol_test/, ablation_test_1pct_seed42/, independent_test/ | Test summaries, per-target metrics and restricted predictions |
| bootstrap_results/, bootstrap_byol_results/ | Aggregate and per-target statistics, input integrity logs, forest plots |
| reviewer2_comment2_audit_stage1/, reviewer2_comment2_audit_stage2/ | Audit counts and provenance diagnostics |
| aggregate_results/ | Aggregate Table 6, Table 9 and Table A2 inputs (seedwise and mean/sample SD, as applicable) |

The Table 7/8 and Appendix A1 quantities come from the two bootstrap outputs. The new aggregate driver reads only each run's summary_metrics.csv, not patient-level labels or predictions. For model variants, use the same selection and evaluation settings. The historical per-target bar figure and architecture graphics were assembled for the manuscript; this source package reproduces the underlying analyses, not the exact vector layouts.

## Verification and limitations

For a lightweight metric check (no dataset required):

```cmd
python patient_clustered_bootstrap.py --self-test
python bootstrap_byol_comparison.py --self-test
python pretrain_step7.py --smoke-test
python pretrain_byol.py --smoke-test
```

The first two tests compare the weighted AUROC and average precision computations with scikit-learn on synthetic inputs. The model smoke tests require installed PyTorch. The supplied source files and additional drivers were reviewed and statically validated; see TEST_REPORT.md for checks actually performed while preparing this package. The packaging process does not certify a new full-data GPU reproduction. The paper's results are retrospective, with single-dataset scope, small rare-target counts, and limited seed coverage. No calibration, clinically validated threshold, external validation, or screening utility is established.

## Citation and code availability

Cite the accompanying EchoFormer-SSL manuscript when published, and the original EchoNext resource and its associated publications as requested by PhysioNet. Dataset DOI: 10.13026/7cfw-d091 (v1.1.1). Repository release/version and the final paper DOI should be recorded by the authors at publication.

The repository must contain research code only. The authors should agree on an appropriate source-code license before public release; no license has been assigned by this packaging step. Do not assume the EchoNext dataset license is a license for the code or for redistribution of the dataset.
