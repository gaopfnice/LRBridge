# LRBridge

**Ligand–receptor prediction from protein sequences and interaction graphs**

[Research notebook](LRBridge.ipynb) · [Benchmark tables](output/published/main_model/) · [CRC experiments](case_study.py) · [Figures](plot.py) · [中文说明](README_CN.md)

![LRBridge architecture and study design](input/workflow.png)

LRBridge integrates whole-protein and segment representations with a relational graph encoder. Two classifiers produce logits. Inner validation determines their contribution to the final interaction score.

## Reproduce the tables

Use Python 3.11 or 3.12 in the repository root. Open the notebook and run all cells.

```bash
python -m pip install -r requirements.txt
jupyter lab LRBridge.ipynb
```

The default archive review reads all four raw datasets, checks frozen split hashes and test counts, and summarizes the study's original fold metrics. Each dot represents the mean of five folds in one repeat. Horizontal lines show means across 20 repeats.

![Cross-validation](output/figures/review/performance.png)

## Train and rank

Install the model dependencies with `python -m pip install -e ".[plm,dev]"` in a CUDA environment with ESM3-open access. Authenticate with the model host outside the repository. Set `TRAIN = True` in the first code cell. Run from the top. The default configuration runs four separate models, 20 repeats of fivefold CV per dataset and ten independent discovery fits per dataset. Features are cached under output/features. Delete or relocate the generated cache before changing encoder settings. Fold checkpoints and prediction tables go to output/runs and output/predictions. Use `python -m pytest` for the model tests in the full environment.

## Colorectal cancer

```bash
python case_study.py
python plot.py
```

The tissue analysis uses frozen study inputs in both modes. Candidate scores are uncalibrated. The six-resource comparison deduplicates directional matches. A separate seven-resource exclusion and P3/P4 expression screen defined the archived 71 pairs. Independent expression replication and positive spatial contrasts in at least two sections jointly prioritize seven directions.

![Paired and spatial evidence](output/figures/review/tissue_evidence.png)

| Path | Contents |
|---|---|
| input/raw, input/splits | D1–D4 and original train, validation and test assignments |
| configs | Dataset mapping and training hyperparameters |
| modules/crlm_lr | Preprocessing, representations, graphs, neural networks, training and discovery |
| modules/case_sources | Selected original study implementations for methodological reference. Historical execution paths and external dependencies require the original study environment |
| input/case_study | Processed study tables, resource provenance and five predicted structures |
| output/published | Original metrics with historical identifiers, ablations, feature comparisons, baselines and generalization |
| output/review | Reconstructed repeat means and sample standard deviations |
| output/case_study | Derived tissue, binding and structural analyses |
| output/figures | PDF, SVG and PNG exports |

The release starts downstream of raw single-cell processing, third-party communication inference, spatial convolution and Boltz-2 inference. It contains study tables for these stages. New rankings require fresh molecular eligibility checks and tissue preprocessing before they can define a new cohort. See [resource provenance](input/case_study/supplement_4.tsv) and [the analysis guide](README_CN.md).
