# NSCL-GenreNet

## Overview

NSCL-GenreNet integrates contextual semantic representations, lexical-semantic narrative cues, cross-attention fusion, genre-prototype contrastive learning, and narrative cue consistency optimization for multiclass literary genre classification.

## Files

- `NSCL_GenreNet.py`: training, evaluation, statistical analysis, ablation and visualization implementation.
- `data.csv`: book synopsis dataset, requiring `summary` and `genre` columns.
- `README.md`: installation and execution instructions.

## Environment

Python 3.11, PyTorch 2.2, Transformers 4.40, NumPy 1.26, pandas 2.2, scikit-learn 1.4, SciPy and Matplotlib 3.8. A CUDA-enabled GPU is recommended. The script selects CUDA automatically when available; otherwise it uses CPU. Internet access is required for the initial pretrained model downloads unless models are cached locally.

```bash
pip install torch==2.2.2 transformers==4.40.0 sentencepiece protobuf numpy==1.26.4 pandas==2.2.2 scikit-learn==1.4.2 scipy==1.12.0 matplotlib==3.8.4
```

## Execution

Place the Python script and dataset in the same directory.

Full comparative evaluation:

```bash
python NSCL_GenreNet.py --data data.csv --out results
```

Comparative evaluation with ablation experiments:

```bash
python NSCL_GenreNet.py --data data.csv --out results_ablation --ablation
```

Proposed model only:

```bash
python NSCL_GenreNet.py --data data.csv --models NSCL-GenreNet --out results_proposed
```

Expanded Supplementary Table S1 lexicon configuration:

```bash
python NSCL_GenreNet.py --data data.csv --lexicon expanded --ablation --out results_expanded
```

## Experimental configuration

| Parameter | Setting |
|---|---|
| Development/test partition | Stratified 80:20 |
| Cross-validation | Stratified seven-fold on development data |
| Contextual encoder | DeBERTa-v3 Base |
| Encoder dimension | 768 |
| Cross-attention heads | 12 |
| Maximum sequence length | 512 |
| Narrative cue dimension | 10 |
| Lexical/semantic weights | 0.40 / 0.60 |
| Fusion dimension | 512 |
| Contrastive dimension | 256 |
| Batch size | 16 |
| Proposed model sampling | Four genres, four records per genre per batch |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Dropout | 0.30 |
| Contrastive temperature | 0.07 |
| Classification/contrastive/consistency weights | 1.0 / 0.5 / 0.3 |
| Scheduler | Cosine annealing |
| Maximum epochs | 50 |
| Early stopping patience | 5 |
| Gradient clipping | 1.0 |
| Selection metric | Macro-F1 |
| Random seed | 42 |

Missing records and duplicate normalized synopses are removed before splitting. Lexical scaling is fitted on the training portion of each fold. Semantic cue representations are extracted using a frozen pretrained encoder. Final training uses the complete development partition and the rounded median of the selected cross-validation epochs.

## Comparison models

XLNet, Longformer, RoBERTa, DeBERTa and NSCL-GenreNet.

## Ablation configurations

Narrative cues removed, narrative consistency loss removed, contrastive module removed, contrastive loss removed, fusion removed, and semantic-only representation. Each configuration undergoes seven-fold development evaluation and final held-out evaluation.

## outputs

| Output | Description |
|---|---|
| `configuration.json` | Execution settings, labels and selected lexicons |
| `split_records.csv` | Preprocessed records and development/test membership |
| `class_counts.csv` | Genre distribution |
| `fold_scores.csv`, `fold_summary.csv` | Cross-validation Macro-F1 and descriptive statistics |
| `average_ranks.csv` | Mean fold ranks |
| `corrected_statistics.csv` | Nadeau–Bengio corrected comparisons and Holm-adjusted p-values |
| `classification_and_efficiency.csv` | Held-out metrics, parameter counts, training time, inference latency and peak training GPU allocation |
| `genre_f1.csv`, `minority_performance.csv` | Genre-level F1 and majority/minority comparisons |
| `ablation.csv` | Ablation results when enabled |
| `separability.csv` | Proposed model embedding silhouette score |
| `*_confusion.png`, `*_confidence.png`, `*_reliability.png` | Confusion matrices, confidence histograms and reliability diagrams |
| `genre_tsne.png` | Proposed model embedding visualization |
| Model-specific fold and test directories | Checkpoints, training histories, predictions, metrics and lexical scaling arrays |
| `NSCL-GenreNet/test/cue_contribution.csv` | Normalized cue-masking predictive sensitivity |


y reported manuscript result.
