# FraudSquad – Amazon

Detection of synthetic product reviews using TF-IDF
and logistic regression.

## Notebooks

| Notebook | Description |
|---|---|
| [01_data_explore](01_data_explore.ipynb) | Dataset exploration |
| [02_artifact_analysis](02_artifact_analysis.ipynb) | Dataset artifact analysis |
| [03_split_baseline](03_split_baseline.ipynb) | Data splitting and baseline classification |
| [04_generalization](04_generalization.ipynb) | Generalization to unseen generators |
| [05_ablation](05_ablation.ipynb) | Ablation and review length analysis |
| [06_error_analysis](06_error_analysis.ipynb) | Feature and error analysis |

## Utility modules

- `config.py` – experiment configuration
- `data_utils.py` – data loading, cleaning, splitting and normalization
- `model_utils.py` – model training and evaluation

## Dataset

| Review source | Original count | After cleaning |
|---|---:|---:|
| Real reviews | 86,758 | 55,567 |
| Llama 3 8B | 2,489 | 2,489 |
| Qwen 72B | 2,495 | 2,495 |
| Qwen DSR1 | 2,500 | 2,500 |

## Methodology

- Only five-star real reviews are retained.
- Duplicate real reviews and reviews without textual content are removed.
- Product-level train/validation/test split (approximately 70/15/15).
- Random seeds: 42, 43 and 44.
- Review text is used as the only model input.
- Word TF-IDF: unigrams and bigrams.
- Character TF-IDF: 3–5-grams (char_wb).
- Logistic regression with balanced class weights.
- Fixed classification threshold of 0.5 for the baseline.
- Validation-based F1 threshold selection for generalization and ablation.
- Recall at 1% FPR is calculated from the test ROC curve.
- AP denotes Average Precision.

## Baseline classification

F1 scores for seed 42 with a fixed threshold of 0.5.

| Train / Test | Llama 3 8B | Qwen 72B | Qwen DSR1 |
|---|---:|---:|---:|
| Llama 3 8B | 0.969 | 0.839 | 0.911 |
| Qwen 72B | 0.892 | 0.950 | 0.902 |
| Qwen DSR1 | 0.689 | 0.564 | 0.948 |

## Generalization

Leave-one-generator-out (LOGO) results, averaged
over three seeds.

| Held-out generator | AP | Recall at 1% FPR | F1 |
|---|---:|---:|---:|
| Llama 3 8B | 0.956 | 0.945 | 0.888 |
| Qwen 72B | 0.925 | 0.896 | 0.818 |
| Qwen DSR1 | 0.978 | 0.976 | 0.932 |
| Mean | 0.953 | 0.939 | 0.879 |

## Ablation

Results averaged over three held-out generators
and three seeds.

| Configuration | AP | F1 | Recall at 1% FPR |
|---|---:|---:|---:|
| Word raw | 0.953 | 0.879 | 0.939 |
| Word normalized | 0.948 | 0.872 | 0.930 |
| Word length-filtered | 0.981 | 0.922 | 0.934 |
| Word normalized + length-filtered | 0.980 | 0.918 | 0.924 |
| Character raw | 0.948 | 0.869 | 0.923 |
| Character normalized | 0.951 | 0.877 | 0.929 |
| Character length-filtered | 0.975 | 0.910 | 0.912 |
| Character normalized + length-filtered | 0.979 | 0.919 | 0.926 |

Length boundaries are determined exclusively from
synthetic training reviews of the known generators.

### Length-only classification

Decision tree using review word count as the only feature.

| Configuration | Mean ROC-AUC |
|---|---:|
| Without length filtering | 0.885 |
| With length filtering | 0.673 |

## Key findings

- High classification performance on known generators.
- Substantial differences in cross-generator generalization.
- Improved average generalization when training on two generators.
- High classification performance retained after normalization
  and length filtering.
- No consistent improvement from character n-grams over word n-grams.
- Residual classification signal in review length.
- Evidence of formatting, stylistic and potential topic-related
  dataset artifacts.

## Limitations

- Experiments are restricted to five-star reviews and three generators.
- Length filtering changes class prevalence and the composition
  of evaluation sets.
- Length filtering does not guarantee identical length distributions.
- Synthetic review prevalence differs between LOGO validation
  and individual test sets.
- No exact raw text overlap was detected between dataset splits.
- After normalization, minor text overlap was detected
  (up to eight unique texts between training and test sets).
- Recall at 1% FPR does not represent performance at
  a predetermined classification threshold.
- Additional dataset-specific artifacts cannot be ruled out.

## Results

- [Baseline classification](../../results/fraudsquad_baseline_tfidf_lr.csv)
- [Generalization](../../results/fraudsquad_generalization.csv)
- [Ablation](../../results/fraudsquad_ablation.csv)
- [Length analysis](../../results/fraudsquad_length_analysis.csv)
- [Top features](../../results/fraudsquad_top_features.csv)
- [Classification errors](../../results/fraudsquad_errors.csv)
- [Repeated false positives](../../results/fraudsquad_repeated_fp.csv)
- [Error summary](../../results/fraudsquad_error_summary.csv)