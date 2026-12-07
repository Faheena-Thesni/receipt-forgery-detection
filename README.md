# Forged receipt detection on *Find it again!*: baselines, localisation and a shortcut

A small study of whether standard document models can detect realistically forged receipts, and whether their explanations point at the forged region.

**Dataset.** *Find it again!* (Martínez Tornés et al., "Receipt Dataset for Document Forgery Detection", ICDAR 2023): 988 scanned receipts from SROIE, 163 of them forged with image-editing software, with bounding boxes of the forged regions. Official split: train 577 / val 193 / test 218 (35 forged in test). The dataset is not included here; the notebooks download it from the authors' site.

## Setup

- Official train/val/test split. Decision threshold chosen on val, all results on test.
- Only ~16% of receipts are forged, so the main metrics are **forged-class PR-AUC** (random ≈ 0.16) and ROC-AUC (random = 0.5). Neural models: 3 seeds, mean ± std.
- Localisation, on the 35 forged test receipts: the **pointing game** (does the most-attributed point fall inside a forged box?) and the **relevance ratio** (share of positive attribution inside forged boxes ÷ share of the page they cover; 1.0 = no better than uniform).
- Data issues found and handled: one receipt appears in both train and val with conflicting labels (removed from train); one forged receipt has no box (kept for classification, excluded from localisation); the annotation format is inconsistent, and "original area" regions mark copy sources rather than forgeries.

## Models

| Notebook | Model |
|---|---|
| `01_whole_page_baselines` | Text: TF-IDF (word + character n-grams) + logistic regression on the transcriptions |
| | Image: ImageNet ResNet-50 fine-tuned on the whole page (896 × 448), Grad-CAM for explanations |
| | Multimodal: LayoutLMv3 fine-tuned on Tesseract OCR words, boxes and the page image; gradient × input for explanations |
| `02_patch_level` | ResNet-18 on 128 × 128 patches at full resolution, labelled forged/clean from the forged-region boxes (box-level weak supervision); receipt score = mean of the top-3 patches |

## Results (test set)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Text, TF-IDF | 0.204 | 0.543 |
| Image, ResNet-50 (whole page) | 0.213 ± 0.032 | 0.483 ± 0.026 |
| LayoutLMv3 | 0.208 ± 0.041 | 0.545 ± 0.066 |
| Patch-level ResNet-18 | 0.175 ± 0.024 | 0.507 ± 0.043 |
| Random | ≈ 0.16 | 0.5 |

All models are at chance level for receipt classification. Their F1 (≈ 0.28) equals the value of flagging every receipt as forged: the thresholds chosen on val end up flagging almost everything (97–99% of test receipts for the patch model).

| Localisation (forged test receipts) | Pointing game | Median relevance ratio | Receipts with ratio > 1 |
|---|---|---|---|
| ResNet-50 Grad-CAM | 0/35 | 0.19 | 26% |
| LayoutLMv3 gradient × input | 0/34 | 0.00 | 29% |
| Patch-level model (3 seeds) | 1/105 | 2.1 | 71% |

## Findings

1. Off-the-shelf document models, fine-tuned on ~94 forged training receipts with one label per page, do not detect these forgeries. This is consistent with the dataset authors' own baselines, which also performed poorly.
2. The patch-level model concentrates its attribution on forged regions about twice as much as a uniform map (Wilcoxon test on the per-receipt ratio, averaged over seeds: p ≈ 0.007), unlike the whole-page models. However, it does not improve receipt classification.
3. The heat maps explain why: the model learned a **shortcut**. It fires on columns of prices and totals in every receipt, forged or not (the highest-scoring test receipts include authentic ones). Most forged boxes in training lie on prices and totals, while clean training patches were sampled at random, mostly from other content. So "dense numeric text" separates the training classes without any forgery traces being learned.

## Next step

Sample clean training patches from the same content as forged ones (untouched prices and totals, located with the OCR boxes), so the model cannot separate classes by content and has to use editing traces. Other directions: colour instead of grayscale, noise-residual inputs, and treating forgery detection as anomaly detection on clean receipts.

## Limitations

The test set has only 35 forged receipts, so all numbers are uncertain (the notebooks report bootstrap confidence intervals). Images are processed in grayscale, and very large scans are reduced to 1,600 px width. OCR quality is poor on some scans (23 receipts gave no words).

## Files

| File | Contents |
|---|---|
| `01_whole_page_baselines.ipynb` | Text, ResNet-50 and LayoutLMv3 baselines, Grad-CAM and gradient × input localisation |
| `02_patch_level.ipynb` | Patch-level model, heat maps and localisation |
| `whole_page_test_results.csv`, `patch_test_results.csv` | Test metrics per model and seed |
| `whole_page_localisation.csv`, `patch_localisation.csv` | Pointing game and relevance ratio per forged test receipt |
| `forgery_stats.png` | Forged regions by entity type and editing technique |
| `gradcam_examples.png` | Grad-CAM of the whole-page ResNet-50 on forged test receipts (green = ground truth) |
| `patch_heatmaps.png` | Patch-model heat maps on forged and authentic test receipts |

## Running

Open the notebooks in Google Colab or Kaggle with a GPU and run all cells. Notebook 1 takes about 1–1.5 hours (OCR is cached after the first run); notebook 2 takes about 30–45 minutes.

The study design and code were developed with AI assistance. I ran all experiments, checked the data and reviewed the results.
