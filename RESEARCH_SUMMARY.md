# Auto tagging and labelling of building points

## Research case study

**Period:** 30 December 2024 to 17 April 2025

**Role:** Sole researcher and implementer

**Goal:** Predict meaningful tags for building management system (BMS) points so that, once written to SkySpark records, users can find and group points by those tags.

I was given the source data, the intended output, and the building domain context. I designed and carried out the data cleaning, model experiments, evaluation, and inference workflow. The project produced a trained model and tagged CSV output; a live SkySpark deployment was outside the demonstrated work.

The work progressed from onboarding and SkySpark training in January 2025, through data preparation and repeated model experiments in February and March, to rule and archetype work in April. The timeline overlaps because model training and data refinement continued while the later inference stages were developed.

## Problem and approach

A BMS point name can contain useful clues about equipment, location, measurement, and control purpose, but its tags are not always complete or consistent. A point may need several tags at once. I treated this as **multilabel text classification**: given a point path or name, predict a set of tags rather than one class.

I cleaned exports from multiple sites into a common table with one `bmspoint` text field and binary tag columns. A Citi Tower file was designated for testing. The packaged final training table has **35,073 rows and 74 target-tag headers**; the Citi Tower test table has **8,578 rows**. The intent was to test a different site's naming convention, but the packaged train and test files overlap, so this cannot be presented as a fully unseen-site benchmark.

The model is DistilBERT with a dense classification head of **768 → 1,536 → 74**. It uses a maximum input length of 128 tokens, binary cross-entropy with logits, Adam at `1e-5`, and seven training epochs. In inference, sigmoid scores are thresholded at 0.5. Rules then **add** tags matched from the point path; they do not remove model tags. Finally, an archetype list is matched against the resulting tag set.

## What I tried

| Research thread | What changed | What I learned or carried forward |
| --- | --- | --- |
| Broad tag vocabulary | An early DistilBERT experiment predicted 354 tag columns from 23,375 rows. | The initial scope exposed difficult and infrequent tags. I narrowed the target set and continued testing on Citi Tower data. Its scores are not directly comparable with the later 74-tag evaluation. |
| Point text and data volume | I prepared filtered and unfiltered point-name datasets and tested training sets of roughly 27k, 35k, 36k, 37k, and 42k rows. | The final pipeline used unfiltered point text and a curated 35k-row training set. The archive does not contain a single controlled comparison proving that one text format or dataset size alone caused the final result. |
| Tag vocabulary | Early experiments used 76 tags. I intentionally removed `his` and `point` for the final 74-tag model. | Those two tags appeared on **34,959 of 34,973** rows in one 76-tag training file, so they offered little help in distinguishing point types. They can be handled as SkySpark record metadata rather than learned predictions. |
| Model and training settings | I tested 3, 5, 6, 7, 10, and 15 epoch checkpoints, different batch sizes, dropout variants, and heads including 768 → 76, 768 → 768 → 76, and 768 → 1,536 → 74. | I kept the seven-epoch, 74-tag, 1,536-unit-head checkpoint after considering the Citi Tower results and inspecting predictions on HSBC MiQ. A complete, directly comparable ranking of every checkpoint was not saved. |
| Confidence thresholds and post-processing | I exported predictions at thresholds from about 0.5 to 0.99, examined wrong or missed tags, added path-pattern rules, and matched archetypes by required tags. | Thresholds changed the balance between prediction coverage and confidence. The final workflow uses 0.5 before rule additions; archived higher-threshold screenshots are exploratory diagnostics, not the final model's benchmark. |

## Measurements retained in the archive

The original training run recorded these **Citi Tower evaluation results at epoch 7**, using a 0.5 decision threshold. They are historical aggregate figures transcribed before notebook outputs containing real point names were cleared, not a freshly reproduced benchmark:

| Metric | Saved value |
| --- | ---: |
| Sample-wise tag-set overlap, named `Hamming Score` in the notebook | 0.8953 |
| Hamming loss | 0.00595 |
| Macro precision | 0.3778 |
| Macro recall | 0.3175 |
| Macro F1 | 0.3048 |

The historical notebook's `Hamming Score` function computes the average intersection-over-union of predicted and true tag sets; it is **not** the complement of Hamming loss. Its recorded epoch 5 macro F1 is **0.3178**, higher than epoch 7's **0.3048**. The final checkpoint therefore should not be described as the best checkpoint on *every* recorded metric. My recollection is that I selected it based on the overall quality of correct positive tags across the Citi Tower evaluation and HSBC MiQ predictions, rather than a retained single-number leaderboard.

An earlier 354-tag notebook used an 85/15 row split and saved **0.3094** average tag-set overlap and **0.0444** macro F1 after one epoch. Its labels, split, and training settings differ from the later run, so the figures describe the exploratory result rather than a controlled before-and-after comparison.

Earlier experiment screenshots showed why I kept iterating, but their settings and data differ. At a 0.95 confidence setting, one early 76-tag, five-epoch run reported **5,875 / 8,578** “absolute correct” points (68.5%), while a later roughly 27k-point run reported **6,768 / 8,578** (78.9%). A later 35k-point, five-epoch head variant reported **6,839 / 8,578** (79.7%) at **0.99**. These figures were transcribed from historical screenshots, which are not included in this curated repository. The exact evaluation procedure was not preserved beside them, so they are not an apples-to-apples ranking of the final model.

I also ran the selected workflow on **1,650 HSBC MiQ points**. The saved final CSV has nonempty tags for **1,641** points and at least one matched archetype for **649**. These are output-coverage counts, **not accuracy scores**. I manually reviewed predictions against known tags; I remember unusual or rare tags being harder, but did not retain a quantified manual-review sample or error breakdown for the final run.

## Why the final design

The chosen version combined a narrower, useful tag set; a training corpus drawn from several sites; and an inference stage that could add obvious tags from point-path patterns. This made the result more useful for downstream SkySpark filtering than a bare model prediction. It also preserved the ability to attach a more specific archetype when the final tag combination matched a documented definition.

The final artifact is a **research prototype and export workflow**, not a claim of production deployment. It demonstrates dataset construction, model iteration, rule-based refinement, and a path from CSV predictions to SkySpark marker tags. Live SkySpark write-back has not been verified against an instance.

### Evaluation and reproducibility limits

A review of the packaged CSVs found **4,857 distinct point names present in both** the 35k training file and the Citi Tower test file; **5,057 of 8,578 test rows** have a point name also present in training. This means the saved Citi Tower metrics do not establish performance on a fully unseen site. The packaged training CSV also has formatting problems: most data rows have one fewer field than its 75-column header, leaving `zone` blank in **35,069** rows, and 12 rows have no parsed label values. The test CSV has 30 rows with no parsed labels. The saved training notebook calls a `validation` function not defined in its current cells. A reliable generalization score still requires retraining and evaluation on the corrected split. These findings do not change what was attempted or delivered, but they limit the accuracy claims that can be made from the archived files.

**Post-audit correction:** I rebuilt a valid 74-label dataset from the intact source exports and removed all **5,069 training rows** whose point names occur in the Citi Tower source. The new files contain **30,004 training rows** and **8,578 Citi Tower test rows**, with no point-name overlap. A separate retraining notebook uses those files and includes the missing validation function. The historical model and scores have **not** been replaced by a new trained model or evaluated on this corrected split.

## Evidence used to prepare this account

- `Training the model/Training_ML_Model.ipynb` — historical local notebook with selected model architecture and training settings; excluded from public Git.
- `Training the model/prepare_site_disjoint_data.py` and `Training_ML_Model_site_disjoint.ipynb` — corrected, disjoint data and a retraining notebook.
- `Training the model/Dataset Preparation (sites)/` — per-site preparation and final train/test tables.
- `Inferencing on the model/Inference (Model + IF Statements + Archtype).ipynb` and `data/output/FINAL_RESULT_INFERENCE.csv` — final inference stages and HSBC MiQ output.

The raw experiment checkpoints and screenshots were reviewed while preparing
this account and then removed from the curated portfolio workspace. Site data
and model weights are kept locally and excluded from Git.
