# AllOfUs

Research projects built on the [All of Us Research Program](https://allofus.nih.gov/) Controlled Tier Dataset.

---

## About the All of Us Research Program

The **All of Us Research Program** is an NIH-funded initiative to build one of the most diverse biomedical datasets in history. With over 800,000 enrolled participants across the United States, it combines electronic health records, Fitbit wearable data, survey responses covering lifestyle and social determinants of health, physical measurements, and whole genome sequencing — all within a single longitudinal dataset following the OMOP Common Data Model.

### Access Tiers

Access to All of Us data is tiered and requires formal approval:

| Tier | Description |
|---|---|
| **Registered Tier** | Aggregate, de-identified summary statistics. Available to approved researchers after completing required training modules and signing a data use agreement. |
| **Controlled Tier** | Individual-level, pseudonymized records across all data domains (EHR, wearables, genomics, surveys). Requires additional vetting, institutional oversight, and a signed Controlled Tier data use agreement. |

All work presented in this repository uses the **Controlled Tier**.

### Data Privacy and Restrictions

All of Us applies multiple layers of privacy protection to the Controlled Tier:

- **Pseudonymization**: Direct identifiers (name, address, contact information) are removed. Each participant is assigned an anonymous `person_id`.
- **Geographic generalization**: Location data is coarsened to protect re-identification.
- **Date shifting**: Event dates are shifted by a random, participant-specific offset to prevent reconstruction of timelines.
- **Small-count suppression**: Aggregate statistics involving fewer than 20 participants are suppressed.

All analysis must be performed within the **All of Us Researcher Workbench** — a secure, access-controlled Google Cloud environment. Data cannot be downloaded or exported outside the workbench. Manuscripts and presentations derived from these analyses are subject to pre-publication review by the All of Us Resource Access Board.

---

## Projects

| Project | Description |
|---|---|
| [clustercorrelateconquer/](#clustercorrelateconquer) | Unsupervised ML analysis of opioid-use survey response patterns |
| [multimodal-sud-prediction/](#multimodal-sud-prediction) | Multimodal transformer classifier for opioid use disorder predisposition |

---

## clustercorrelateconquer

**Cluster, Correlate, Conquer: Machine Learning Approaches to Substance Use Risk**
*Peter Simko, Jane Yi*

### Overview

This project identifies psychosocial and health-related response patterns among All of Us participants who reported street opioid use versus those who reported no use. Free-text survey question–answer (Q-A) pairs are cleaned, embedded with a sentence transformer, clustered in high-dimensional space, and visualized to expose latent structure and case–control differences.

### Methods Summary

| Step | Approach |
|---|---|
| Cohort | Cases: once-or-twice / monthly / weekly / daily street opioid use (`answer_concept_id` ∈ {1585694–1585697}). Controls: never use (`answer_concept_id` = 1585693). |
| Preprocessing | Remove junk responses (Skip, Don't Know, Prefer Not to Answer). Strip question text embedded in answer strings via regex + sequence matching. |
| Embedding | Separate question and answer encoding with `all-mpnet-base-v2` (768-D each); concatenate with equal weights (α=β=1.0) → 1536-D vectors. |
| Dimensionality reduction | PCA to 50 dimensions (randomized SVD), then supervised UMAP to 3-D for visualization (HDBSCAN labels as `y`). |
| Clustering | HDBSCAN (`min_cluster_size=100`, `min_samples=10`) in 50-D PCA space. |
| Analysis | Per-cluster centroid labeling, case/control composition, and separation scoring (cosine distance between case and control centroids, normalized by within-cluster spread). |

### Key Results

- 37,464 cleaned Q-A pairs across 343 case participants and 221 control participants, spanning all 8 All of Us survey domains.
- ~150 clusters identified; clusters with the strongest case–control separation corresponded to **living situation** (cluster 114), **daily practical support / chores** (cluster 149), and **insurance access** (cluster 15).
- Social determinants (housing instability, support systems) were more discriminative than many clinical items.

### Execution Environment

The All of Us Researcher Workbench enforces Jupyter-based execution: researchers interact exclusively through JupyterLab, and all BigQuery credentials and environment variables (including `WORKSPACE_CDR`) are injected automatically by the platform. Direct terminal or script-based execution is not supported. Accordingly, `run_pipeline.ipynb` is the primary entry point for this project. The pipeline logic is factored into a set of importable `.py` modules — keeping the notebook thin and readable — but execution always starts in Jupyter.

### File Structure

```
clustercorrelateconquer/
├── run_pipeline.ipynb  # Primary entry point: step-by-step orchestration notebook
├── config.py           # Tunable constants (model, PCA/HDBSCAN/UMAP params, paths)
├── queries.py          # BigQuery SQL builders for case and control cohorts
├── preprocessing.py    # Answer cleaning and normalization logic
├── embedding.py        # Sentence encoding, weighted concatenation, artifact save/load
├── clustering.py       # PCA reduction, HDBSCAN clustering, UMAP 3-D projection
├── analysis.py         # Cluster labeling, separation scoring, cohort breakdown tables
├── visualization.py    # Plotly figures and styled Pandas HTML tables
└── pipeline.py         # Full pipeline as a single importable function
```

### Dependencies

```
pandas
numpy
scikit-learn
sentence-transformers
hdbscan
umap-learn
plotly
dataframe-image
IPython
```

The install cell at the top of `run_pipeline.ipynb` handles any packages not pre-installed in the Workbench runtime:

```python
!pip install --quiet sentence-transformers hdbscan umap-learn plotly dataframe-image
```

### Usage

Open `run_pipeline.ipynb` in the **All of Us Researcher Workbench** and run cells top-to-bottom. The notebook progresses through eight sections — data loading, preprocessing, embedding, clustering, labeling, visualization, and per-cluster deep dives — with intermediate outputs at each stage.

Pre-computed embeddings are cached as `.parquet` and `.npy` files after the first run. The embedding cell detects the cache automatically; set `force_recompute=True` if you change preprocessing or model parameters.

**Individual pipeline stages** can also be called directly from the module API:

```python
from preprocessing import build_clean_dataframe
from embedding import load_model, encode_questions_and_answers
from clustering import reduce_pca, cluster_hdbscan, embed_umap_3d
from analysis import label_clusters_by_centroid, cluster_case_control_separation
from visualization import plot_umap_3d, plot_separation_scores
```

---

## multimodal-sud-prediction

**Multimodal Transformer Classifier for Opioid Use Disorder Predisposition**
*Jane Yi*

### Overview

This project trains a binary classifier to distinguish participants with opioid use disorder or self-reported opioid misuse (cases) from the broader All of Us cohort (controls), using a rich multimodal feature set spanning EHR records, wearable sensor data, and survey responses. The core model fine-tunes BioBERT with Low-Rank Adaptation (LoRA/PEFT) on serialized clinical text, fused with a numerical MLP encoding wearable and vital signals.

The dataset is severely imbalanced (~14,000 cases against >600,000 controls), reflecting real-world prevalence of opioid use disorder, and the pipeline is designed with this in mind throughout — from weighted sampling to choice of evaluation metrics.

### Case / Control Definition

| Group | Criteria |
|---|---|
| **Case** | EHR condition code for opioid abuse or dependence (OMOP SNOMED descendants of concepts 440069, 40483553, 36713918) **or** survey answer indicating opioid use at least monthly in the past 3 months |
| **Control** | All other cohort participants not meeting either criterion |

### Data Modalities

| Modality | Source | Features Used |
|---|---|---|
| Demographics | `person` table | Age, gender, race, ethnicity, sex at birth |
| Conditions | `condition_occurrence` | Top-12 most frequent diagnoses (text) |
| Medications | `drug_exposure` | Top-12 most frequent drugs (text) |
| Surveys | `T_ENT_surveyOccurrence` | Up to 25 Q/A pairs per participant (text) |
| BMI | `T_ENT_bmi` | Mean, std, min, max across visits |
| Blood pressure | `T_ENT_bloodPressure` | Systolic / diastolic summary stats |
| Heart rate | `T_ENT_heartRateLevel`, `heart_rate_summary` | Daily avg HR, per-zone time and calorie stats |
| Activity | `activity_summary` | Steps, calories, active and sedentary minutes |
| Sleep | `sleep_daily_summary` | Minutes asleep, deep, REM, and awake |

### Architecture

```
Text input (serialized clinical + survey text)
    └── BioBERT [LoRA fine-tuned] → [CLS] embedding (768-d)

Numerical input (wearable / vital summary stats, ~30 features)
    └── MLP encoder → numerical embedding (128-d)

[CLS embedding ‖ numerical embedding] (896-d)
    └── Fusion classifier → binary logits (case / control)
```

**LoRA configuration:** rank=16, α=32, dropout=0.1, target modules: `query`, `value`. Fewer than 0.5 M parameters are trained in the text tower; the rest of BioBERT remains frozen.

**Imbalance handling:** `WeightedRandomSampler` draws balanced batches at training time; a soft class weight is applied to the cross-entropy loss as a secondary correction.

**Evaluation metrics:** AUC-ROC and AUPR (area under precision-recall curve). AUPR is the primary metric given that the positive class is rare — it is sensitive to false positives in a way that AUC-ROC is not.

### File Structure

```
multimodal-sud-prediction/
└── sud-data-bucket/
    ├── AllofUsControlledTierDatasetv8_Substance_Use_Predisposition_v1_*_Jupyter.ipynb
    │                           # AoU Workbench-generated cohort query notebook
    └── multimodal_sud_classifier.ipynb
                                # Full ML pipeline: labels → features → model → evaluation
```

### Dependencies

```
pandas
pandas-gbq
torch
transformers
peft
scikit-learn
tqdm
matplotlib
```

### Usage

Open `multimodal_sud_classifier.ipynb` in the **All of Us Researcher Workbench**. The notebook is self-contained and runs top-to-bottom. BigQuery authentication is handled automatically by the Workbench environment.

Hyperparameters are collected in a single config cell near the top (model name, LoRA rank, batch size, learning rate, etc.) for easy experimentation.

---

*Each project runs inside the All of Us Researcher Workbench and requires Controlled Tier access. Data cannot be shared outside the secure environment.*
