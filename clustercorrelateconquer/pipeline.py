import os

import numpy as np
import pandas as pd

from analysis import (
    cluster_case_control_separation,
    label_clusters_by_centroid,
    label_top_separation_clusters,
    show_cluster_by_cohort,
)
from clustering import cluster_hdbscan, embed_umap_3d, reduce_pca
from config import (
    ARTIFACTS_DIR,
    EMBEDDING_ALPHA,
    EMBEDDING_BETA,
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
    MODEL_NAME,
    OUTPUT_DIR,
    PCA_N_COMPONENTS,
    UMAP_MIN_DIST,
    UMAP_N_EPOCHS,
    UMAP_N_NEIGHBORS,
)
from embedding import (
    artifacts_exist,
    encode_questions_and_answers,
    load_artifacts,
    load_model,
    save_artifacts,
)
from preprocessing import build_clean_dataframe
from queries import never_cohort_query, street_opioids_query
from visualization import (
    plot_case_control_fractions,
    plot_clusters_side_by_side,
    plot_separation_scores,
    plot_umap_3d,
    styled_cluster_cohort_table,
    styled_cluster_summary,
)


def load_survey_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    use_bqstorage = "BIGQUERY_STORAGE_API_ENABLED" in os.environ
    df_ctrl = pd.read_gbq(
        never_cohort_query(),
        dialect="standard",
        use_bqstorage_api=use_bqstorage,
        progress_bar_type="tqdm_notebook",
    )
    df = pd.read_gbq(
        street_opioids_query(),
        dialect="standard",
        use_bqstorage_api=use_bqstorage,
        progress_bar_type="tqdm_notebook",
    )
    print(f"Controls: {df_ctrl.shape}  |  Cases: {df.shape}")
    return df_ctrl, df


def build_embeddings(
    df_cases: pd.DataFrame,
    df_controls: pd.DataFrame,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    if not force_recompute and artifacts_exist(ARTIFACTS_DIR):
        print("Loading pre-computed embeddings from disk...")
        return load_artifacts(ARTIFACTS_DIR)

    model = load_model(MODEL_NAME)
    X2 = encode_questions_and_answers(model, df_cases, EMBEDDING_ALPHA, EMBEDDING_BETA)
    X3 = encode_questions_and_answers(model, df_controls, EMBEDDING_ALPHA, EMBEDDING_BETA)

    df_all = pd.concat(
        [
            df_cases[["person_id", "question", "clean_answer"]].reset_index(drop=True),
            df_controls[["person_id", "question", "clean_answer"]].reset_index(drop=True),
        ],
        axis=0,
        ignore_index=True,
    )

    save_artifacts(df_cases, df_controls, df_all, X2, X3, ARTIFACTS_DIR)
    return df_cases, df_controls, df_all, X2, X3


def run_pipeline() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    # --- Data loading ---
    df_ctrl_raw, df_raw = load_survey_data()

    # --- Preprocessing ---
    df_cases = build_clean_dataframe(df_raw)
    df_controls = build_clean_dataframe(df_ctrl_raw)
    print(
        f"After cleaning — cases: {df_cases.shape}  |  controls: {df_controls.shape}\n"
        f"Unique case IDs: {df_cases['person_id'].nunique()}  |  "
        f"Unique control IDs: {df_controls['person_id'].nunique()}"
    )

    # --- Embeddings ---
    df_cases, df_controls, df_all, X2, X3 = build_embeddings(df_cases, df_controls)
    X_all = np.vstack([X2, X3])
    cohort = np.array(["case"] * len(X2) + ["control"] * len(X3))

    # --- Dimensionality reduction + clustering ---
    X50 = reduce_pca(X_all, n_components=PCA_N_COMPONENTS)
    labels, probs = cluster_hdbscan(X50, HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES)
    X3d = embed_umap_3d(
        X50, labels=labels,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_epochs=UMAP_N_EPOCHS,
    )

    # --- Attach results to df_all ---
    df_all["u1"] = X3d[:, 0]
    df_all["u2"] = X3d[:, 1]
    df_all["u3"] = X3d[:, 2]
    df_all["cluster"] = labels
    df_all["prob"] = probs
    df_all["cohort"] = cohort

    print("\nCluster distribution:")
    print(df_all["cluster"].value_counts().sort_index())

    # --- Analysis ---
    cluster_summary = label_clusters_by_centroid(df_all, X_all, k_exemplars=8, top_clusters=10)
    _fmt = {c: "{:.4f}".format for c in ["case_%", "control_%"]}
    print("\nCluster summary:")
    print(cluster_summary[["cluster", "n_points", "case_%", "control_%", "label"]].to_string(
        index=False, formatters=_fmt,
    ))

    top_sep = cluster_case_control_separation(df_all, X_all, top_n=10)
    _fmt_sep = {c: "{:.4f}".format for c in ["case_%", "control_%", "centroid_dist", "sep_score"]}
    print("\nTop separated clusters:")
    print(top_sep.to_string(index=False, formatters=_fmt_sep))

    top_sep_labeled = label_top_separation_clusters(df_all, X_all, top_n=10, k_exemplars=8)
    print("\nTop separated clusters (labeled):")
    print(top_sep_labeled[[
        "cluster", "n_points", "case_%", "control_%", "centroid_dist", "sep_score", "label",
    ]].to_string(index=False, formatters=_fmt_sep))

    # --- Visualization ---
    plot_umap_3d(df_all, min_cluster_size=300,
                 output_path=f"{OUTPUT_DIR}/clusters_umap3d.png")
    plot_case_control_fractions(top_sep,
                                output_path=f"{OUTPUT_DIR}/frac_sep.png")
    plot_separation_scores(top_sep,
                           output_path=f"{OUTPUT_DIR}/sep_score.png")
    plot_clusters_side_by_side(
        df_all, cluster_ids=[114, 149, 15],
        eye_scale=4.0, pad=0.15, gap=0.02,
        ypad_scene=0.08, width_per_col=560, height=540, ortho=True,
    )

    # --- Styled notebook displays ---
    styled_cluster_summary(cluster_summary)

    cohort_breakdown = show_cluster_by_cohort(df_all, cluster_id=114, topn=50, sort="total")
    styled_cluster_cohort_table(cohort_breakdown)

    return df_all, X_all, cluster_summary, top_sep


if __name__ == "__main__":
    run_pipeline()
