import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_distances

_CUSTOM_STOP_WORDS = {
    "overall", "health", "agree", "disagree", "think", "following",
    "month", "time", "things", "told", "old", "often", "fairly",
    "very", "never", "sometimes", "always", "yes", "no", "doctor",
    "nurse", "care", "provider", "question", "answer", "participant",
    "feel", "felt", "day", "days", "week", "weeks", "year", "years",
}


def _suggest_label(texts: list[str], n_terms: int = 3) -> str:
    if not texts:
        return ""
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
    Xv = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    freqs = Xv.sum(axis=0).A1

    keep = [
        (tok, int(f))
        for tok, f in zip(vocab, freqs)
        if tok not in _CUSTOM_STOP_WORDS
        and not any(w in _CUSTOM_STOP_WORDS for w in tok.split())
        and len(tok) >= 3
    ]
    if not keep:
        return ""
    keep.sort(key=lambda x: x[1], reverse=True)
    return ", ".join(w for w, _ in keep[:n_terms])


def label_clusters_by_centroid(
    df: pd.DataFrame,
    X_space: np.ndarray,
    k_exemplars: int = 5,
    top_clusters: int = 10,
) -> pd.DataFrame:
    """Return a summary table for the largest clusters with auto-generated labels."""
    sizes = df["cluster"].value_counts()
    valid = sorted(
        [c for c in sizes.index if c != -1],
        key=lambda c: sizes[c],
        reverse=True,
    )[:top_clusters]

    rows = []
    for cid in valid:
        idx = df.index[df["cluster"] == cid].to_numpy()
        Xc = X_space[idx]
        centroid = Xc.mean(axis=0, keepdims=True)
        order = np.argsort(cosine_distances(Xc, centroid).ravel())[:k_exemplars]
        sel_idx = idx[order]

        reps = df.loc[sel_idx, ["question", "clean_answer"]].copy()
        reps["qa_text"] = "Q: " + reps["question"].astype(str) + " A: " + reps["clean_answer"].astype(str)
        label = _suggest_label(reps["qa_text"].tolist(), n_terms=3)
        examples = reps["qa_text"].tolist()[:3]

        rows.append({
            "cluster": int(cid),
            "n_points": len(idx),
            "case_%": float((df.loc[idx, "cohort"] == "case").mean()),
            "control_%": float((df.loc[idx, "cohort"] == "control").mean()),
            "label": label,
            "example_1": examples[0] if examples else "",
            "example_2": examples[1] if len(examples) > 1 else "",
            "example_3": examples[2] if len(examples) > 2 else "",
        })

    return pd.DataFrame(rows).sort_values("n_points", ascending=False)


def cluster_case_control_separation(
    df: pd.DataFrame,
    X_space: np.ndarray,
    top_n: int = 10,
    metric: str = "cosine",
) -> pd.DataFrame:
    """Rank clusters by how far apart their case and control centroids are."""
    rows = []
    for cid, g in df.groupby("cluster"):
        if cid == -1 or g["cohort"].nunique() < 2:
            continue

        idx = g.index.to_numpy()
        case_idx = g.index[g["cohort"] == "case"].to_numpy()
        ctrl_idx = g.index[g["cohort"] == "control"].to_numpy()
        if len(case_idx) < 5 or len(ctrl_idx) < 5:
            continue

        mu_case = X_space[case_idx].mean(axis=0, keepdims=True)
        mu_ctrl = X_space[ctrl_idx].mean(axis=0, keepdims=True)

        if metric == "cosine":
            dist = float(cosine_distances(mu_case, mu_ctrl)[0, 0])
        else:
            dist = float(np.linalg.norm(mu_case - mu_ctrl))

        spread = float(X_space[idx].std())
        rows.append({
            "cluster": int(cid),
            "n_points": len(g),
            "case_%": float((g["cohort"] == "case").mean()),
            "control_%": float((g["cohort"] == "control").mean()),
            "centroid_dist": dist,
            "sep_score": dist / (spread + 1e-12),
        })

    return pd.DataFrame(rows).sort_values("sep_score", ascending=False).head(top_n)


def label_top_separation_clusters(
    df: pd.DataFrame,
    X_space: np.ndarray,
    top_n: int = 10,
    k_exemplars: int = 8,
    metric: str = "cosine",
) -> pd.DataFrame:
    """Combine separation scoring with auto-generated cluster labels."""
    sep_df = cluster_case_control_separation(df, X_space, top_n=top_n, metric=metric).copy()

    rows = []
    for cid in sep_df["cluster"].tolist():
        g = df[df["cluster"] == cid].copy()
        idx = g.index.to_numpy()
        Xc = X_space[idx]

        centroid = Xc.mean(axis=0, keepdims=True)
        order = np.argsort(cosine_distances(Xc, centroid).ravel())[:k_exemplars]
        sel_idx = idx[order]

        reps = g.loc[sel_idx, ["question", "clean_answer"]].copy()
        reps["qa_text"] = (
            "Q: " + reps["question"].astype(str).str.strip()
            + " A: " + reps["clean_answer"].astype(str).str.strip()
        )
        label = _suggest_label(reps["qa_text"].tolist(), n_terms=3)
        examples = reps["qa_text"].tolist()[:3]
        row_sep = sep_df.loc[sep_df["cluster"] == cid].iloc[0]

        rows.append({
            "cluster": int(cid),
            "n_points": len(g),
            "case_%": float((g["cohort"] == "case").mean()),
            "control_%": float((g["cohort"] == "control").mean()),
            "centroid_dist": float(row_sep["centroid_dist"]),
            "sep_score": float(row_sep["sep_score"]),
            "label": label,
            "example_1": examples[0] if examples else "",
            "example_2": examples[1] if len(examples) > 1 else "",
            "example_3": examples[2] if len(examples) > 2 else "",
        })

    return pd.DataFrame(rows).sort_values("sep_score", ascending=False, ignore_index=True)


def show_cluster_by_cohort(
    df: pd.DataFrame,
    cluster_id: int,
    topn: int = 30,
    sort: str = "total",
) -> pd.DataFrame:
    """
    Return a Q/A breakdown table for a single cluster annotated with case/control counts.

    sort: 'total' | 'case_%' | 'abs_diff'
    """
    sub = df[df["cluster"] == cluster_id].copy()
    if sub.empty:
        print(f"Cluster {cluster_id} not found.")
        return pd.DataFrame(
            columns=["Question", "Answer", "case_count", "control_count", "case_%", "control_%"]
        )

    print(f"\nCluster {cluster_id} — {len(sub)} rows ({sub['cohort'].value_counts().to_dict()})")

    tbl = (
        sub.groupby(["question", "clean_answer", "cohort"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={"case": "case_count", "control": "control_count"})
    )
    tbl["total"] = tbl["case_count"] + tbl["control_count"]
    tbl["case_%"] = tbl["case_count"] / tbl["total"].where(tbl["total"] > 0, 1)
    tbl["control_%"] = tbl["control_count"] / tbl["total"].where(tbl["total"] > 0, 1)
    tbl["abs_diff"] = (tbl["case_count"] - tbl["control_count"]).abs()

    sort_map = {
        "case_%": (["case_%", "total"], [False, False]),
        "abs_diff": (["abs_diff", "total"], [False, False]),
        "total": (["total", "case_%"], [False, False]),
    }
    cols, ascending = sort_map.get(sort, sort_map["total"])
    tbl = tbl.sort_values(cols, ascending=ascending)

    return (
        tbl[["case_count", "control_count", "case_%", "control_%"]]
        .reset_index()
        .rename(columns={"question": "Question", "clean_answer": "Answer"})
        .head(topn)
    )
