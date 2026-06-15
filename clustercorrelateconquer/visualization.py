import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from IPython.display import HTML, display
from plotly.subplots import make_subplots

_COHORT_COLORS = {"case": "crimson", "control": "steelblue"}

_FLOAT_COLS = ["case_%", "control_%", "centroid_dist", "sep_score"]


def plot_umap_3d(
    df: pd.DataFrame,
    min_cluster_size: int = 300,
    output_path: str = None,
) -> go.Figure:
    """3D scatter of all UMAP-projected points, colored by cluster."""
    sizes = df["cluster"].value_counts()
    keep = [c for c, n in sizes.items() if c != -1 and n >= min_cluster_size]
    df_plot = df[df["cluster"].isin(keep)].copy()
    print("Clusters shown:", keep)

    fig = px.scatter_3d(
        df_plot, x="u1", y="u2", z="u3",
        color="cluster", opacity=0.6,
        hover_data={"person_id": True, "cluster": True, "prob": ":.2f"},
        color_continuous_scale="Turbo",
    )
    fig.update_traces(marker=dict(size=2))
    fig.update_layout(
        width=900, height=800,
        margin=dict(l=50, r=50, t=54, b=70),
        title=dict(
            text="Clusters from high-dim (HDBSCAN) visualized with UMAP-3D",
            x=0.5, xanchor="center", y=0.92, yanchor="top",
            font=dict(size=24), pad=dict(t=2, b=0),
        ),
        font=dict(size=14),
        legend=dict(font=dict(size=14)),
        scene=dict(
            xaxis=dict(title=dict(text="u1", font=dict(size=16)), tickfont=dict(size=14)),
            yaxis=dict(title=dict(text="u2", font=dict(size=16)), tickfont=dict(size=14)),
            zaxis=dict(title=dict(text="u3", font=dict(size=16)), tickfont=dict(size=14)),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
        coloraxis_colorbar=dict(
            x=0.86, xanchor="left", len=0.82, y=0.5,
            thickness=14, outlinewidth=0,
            tickfont=dict(size=14), title=dict(font=dict(size=14)),
        ),
    )
    display(HTML(fig.to_html(include_plotlyjs="inline", full_html=False)))
    if output_path:
        fig.write_image(output_path, format="png", width=1200, height=900, scale=2)
    return fig


def plot_case_control_fractions(
    top_sep: pd.DataFrame,
    output_path: str = None,
) -> go.Figure:
    """Stacked bar chart of case/control fraction per cluster, sorted by separation score."""
    order = (
        top_sep.sort_values("sep_score", ascending=False)["cluster"]
        .astype(str).tolist()
    )
    melt = top_sep.copy()
    melt["cluster"] = melt["cluster"].astype(str)
    melt = melt.melt(
        id_vars=["cluster", "n_points", "centroid_dist", "sep_score"],
        value_vars=["case_%", "control_%"],
        var_name="cohort", value_name="fraction",
    )
    melt["cohort"] = melt["cohort"].map({"case_%": "case", "control_%": "control"})

    fig = px.bar(
        melt, x="cluster", y="fraction", color="cohort",
        category_orders={"cluster": order, "cohort": ["case", "control"]},
        barmode="stack", range_y=[0, 1],
        text=melt["fraction"].map(lambda v: f"{v:.2f}"),
        color_discrete_map=_COHORT_COLORS,
    )
    fig.update_traces(
        textposition="inside", insidetextanchor="middle",
        cliponaxis=False, textfont=dict(size=14),
    )
    fig.update_layout(
        title=dict(
            text="Case/Control Percentage by Cluster (sorted by separation)",
            x=0.5, font=dict(size=24),
        ),
        font=dict(size=14),
        xaxis=dict(title="Cluster", title_font=dict(size=14), tickfont=dict(size=14)),
        yaxis=dict(title="Percentage", title_font=dict(size=14), tickfont=dict(size=14)),
        legend=dict(title="Cohort", title_font=dict(size=14), font=dict(size=14)),
        margin=dict(l=40, r=20, t=60, b=40),
        width=900, height=500,
        plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    display(HTML(fig.to_html(include_plotlyjs="inline", full_html=False)))
    if output_path:
        fig.write_image(output_path, format="png", width=1200, height=900, scale=2)
    return fig


def plot_separation_scores(
    top_sep: pd.DataFrame,
    output_path: str = None,
) -> go.Figure:
    """Horizontal bar chart of normalized centroid separation score per cluster."""
    ts = top_sep.copy()
    ts["cluster"] = ts["cluster"].astype(str)
    ts = ts.sort_values("sep_score", ascending=True)

    fig = px.bar(
        ts, y="cluster", x="sep_score", orientation="h",
        text=ts["sep_score"].map(lambda v: f"{v:.3f}"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False, textfont=dict(size=14))
    fig.update_layout(
        title=dict(
            text="Separation Score (case vs control centroid, normalized)",
            x=0.5, font=dict(size=24),
        ),
        xaxis_title="sep_score",
        yaxis_title="Cluster",
        font=dict(size=14),
        margin=dict(l=80, r=40, t=60, b=40),
        width=800, height=500,
    )
    display(HTML(fig.to_html(include_plotlyjs="inline", full_html=False)))
    if output_path:
        fig.write_image(output_path, format="png", width=1200, height=900, scale=2)
    return fig


def _pad_range(a: np.ndarray, frac: float) -> list[float]:
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    if hi == lo:
        hi = lo + 1.0
    span = hi - lo
    return [lo - frac * span, hi + frac * span]


def plot_clusters_side_by_side(
    df: pd.DataFrame,
    cluster_ids: tuple = (1, 2, 4),
    eye_scale: float = 3.0,
    pad: float = 0.12,
    gap: float = 0.02,
    ypad_scene: float = 0.06,
    ortho: bool = True,
    width_per_col: int = 520,
    height: int = 520,
) -> go.Figure:
    """Side-by-side 3D scatter panels for a selection of cluster IDs."""
    df = df[df["cluster"].isin(cluster_ids)].copy()
    if df.empty:
        print("No data for the requested cluster IDs.")
        return

    cols = len(cluster_ids)
    slot_w = (1 - gap * (cols + 1)) / cols
    domains = [
        [gap + i * (slot_w + gap), gap + i * (slot_w + gap) + slot_w]
        for i in range(cols)
    ]

    fig = make_subplots(
        rows=1, cols=cols,
        specs=[[{"type": "scene"}] * cols],
        subplot_titles=[f"Cluster {cid}" for cid in cluster_ids],
        horizontal_spacing=gap,
    )

    shown = set()
    for j, cid in enumerate(cluster_ids, start=1):
        sub = df[df["cluster"] == cid]
        if sub.empty:
            continue

        xr = _pad_range(sub["u1"].to_numpy(), pad)
        yr = _pad_range(sub["u2"].to_numpy(), pad)
        zr = _pad_range(sub["u3"].to_numpy(), pad)

        for cohort in ("case", "control"):
            ss = sub[sub["cohort"] == cohort]
            if ss.empty:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=ss["u1"], y=ss["u2"], z=ss["u3"],
                    mode="markers",
                    marker=dict(size=2, opacity=0.28, color=_COHORT_COLORS.get(cohort)),
                    name=cohort, legendgroup=cohort,
                    showlegend=(cohort not in shown),
                ),
                row=1, col=j,
            )
            shown.add(cohort)

        eye = {k: v * eye_scale for k, v in dict(x=1.5, y=1.5, z=1.2).items()}
        cam = dict(eye=eye)
        if ortho:
            cam["projection"] = dict(type="orthographic")

        fig.update_scenes(
            dict(
                xaxis=dict(range=xr, title_text="u1"),
                yaxis=dict(range=yr, title_text="u2"),
                zaxis=dict(range=zr, title_text="u3"),
                aspectmode="cube",
                domain=dict(x=domains[j - 1], y=[ypad_scene, 1 - ypad_scene]),
                camera=cam,
            ),
            row=1, col=j,
        )

    # Enlarge legend markers so they're actually visible.
    for tr in fig.data:
        if tr.showlegend:
            tr.marker.size = 10
            tr.marker.opacity = 1.0

    fig.update_layout(
        width=width_per_col * cols + 80,
        height=height,
        margin=dict(l=40, r=40, t=70, b=40),
        title=dict(text="UMAP (3D) — Selected Clusters", x=0.5, font=dict(size=24)),
        font=dict(size=14),
        legend=dict(font=dict(size=14)),
    )
    fig.update_annotations(font=dict(size=14))
    fig.update_scenes(
        xaxis=dict(
            title=dict(font=dict(size=14)), tickfont=dict(size=14),
            tickformat=".0f", nticks=5, ticks="outside",
        ),
        yaxis=dict(
            title=dict(font=dict(size=14)), tickfont=dict(size=14),
            tickformat=".0f", nticks=5, ticks="outside",
        ),
        zaxis=dict(
            title=dict(font=dict(size=14)), tickfont=dict(size=14),
            tickformat=".0f", nticks=5, ticks="outside",
        ),
    )
    display(HTML(fig.to_html(include_plotlyjs="inline", full_html=False)))
    return fig


def styled_cluster_summary(cluster_summary: pd.DataFrame) -> None:
    """Render a styled HTML table of the cluster summary in a Jupyter notebook."""
    nice = cluster_summary.rename(columns={
        "cluster": "Cluster", "n_points": "Points",
        "case_%": "Case %", "control_%": "Control %", "label": "Label",
    })[["Cluster", "Points", "Case %", "Control %", "Label"]]

    styled = (
        nice.style
        .hide(axis="index")
        .format({"Case %": "{:.4f}", "Control %": "{:.4f}"})
        .set_properties(subset=["Label"], **{
            "text-align": "left", "white-space": "normal", "max-width": "600px",
        })
        .set_table_styles([
            {"selector": "thead th", "props": [
                ("background", "#ffffff"), ("color", "#222"),
                ("font-weight", "600"), ("text-align", "center"),
                ("border-bottom", "2px solid #ffffff"),
            ]}
        ], overwrite=True)
    )
    display(styled)


def styled_cluster_cohort_table(out: pd.DataFrame) -> None:
    """Render a styled HTML Q/A table with case/control fractions in a Jupyter notebook."""
    qa = out.rename(columns={"case_%": "Case %", "control_%": "Control %"})[
        ["Question", "Answer", "Case %", "Control %"]
    ]
    styled = (
        qa.style
        .hide(axis="index")
        .format({"Case %": "{:.4f}", "Control %": "{:.4f}"})
        .set_properties(subset=["Question"], **{
            "text-align": "left", "white-space": "normal",
            "max-width": "600px", "overflow-wrap": "anywhere", "word-break": "break-word",
        })
        .set_properties(subset=["Answer"], **{
            "text-align": "left", "white-space": "normal",
            "max-width": "480px", "overflow-wrap": "anywhere", "word-break": "break-word",
        })
        .set_table_styles([
            {"selector": "thead th", "props": [
                ("background", "#ffffff"), ("color", "#222"),
                ("font-weight", "600"), ("text-align", "center"),
                ("border-bottom", "2px solid #ffffff"),
            ]}
        ], overwrite=True)
    )
    display(styled)
