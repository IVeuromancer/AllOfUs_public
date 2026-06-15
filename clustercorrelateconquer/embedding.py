from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def encode_questions_and_answers(
    model: SentenceTransformer,
    df: pd.DataFrame,
    alpha: float = 1.0,
    beta: float = 1.0,
    batch_size: int = 512,
) -> np.ndarray:
    """Encode question and answer columns and return their weighted concatenated embeddings."""
    questions = df["question"].astype(str).tolist()
    answers = df["clean_answer"].astype(str).tolist()

    q_emb = model.encode(
        questions,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    a_emb = model.encode(
        answers,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.hstack([alpha * q_emb, beta * a_emb])


def save_artifacts(
    df_cases: pd.DataFrame,
    df_controls: pd.DataFrame,
    df_all: pd.DataFrame,
    X_cases: np.ndarray,
    X_controls: np.ndarray,
    artifacts_dir: str = ".",
) -> None:
    d = Path(artifacts_dir)
    df_cases.to_parquet(d / "df_2.parquet", index=False)
    df_controls.to_parquet(d / "df_3.parquet", index=False)
    df_all.to_parquet(d / "df_all.parquet", index=False)
    np.save(d / "X2.npy", X_cases)
    np.save(d / "X3.npy", X_controls)
    print(f"Artifacts saved to {d.resolve()}")


def load_artifacts(
    artifacts_dir: str = ".",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    d = Path(artifacts_dir)
    df_cases = pd.read_parquet(d / "df_2.parquet")
    df_controls = pd.read_parquet(d / "df_3.parquet")
    df_all = pd.read_parquet(d / "df_all.parquet")
    X_cases = np.load(d / "X2.npy")
    X_controls = np.load(d / "X3.npy")
    print(f"Artifacts loaded — cases: {X_cases.shape}, controls: {X_controls.shape}")
    return df_cases, df_controls, df_all, X_cases, X_controls


def artifacts_exist(artifacts_dir: str = ".") -> bool:
    d = Path(artifacts_dir)
    return all(
        (d / f).exists()
        for f in ["df_2.parquet", "df_3.parquet", "df_all.parquet", "X2.npy", "X3.npy"]
    )
