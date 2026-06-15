import time

import hdbscan
import numpy as np
import umap
from sklearn.decomposition import PCA


def reduce_pca(
    X: np.ndarray,
    n_components: int = 50,
    random_state: int = 42,
) -> np.ndarray:
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state)
    X_reduced = pca.fit_transform(X)
    print(f"PCA: {X.shape} → {X_reduced.shape}")
    return X_reduced


def cluster_hdbscan(
    X: np.ndarray,
    min_cluster_size: int = 100,
    min_samples: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        core_dist_n_jobs=-1,
        prediction_data=False,
    )
    labels = clusterer.fit_predict(X)
    probs = clusterer.probabilities_
    print(f"HDBSCAN: {time.perf_counter() - t0:.1f}s  |  clusters found: {sorted(set(labels) - {-1})}")
    return labels, probs


def embed_umap_3d(
    X: np.ndarray,
    labels: np.ndarray = None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_epochs: int = 150,
    random_state: int = 42,
) -> np.ndarray:
    """Fit a supervised UMAP (when labels provided) to 3D for visualization."""
    t0 = time.perf_counter()
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_epochs=n_epochs,
        negative_sample_rate=3,
        low_memory=True,
        random_state=random_state,
        verbose=True,
    )
    X3d = reducer.fit_transform(X, y=labels)
    print(f"UMAP: {time.perf_counter() - t0:.1f}s  |  shape: {X3d.shape}")
    return X3d
