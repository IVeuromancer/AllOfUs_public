import os

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_ALPHA = 1.0
EMBEDDING_BETA = 1.0

PCA_N_COMPONENTS = 50
HDBSCAN_MIN_CLUSTER_SIZE = 100
HDBSCAN_MIN_SAMPLES = 10
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_N_EPOCHS = 150

OUTPUT_DIR = "/home/jupyter/workspaces/clustercorrelateconquer"
ARTIFACTS_DIR = "."

WORKSPACE_CDR = os.environ.get("WORKSPACE_CDR", "")
