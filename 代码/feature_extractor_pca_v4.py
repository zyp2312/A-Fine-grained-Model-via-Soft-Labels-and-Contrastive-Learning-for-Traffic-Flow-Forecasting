"""
PCA-based feature extraction - per-dataset, cached eigenvalues, VECTORIZED.
Key optimization: extract_temporal_features now uses numpy batch ops.
"""

import numpy as np
import pandas as pd
import os, sys, pickle, time
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import IncrementalPCA
from scipy.linalg import eig
from feature_extractor import (
    load_adj_matrix,
    extract_time_period_features,
    extract_statistical_features,
)

BATCH_SIZE = 2000
BAR_WIDTH = 40
data_dir = "data/pems"
datasets = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]


def progress_bar(current, total, elapsed, suffix=""):
    pct = current / total if total > 0 else 1
    filled = int(BAR_WIDTH * pct)
    if filled < BAR_WIDTH:
        bar = "=" * max(0, filled - 1) + ">" + " " * (BAR_WIDTH - filled)
    else:
        bar = "=" * BAR_WIDTH
    eta = elapsed / current * (total - current) if current > 0 else 0
    line = "\r  [%s] %5.1f%% (%d/%d) elapsed: %.0fs ETA: %.0fs %s" % (
        bar, pct*100, current, total, elapsed, eta, suffix
    )
    print(line, end="", flush=True)
    if current >= total:
        print()


def extract_temporal_features_vectorized(hour_data):
    """Vectorized per-column temporal stats - replaces Python loop with numpy."""
    data = hour_data.astype(np.float64)
    features = np.concatenate([
        np.mean(data, axis=0),
        np.std(data, axis=0),
        np.max(data, axis=0),
        np.min(data, axis=0),
        np.median(data, axis=0),
        np.percentile(data, 25, axis=0),
        np.percentile(data, 75, axis=0),
        np.sum(data, axis=0),
    ])
    return features.tolist()


def compute_cached_eigenvalues(adj_matrix):
    degree_matrix = np.diag(np.sum(adj_matrix, axis=1))
    laplacian = degree_matrix - adj_matrix
    eigenvalues, _ = eig(laplacian)
    eigenvalues = np.real(eigenvalues)
    eigenvalues.sort()
    return eigenvalues[:10].tolist()


def extract_spatial_features_cached(adj_matrix, node_data, cached_eigenvalues):
    features = list(cached_eigenvalues)
    num_nodes = node_data.shape[1]
    max_nodes = min(num_nodes, adj_matrix.shape[0])
    for i in range(max_nodes):
        try:
            neighbors = np.where(adj_matrix[i] > 0)[0]
            valid_neighbors = [n for n in neighbors if n < num_nodes]
            if len(valid_neighbors) > 0:
                features.append(np.mean(node_data[:, valid_neighbors], axis=(0, 1)))
            else:
                features.append(0.0)
        except:
            features.append(0.0)
    if max_nodes < num_nodes:
        features.extend([0.0] * (num_nodes - max_nodes))
    return features


def extract_raw_features(hour_data, adj_matrix, cached_eig):
    temporal_f = extract_temporal_features_vectorized(hour_data)
    spatial_f = extract_spatial_features_cached(adj_matrix, hour_data, cached_eig)
    period_f = extract_time_period_features(hour_data)
    return np.array(temporal_f + spatial_f + period_f, dtype=np.float32)


def collect_segment_files(dataset_name):
    seg_dir = os.path.join(data_dir, dataset_name, "segments_new")
    files = []
    for root, dirs, fnames in os.walk(seg_dir):
        for fn in sorted(fnames):
            if fn.endswith('.csv'):
                files.append((os.path.join(root, fn), fn))
    return files


def process_dataset(dataset_name):
    t_start = time.time()
    print("")
    print("=" * 50)
    print("  Dataset: %s" % dataset_name)
    print("=" * 50)

    adj_matrix, _ = load_adj_matrix(data_dir, dataset_name)
    cached_eig = compute_cached_eigenvalues(adj_matrix)
    print("  [Setup] Nodes=%d, eigenvalues cached" % adj_matrix.shape[0])

    files = collect_segment_files(dataset_name)
    n_total = len(files)
    print("  [Setup] %d segments found" % n_total)

    # Pass 1: Scaler
    print("  [Pass 1/3] Fitting StandardScaler...")
    scaler = StandardScaler()
    t0 = time.time()
    for batch_idx in range(0, n_total, BATCH_SIZE):
        batch_files = files[batch_idx:batch_idx + BATCH_SIZE]
        batch_raw = []
        for fp, fn in batch_files:
            hour_data = pd.read_csv(fp).values
            batch_raw.append(extract_raw_features(hour_data, adj_matrix, cached_eig))
        scaler.partial_fit(np.array(batch_raw))
        done = min(batch_idx + BATCH_SIZE, n_total)
        progress_bar(done, n_total, time.time() - t0, suffix="[Scaler fit]")
    print("")
    print("  [Pass 1/3] Done. Feature dim = %d" % scaler.n_features_in_)

    # Pass 2: PCA
    print("  [Pass 2/3] Fitting IncrementalPCA(512)...")
    ipca = IncrementalPCA(n_components=512, batch_size=BATCH_SIZE)
    t0 = time.time()
    for batch_idx in range(0, n_total, BATCH_SIZE):
        batch_files = files[batch_idx:batch_idx + BATCH_SIZE]
        batch_raw = []
        for fp, fn in batch_files:
            hour_data = pd.read_csv(fp).values
            batch_raw.append(extract_raw_features(hour_data, adj_matrix, cached_eig))
        batch_scaled = scaler.transform(np.array(batch_raw))
        if len(batch_raw) >= 512:
            ipca.partial_fit(batch_scaled)
        done = min(batch_idx + BATCH_SIZE, n_total)
        progress_bar(done, n_total, time.time() - t0, suffix="[PCA fit]   ")
    print("")

    cumsum = np.cumsum(ipca.explained_variance_ratio_)
    explained_total = ipca.explained_variance_ratio_.sum()
    print("  [Pass 2/3] Done.")
    print("    Total explained variance (512 comp.): %.4f (%.2f%%)" % (explained_total, explained_total*100))
    for thresh in [0.80, 0.90, 0.95, 0.99]:
        n = int(np.argmax(cumsum >= thresh) + 1)
        print("    Components for %.0f%% variance: %d" % (thresh*100, n))

    # Save models
    models_dir = os.path.join(data_dir, "feature_pca_models")
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, "%s_scaler.pkl" % dataset_name), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(models_dir, "%s_pca_512.pkl" % dataset_name), "wb") as f:
        pickle.dump(ipca, f)

    # Pass 3: Transform + Save
    print("  [Pass 3/3] Transforming and saving...")
    out_dir = os.path.join(data_dir, dataset_name, "features_pca")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "%s_features_pca.csv" % dataset_name)

    cols_512 = ["feature_%d" % i for i in range(512)]
    cols_stat = ["stat_feature_%d" % i for i in range(24)]
    header_written = False

    t0 = time.time()
    for batch_idx in range(0, n_total, BATCH_SIZE):
        batch_files = files[batch_idx:batch_idx + BATCH_SIZE]
        batch_raw, batch_stat, batch_names = [], [], []
        for fp, fn in batch_files:
            hour_data = pd.read_csv(fp).values
            batch_raw.append(extract_raw_features(hour_data, adj_matrix, cached_eig))
            batch_stat.append(extract_statistical_features(hour_data))
            batch_names.append("%s_%s@0" % (dataset_name, fn))

        batch_scaled = scaler.transform(np.array(batch_raw))
        batch_pca = ipca.transform(batch_scaled)
        batch_combined = np.hstack([batch_pca, np.array(batch_stat)])

        df = pd.DataFrame(batch_combined, columns=cols_512 + cols_stat)
        df.insert(0, "sample_name", batch_names)
        df.to_csv(out_file, mode="a", index=False, header=not header_written)
        header_written = True

        done = min(batch_idx + BATCH_SIZE, n_total)
        progress_bar(done, n_total, time.time() - t0, suffix="[Transform] ")
    print("")

    total_time = time.time() - t_start
    print("  [Done] %s: %d segments -> %s" % (dataset_name, n_total, out_file))
    print("  Total time: %.0fs (%.1fmin)" % (total_time, total_time/60))
    return explained_total


if __name__ == "__main__":
    print("=" * 50)
    print("PCA Feature Extraction - Per-Dataset VECTORIZED (v4)")
    print("Batch size: %d" % BATCH_SIZE)
    print("=" * 50)

    t_all_start = time.time()
    results = {}
    for ds in datasets:
        results[ds] = process_dataset(ds)

    print("")
    print("=" * 50)
    print("ALL DONE. Variance explained summary:")
    for ds, v in results.items():
        print("  %s: %.4f (%.2f%%)" % (ds, v, v*100))
    print("Total wall time: %.1f min" % ((time.time()-t_all_start)/60))
    print("=" * 50)
