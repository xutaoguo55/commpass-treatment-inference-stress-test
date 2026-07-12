#!/usr/bin/env python3
"""QC CoMMpass TPM data and derive outcome-blind molecular representations.

No treatment or outcome column is read here. This separation is deliberate:
all expression filtering, PCA, and clustering are frozen before effect models.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
SOURCE = DERIVED / "commpass_primary_tpm_matrix.npz"

if not SOURCE.exists():
    raise SystemExit(f"Missing {SOURCE}; finish analysis/04_stream_expression_matrix.py first")

data = np.load(SOURCE, allow_pickle=False)
tpm = data["tpm"].astype(np.float64)
gene_id = data["gene_id"].astype(str)
gene_name = data["gene_name"].astype(str)
gene_type = data["gene_type"].astype(str)
case_id = data["case_id"].astype(str)

if tpm.shape != (len(case_id), len(gene_id)):
    raise ValueError("Matrix dimensions disagree with identifiers")
if not np.isfinite(tpm).all() or (tpm < 0).any():
    raise ValueError("TPM matrix contains non-finite or negative values")
if len(set(case_id)) != len(case_id):
    raise ValueError("Duplicate case identifiers")

log_tpm = np.log2(tpm + 1.0)
protein = gene_type == "protein_coding"
detected = (tpm >= 1.0).mean(axis=0) >= 0.10
eligible = protein & detected
eligible_idx = np.flatnonzero(eligible)
if len(eligible_idx) < 5000:
    raise ValueError(f"Only {len(eligible_idx)} eligible protein-coding genes")

variance = log_tpm[:, eligible_idx].var(axis=0, ddof=1)
top_n = min(5000, len(eligible_idx))
top_idx = eligible_idx[np.argsort(variance)[-top_n:]]
X = StandardScaler().fit_transform(log_tpm[:, top_idx])

# Fixed-dimensional representation; randomized solver is seeded.
n_components = min(20, X.shape[0] - 1, X.shape[1])
pca = PCA(n_components=n_components, svd_solver="randomized", random_state=20260712)
scores = pca.fit_transform(X)

# Four outcome-blind states are fixed a priori to limit downstream multiplicity.
clusterer = KMeans(n_clusters=4, n_init=50, random_state=20260712)
cluster = clusterer.fit_predict(scores[:, : min(10, n_components)])
silhouette = float(silhouette_score(scores[:, : min(10, n_components)], cluster))

score_df = pd.DataFrame({"case_id": case_id, "molecular_state": cluster + 1})
for index in range(n_components):
    score_df[f"PC{index + 1}"] = scores[:, index]
score_df.to_csv(DERIVED / "commpass_outcome_blind_molecular_scores.csv", index=False)

loading_df = pd.DataFrame({
    "gene_id": gene_id[top_idx],
    "gene_name": gene_name[top_idx],
    "gene_type": gene_type[top_idx],
    "log_tpm_variance": log_tpm[:, top_idx].var(axis=0, ddof=1),
})
for index in range(n_components):
    loading_df[f"PC{index + 1}_loading"] = pca.components_[index]
loading_df.to_csv(DERIVED / "commpass_outcome_blind_pca_loadings.csv", index=False)

summary = {
    "n_cases": int(tpm.shape[0]),
    "n_genes_input": int(tpm.shape[1]),
    "n_protein_coding_detected": int(eligible.sum()),
    "n_variable_genes": int(top_n),
    "n_pcs": int(n_components),
    "pc_variance_explained": pca.explained_variance_ratio_.tolist(),
    "pc_variance_explained_cumulative": np.cumsum(pca.explained_variance_ratio_).tolist(),
    "molecular_state_counts": {
        str(key): int(value) for key, value in
        score_df["molecular_state"].value_counts().sort_index().items()
    },
    "four_state_silhouette": silhouette,
    "outcome_blinding": "No clinical, treatment, or outcome data were read by this script.",
}
with (DERIVED / "commpass_molecular_qc_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
