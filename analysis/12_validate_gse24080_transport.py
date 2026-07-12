#!/usr/bin/env python3
"""Validate an outcome-blind CoMMpass expression axis in GSE24080.

The molecular score is frozen from CoMMpass PC1 loadings before this script
reads any GSE24080 outcome. Expression is standardized within platform, then
combined using the signed CoMMpass loadings. This is a prognostic/molecular
transportability analysis, not a treatment-effect validation.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources" / "GSE24080_series_matrix.complete.txt.gz"
ANNOTATION = ROOT / "sources" / "GPL570.annot.gz"
LOADINGS = ROOT / "analysis" / "derived" / "commpass_outcome_blind_pca_loadings.csv"
OUT = ROOT / "analysis" / "derived"
RNG = np.random.default_rng(20260712)


def parse_annotation() -> dict[str, str]:
    mapping: dict[str, str] = {}
    with gzip.open(ANNOTATION, "rt", errors="strict") as handle:
        reader = csv.DictReader((line for line in handle if not line.startswith(("#", "!", "^"))), delimiter="\t")
        for row in reader:
            probe, symbol = row.get("ID", "").strip(), row.get("Gene symbol", "").strip()
            if probe and symbol and "///" not in symbol:
                mapping[probe] = symbol
    return mapping


def parse_series(wanted_probes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata: dict[str, list[str]] = {}
    characteristics: list[list[str]] = []
    samples: list[str] | None = None
    probes: list[str] = []
    values: list[np.ndarray] = []
    in_table = False
    with gzip.open(SOURCE, "rt", errors="strict") as handle:
        for line in handle:
            if line.startswith("!Sample_"):
                row = next(csv.reader([line.rstrip("\n")], delimiter="\t", quotechar='"'))
                key = row[0].removeprefix("!Sample_")
                if key == "characteristics_ch1":
                    characteristics.append(row[1:])
                else:
                    metadata[key] = row[1:]
            elif line.startswith("!series_matrix_table_begin"):
                header = next(csv.reader([next(handle).rstrip("\n")], delimiter="\t", quotechar='"'))
                samples = header[1:]
                in_table = True
            elif in_table and line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                row = line.rstrip("\n").replace('"', "").split("\t")
                if row[0] in wanted_probes:
                    probes.append(row[0])
                    values.append(np.asarray(row[1:], dtype=np.float64))
    if samples is None or not values:
        raise ValueError("GSE24080 expression table was not parsed")
    n = len(samples)
    if any(len(row) != n for row in characteristics) or any(len(row) != n for row in values):
        raise ValueError("GSE24080 sample dimensions disagree")

    records = []
    accessions = metadata["geo_accession"]
    for i, accession in enumerate(accessions):
        record: dict[str, object] = {"geo_accession": accession, "matrix_sample": samples[i]}
        for row in characteristics:
            text = row[i].strip()
            if ":" not in text:
                continue
            key, content = text.split(":", 1)
            key = key.strip().lower().replace(" ", "_")
            if "milestone_outcome" in key:
                content = content.rsplit(":", 1)[-1].strip()
            record[key] = content.strip()
        records.append(record)
    return pd.DataFrame(records), pd.DataFrame(np.vstack(values).T, index=accessions, columns=probes)


def bootstrap_auc(y: np.ndarray, score: np.ndarray, reps: int = 2000) -> tuple[float, float, float]:
    estimate = float(roc_auc_score(y, score))
    draws = []
    n = len(y)
    for _ in range(reps):
        idx = RNG.integers(0, n, n)
        if len(np.unique(y[idx])) == 2:
            draws.append(roc_auc_score(y[idx], score[idx]))
    low, high = np.quantile(draws, [0.025, 0.975])
    return estimate, float(low), float(high)


def evaluate(df: pd.DataFrame, outcome: str, subset: str) -> dict[str, object]:
    part = df.loc[df["maqc_distribution_status"].eq(subset)].dropna(subset=[outcome, "age", "sex", "pc1_transport_score"]).copy()
    y = part[outcome].astype(int).to_numpy()
    score = part["pc1_transport_score"].to_numpy()
    auc, auc_low, auc_high = bootstrap_auc(y, score)

    x = pd.DataFrame({
        "score_per_sd": score,
        "age_per_10y": part["age"].astype(float).to_numpy() / 10.0,
        "male": part["sex"].str.lower().eq("male").astype(int).to_numpy(),
    })
    fit = sm.Logit(y, sm.add_constant(x, has_constant="add")).fit(disp=False, cov_type="HC1")
    beta = float(fit.params["score_per_sd"])
    se = float(fit.bse["score_per_sd"])
    probability = fit.predict(sm.add_constant(x, has_constant="add"))
    return {
        "subset": subset,
        "outcome": outcome,
        "n": int(len(part)),
        "events": int(y.sum()),
        "frozen_score_auc": auc,
        "frozen_score_auc_ci95": [auc_low, auc_high],
        "adjusted_score_odds_ratio_per_sd": float(np.exp(beta)),
        "adjusted_score_or_ci95_hc1": [float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))],
        "adjusted_score_p_hc1": float(fit.pvalues["score_per_sd"]),
        "refit_model_auc_apparent": float(roc_auc_score(y, probability)),
        "refit_model_brier_apparent": float(brier_score_loss(y, probability)),
    }


loadings = pd.read_csv(LOADINGS)
loadings = loadings.loc[loadings["gene_name"].notna() & loadings["gene_name"].ne("")].copy()
# Freeze the 200 largest absolute PC1 contributors without looking at GSE24080.
signature = loadings.sort_values("PC1_loading", key=np.abs, ascending=False).drop_duplicates("gene_name").head(200)
annotation = parse_annotation()
probes_for_gene: dict[str, list[str]] = {}
signature_genes = set(signature["gene_name"])
for probe, gene in annotation.items():
    if gene in signature_genes:
        probes_for_gene.setdefault(gene, []).append(probe)

metadata, probe_matrix = parse_series({p for probes in probes_for_gene.values() for p in probes})
gene_columns: dict[str, pd.Series] = {}
for gene, probes in probes_for_gene.items():
    present = [probe for probe in probes if probe in probe_matrix.columns]
    if present:
        gene_columns[gene] = probe_matrix[present].median(axis=1)
gene_matrix = pd.DataFrame(gene_columns, index=probe_matrix.index)

weights = signature.set_index("gene_name")["PC1_loading"].reindex(gene_matrix.columns)
# The predefined MAQC Training subset supplies platform centering/scaling;
# Validation samples do not influence this transformation.
metadata = metadata.set_index("geo_accession").loc[gene_matrix.index].copy()
training_ids = metadata.index[metadata["maqc_distribution_status"].eq("Training")]
training_expression = gene_matrix.loc[training_ids]
gene_mean = training_expression.mean(axis=0)
gene_sd = training_expression.std(axis=0, ddof=1).replace(0, np.nan)
z = (gene_matrix - gene_mean) / gene_sd
usable = weights.notna() & z.notna().all(axis=0)
weights = weights.loc[usable]
z = z.loc[:, usable]
score = z.to_numpy() @ weights.to_numpy() / np.sum(np.abs(weights.to_numpy()))
training_score = pd.Series(score, index=gene_matrix.index).loc[training_ids]
score = (score - training_score.mean()) / training_score.std(ddof=1)

metadata["age"] = pd.to_numeric(metadata["age"], errors="coerce")
metadata["efs_24m"] = pd.to_numeric(metadata["efs_milestone_outcome_(24_months)"], errors="coerce")
metadata["os_24m"] = pd.to_numeric(metadata["os_milestone_outcome_(24_months)"], errors="coerce")
metadata["pc1_transport_score"] = score
metadata.reset_index().to_csv(OUT / "gse24080_transport_scores.csv", index=False)

signature.assign(
    probe_count=signature["gene_name"].map(lambda gene: len(probes_for_gene.get(gene, []))),
    used=signature["gene_name"].isin(weights.index),
).to_csv(OUT / "commpass_pc1_transport_signature.csv", index=False)

results = []
for subset in ["Training", "Validation"]:
    for outcome in ["os_24m", "efs_24m"]:
        results.append(evaluate(metadata.reset_index(), outcome, subset))

summary = {
    "source_cohort": "CoMMpass RNA-seq; outcome-blind PC1 loadings",
    "external_cohort": "GSE24080 Affymetrix GPL570",
    "signature_rule_frozen_before_external_outcomes": "top 200 unique genes by absolute CoMMpass PC1 loading",
    "n_signature_genes": int(len(signature)),
    "n_signature_genes_mapped_and_used": int(len(weights)),
    "external_standardization": "probes collapsed by median; gene centering/scaling and final score scaling estimated in the predefined MAQC Training subset and applied unchanged to Validation",
    "results": results,
    "interpretation_boundary": "This tests molecular/prognostic transportability only. GSE24080 has no treatment arm, so it cannot validate a causal treatment effect or treatment-effect heterogeneity.",
    "model_boundary": "Frozen-score AUC is externally evaluated. Adjusted odds ratios and apparent multivariable metrics are refit within each external subset and are not external calibration estimates.",
}
with (OUT / "gse24080_transport_validation.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
