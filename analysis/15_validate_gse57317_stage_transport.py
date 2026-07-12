#!/usr/bin/env python3
"""Evaluate a frozen CoMMpass PC1 direction in treated GSE57317 patients.

GSE57317 uses a different public intensity scale from GSE24080 despite sharing
GPL570. We therefore log2-transform its raw-scale matrix and perform outcome-
blind within-cohort gene standardization before applying the frozen loadings.
The result tests prognostic direction transport across disease stage, not a
locked absolute risk model or treatment-effect transport.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index


ROOT = Path(__file__).resolve().parents[1]
SRC_TRAIN = ROOT / "sources" / "GSE24080_series_matrix.complete.txt.gz"
SRC_TEST = ROOT / "sources" / "GSE57317_series_matrix.txt.gz"
ANNOTATION = ROOT / "sources" / "GPL570.annot.gz"
LOADINGS = ROOT / "analysis" / "derived" / "commpass_outcome_blind_pca_loadings.csv"
OUT = ROOT / "analysis" / "derived"
RNG = np.random.default_rng(20260712)


def annotation_map() -> dict[str, str]:
    mapping = {}
    with gzip.open(ANNOTATION, "rt", errors="strict") as handle:
        reader = csv.DictReader((x for x in handle if not x.startswith(("#", "!", "^"))), delimiter="\t")
        for row in reader:
            probe, symbol = row.get("ID", "").strip(), row.get("Gene symbol", "").strip()
            if probe and symbol and "///" not in symbol:
                mapping[probe] = symbol
    return mapping


def parse_series(source: Path, wanted: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata: dict[str, list[str]] = {}
    characteristics: list[list[str]] = []
    samples = None
    probes, values = [], []
    in_table = False
    with gzip.open(source, "rt", errors="strict") as handle:
        for line in handle:
            if line.startswith("!Sample_"):
                row = next(csv.reader([line.rstrip("\n")], delimiter="\t", quotechar='"'))
                key = row[0].removeprefix("!Sample_")
                if key == "characteristics_ch1":
                    characteristics.append(row[1:])
                else:
                    metadata[key] = row[1:]
            elif line.startswith("!series_matrix_table_begin"):
                samples = next(csv.reader([next(handle).rstrip("\n")], delimiter="\t", quotechar='"'))[1:]
                in_table = True
            elif in_table and line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                row = line.rstrip("\n").replace('"', "").split("\t")
                if row[0] in wanted:
                    probes.append(row[0])
                    values.append(np.asarray(row[1:], dtype=float))
    if samples is None or not values:
        raise ValueError(f"Could not parse {source.name}")
    accessions = metadata["geo_accession"]
    records = []
    for i, accession in enumerate(accessions):
        rec: dict[str, object] = {"geo_accession": accession, "matrix_sample": samples[i]}
        for row in characteristics:
            text = row[i].strip()
            if ":" in text:
                key, val = text.split(":", 1)
                rec[key.strip().lower().replace(" ", "_")] = val.strip()
        records.append(rec)
    matrix = pd.DataFrame(np.vstack(values).T, index=accessions, columns=probes)
    return pd.DataFrame(records).set_index("geo_accession"), matrix


loadings = pd.read_csv(LOADINGS)
signature = (loadings.loc[loadings["gene_name"].notna() & loadings["gene_name"].ne("")]
             .sort_values("PC1_loading", key=np.abs, ascending=False)
             .drop_duplicates("gene_name").head(200))
probe_to_gene = annotation_map()
probes_for_gene: dict[str, list[str]] = {}
for probe, gene in probe_to_gene.items():
    if gene in set(signature["gene_name"]):
        probes_for_gene.setdefault(gene, []).append(probe)
wanted = {p for probes in probes_for_gene.values() for p in probes}


def collapse(probe_matrix: pd.DataFrame) -> pd.DataFrame:
    data = {}
    for gene, probes in probes_for_gene.items():
        present = [p for p in probes if p in probe_matrix.columns]
        if present:
            data[gene] = probe_matrix[present].median(axis=1)
    return pd.DataFrame(data, index=probe_matrix.index)


train_meta, train_probe = parse_series(SRC_TRAIN, wanted)
test_meta, test_probe = parse_series(SRC_TEST, wanted)
train_gene, test_gene = collapse(train_probe), collapse(test_probe)
common = train_gene.columns.intersection(test_gene.columns)
weights = signature.set_index("gene_name")["PC1_loading"].reindex(common).dropna()
train_gene, test_gene = train_gene[weights.index], test_gene[weights.index]

# The two GEO matrices use incompatible public intensity scales. GSE57317 is
# raw-like (large positive intensities), so preprocessing is performed without
# outcomes: log2(x + 1), followed by within-cohort gene z-scores.
if np.nanquantile(test_gene.to_numpy(), 0.99) > 100:
    test_gene = np.log2(test_gene + 1.0)
test_mu = test_gene.mean(axis=0)
test_sd = test_gene.std(axis=0, ddof=1).replace(0, np.nan)
usable = test_sd.notna() & test_gene.notna().all(axis=0)
weights, test_mu, test_sd = weights[usable], test_mu[usable], test_sd[usable]
test_z = (test_gene[weights.index] - test_mu) / test_sd
test_score = test_z.to_numpy() @ weights.to_numpy() / np.abs(weights.to_numpy()).sum()
test_score = (test_score - test_score.mean()) / test_score.std(ddof=1)

test_meta["os_time_days"] = pd.to_numeric(test_meta["os_time"], errors="coerce")
# GEO labels this field "os censored": 1 denotes censored, 0 denotes death.
test_meta["os_event"] = 1 - pd.to_numeric(test_meta["os_censored"], errors="coerce")
test_meta["pc1_transport_score"] = test_score
analysis = test_meta.dropna(subset=["os_time_days", "os_event", "pc1_transport_score"]).copy()

cox_data = analysis[["os_time_days", "os_event", "pc1_transport_score"]]
fit = CoxPHFitter().fit(cox_data, duration_col="os_time_days", event_col="os_event", robust=True)
beta = float(fit.params_["pc1_transport_score"])
se = float(fit.standard_errors_["pc1_transport_score"])
cindex = float(concordance_index(analysis["os_time_days"], -analysis["pc1_transport_score"], analysis["os_event"]))

draws = []
for _ in range(2000):
    idx = RNG.integers(0, len(analysis), len(analysis))
    part = analysis.iloc[idx]
    if part["os_event"].nunique() == 2:
        draws.append(concordance_index(part["os_time_days"], -part["pc1_transport_score"], part["os_event"]))
ci = np.quantile(draws, [0.025, 0.975])

analysis.reset_index().to_csv(OUT / "gse57317_stage_transport_scores.csv", index=False)
summary = {
    "source_score": "top 200 unique genes by absolute outcome-blind CoMMpass PC1 loading",
    "normalization": "outcome-blind log2(x+1) for raw-like intensity scale, then within-GSE57317 gene z-scores and final score z-score",
    "external_cohort": "GSE57317, 55 previously treated TT6 multiple-myeloma patients",
    "n": int(len(analysis)),
    "deaths": int(analysis["os_event"].sum()),
    "n_signature_genes_mapped_and_used": int(len(weights)),
    "harrell_c_index": cindex,
    "harrell_c_index_bootstrap_ci95": [float(ci[0]), float(ci[1])],
    "cox_hazard_ratio_per_external_score_sd": float(np.exp(beta)),
    "cox_hr_robust_ci95": [float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))],
    "cox_p_robust": float(fit.summary.loc["pc1_transport_score", "p"]),
    "interpretation_boundary": "Small independent test of frozen prognostic direction after unsupervised platform harmonization; not a locked absolute-risk model and no treatment-effect validation.",
}
with (OUT / "gse57317_stage_transport_validation.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
