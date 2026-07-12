#!/usr/bin/env python3
"""Parse GSE19784 metadata and document what is and is not reusable."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources" / "GSE19784_series_matrix.complete.txt.gz"
OUT = ROOT / "analysis" / "derived"

metadata_rows = {}
characteristics = []
table_header = None
n_probes = 0
with gzip.open(SOURCE, "rt", errors="strict") as handle:
    for line in handle:
        if line.startswith("!Sample_"):
            parsed = next(csv.reader([line.rstrip("\n")], delimiter="\t", quotechar='"'))
            key, values = parsed[0].removeprefix("!Sample_"), parsed[1:]
            if key == "characteristics_ch1":
                characteristics.append(values)
            else:
                metadata_rows[key] = values
        elif line.startswith("!series_matrix_table_begin"):
            table_header = next(csv.reader([next(handle).rstrip("\n")], delimiter="\t", quotechar='"'))
        elif table_header is not None and not line.startswith("!series_matrix_table_end"):
            n_probes += 1

accessions = metadata_rows["geo_accession"]
n = len(accessions)
if any(len(row) != n for row in characteristics):
    raise ValueError("GEO characteristic row length mismatch")
if table_header is None or len(table_header) - 1 != n:
    raise ValueError("Expression table sample count mismatch")

samples = []
for index, accession in enumerate(accessions):
    sample = {"geo_accession": accession, "title": metadata_rows["title"][index]}
    for row in characteristics:
        value = row[index].strip()
        if not value or ":" not in value:
            continue
        key, content = value.split(":", 1)
        sample[key.strip().lower().replace(" ", "_")] = content.strip()
    samples.append(sample)
df = pd.DataFrame(samples)
df.to_csv(OUT / "gse19784_sample_metadata.csv", index=False)

survival_like = [column for column in df.columns if any(term in column for term in ["survival", "event", "pfs", "os", "follow"])]
summary = {
    "n_samples": n,
    "n_expression_probes": n_probes,
    "study_group_counts": dict(Counter(df.get("study_group", pd.Series(dtype=str)).dropna())),
    "iss_available": int(df.get("iss", pd.Series(dtype=str)).notna().sum()),
    "cluster_available": int(df.get("cluster", pd.Series(dtype=str)).notna().sum()),
    "survival_or_event_columns": survival_like,
    "treatment_mapping_status": "study_group is present, but group-to-regimen mapping must be sourced from trial documentation rather than guessed",
    "external_validation_status": "Expression and randomized study group are public; individual survival/event fields are absent from the GEO series matrix, so patient-level treatment-effect validation is not currently reproducible from GEO alone.",
}
with (OUT / "gse19784_audit_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
