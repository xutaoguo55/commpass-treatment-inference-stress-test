#!/usr/bin/env python3
"""Create a reproducible title-level map of the five-year BioData Mining corpus."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources" / "crossref_biodata_mining_2021-07-12_to_2026-07-12.json"
OUT = ROOT / "analysis" / "derived"
OUT.mkdir(parents=True, exist_ok=True)

patterns = {
    "machine_deep_learning": r"machine learning|deep learning|neural|transformer|xgboost|random forest",
    "graph_network": r"graph|network|interactome",
    "clinical_patient": r"electronic health|\behr\b|clinical data|patient",
    "explainability_fairness": r"explain|interpretable|fairness|equity",
    "survival_outcome": r"survival|prognos|mortality|outcome",
    "multiomics": r"multi-omics|multiomics|omics integration|transcriptom|proteom|metabolom",
    "causal_treatment_effect": r"causal|mendelian|target trial|treatment effect",
    "single_cell": r"single-cell|single cell",
    "calibration_uncertainty": r"calibrat|uncertainty|conformal",
    "longitudinal": r"longitudinal|time series|trajectory|weekly",
}

items = json.load(SOURCE.open())["message"]["items"]
rows, counts = [], Counter()
for item in items:
    title = (item.get("title") or [""])[0]
    lower = title.lower()
    labels = [name for name, pattern in patterns.items() if re.search(pattern, lower)]
    counts.update(labels)
    date_parts = ((item.get("published") or {}).get("date-parts") or [[None]])[0]
    rows.append({
        "year": date_parts[0],
        "doi": item.get("DOI"),
        "title": title,
        "categories": ";".join(labels),
        "url": item.get("URL"),
    })

with (OUT / "biodata_mining_five_year_corpus.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda x: (x["year"] or 0, x["title"])))

summary = {"n_records": len(rows), "category_counts": dict(counts)}
with (OUT / "biodata_mining_five_year_corpus_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))

