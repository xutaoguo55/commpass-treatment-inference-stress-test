#!/usr/bin/env python3
"""Stream open GDC STAR-count files into a compact TPM matrix.

Only one primary bone-marrow expression file is selected per patient in the
prespecified clinical contrast. Raw 4-MB-per-sample files are never retained.
"""

from __future__ import annotations

import csv
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FILES_JSON = ROOT / "sources" / "gdc_mmrf_open_gene_expression_files_2026-07-12.json"
COHORT_CSV = ROOT / "analysis" / "derived" / "primary_contrast_design_cohort.csv"
OUT = ROOT / "analysis" / "derived"
URL = "https://api.gdc.cancer.gov/data/{}"


def selected_files():
    cohort = pd.read_csv(COHORT_CSV)
    wanted = set(cohort.loc[cohort.has_open_primary_gene_expression.eq(1), "case_id"])
    records = json.load(FILES_JSON.open())["data"]["hits"]
    choices = {}
    for record in records:
        for case in record.get("cases", []):
            case_id = case.get("case_id")
            if case_id not in wanted:
                continue
            samples = case.get("samples", [])
            primary_bm = [s for s in samples if s.get("sample_type") == "Primary Blood Derived Cancer - Bone Marrow"]
            primary_any = [s for s in samples if (s.get("sample_type") or "").startswith("Primary Blood Derived Cancer")]
            chosen_sample = (primary_bm or primary_any)
            if not chosen_sample:
                continue
            candidate = {
                "case_id": case_id,
                "case_submitter_id": case.get("submitter_id"),
                "sample_id": chosen_sample[0].get("sample_id"),
                "sample_submitter_id": chosen_sample[0].get("submitter_id"),
                "file_id": record["file_id"],
                "file_name": record["file_name"],
                "is_bone_marrow": bool(primary_bm),
            }
            current = choices.get(case_id)
            # Prefer bone marrow; then lexicographically first stable identifier.
            if current is None or (candidate["is_bone_marrow"] and not current["is_bone_marrow"]):
                choices[case_id] = candidate
            elif candidate["is_bone_marrow"] == current["is_bone_marrow"] and candidate["file_id"] < current["file_id"]:
                choices[case_id] = candidate
    return sorted(choices.values(), key=lambda x: x["case_id"])


def fetch(file_id, attempts=5):
    last = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(URL.format(file_id), headers={"User-Agent": "BioDataMining-MM/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read().decode("utf-8")
        except Exception as exc:  # network retry is intentional
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed {file_id}: {last}")


def parse_tpm(text, expected_gene_ids=None):
    # GDC STAR-count files begin with a provenance comment before the header.
    # Strip comments explicitly so DictReader sees the `gene_id` header.
    noncomment = (line for line in io.StringIO(text) if not line.startswith("#"))
    reader = csv.DictReader(noncomment, delimiter="\t")
    ids, names, types, values = [], [], [], []
    for row in reader:
        gene_id = row.get("gene_id", "")
        if not gene_id.startswith("ENSG"):
            continue
        ids.append(gene_id)
        names.append(row.get("gene_name", ""))
        types.append(row.get("gene_type", ""))
        try:
            values.append(float(row.get("tpm_unstranded") or 0.0))
        except ValueError:
            values.append(0.0)
    if expected_gene_ids is not None and ids != expected_gene_ids:
        raise ValueError("Gene order differs from reference GENCODE table")
    if not ids:
        raise ValueError("No ENSG rows parsed from GDC STAR-count file")
    return ids, names, types, np.asarray(values, dtype=np.float32)


records = selected_files()
if not records:
    raise SystemExit("No matching open primary expression files")

reference_text = fetch(records[0]["file_id"])
gene_ids, gene_names, gene_types, first_values = parse_tpm(reference_text)
if len(gene_ids) < 10_000:
    raise ValueError(f"Implausibly small gene table: {len(gene_ids)} rows")
matrix = np.empty((len(records), len(gene_ids)), dtype=np.float32)
matrix[0] = first_values


def worker(index_record):
    index, record = index_record
    text = fetch(record["file_id"])
    _, _, _, values = parse_tpm(text, expected_gene_ids=gene_ids)
    return index, values


with ThreadPoolExecutor(max_workers=8) as pool:
    futures = [pool.submit(worker, item) for item in enumerate(records[1:], start=1)]
    completed = 1
    for future in as_completed(futures):
        index, values = future.result()
        matrix[index] = values
        completed += 1
        if completed % 50 == 0 or completed == len(records):
            print(f"downloaded {completed}/{len(records)}", flush=True)

np.savez_compressed(
    OUT / "commpass_primary_tpm_matrix.npz",
    tpm=matrix,
    gene_id=np.asarray(gene_ids),
    gene_name=np.asarray(gene_names),
    gene_type=np.asarray(gene_types),
    case_id=np.asarray([r["case_id"] for r in records]),
    sample_id=np.asarray([r["sample_id"] for r in records]),
)

pd.DataFrame(records).to_csv(OUT / "commpass_primary_tpm_manifest.csv", index=False)

summary = {
    "n_cases": len(records),
    "n_bone_marrow": sum(r["is_bone_marrow"] for r in records),
    "n_genes": len(gene_ids),
    "matrix_shape": list(matrix.shape),
    "output": "analysis/derived/commpass_primary_tpm_matrix.npz",
}
with (OUT / "commpass_primary_tpm_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
