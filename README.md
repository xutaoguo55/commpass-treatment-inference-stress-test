# CoMMpass treatment-inference stress test: public release candidate

This archive accompanies the manuscript **“Stress-testing precision treatment
inference from observational molecular-clinical data: a target-trial emulation
and transportability study in CoMMpass multiple myeloma.”**

It contains the analysis source code, aggregate machine-readable results,
manuscript figures, and the aggregate source-data workbook. It intentionally
does **not** redistribute patient-level clinical records, sample-level scores,
expression matrices, repository metadata snapshots containing case or file
identifiers, or raw GDC/GEO downloads.

## What can be checked directly

- All analysis decisions and estimators can be inspected in `analysis/`.
- The numerical results used by the figures can be checked in
  `aggregate_results/` and `source_data/Additional_file_2_source_data.xlsx`.
- The submitted figures are in `figures/`.
- `MANIFEST.sha256` records the exact archive contents.

## Reproduction boundary

The released scripts use project-relative paths and contain no local-machine
paths. A complete rerun additionally requires reconstruction of the public
MMRF CoMMpass/GDC and GEO inputs described in the manuscript and in
`DATA_RECONSTRUCTION.md`. Those inputs and patient-level derived intermediates
are excluded from this archive to minimize redistribution and re-identification
risk. Therefore, the archive is an auditable analysis release, not a bundled
copy of the patient-level source data.

Install the Python dependencies with `python -m pip install -r requirements.txt`.
The top-level `run_analysis.sh` documents the execution order, but it will stop
if the excluded inputs have not first been reconstructed.

## Citation and license

The code is released under the MIT License. Cite the versioned archival record
listed in the repository metadata once the DOI has been minted. The author list
and release metadata are recorded in `CITATION.cff`.
