#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
REBUILD_EXPRESSION=0
if [[ "${1:-}" == "--rebuild-expression" ]]; then
  REBUILD_EXPRESSION=1
fi

for step in \
  analysis/00_scan_biodata_mining_corpus.py \
  analysis/01_audit_commpass.py \
  analysis/02_propensity_overlap_gate.py \
  analysis/03_crossfit_clinical_effect_gate.py; do
  "$PYTHON" "$step"
done

if [[ "$REBUILD_EXPRESSION" -eq 1 ]]; then
  "$PYTHON" analysis/04_stream_expression_matrix.py
elif [[ ! -s analysis/derived/commpass_primary_tpm_matrix.npz ]]; then
  echo "Missing cached expression matrix; rerun with --rebuild-expression" >&2
  exit 2
else
  echo "Using cached open-access CoMMpass expression matrix."
fi

for step in \
  analysis/05_qc_molecular_states.py \
  analysis/06_crossfit_molecular_hte_gate.py \
  analysis/07_grace_period_regimen_audit.py \
  analysis/08_grace_period_effect_sensitivity.py \
  analysis/09_asct_time_alignment_stress_test.py \
  analysis/10_equity_positivity_audit.py \
  analysis/11_audit_gse19784.py \
  analysis/12_validate_gse24080_transport.py \
  analysis/13_missing_outcome_sensitivity.py \
  analysis/15_validate_gse57317_stage_transport.py \
  analysis/14_make_main_result_figures.py; do
  "$PYTHON" "$step"
done

"$PYTHON" scripts/verify_project.py --allow-author-placeholders
echo "Analysis and machine-readiness verification completed."
