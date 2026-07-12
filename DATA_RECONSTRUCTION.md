# Data reconstruction and redistribution boundary

## Public repositories used

- MMRF CoMMpass clinical and open-access STAR-count expression data were
  obtained through the NCI Genomic Data Commons.
- GSE24080 was used for the prespecified prognostic validation.
- GSE19784 was audited for treatment-effect validation feasibility.
- GSE57317 was used as an independent disease-stage transport stress test.

The manuscript reports the accessions, cohort definitions, endpoints, and
analysis dates. Repository records can change; a future rerun should record the
retrieval date and retain a local checksum manifest for the downloaded inputs.

## Deliberately excluded classes

- raw repository downloads and API response snapshots;
- case, sample, aliquot, and file identifiers;
- patient-level clinical audit and treatment-label tables;
- sample-level molecular scores and transport predictions;
- expression matrices and sample manifests;
- large gene-loading matrices not required to verify reported aggregate results.

These exclusions do not imply that the source repositories are non-public.
They are a conservative release decision that separates transparent analysis
code and reported aggregate results from redistribution of record-level data.

## Expected local inputs for a full rerun

The scripts themselves define the precise project-relative filenames. In broad
terms, a full reconstruction requires the GDC clinical response, the GDC open
gene-expression file response and downloaded STAR-count files, plus the GEO
series matrices and platform annotations for the named accessions. Running
`run_analysis.sh` without those reconstructed inputs is expected to fail early.

