# External raw prerequisites

Paths are relative to `02_REPRODUCIBILITY_PROJECT`:

- `dynamic_model_v1/faers_2016_2025/faers_2004_2025_target.sqlite`: normalized report database, not bundled.
- `work/report_only_cohort_rebuild_v1/outputs/source_faers_mapping.sqlite` and `target_faers_mapping.sqlite`: source/target report mapping databases, not bundled.
- `data/raw/faers_history/source_manifest_v1.json` and `dynamic_model_v1/faers_2016_2025/manifest.json`: original archive provenance, bundled; original local paths inside historic manifests document provenance and may require mapping to downloaded files.
- Official quarterly FAERS archives, including DEMO/DRUG/REAC/OUTC/INDI/RPSR inputs used by the original ingestion/context pipeline, must be obtained independently. Historical cutoffs are 2015Q4 and 2022Q4.
- Hepatic term definition configuration and its publisher XML source are bundled to preserve the original term extraction contract. Third-party vocabularies and source data retain their original rights.

The two identity/panel builders in `work/report_only_cohort_rebuild_v1/scripts` and ingestion modules in `scripts` preserve the original upstream code. Raw ingestion has broader external dependencies than the self-contained aggregate replay. No automatic download or full raw rebuild was executed by packaging.
