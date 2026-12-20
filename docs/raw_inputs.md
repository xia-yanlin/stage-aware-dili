# External raw prerequisites

Bundled derived tables under `data/` allow all 196 features, locked model inference, evidence exports, and R1 verification checks to run offline without report-level databases. Full raw-data reconstruction requires separately obtained external inputs placed in an external project snapshot (passed via `--raw-data-dir PATH` or `DILI_RAW_DATA_DIR`):

- Normalized FAERS SQLite database (`faers_2004_2025_target.sqlite`), not bundled.
- Source and target report-mapping SQLite databases (`source_faers_mapping.sqlite`, `target_faers_mapping.sqlite`), not bundled.
- Official FDA quarterly FAERS ASCII archives (DEMO/DRUG/REAC/OUTC/INDI/RPSR) through cutoffs 2015Q4 (development) and 2022Q4 (target). Archive provenance manifests are bundled under `configs/faers_history_source_manifest.json` and `configs/faers_2016_2025_manifest.json`.
- Prespecified 47-term hepatic MedDRA PT definition XML (`configs/dili_smq47.xml`) and FAERS contract configs (`configs/`) are bundled; third-party vocabularies and source data retain their original rights.

Upstream ingestion and cohort-panel builders are preserved under `src/faers/` and `src/cohort/`.
