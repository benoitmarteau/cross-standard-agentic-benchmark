# Cross-Standard Clinical Agentic AI Benchmark

Benchmark, query adapters, reference-query generators, and evaluation suite for **"Benchmarking Clinical Agentic AI Retrieval Across Healthcare Data Standards"** (*IEEE EMBS International Conference on Biomedical and Health Informatics (BHI), 2026*; [OpenReview](https://openreview.net/forum?id=VCtNPy6mYz)).

## Overview

Does the data standard used to store clinical records affect how reliably LLM agents retrieve patient information? This benchmark evaluates open-weight LLM agents over the same clinical questions and the same underlying patients across five live query surfaces:

1. **Raw SQL (`raw`)**: Native MIMIC-IV relational tables served via PostgreSQL.
2. **OMOP CDM Standard (`omop_cdm`)**: OMOP Common Data Model queried via standardized vocabulary concepts.
3. **OMOP CDM Source (`omop_source`)**: OMOP Common Data Model queried via source codes.
4. **FHIR REST (`fhir`)**: HL7 FHIR R4 resources served via a live HAPI FHIR JPA REST server.
5. **SQL-on-FHIR (`fhir_sql`)**: Tabular SQL views projected over FHIR R4 resources.

Every question carries an executable reference query per standard, and each agent is scored against its own standard's ground truth. Across 10,000 MIMIC-IV patients, 857 questions, and 10 open-weight LLMs, healthcare data representation shifts F1 by **0.44 to 0.60**, whereas agentic scaffolding techniques add at most **0.24**. A synthetic **Synthea** track is also included for open, non-credentialed reproduction.

## Repository Structure

```text
pyproject.toml                  Package configuration and pytest settings
code/
  configs/                      Path configuration (CSDB_* env vars), model registry, experiment settings
  core/                         Agent loop, LLM client, ephemeral PostgreSQL/HAPI FHIR services, oracle, parser
  tests/                        Unit tests (parsing, metrics, scoring) and data-backed integration tests
data/
  raw_data/sources/adapters/    Query adapters for raw SQL, OMOP CDM, OMOP Source, FHIR REST, SQL-on-FHIR
  raw_data/sources/synthea*.py  Synthetic Synthea cohort loaders, specs, and adapters
  GT/gtbuild/                   Per-standard reference query builders and question specifications
results/
  analysis/                     Evaluation runners, agent harnesses, scoring, aggregation, and plotting scripts
```

## Data Access & PhysioNet DUA Notice

**No patient-derived records are distributed in this repository.** MIMIC-IV v3.1, its OMOP Common Data Model build, and MIMIC-IV-on-FHIR are credentialed-access resources on [PhysioNet](https://physionet.org/). Users must complete the required CITI training and sign the PhysioNet Data Use Agreement before downloading the datasets locally.

Point the benchmark to your local dataset directories via environment variables (see `code/configs/paths.py`):

```bash
export CSDB_MIMIC_HOSP_DIR=/path/to/mimiciv/3.1/hosp
export CSDB_MIMIC_ICU_DIR=/path/to/mimiciv/3.1/icu
export CSDB_OMOP_DIR=/path/to/mimic_omop
export CSDB_MIMIC_FHIR_DIR=/path/to/mimic-iv-fhir/2.1/fhir
export CSDB_PG_BIN=/path/to/postgres/bin
export CSDB_HAPI_SIF=/path/to/hapi.sif
```

For open synthetic testing without credentialed access, set `CSDB_SYNTHEA_ROOT` and `CSDB_SYNTHEA_OMOP_DIR`.

## Running Unit Tests

Core unit tests (parsing, metrics, and cross-standard scoring) run without MIMIC-IV data or GPUs; integration tests that require local MIMIC-IV / OMOP / FHIR datasets skip automatically when the data directories are not configured.

```bash
pip install -e ".[test]"
pytest -q code/tests/test_parsing.py code/tests/test_metrics.py code/tests/test_xstd_score.py
```

## Citation

```bibtex
@inproceedings{marteau2026crossstandard,
  title     = {Benchmarking Clinical Agentic AI Retrieval Across Healthcare Data Standards},
  author    = {Marteau, Benoit L. and Li, Clara and Liang, Yishan and Tan, Sean Q. Y. and Nnamdi, Micky C. and Wang, May D.},
  booktitle = {IEEE EMBS International Conference on Biomedical and Health Informatics (BHI)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=VCtNPy6mYz}
}
```
