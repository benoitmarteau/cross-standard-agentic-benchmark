# Cross-standard agentic benchmark

Benchmark and agent code for **"Benchmarking Clinical Agentic AI Retrieval Across
Healthcare Data Standards"** (IEEE BHI 2026).

The benchmark asks the same clinical questions of the same MIMIC-IV patients
through five query surfaces: raw relational tables, OMOP by standard concept,
OMOP by source code, FHIR over REST, and SQL-on-FHIR. Every question carries an
executable reference query per standard, and every agent is scored against its
own standard's ground truth.

## Status

Code release in preparation. This repository will hold the question templates,
the reference-query generators, the scorer, and the agent code.

Patient-derived records are **not** distributed here. MIMIC-IV, its OMOP Common
Data Model build, and its FHIR representation are credentialed-access resources
on PhysioNet, and each user must complete the required training and data use
agreement and download them directly. Model weights likewise remain subject to
their own licences.

## Citation

Citation details will be added when the proceedings appear.
