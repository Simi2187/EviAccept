# Reusing validation evidence in scientific agents under changing requirements

Code, contracts, benchmark and frozen data manifests for the paper

> Q. Huang, F. Xiong, X. Luo, J. Dang and L.-J. Zhang, "Reusing validation evidence in scientific agents under
> changing requirements," submitted to *Knowledge-Based Systems*.

The method is called EviAccept in the paper. Its implementation is the package `breeding_cc`.

The repository contains:

- the deterministic control plane, which authorises contract changes, decides whether each piece of evidence still
  applies and runs the remaining validation incrementally;
- the prediction and validation capabilities;
- the 225-episode contract-change benchmark, with its rice and missing-capability blocks;
- the comparison baselines, the migration chains and the stress tests;
- the expensive-validator timing runners;
- the LLM agents (B0, B0-R) and the contract generators;
- the matched soybean comparison and the two ozone studies;
- the held-out audit plan and a Lean 4 formalisation of selected applicability lemmas.

Run results are not included. The scripts below regenerate them.

## Layout

| Path | Content |
| --- | --- |
| `breeding_cc/contracts` | contract schema and model |
| `breeding_cc/evolution` | semantic diff, authorisation rules, migrations, intent rendering |
| `breeding_cc/verification` | validators, evidence applicability, obligation judgement |
| `breeding_cc/dependency` | typed dependency graph, incremental validation, comparison baselines |
| `breeding_cc/harness` | evidence store, snapshots, sealed data access, acceptance decision |
| `breeding_cc/capabilities` | genomic prediction (kernel ridge with GCV, group mean + ridge) |
| `breeding_cc/agents` | LLM client, LLM agents B0 and B0-R, contract generator |
| `contracts/` | season contracts (T1/T2/T3) |
| `benchmark/` | benchmark episodes, discriminating subset, audit plan |
| `data/manifests/` | frozen splits, identifier mappings, QC and missingness reports per crop |
| `scripts/` | data preparation, benchmark construction and experiment runners |
| `controlled_comparison/` | matched soybean comparison, independent check, provenance and restart experiments |
| `air_quality/` | New York ozone windows |
| `connecticut_ozone/` | replay of Connecticut's 2023 wildfire exclusion request |
| `lean/` | Lean 4 formalisation of selected applicability lemmas (`lean ContractLemmas.lean`, Lean 4.34.1, core library only) |

In `data/manifests/`, `split_frozen_copy.json` is the reference copy that the scripts compare against to confirm the
frozen split has not been altered, and `data/manifests/soybean/split_dev_noMI.json` is the development-split variant
used by the pilot scripts.

## Setup

```
conda env create -f environment.yml -n cc
conda activate cc
```

The matched soybean comparison and the two ozone studies need only the Python standard library (Python 3.10 or
later).

### Data

All datasets are public. They are not redistributed here, so download them from their providers.

| Place under | What to download |
| --- | --- |
| `data/raw/soybean_soynam/` | From SoyBase, https://data.soybase.org/annex/Glycine/max/projects/SoyNAM/ : `SoyNAM_all_familes_phenotype_data.tsv.gz`, `SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz`, `SoyNAM_parents_4312_SNP_genotypes_Wm82.a2.tsv.gz` and `SoyNAM_parent_codes.xlsx`, plus Table S1 of Diers et al., *G3* (2018) as `Diers_et_al_G3_2018_Table_S1.xlsx` |
| `data/raw/maize_g2f/` | Genomes to Fields maize, CyVerse Data Commons, https://doi.org/10.25739/78mn-4394 : the `Training_data` and `Testing_data` folders |
| `data/raw/rice_irri/` | IRRI elite rice, supplementary files of Nguyen et al., *Rice* 16:7 (2023), https://doi.org/10.1186/s12284-023-00623-6 : the six supplementary files `12284_2023_623_MOESM1_ESM.xlsx` to `MOESM6_ESM.zip` |
| `air_quality/ozone.csv` | R's built-in `datasets::airquality` (New York, May–September 1973); see below |
| `connecticut_ozone/daily.csv`, `annual.csv` | EPA AirData 2023 files `daily_44201_2023.zip` and `annual_conc_by_monitor_2023.zip` from https://aqs.epa.gov/aqsweb/airdata/download_files.html ; see below |

`data/raw/source_manifest.json` lists the SHA-256 digest of every raw breeding file used in the paper, and
`python data/make_source_manifest.py` computes the digests of your copies. The frozen manifests in `data/manifests/`
were built from these files with `scripts/run_inventory.py`.

The ozone inputs are created from the downloads by two scripts, which check the digests of the files used in the
paper:

```
# New York: export airquality from R with write.csv(datasets::airquality, "airquality.csv"), or download
# https://vincentarelbundock.github.io/Rdatasets/csv/datasets/airquality.csv
python air_quality/prepare_data.py airquality.csv

# Connecticut: the source digests are in connecticut_ozone/airdata_sources.json
python connecticut_ozone/extract_airdata.py daily_44201_2023.zip annual_conc_by_monitor_2023.zip --out connecticut_ozone
```

### LLMs

API keys are read from environment variables and are never stored or logged.

| Model configuration | Environment variables |
| --- | --- |
| `deepseek-flash`, `deepseek-v4-pro` (and their `-nothink` and `-rules` variants) | `BVG_API_KEY` |
| `gpt-5.2`, `gpt-5.2-high`, `gpt-5.2-rules` | `BVG_GPT_KEY`; optional `BVG_GPT_BASE_URL` for an OpenAI-compatible endpoint (default `https://api.openai.com/v1`) |
| `claude-sonnet-5.5` | `BVG_CLAUDE_KEY`, `BVG_CLAUDE_BASE_URL` (an OpenAI-compatible chat-completions endpoint) and optional `BVG_CLAUDE_MODEL` |

Local models are served with llama.cpp. Set `BVG_LLAMA_SERVER` (server binary) and `BVG_MODELS_DIR` (GGUF files),
and optionally `BVG_CONTEXT` and `BVG_NGL`.

## Reproducing the results

Workflow benchmark (run from the repository root):

```
python scripts/run_t2_base.py maize            # base prediction runs (also soybean, rice)
python scripts/run_benchmark.py                # EviAccept and the baselines on the 225 episodes
python scripts/run_benchmark.py --episodes benchmark/episodes_rice.json --out runs/benchmark_rice
python scripts/run_benchmark.py --episodes benchmark/episodes_rq4.json --out runs/benchmark_rq4     # missing capability
python scripts/derived_baselines.py            # B1, B2, B5
python scripts/derived_auth_baselines.py       # baselines with an authorisation step
python scripts/run_full_key_cache.py all       # full-key cache B4* and B4*+A
python scripts/evidence_level_errors.py        # obligation-level comparison with full re-execution
python scripts/run_timing.py 3                 # repeated timing of the five strategies
python scripts/run_timing_bootstrap.py 3       # timing with bootstrap validators
python scripts/run_timing_refit.py 3           # timing with validators that refit the prediction model
python scripts/run_migration_chains.py         # seven-step migration chains
python scripts/run_stress_tests.py             # stress episodes (run from a disposable copy; see the script)
```

LLM agents and contract generation:

```
python scripts/run_rq0_benchmark.py deepseek-flash --reps 3          # B0; local models by GGUF name
python scripts/run_rq0_benchmark.py gpt-5.2 --reps 3 --out runs/rq0_gpt52
python scripts/run_rq0_benchmark.py deepseek-flash-rules --reps 3 --out runs/rq0_rules             # B0-R
python scripts/run_rq0_benchmark.py gpt-5.2-high --subset benchmark/discriminating_episodes.json --reps 3 --out runs/rq0_gpt52_high
python scripts/run_rq0_benchmark.py claude-sonnet-5.5 --subset benchmark/discriminating_episodes.json --reps 3 --out runs/rq0_claude
python scripts/run_rq1_benchmark.py deepseek-flash --reps 3                     # explicit requests
python scripts/run_rq1_benchmark.py deepseek-flash --reps 3 --style colloquial  # colloquial requests
```

The benchmark runner is resumable. It skips episodes that already have a graded record.

Matched soybean comparison and ozone studies (after preparing the data as described above):

```
python controlled_comparison/run.py --output controlled_comparison/results.json
python -m unittest discover -s controlled_comparison
python controlled_comparison/assurance_examples.py --output traces.json
python controlled_comparison/independent_check.py --output independent.json
python controlled_comparison/boundary_check.py
python air_quality/run.py --output ozone.json
python connecticut_ozone/replay.py --output connecticut.json
```

`controlled_comparison/README.md` describes the provenance and restart experiments. `air_quality/protocol.md`
describes the New York workload.

The final audit (`scripts/final_audit.py`) releases held-out labels once per frozen candidate and logs every
release. It is included so that the protocol can be inspected.

Results are written to `runs/` and to the output paths given above. The repository contains the code needed to run
the experiments. Scripts that only format the paper's tables and figures are not included.

## License

MIT License; see `LICENSE`. The datasets remain under the terms of their providers.
