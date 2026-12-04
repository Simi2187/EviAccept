# Matched soybean comparison

Run from the repository root with Python 3.10 or later, after placing the SoyNAM and G2F files under `data/raw/` (see the top-level README). The reference run used Python 3.12.14. Only the standard library is required.

```sh
python controlled_comparison/run.py --output controlled_comparison/results.json
```

The provenance commands and tests below read this output. Python or platform differences in floating-point arithmetic can affect last digits and the resulting prediction digests. The command independently tests each incremental output against clean re-execution (identical statuses and decisions, absolute value tolerance 1e-12). Run with assertions enabled, as in the command above.

## Undefined-correlation regression tests

Run `python -m unittest discover -s controlled_comparison -v` from the project root. Five tests exercise the same execution and decision code as the comparison. The three-observation fixture uses yields 1, 2 and 3 and predictions 5, 5 and 5. Its expected output is a passing quality check, two undefined correlations (JSON `null`), two failed correlation statuses and a contract decision of `stop`. Both cold re-execution and incremental validation exercise this case, including rebuilding and hitting a previously recorded result. The fixtures also cover removal or retention of an undefined component, samples with fewer than three pairs, unavailable data, constant observations and constant training dosages. A constant training dosage gives an intercept-only fit. These tests are separate from the 73 soybean changes.

For this experiment, both correlation validators require three pairs and positive variance in both variables in each requested environment. The mean records individual undefined components as well as defined ones, so restriction can clear a failure. A readable but undefined correlation is a failed obligation. The access gate returns `defer` before validation when the inputs cannot be read.

## Validator qualification and diagnostic traces

```sh
python controlled_comparison/assurance_examples.py --output traces.json
```

The QC registration binds the exact evaluator source, form, version and fixed parameters. The recognised finite interval tests each prediction independently. Only a prior pass for that same registration, with unchanged inputs and restricted scope, can transfer. The distance-from-current-mean form reads the population and requires fresh validation on a smaller scope. The results contain one registration for the main comparison and the matching key for each of the 39 transfers. An edit to the evaluator source, including whitespace, changes the key. The counterexample also checks a new version, changed bounds and loss of the stored binding in the regression suite.

The diagnostic example joins observed maize hybrids to the usable identifier map. For NYH3_2015 and CG108 the map contains one observed usable hybrid. Excluding that hybrid in memory produces an empty target. Keeping the original map and supplying an empty prediction set exposes a missing prediction. The example reports a planning failure only if the prediction remains missing after the supplementary round. The missing predictions and the mapping edit are controlled inputs. The trace reconstructs the documented failure mode without access to the historical episode log.

## Seven-parent derivation and restart

From this directory, use these separate invocations:

```sh
python read_evidence.py results.json --export checkpoint.json
python workflow_followup.py resume checkpoint.json --output next.json
python workflow_followup.py granularity --output guards.json
```

The reader also accepts the standalone checkpoint as its sole input. Copying the reader and either JSON input to an empty directory suffices to check the mean. The restart and sensitivity commands need the raw data and project code.

The Iowa episode's `mean_record_id` identifies an arithmetic-mean record in `iowa_checkpoint.records`. Its seven parents each name an environment, a Pearson value, the family-set digest, the partition's observation digest, the prediction artifact digest and the source-input manifest digest. IDs are SHA-256 digests of canonical JSON, with sorted keys and compact separators. `manifest_id` binds the target scope and three current output records. For each referenced object the reader checks its content hash, dependency bindings, the population and the exact retained environment set. The seven values are averaged as exact fractions of their stored binary values, independently of the validator's `fmean` implementation. The audit checks consistency of the supplied records. Authenticating the publisher or independently estimating each component from raw data requires additional evidence.

The new process verifies the recorded predictor, evaluator identity and inputs through the reuse checks, restores the prediction artifact and obligation records from the saved state, and removes family NAM 10. The result identifies the old quality record as its evidence parent and the two old correlation records as superseded. Clean execution is run separately as a numerical comparator. The default 73 comparisons use the whole observation table as a dependency. The supplemental sensitivity supplies per-environment digests to the same execution path. A changed retained partition causes conservative revalidation. Each environment digest covers all its ordered material, group and yield rows. No wall-clock saving is asserted.

## Scope

This post hoc program implements the three reuse policies described in the paper. It is a stand-alone reference implementation developed with OpenAI Codex assistance. The predictions, validators, evidence payloads, warm snapshot, authorization gate and input-access gate are shared. The experiment is separate from the original EviAccept benchmark and its planner.

Each policy receives a warm Boolean quality-check record, the per-environment correlations and their mean, and one pooled scalar. The control named `components` can recover a mean by looking up the recorded components. The policy named `rules` can also carry a successful universal check to a subset. The clean reference (`full`) rebuilds and revalidates each evaluable request. A full validator call counts once, regardless of its input size. Counts exclude warm-up, cached arithmetic, digest computation and lookups. They do not measure elapsed time.

## Output

The top-level summary counts episodes, prediction builds, and validator executions by change class and policy. Each episode also includes the changed family/environment or, for a synthetic genotype correction, the family, material ID and one-based marker index. Evaluated outcomes include a prediction digest, the actions, values and primary threshold statuses for the three claims, and a retrospective decision at 0.02. Denied and unavailable requests produce no values. The separate failed_universal_guard entry injects one negative predicted value and checks that removing its family clears the failure, whereas removing a different family preserves it. These two guard checks are outside the 73 episodes. The primary correlation threshold is zero. The soybean comparison reads the four archived soybean files below. The diagnostics also read the listed maize files. Synthetic changes are applied in memory.

| Input relative to project root | SHA-256 |
|---|---|
| data/manifests/soybean/split_frozen.json | 9a9bc43dbed13174a725ebb00bb715bbdf71bed713f1353b1fe9603b7c114809 |
| data/manifests/soybean/id_mapping.csv | 9ae76fbc07592cb13b64b506f807089d5d4a48fc957bbaa5aff6e012ce6e1d51 |
| data/raw/soybean_soynam/SoyNAM_all_familes_phenotype_data.tsv.gz | 65b7ca9635f0aebd411fad84b3d212f13c8f9c5df0ca381a117def995ebdb0e8 |
| data/raw/soybean_soynam/SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz | 1b5d81274bae01b2a2cc013db1b80c3354af6b9d502cd964a0a0458bdb6770c4 |
| data/manifests/maize/id_mapping.csv | 080857180286232e5de480f45d0e7f48d0bc38f194d2a9e47307b36898b49dcd |
| data/manifests/maize/split_frozen.json | fecb8643cf60e888b39581ef0bc97583fd5d8f9eb9d373983f10e810b694055e |
| data/raw/maize_g2f/Training_data/1_Training_Trait_Data_2014_2023.csv | f206848428c9e7ff330716b0fc46ed78590deeb6dd38433b0b1b23a0390a21fb |
