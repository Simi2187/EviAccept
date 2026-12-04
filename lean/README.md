# Lean 4 formalization of the P3 core (ContractLemmas.lean)

Checked with Lean 4.34.1 (core library only, no Mathlib):

```
lean ContractLemmas.lean
```

No `sorry`, `admit` or user axioms; `#print axioms` shows that every theorem depends at most on Lean's standard
axioms (propext, Classical.choice, Quot.sound).

| Theorem | Statement | Corresponds to (paper's supplementary material) |
| --- | --- | --- |
| `elementwise_reuse_sound` | applicable, faithful evidence judges an elementwise claim exactly as full re-execution | Case 1 |
| `aggregate_rederive_sound` | a mean-over-elements aggregate re-derived on a subset of environments judges exactly as full re-execution | Case 2 (A6) |
| `pooled_reuse_sound` | a pooled statistic, reused only on the same environments, equals the recomputed one | Case 1, pooled |
| `pooled_subset_can_differ` | counterexample: without that condition a pooled statistic on a subset can differ | why pooled is never re-derived |
| `universal_subset` | satisfied universal claims are monotone under subsets | A7 |
| `failed_universal_subset_can_hold` | counterexample: a failed universal claim can hold on a subset, so failed universal evidence is revalidated rather than reused on a subset | A9 |
| `cutoff_unrecoverable` | if a target environment lies after the cut-off, no evaluation scoring the targets is admissible | Case 5 (ii), A8 |
| `weakening_after_result_illegal` | a weakening triggered by an evaluation result makes the migration illegal, also with goal approval | authorization rule (iii) |
| `same_statuses_same_decision`, `soundness` | equal obligation statuses give equal decisions; incremental accept implies full accept | Theorem 1 |

Modelling choices. Values, environments, materials and populations are abstract. "Faithful" evidence (stored values
equal recomputed values on the evidence's own scope) is a hypothesis that stands for assumptions A0, A1, A2 and A4,
which concern the implementation (digests, locality, determinism, label stability) and are checked by tests and
experiments, not in Lean. The mean-over-elements aggregator is abstract with a congruence property; `sumAgg` shows a
concrete aggregator satisfying it. The authorization model keeps only the weakening rule.
