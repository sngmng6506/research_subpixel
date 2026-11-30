# T9j — Evaluation validity contract (v4.5)

Decision: preserve v3.7 and its comparators byte-for-byte. This is a prospective protocol, not a revised estimator or an empirical result. First real archive audit remains the next scientific step.

## Contract
Separate input support, numerical execution, ambiguity diagnostics, and physical correctness. A finite estimate is not a certificate of the latter. Use the complete predetermined condition/frame/patch/method/budget universe; retain failures in that universe.

| Status | Meaning | Action |
|---|---|---|
| invalid_input | malformed or nonfinite input, unsupported patch | block |
| invalid_candidate | undefined normalized score enters candidate selection | block affected evaluation |
| ambiguous_candidate | multiple indistinguishable best candidates under declared numerical tolerance | record and review; no physical uniqueness claim |
| search_boundary | coarse or refinement optimum at search endpoint | record and review; not proof of out-of-range motion |
| numerical_failure | solver failure or nonfinite result | block affected evaluation |
| unobservable_scale | existing anchor energy below frozen threshold | block affected budget/transfer |
| computed | finite result with supported numerical operations | eligible only after data/protocol review |

These labels are proposed for a versioned successor; frozen scripts do not emit them. Do not retrospectively relabel a frozen run as a validated successor run.

## Score semantics
ZNCC is defined only when both centered norms exceed the declared threshold. Invalid candidates must be represented separately from scores: -1 is a legitimate anticorrelation, not a missing-value marker. The current preflight checks existence of a supported integer candidate, not validity of every candidate or interpolated score. A successor must explicitly check score support at integer and refinement evaluations; the parabolic fit requires three valid scores. Do not silently replace invalid neighboring scores with zeros or a fallback estimate. The aggregation contract must retain all nine planned patch statuses; no implicit available-case median.

A numerical tie tolerance must be fixed before real-data inspection and is not a statistical uncertainty threshold. A unique grid maximum does not imply continuous or physical identifiability. Boundary findings do not prove failure in themselves.

## Reporting and release gate
For every method and budget retain intended count, computed count, failure counts by reason, frame/patch IDs, input and code hashes, and label IDs. Do not publish a conditional MAE as an unconditional result. Any blocked cell prevents the primary complete-case comparison until a versioned protocol is agreed; descriptive conditional results must identify denominators. For a future selective estimator, report acceptance and tolerance-success over the entire intended population separately.

Before a successor replaces any frozen code, require fixtures for flat reference/target, mixed valid and invalid candidates, valid anticorrelation, exact ties, boundary maxima, nonfinite inputs/results, interpolation support, patch aggregation failure, zero anchor energy, and unchanged valid-input estimates where the algorithm is unchanged. Test actual entrypoints and transfer integration; preserve old results and separately label successor outputs. No performance or physical validity claim follows from these checks.

## Next action
No additional comparator or AI architecture. On DIC upload run v4.4 preflight and manual physical reference audit first. If the frozen protocol is blocked, use this contract to design a separately versioned evaluator before interpreting performance. No successor code or tests executed in this documentation step.
