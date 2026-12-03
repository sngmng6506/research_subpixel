# Subpixel Localization Research

## Objective
Develop a theoretically grounded AI method for robust, continuous subpixel localization under uncertain image-formation physics. Primary targets: CVPR / ICCV / ECCV; NeurIPS / ICML / ICLR only if the contribution generalizes beyond vision. Theory first; architecture and performance experiments follow.

## Current status (2026-12-03; v21.5)
See [current research status](RESEARCH_STATUS.md) for the authoritative handoff. Exploratory theory and DIC diagnostics are complete for the current evidence set; research itself is not complete. Existing classical baselines are retained; learned-prior and synthetic-method expansion remains paused. The [reproducibility index](experiments/archive/README.md) preserves its stated v18.4 scope; the original ANNDSS logic diagnostic is recovered separately. No validated AI-specific contribution or submission readiness.

The separate [multi-point scope feasibility screen](research/MULTIPOINT_SCOPE_V201.md) closed generic grid-collision removal as a distinct contribution after identifying direct Piscis prior art (v20.2). No validated new contribution or replacement of the physical task; label-only consensus debiasing also closed (v20.3). NIST sample archives identified but not acquired; focal-reference and independent physical truth must be distinguished (v20.5). Separate simulator benchmark intake (v20.6) retrieved original Deep-STORM training images/coordinates and test images; actual per-frame test truth missing, official EPFL candidate archives pending. Matched-coordinate NAIRR-SMLM Airy/Gauss training images and labels now decoded (v20.7); simulator-only optical-domain diagnostic, not an isolated PSF intervention or physical validation. Frame attribution counterexample (v20.8) shows identical pooled coordinates and per-frame counts cannot certify framewise localization. Generator audit (v20.9) verifies pixel conventions, asymmetric Airy quadrature, artificial zero frame and strong same-emitter overlap across chronological splits; require independent scenes and a distinct recoverable mismatch beyond known classical corrections before scoring. Targeted prior-art screen (v21.0) identifies direct numerical-integration, confidence and self-supervised physics-learning overlap; pause separate simulator method development until a distinct residual mechanism and independent scene evidence exist. Pursue a different specific gap only with suitable benchmark evidence and defensible label semantics. Quantized original-label supervision (v21.4) distinguishes mean from tolerance identifiability, but generic dither/interval learning overlaps established current-status regression; no distinct candidate established. v21.5 audits a real conditional FP16 coordinate-export pathway and numerical tolerance loss; wider coordinate precision is established practice, retain as comparator preflight only.

Next work depends on concrete evidence, not additional synthetic variants:
- **Physical validation (primary):** independent measured displacement with uncertainty, noise/repeat frames and optics evidence. See [evidence gate](research/EVIDENCE_GATE_V169.md), [acquisition handoff](research/DATA_ACQUISITION_V170.md) and [provisional prospective protocol](research/PROSPECTIVE_VALIDATION_GATE_V124.md). Existing DIC sequences are not independent confirmation. The SUN-DIC stationary estimator comparison (v19.2) is complete; do not treat common apparent motion as error or tune Sample6 further. [KITopen capacitive-reference candidate](research/DATA_ACQUISITION_V170.md#v194--independent-capacitive-reference-candidate-2026-12-03) identified; archive and independent synchronized labels remain unverified.
- **Industrial dimensional-reference feasibility (separate):** [v21.1 washer CMM candidate](research/DATA_ACQUISITION_V170.md#v211--independent-industrial-dimensional-reference-candidate-2026-12-03): original workbook and four image files retrieved; v21.2 confirms all 45 spreadsheet formulas conflict with README normalization, two actual PNG rasters decoded. v21.3 confirms legacy CCD4 CMM values are exactly twice workbook normalized values for all 45 matching IDs, not independent labels. Author/CMM report clarification needed for radial/diametral definition, calibration, image mapping, uncertainty and common comparator contract before scoring. Not independent displacement validation.
- **ANNDSS comparator:** [v18.6 capture handoff](research/ANNDSS_SELECTOR_AUDIT_V185.md#artifact-recovery-and-capture-handoff-2026-12-03); original diagnostic code/report recovered, actual trained predictions not obtained. Require pinned original MATLAB execution or verified original prediction export before further comparison.
- **LIIF-S comparator:** [reproduction audit](research/LIIFS_REPRODUCIBILITY_V178.md); require complete original checkpoint, DIC integration, provenance, usage permission and compatible runtime. No original localization score reproduced.

Do not reopen suspended method development without new evidence or an explicit researcher-directed scope decision. These are separate dependencies; comparator reproduction alone cannot satisfy the physical validation gate.

## Research record
- [Theory and open questions](research/THEORY.md): compact mathematical record (v4.3).
- [Factorial residual diagnostic](research/FACTORIAL_DIAGNOSTIC.md): first synthetic image-domain comparison, including negative learning-necessity result.
- [Held-out model-family diagnostic](research/MISSPECIFICATION.md): predeclared negative gate for current residual learning candidate.
- [Coupled-edge diagnostic](research/COUPLED_EDGE.md): narrow-line ambiguity and learning gate.
- [Benchmark protocol](research/BENCHMARK_PROTOCOL.md): modern refinement prior art, reference-label audit and proposed fixed-coarse relative correspondence track.
- [First real Middlebury Q diagnostic](research/MIDDLEBURY_Q_DEV.md): PFM correction, paired scene results and tail-error analysis.
- [Reliability diagnostic](research/RELIABILITY_DIAGNOSTIC.md): scene-held-out contextual shrinkage and all-match limitation.
- [Reliability ablation](research/RELIABILITY_ABLATION.md): local vs extra-search features, direct/mixture baselines, robust optimization limitation.
- [MAE refinement and proposed validity focus](research/MAE_REFINEMENT.md): converged smooth surrogate and non-accuracy research hypothesis.
- [Validity protocol](research/VALIDITY_PROTOCOL.md): scene-level statistical calibration, tolerance acceptance and physical validity research gate.
- [Physical validity](research/PHYSICAL_VALIDITY.md): conditional continuous disparity sets and wrong-model counterexample.
- [Paired photometric validity](research/VALIDITY_INTERVENTION.md): real repeatability failure and independent motion-data feasibility gate.
- [DIC calibration budget](research/DIC_CALIBRATION_BUDGET.md): physical-length reference audit and fixed-label-budget evaluation.
- [DIC transfer protocol](research/DIC_TRANSFER_PROTOCOL.md): frozen exposure split and matched target calibration budgets.
- [Transfer information](research/TRANSFER_INFORMATION.md): conditional calibration bounds and narrow learning contribution gate.
- [Post-calibration information value](research/POST_CALIBRATION_VALUE.md): task-specific prior utility and correlated-noise baseline.
- [Calibration contribution gate](research/CALIBRATION_CONTRIBUTION_GATE.md): fixed-tolerance evidence requirements, direct comparators and stop criteria.
- [Fourier comparator](research/FOURIER_COMPARATOR.md): conventional bias-prevention comparator preparation and software checks.
- [Spectrum comparator](research/SPECTRUM_COMPARATOR.md): reference-spectrum phase-response inversion and software checks.
- [Symmetric comparator](research/SYMMETRIC_COMPARATOR.md): midpoint/prefilter software checks and direct LIIF-S overlap.
- [Novelty gate](research/NOVELTY.md): initial related-work screen and rejection criteria.
- [Research decisions and roadmap](research/ROADMAP.md): direction, limitations, next milestones.
- [AGENTS.md](AGENTS.md): research documentation rules.

The central task is **localization**, not full camera calibration, unrestricted physical-model discovery, or image reconstruction. No novelty or top-conference readiness is established yet.

## Theory checks
Run `python experiments/phase_oracle.py` with NumPy installed. Synthetic coordinate checks only, not optical-image performance benchmarks. Run `node experiments/observability_checks.mjs` for algebraic risk/ambiguity checks. Run `node experiments/physical_bias_checks.mjs` for ideal integrated-edge phase-bias checks. Run `node experiments/composition_checks.mjs` for sensor-interaction and exposure-cancellation checks.

Run `node experiments/factorial_diagnostic.mjs` for the deterministic anchored image-domain diagnostic; recorded metrics in `experiments/results/factorial_diagnostic.json`.

Run `node experiments/misspecification_diagnostic.mjs` for the three-seed held-out family test; complete metrics in `experiments/results/misspecification_diagnostic.json`.

Run `node experiments/ordinal_acquisition_checks.mjs` for monotone-response ordinal interval checks; results in `experiments/results/ordinal_acquisition_checks.json`.

Run `node experiments/spatial_ordinal_checks.mjs` for single-image slanted-edge coverage and symmetry-mismatch checks; metrics in `experiments/results/spatial_ordinal_checks.json`.

Run `node experiments/spatial_context_checks.mjs` for curved-edge row-area identities and analytic spatial-context risk checks; metrics in `experiments/results/spatial_context_checks.json`.

Run `node experiments/joint_geometry_blur.mjs` for the small single-image joint contour/blur diagnostic; metrics in `experiments/results/joint_geometry_blur.json`.

Run `node experiments/task_directed_model_checks.mjs` for local analytic risk and constructed near-indistinguishable image pairs; metrics in `experiments/results/task_directed_model_checks.json`.

Run `node experiments/task_representation_checks.mjs` for algebraic task-sufficiency and transfer counterexamples; results in `experiments/results/task_representation_checks.json`.

Run `node experiments/coupled_edge_diagnostic.mjs` for the three-seed narrow-line paired-world diagnostic; metrics in `experiments/results/coupled_edge_diagnostic.json`.

Run `node experiments/run_stereo_refinement.mjs --self-test` for fixed-coarse evaluation smoke checks. Real-data commands, dependencies and official archive links are in [BENCHMARK_PROTOCOL.md](research/BENCHMARK_PROTOCOL.md).

For the end-to-end synthetic file integration check: `python -m pip install numpy pillow`, then `python experiments/test_middlebury_q.py`. For actual official Q development data on a networked machine: `python experiments/run_middlebury_q.py --root data/middlebury_q --output results/middlebury_q_dev --download` (requires Pillow and Node; output must be new). See protocol for provenance and limits.

Run `python experiments/dic_preflight.py --self-test` to verify input-audit software. For actual DIC data, follow [DIC execution readiness](research/DIC_EXECUTION_READINESS.md) before the frozen Stage A protocol. The preflight detects a specific unsupported-flat-target failure in the frozen estimator; it does not certify physical validity.

## Historical status (v4.4; superseded by current handoff)
Theoretical design and exploratory diagnostics. Current residual-regression candidate failed the predeclared gate; active acquisition suspended as primary track. Unknown-contrast coupled-edge universal recovery rejected in the relaxed model. Generic residual neural development suspended; proposed next feasibility track is local relative correspondence in existing rectified image pairs; independent single-image absolute labels remain unresolved. Local batch runner and file-based synthetic end-to-end test completed. User-uploaded Q archives evaluated after PFM unit correction; first real development scores recorded, 9 nonempty scenes. Scene-held-out contextual shrinkage improves conditional localization, not all-match MAE. Local-only shrinkage competitive; smooth robust surrogate certified to stated numerical tolerance. Validity-centric statistical baseline shows high coverage but poor useful tolerance acceptance with current coarse matcher; physical feasible sets derived but ordinary ZNCC competitive and model mismatch invalidates certificates. Real paired photometric tests show agreement cannot certify accuracy; blind physical certificate suspended. Controlled relative displacement DIC evaluator implemented and synthetic smoke-tested; DIC transfer evaluator implemented and smoke-tested; user deferred data upload, empirical track paused. Direct literature screen narrows candidate to residual phase-prior transfer beyond classical bias prediction; conditional error bounds and post-calibration information criterion derived. Evidence and stop criteria consolidated; next action frozen real DIC evaluation when available, no more theoretical variants or architecture; separate classical Fourier, spectrum, midpoint and prefilter comparators prepared and software-tested, not evaluated on real data; LIIF-S prior art identified. Comparator expansion paused until actual DIC; input preflight implemented and tested (v4.4); novelty not established. Locked held-out testing, exact paper reproduction and stronger baselines pending. Previously discussed synthetic pilot results are exploratory and require source/provenance verification before being used as evidence.
