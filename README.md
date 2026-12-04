# Subpixel Localization Research

## Active research direction (2026-12-04)
**Prediction-Preserving Physical Concept Reparameterization** — user-approved PR1–PR2. Reorganize frozen model representations into physically grounded optical/geometry blocks while preserving predictions; validate finite physical interventions rather than claiming interpretability from coordinate labels. [Active PR and historical evidence](research/RESEARCH_DIRECTION.md). Subpixel metrology first, pretrained vision backbone/VLM conditional. No established novelty or empirical validation.

## Historical architecture direction (2026-12-04)
**Physics-Guided Neural Architecture for Subpixel Localization** — user-approved A1 exploration. Test physical inductive bias against matched classical and learned controls for precision, data efficiency and OOD. [Historical A1 and prior results](research/RESEARCH_DIRECTION.md); continuous tracking is downstream. No established novelty or measured advantage. The following earlier direction is historical.

## Historical research direction (2026-12-03)
**Physics-Informed Subpixel Localization under Imperfect Physical Priors**

Develop a theoretically grounded AI method that uses incomplete imaging physics to infer continuous relative subpixel displacement, without reconstructing the entire imaging system. Target CVPR / ICCV / ECCV; no established contribution yet.

**Research question:** Can learning the task-specific discrepancy between nominal and true physical displacement response improve localization beyond matched classical calibration and direct learned predictors?

Initial scope: fixed coarse alignment, two patches, signed 1D residual displacement, same texture and optics within a pair, conditions vary between setups. Learn the conditional physical response correction and invert it analytically. This is a candidate, not a verified method.

- [Active direction, mathematical candidate and milestones](research/RESEARCH_DIRECTION.md)
- [Current status and historical evidence](RESEARCH_STATUS.md)
- [Physical evidence gate](research/EVIDENCE_GATE_V169.md) · [Acquisition handoff](research/DATA_ACQUISITION_V170.md)

**Historical task:** user-approved [PX1 physically grounded explanations of frozen metrology AI](research/PHYSICAL_EXPLANATION.md). Explore physical-unit response identifiability under incomplete physics, not a new localizer; PX1 gives exact mixed-intervention rank and bounded-Jacobian explanation set, no established novelty or empirical validation. M0–M8 paused. Historical [subpixel metrology problem discovery M0/M1](research/METROLOGY_PROBLEM_SCREEN.md). Prior-art screen rejects generic dimension-centric, illumination compensation and calibration selection claims; M2 finds direct illumination-correction/edge-quality overlap and a pure-gain Poisson sufficiency null; no eligible raw reference data verified. Short perturbation-based calibration-transfer candidate paused. M3 retrospective common-failure audit gives >=29.07% accepted midpoint failure for a fixed agreement gate from v156/v157 aggregates; next needs distinct-estimator physical signed repeats or original report recovery. M4 derives exact crossed-frame covariance, minimal 2x2 variance contrasts, acquisition allocation and shared truth bias bounds for arbitrary fixed nonlinear estimators; no image experiment or established novelty. M5 identifies a restricted strain–asymmetric optical phase ambiguity (even with known MTF and no alias); physical significance and originality unverified. M6 proves finite-tone ambiguity even for analytic PSFs, continuous band-gap ambiguity for a broader class, and complementary analytic/low-frequency uniqueness and conditional stability bound. M7 adds known-optics nonaliased finite-pixel ambiguity and exact energy-constrained displacement profile; practical magnitude and energy prior unverified. M8 removes global energy cap via exact amplitude-bounded optical feasibility, optimal finite-reference prediction and conditional guard-band certificate; useful physical radius not established. No physical validation. H-C1 paused, no final pivot or novel method. Historical [composition-aware representation gate H-C1](research/COMPOSITION_REPRESENTATION.md), building on v145–146/v150. C23 exact stacked-score all-or-nothing retention under joint unrestricted nuisances; C24 bounded-nuisance transition. C25–C26 compare exact reflection augmentation and structure at matched original-label budget: complete paired augmentation equals parity-constrained linear OLS; random partial augmentation incurs conditional excess risk. C27 derives an exact noninvertible two-pixel optical family: robust conservation representation beats misspecified nominal simulator population risk, but appropriate robust augmentation matches it. Next evidence-supported nonconservative mechanism only; no generic augmentation advantage, learned benefit or novelty established. Historical [pseudo-space theoretical gate H-P1](research/PSEUDO_SPACE_THEORY.md): P4–P6 derive computable spectral residuals, classical correction, sharp local smooth-alias minimax ambiguity and exact feasible interval. Alias-specific AI candidate closed under present evidence; no independently justified common residual law. Next requires independent physical bounds/signed repeats or explicit user decision on a different mechanism, not more arbitrary spectral priors. Earlier H-R1 response learner and step 5b acquisition dependency are preserved, paused during this focused theory extension. Provisional pre-scoring protocol specified; no verified eligible signed repeat blocks, no physical scoring or training. Step 4 identifies direct overlap with classical optimized motion filters and dynamic filters; the 86-parameter candidate is frozen, not a novel architecture. H-R1 requires observable noncollinear physical response and improvement over matched classical/direct learners; neither candidate is trained or novel by evidence. No dataset search or new performance benchmark until tied to the candidate. Historical negative findings and physical validation requirements remain binding; no new empirical results. [Pre-reset README (v21.5)](https://github.com/sngmng6506/research_subpixel/blob/1b67aa5e44961c97df37f1a1321cb4526291c845/README.md) preserves the detailed earlier handoff.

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
