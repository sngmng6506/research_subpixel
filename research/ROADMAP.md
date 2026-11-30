# Research roadmap (2026-11-30)
Goal: AI top-conference contribution grounded in subpixel localization, not camera reconstruction. CVPR/ICCV/ECCV primary; general ML venues conditional on broader methodological novelty.

| Decision | Rationale |
|---|---|
| Theory before performance | Derive estimator and its limits before choosing architecture/loss |
| ERF is baseline, not mandatory starting model | Unknown imaging physics; residual may miss location-aligned errors |
| Physical primitives allowed to compose | Capture realistic nuisance/interactions; full symbolic discovery is not the task |
| Task-relevant geometry/physics | Preserve continuous displacement response while limiting nuisance sensitivity |
| Distinguish local and absolute results | Known relative shifts do not establish absolute calibration |

## Milestones
- T0 local formulation, bias, ambiguity, robust oracle: derived; established theory, not novel.
- T1 task-relevant risk and misspecification bounds: derived for fixed local estimator.
- T2 compositional generalization: mixed derivative bound and counterexample derived; global and learning results open.
- T3 global scalar minimax characterization, finite nonlinear bounds and cycle/anchor consistency: derived; symmetric unknown PSF point-sampling ambiguity gives p/4 noiseless worst-case absolute error (restricted model class, novelty unverified).
- T3b fixed full-fill aperture: conservation estimator, tail/noise bound, generic finite-window ambiguity derived. CIS (2025 preprint) is a mandatory baseline; area summation is not novel. The point-sampling p/4 lower bound does not automatically transfer.
- T3c upper-bandlimit class: constructive finite-window ambiguity persists even with known full-fill aperture; with no uniform upper blur bound and any positive bounded noise, worst-case scalar absolute risk equals half the coordinate interval width. Derived, not a theorem for a particular optical pupil.
- T3d moment-bounded symmetric PSF measure relaxation: exact finite SOCP at fixed coordinate, certified outer coordinate enclosure via Lipschitz subdivision, and conditional coverage of learned priors derived. Generalized moment optimization and conformal inverse-problem UQ are established prior art.
- T3e task-directed scalar response calibration: exact clip-expectation identity, same-PSF monotonicity, interpolation/noise/drift bounds, and reference-functional ambiguity certificate derived. Strong non-neural calibration baseline is mandatory.
- T3f local Gaussian context-gain identity derived; strict improvement requires overlap with localization-relevant nuisance direction. Not novel estimation theory.
- T4a initial primary-source/abstract novelty screen recorded in [NOVELTY.md](NOVELTY.md); several proposed novelty claims rejected, remaining hypothesis unverified. Next: fixed-budget episodic task and full-text comparison. Sensor-response uncertainty remains open.
- T4b complete full-text/citation-graph review of related work (subpixel keypoint learning, shift equivariance, nuisance-tangent/robust statistics, compositional generalization, physics-aware inverse problems). Acceptance: primary-source comparison and defensible research gap.
- T5a phase-aware relative supervision: population spectral observability, optimal single-shift design for finite harmonic band, finite-support rank condition and ridge-adaptation candidate specified. Assumes stationary integer-equivariant response; no novelty or empirical claim.
- T5b Fourier correction oracle implemented; six synthetic-coordinate check groups passed; exact source blob verified. Errors-in-variables bound derived and SPIFF assumption comparison recorded. Independent proof review and full literature audit still open.
- T5c directional shrinkage risk, prior mismatch and exact noiseless query-specific coefficient-ball certificate derived; five algebraic sanity-check groups passed. Nullspace learning and learned subspace priors are established, not novelty.
- T5d edge-difference centroid bias spectrum derived; Gaussian truncation bound, full-fill cancellation, full affine-span counterexample and forward/inverse distinction recorded. Ideal edge numerical sanity checks passed; conditional empirical-Bayes baseline specified. No new AI method established.
- T5e normalized sensor nonlinearity and gain/response interactions, finite-anchor unknown-response ambiguity, and two-exposure polynomial cancellation derived; five constructed numerical sanity checks passed. Radiometric calibration is established prior art.
- T5f initial anchored absolute image-domain factorial diagnostic executed: [FACTORIAL_DIAGNOSTIC.md](FACTORIAL_DIAGNOSTIC.md). Context ridge improves on target-only ridge, but known-family parametric fit wins at equal context budget; no AI necessity established. Spatial gain breaks stationarity. Relative-only, Fourier shift adaptation and conditional empirical Bayes remain untested.
- T5g completed: [MISSPECIFICATION.md](MISSPECIFICATION.md). Three-seed held-out family diagnostic fails predeclared learning-necessity gate. Residual ridge does not consistently beat matched flexible physical fitting; paired conditional bootstrap intervals include zero. Suspend neural escalation for current residual-regression candidate. Flexible response monotonicity, full conditional Fourier EB, relative-only track and independent review remain open.
- T5h shared monotone-response ordinal localization: exact deterministic noiseless minimax frame-budget bounds (fixed W/[2(K+1)], adaptive W/2^(K+1)); bounded intensity/shift/drift guarantee derived; numerical order/interval sanity checks passed. Bisection is a non-learned baseline, not AI novelty.
- T5i decision: suspend active acquisition as primary track; real shared-reference and precision protocol not established, no distinctive AI advantage shown. Retain as optional metrology baseline, not proven infeasible.
- T6a single-image 2D straight edge: relaxed symmetric monotone ESF ordinal halfplane feasibility derived; 1152 valid synthetic episodes covered, but area baseline much more accurate. Asymmetric response counterexample: narrow intervals with zero coverage at 15 rows/slope .23. Spatial phase diversity is established in slanted-edge metrology, not AI novelty.
- T6b curved-edge spatial context: exact ideal row-area response, fixed-window bias/variance, local quadratic correction and curvature/blur ambiguity of area summaries derived; deterministic numerical checks passed. Adaptive bandwidth and curvature correction are established.
- T6c continuous row variance curvature identity derived; reduced 45-image, three-seed full-image joint geometry/blur diagnostic completed after larger run timed out. Classical joint fit improves area summaries in tested groups; weak curvature yields unstable vertical blur estimates; horizontal Laplace mismatch worsens localization. No AI advantage evaluated. Partial-area/Zernike and adaptive model selection remain open.
- T6d task-directed scalar bounded-nuisance shrinkage, exact local bounded-noise coordinate enclosure and two-world absolute-risk lower bound derived; constructed nonlinear image pairs checked. Classical shrinkage improves fixed-linear worst-case risk, not a new AI method. No noisy performance experiment.
- T6e fixed-linear task-relevant residual prediction: geometry-equivariant estimator class and conditional mean risk characterized; exact PCA/nonlinear/transfer counterexamples checked. Conditional regression and supervised dimension reduction are established, no AI novelty claimed.
- T6f next go/no-go: identify a concrete physical mechanism with transferable nonlinear conditional position bias and independently calibrated labels. Predeclare same-input comparisons against affine/ridge, polynomial/kernel, robust covariance and joint contour/blur fit. Close this candidate if no realistic protocol or distinct advantage; retain v1.7 failed gate.
- E0 reproduce prior synthetic pilot with code, configs/seeds and result files; prior chat results not verified in repo.
- E1 only after theoretical design: synthetic factorial holdout, oracle and calibrated real-image evaluation (relative vs absolute), then 2D tasks and modern baselines.

## Stop conditions
If unseen compositions are indistinguishable under permitted observations, report ambiguity rather than claim recovery. If simple factorial augmentation/robust regression explains improvements, reassess novelty. No top-conference readiness claim without verified literature and strong experiments.
