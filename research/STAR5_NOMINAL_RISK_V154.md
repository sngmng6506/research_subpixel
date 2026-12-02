# Nominal uncertainty diagnostic (v15.4 empirical track, 2026-12-02)
EMPIRICAL retrospective diagnostic, same generated Star5 scene and 197 centers as v153; no independent confirmation. Question: do classical residual, Gauss-Newton nominal SE, condition and fixed Even4/Extended disagreement predict tolerance failure? Before execution fixed nominal 1.96*SE interval, acceptance when halfwidth <= historical tolerance .1/8.3 px, AUROC (higher score predicts failure), lowest-SE floor(N/2) subset. No learned parameters, no truth-based threshold selection, no new fitting. Preserve two-frame information budget for each fit; disagreement costs two fits. No use of noise image as extra reference. Reference and target gradients/noise not independent in actual fitting; no independently justified noise covariance or deformation bound.

Method: reconstruct normalized residual r and projected target Jacobian J at stored v153 parameters (cubic spline, centered/unit-norm intensities, derivative step .001). SE=sqrt((r^T r)/(N-2-p) * [(J^T J)^(-1)]_00), computed via SVD; p=number of warp coefficients. N-2-p nominal residual dof removes two normalization directions and fitted parameters. This is a plug-in iid tangent-space approximation, not a valid physical confidence interval under interpolation, noisy reference, correlation, nonlinear fit or misspecification. Check rank/condition, no exact degrees-of-freedom or Gaussian coverage claim. Truth 0/.5 for scoring only; tolerance numeric not physical scale. Four software checks (inverse formula, AUC order, ties, rank rejection); 4728 reconstruction assertions across 2364 stored fits (loss and condition match). Original TIFFs, prior source and pilot hashes verified; direct report hash matches v153. Actual container execution; no new estimator runs. Historical theory/roadmap relevant portions checked, no exhaustive audit/new novelty screen.

Results (coverage out of197, noise/def; accepted and failures among accepted noise/def):
affine9 184/161; 0/0, 0/0
affine29 188/24; 196/2, 153/111
even4 185/173; 0/0, 0/0
quadratic 184/159; 0/0, 0/0
union 183/176; 0/0, 0/0
extended 181/179; 0/0, 0/0.
Each accepted/failure pair is count, not ratio with zero denominator. Affine29 deformation: median nominal SE .0050051 px vs median abs error .0282762 px; 111/153 accepted exceed tolerance. Noise: 2/196 accepted exceed tolerance. Even4: 0 nominal accepts in both pairs, though 151/197 deformation estimates satisfy tolerance. Deformation AUROC loss/SE/condition/disagreement:
affine9 .57187/.59740/.42641/.61789
affine29 .74086/.70538/.46851/.42796
even4 .57256/.57371/.51195/.58033
quadratic .64007/.76142/.57555/.64328
union .60033/.63942/.53802/.65897
extended .57867/.68077/.53100/.68077.
Even4 lowest-SE98:20 failures vs 46/197 overall; modest ranking only. Quadratic lowest-SE98:17 failures vs 67/197 overall; no rule selection on these results. These are descriptive correlated spatial samples, not independent calibration, not uncertainty guarantee. Low observed coverage and overconfidence counterexample do not establish universal failure of uncertainty estimators. No AI novelty or physical validity.

DERIVED interpretation: under fixed linearized normalized residual model r=J delta + d + eps, full rank J, LS coordinate error contains e0^T J^+ d; fitted residual contains (I-JJ^+)d only. If d=J a, residual unchanged yet coordinate bias a0 arbitrary within modeled displacement restrictions. This is the existing aligned-discrepancy argument (C12a, v3.5 related), not a new claim. Need independent bound or observably informative physical context before claiming coverage.

Reproduce in local /mnt/data/star5: OPENBLAS_NUM_THREADS=1 python risk_audit.py --out NEW.json. Dependencies direct_polynomial.py/json, pilot.json, ../files TIFFs, NumPy/SciPy/Pillow. SHA256 risk_audit.py 29a306e65549cc78219bf572a75ed3f73f518991aba43596aafffed4e97695d7; risk_audit.json bb2407a8280af224c468f524fd86bd8ea594ec2453ba9b75370f81155b5675c0; direct_polynomial.json ef7b712a4e7d3a0f6dc819015c6db7d0b5a4d62bf11e86074d03f4cdcd93ecc0. Code and full report local, not uploaded raw.

Decision: reject naive GN plug-in intervals as universal tolerance certificate; do not calibrate or learn model selection on same 197 points. Current Star5 scene can diagnose failure, cannot establish transfer. Next prioritize independent scene/physical-condition datasets already available if recoverable, or measured nuisance/noise bounds. Freeze candidate rules on separate development before confirmation; retain direct polynomial comparator and v124 physical gate. No architecture escalation; preserve C1–C22 and any concurrent theory.
