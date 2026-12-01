# DIC real-data diagnostic v5.3 (2026-12-01)
Development only; no AI novelty claim. Actual uploaded 12-condition DIC data, 45 target frames per condition. Odd anchors, 22 even query frames, nested budgets 1/2/4/8/16/23, tau=.1 um, exposure-held-out transfer. Source labels are additional cost.

## Reproducibility
Previous local symmetric raw report contains only five conditions although its summary contains twelve. Recomputed Gaussian one-sided from all 540 raw target images using algebraically equivalent grid-ZNCC (sigma .8, 1/128 px, nine patches). Exact agreement on 225 retained positions and all 72 previous condition-budget scale MAEs. Other symmetric methods not independently recovered. Transcribed local implementation, not exact original CLI execution.

## Results
Gaussian scale MAE by budget: .0351/.0328/.0319/.0310/.0306/.0306 um; 9/12 passing at every budget. Adaptive phase transfer: .0345/.0340/.0325/.0287/.0290/.0281; passing 9/8/9/9/9/9. No aggregate success benefit; 50/x2 passes at budget 4 with joint or adaptive, while other conditions fail at that budget. At budget 1, 50/x1,x2,x4 fail all Gaussian policies.
Spectrum: 12 conditions, six synthetic analytic shift checks pass, both inverses used on 4860/4860 patches each. Budget 1 scale/adaptive MAE (um) and adaptive passing: parabola .0994/.0347 10/12; spectral parabola .0909/.0496 6/12; exact linear .1968/.3018 0/12; spectral linear .2505/.3192 0/12. Periodic model mismatch is a hypothesis, not identified cause.
Fourier128: six synthetic shift checks pass; local execution timed out after 3/12 real conditions. Budget 1 scale MAE/max um: 1000/x1 .032681/.102094 fail; x2 .026713/.070123 pass; x4 .036611/.083420 pass. No full comparison or exposure transfer inference.

## Decision
Finish Fourier and recover remaining symmetric raw outputs, preserve exact source and data hashes, verify matched protocol. No neural escalation. Distinguish random error vs repeatable phase bias under independent acquisitions; current conditions do not establish cross-device generalization. Local reports and scripts not committed in this step; this note is a compact record only. Existing results are exploratory and not independent validation.
