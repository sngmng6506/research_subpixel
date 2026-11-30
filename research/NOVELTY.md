# Novelty gate — initial screen (2026-11-30)
Status: PARTIAL; primary-source abstracts/selected descriptions screened, not exhaustive full-text/citation-graph review. No validated novelty claim.

| Work | Established contribution / implication |
|---|---|
| [Subpixel Edge Localization with Statistical Error Compensation, 1996](https://re.public.polimi.it/handle/11311/691238) | Statistical systematic localization-error compensation, including camera calibration; simple learned bias correction is insufficient novelty. |
| [Ha et al., ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Ha_Accurate_Camera_Calibration_ICCV_2015_paper.pdf) | Known displayed patterns, Gaussian deconvolution, joint blur and subpixel feature localization; multiple observations with physics are established. |
| [Finn et al., MAML, ICML 2017](https://proceedings.mlr.press/v70/finn17a.html) | Few-shot regression/adaptation is established. |
| [Goal-oriented optimal experimental design, 2018](https://arxiv.org/abs/1802.06517) | Optimize uncertainty of quantity of interest rather than full inverse parameters; task-directed information selection alone is established. |
| [Chi et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Chi_Test-Time_Fast_Adaptation_for_Dynamic_Scene_Deblurring_via_Meta-Auxiliary_Learning_CVPR_2021_paper.html) | Self-supervised meta-auxiliary adaptation to unseen blurred images; test-time physics adaptation alone is insufficient. |
| [Kim, Pollefeys, Barath, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/10082_ECCV_2024_paper.php) | Detector-agnostic learned subpixel offsets optimized for downstream geometry; direct refinement baseline. Relative pose error is not independent absolute edge ground truth. |
| [Task-Driven Uncertainty Quantification in Inverse Problems via Conformal Prediction, ECCV 2024](https://arxiv.org/abs/2405.18527) | Task-level inverse-problem uncertainty; conformal + physics alone not novelty. |
| [LUNAR, Nature Communications 2026](https://www.nature.com/articles/s41467-026-73045-9) ([accessible record](https://pmc.ncbi.nlm.nih.gov/articles/PMC13376372/)) | Self-supervised neural-physics joint molecular localization and optical aberration estimation; especially close in spirit, but microscopy emission model differs from edge imaging. Publisher full-text retrieval failed; abstract/search evidence only. |

## Decision
Reject novelty claims based only on combining physics with neural regression, joint PSF estimation, calibration, few-shot learning, uncertainty sets, or task-oriented OED. The v1.0 context-gain identity is a useful analytical baseline, not new statistical theory.
Remaining hypothesis: learn geometry-calibrated context adaptation under a fixed support budget and unseen imaging families, using localization-relevant variation instead of full PSF reconstruction. This must show a distinct benefit over strong classical and learned context baselines; not yet a defensible paper contribution.
## Next
Full-text and forward/backward citation audit on direct subpixel/physics methods; define realistic episode and coordinate/shift labels. Equal acquisition and compute budgets; distinguish relative and anchored absolute tasks; held-out hardware, nuisance families and compositions. Reject if scalar calibration, conditional GLS, or standard meta-learning is sufficient. Avoid further optics-only derivations unless they change the method. No empirical result this step.

## Phase-bias prior-art screen (v1.1)
- [Feng et al., Accurate particle position measurement from images, 2007](https://pubmed.ncbi.nlm.nih.gov/17552822/): pixel locking and random errors explicitly studied.
- [Non-Bias-Limited Tracking of Spherical Particles, 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3353059/): pixel-grid-periodic bias recognized; full PMC text blocked during this session, abstract/search evidence only.
- [Single-pixel interior filling function (SPIFF), 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5240672/): existing pixel-bias detection/correction approach, direct comparator; full text access blocked in this session.
- [Analyzing the Effect of the Intra-Pixel Position of Small PSFs, 2023/2024](https://www.engineering.org.cn/engi/EN/10.1016/j.eng.2023.03.009): intra-pixel systematic error and ePSF calibration; shape-specific phase-bias correction is established.
- [Subpixel image registration with reduced bias, 2011](https://opg.optica.org/ol/abstract.cfm?uri=ol-36-5-763): half/quarter-pixel offset reference images already used for approximation bias correction; distinct from physically acquired shift supervision, but strong overlap in motivation.
- [Shortcut in DIC error assessment induced by image interpolation used for subpixel shifting, 2017](https://www.sciencedirect.com/science/article/pii/S0143816616304511): digital shift generation can itself affect measured bias; physical/synthetic pre-sampling shift distinction required.
Decision: do not claim novelty for periodic bias, correction tables, relative shifts, or Fourier analysis alone. Test context-conditioned low-dimensional adaptation with spectral coverage as a design constraint against fixed Fourier correction, SPIFF (where assumptions apply), direct neural adaptation and classical calibration. This is a focused candidate, not an established literature gap. Full-text and citation-graph audit remains incomplete.

## v1.2 SPIFF comparison
Rechecked Burov et al. (2017), https://pmc.ncbi.nlm.nih.gov/articles/PMC5240672/ and https://www.osti.gov/servlets/purl/1345416 : SPIFF integrates an estimated within-pixel position distribution to rescale toward uniform true-phase filling. This is a strong non-neural comparator when the true-phase distribution is uniform and the response is monotone. Known physical shift supervision does not need that distributional assumption for finite full-rank inverse regression, but requires shift labels; the population Fourier loss identity still assumes uniform true phases. No claim of superiority or novelty; compare under separate observation budgets and matched assumptions. Broader citation audit remains incomplete.

## v1.3 prior-learning screen
- [Schwab et al., Deep Null Space Learning for Inverse Problems (2019)](https://arxiv.org/abs/1806.06137): learned null-space completion preserves data consistency. Direct conceptual overlap; nullspace learning is not new.
- [Saunshi et al., ICML 2020](https://proceedings.mlr.press/v119/saunshi20a.html): sample-complexity benefit of subspace/meta-representation learning in a constructed linear task family.
- [Subspace Adaptation Prior for Few-Shot Learning](https://doi.org/10.1007/s10994-023-06393-y): learned initialization and adaptation subspaces are established.
- [Meta-Learning Priors Using Unrolled Proximal Networks, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f93df618c6907bc0a03222040d70d004-Abstract-Conference.html): learned prior and optimization-based few-shot adaptation are established.
Screened abstracts/primary records, not exhaustive. v1.3 identities are standard shrinkage and optimal recovery applied to phase correction. Reject a claim based solely on learned nullspace completion. The remaining hypothesis must demonstrate a physically justified, localization-specific transferable prior with measurable benefit over pooled/conditional empirical Bayes, matched meta-learning and fixed calibration at equal support budget. Query-specific certificates distinguish what data prove from what the learned prior predicts.

## v1.4 physical spectrum comparison
- [Minimum variance unbiased subpixel centroid estimation of point image limited by photon shot noise, JOSA A 2010](https://opg.optica.org/josaa/abstract.cfm?uri=josaa-27-9-2038): systematic center-of-mass bias compensation; direct overlap with Fourier bias analysis (point image rather than edge differences).
- [Robertson, Detector Sampling of Optical/IR Spectra, 2017](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/detector-sampling-of-opticalir-spectra-how-many-pixels-per-fwhm/530D2419763BAA8576733C007A865BBD): pixel phase/centroid bias and sawtooth weighting.
- [Unbiased centroiding of point targets close to the Cramer Rao limit, 2023](https://arxiv.org/abs/2307.09557): coarse sampling and ROI truncation bias with analytical variance and correction.
- [Micro-pixel accuracy centroid displacement estimation and detector calibration, 2011](https://arxiv.org/abs/1102.2248): Fourier representation and Taylor expansion of detector response variation.
Evidence: primary landing pages/abstracts and indexed descriptions checked, not complete full-text audit. Do not claim a new Fourier centroid theorem. v1.4 is a specific edge-difference baseline and counterexample to assuming globally low-rank coefficients from low-dimensional physics. AI hypothesis survives only if context predicts physically meaningful residual beyond analytic calibration and matched empirical Bayes.

## v1.5 radiometric calibration overlap
- [Debevec and Malik, SIGGRAPH 1997](https://doi.org/10.1145/258734.258884): multi-exposure camera-response and radiance recovery up to scale; [author PDF](https://people.eecs.berkeley.edu/~malik/papers/debevec-malik97.pdf).
- [Grossberg and Nayar, TPAMI 2003](https://cave.cs.columbia.edu/old/publications/pdfs/Grossberg_PAMI03.pdf): camera response recovery and ambiguity under exposure variation.
- [Grossberg and Nayar, TPAMI 2004](https://pubmed.ncbi.nlm.nih.gov/15641715/): modeling the space of response functions.
Primary records/abstracts checked, not full-text audit. Exposure-based response calibration and low-dimensional response priors are established. v1.5 finite-edge ambiguity and polynomial cancellation are derived diagnostic results, not verified novel contributions. Do not claim novelty for radiometric calibration; compare against it at equal acquisition budget. Next evaluate residual learnability and stationarity under controlled physical compositions.

## v1.8 active measurement overlap
- [Balcan, Beygelzimer, Langford, Agnostic Active Learning, 2006](https://www.cs.cmu.edu/~ninamf/papers/active-final.pdf): noiseless threshold bisection and logarithmic versus inverse-accuracy passive query complexity are established.
- [Ramdas et al., AISTATS 2014](https://proceedings.mlr.press/v33/ramdas14.html): minimax active/passive threshold estimation with feature noise.
- [Bisection Search with Noisy Responses](https://doi.org/10.1137/120861898): existing noisy bisection literature.
- [Computing c-optimal experimental designs using the simplex method of linear programming](https://www.sciencedirect.com/science/article/pii/S0167947308003320): task-specific linear functional measurement design is established.
Primary abstracts/indexed passages screened; no exhaustive citation audit. The v1.8 finite-frame lower bound and rank-based reduction concern a particular shared monotone edge model. Neither bisection nor task-directed acquisition constitutes AI novelty. Shared-reference feasibility and drift must be independently checked before further method development.

## v1.9 spatial edge prior art
- [Burns, Slanted-Edge MTF for Digital Camera and Scanner Analysis (2000)](https://www.imaging.org/common/uploaded%20files/pdfs/Papers/2000/PICS-0-81/1621.pdf): slanted-edge ESF oversampling established.
- [Modified slanted-edge method and multidirectional MTF estimation (2014)](https://doi.org/10.1364/OE.22.006040): slanted edge angle/noise and curved-edge effects studied.
- [Subpixel Localization of Isolated Edges and Streaks in Digital Images](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321028/): 2D image-moment/ramp subpixel methods, small patches.
- [Accurate subpixel edge location based on partial area effect](https://www.sciencedirect.com/science/article/pii/S0262885612001850): straight and circular edge geometry from pixel integration.
Evidence: indexed primary-source abstracts/passages, not full-text/citation audit. Spatial phase diversity and area conservation are established, not novelty. Relaxed symmetric ESF halfplane feasibility is derived here; novelty unverified. A tight region under incorrect response symmetry is not a confidence guarantee. Test geometry-aware sharing under actual mismatch against classical methods before claiming an AI contribution.

## v2.0 curvature and adaptive spatial context prior art
- [Trujillo-Pino et al., Accurate subpixel edge location based on partial area effect](https://www.sciencedirect.com/science/article/pii/S0262885612001850): subpixel position, orientation and curvature from partial-area imaging.
- [Subpixel edge extraction using third-order Taylor expansion and curvature correction (2011)](https://www.jstage.jst.go.jp/article/jjspe/77/8/77_8_793/_article/-char/en): explicitly corrects curved-edge localization bias.
- [Fan and Gijbels, Adaptive Order Polynomial Fitting (1995)](https://doi.org/10.1080/10618600.1995.10474678) and [Data-Driven Bandwidth Selection in Local Polynomial Fitting (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02034.x): local order/bandwidth selection by estimated bias and variance.
- [Subpixel Localization of Isolated Edges and Streaks in Digital Images](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321028/): Zernike/ramp and comparison with partial-area methods.
Primary records/abstracts checked; no full-text audit. Adaptive patch size and curvature correction are established. v2.0 area-summary ambiguity is a restricted derived result, not a theorem about full images. A useful AI contribution must go beyond classical joint contour/blur estimation and adaptive local regression.

## v2.3 task-directed representation prior art
- [Li, Sliced Inverse Regression for Dimension Reduction (JASA 1991)](https://doi.org/10.1080/01621459.1991.10475035): supervised dimension reduction is established.
- [A Review on Dimension Reduction](https://pmc.ncbi.nlm.nih.gov/articles/PMC3685755/): central mean subspace and related supervised methods.
- [Learned Full Waveform Inversion Incorporating Task Information for Ultrasound Computed Tomography](https://pmc.ncbi.nlm.nih.gov/articles/PMC11343509/): task-specific features and task-aware learning in inverse imaging are established.
Primary indexed abstracts/passages reviewed, not full-text audit. v2.3 geometry-equivariant estimator characterization and conditional mean decomposition are derived for fixed local linear experiment; do not claim novel general learning principle. Need a localization-specific physical transfer mechanism beyond ordinary supervised regression. No real data or verified AI novelty.

## v2.4 coupled-edge prior art (primary records/abstracts screened)
- [Steger, An Unbiased Detector of Curvilinear Structures, TPAMI 1998](https://www.computer.org/csdl/journal/tp/1998/02/i0113/13rRUyfbwrN) and [Removing the Bias from Line Detection, CVPR 1997](https://iuks.in.tum.de/_media/members/steger/publications/1997/cvpr-97-steger.pdf): explicit line model and subpixel width/position correction, including different lateral contrast. Mandatory comparator if reopened.
- [Steger, Unbiased extraction of lines with parabolic and Gaussian profiles](https://www.sciencedirect.com/science/article/pii/S107731421200118X): additional line-profile models and bias correction.
- [Submicrometer Linewidth Metrology In the Optical Microscope](https://pmc.ncbi.nlm.nih.gov/articles/PMC5286966/): physically meaningful edge definition, diffraction and calibration dependence of linewidth measurement.
- [Subpixel Localization of Isolated Edges and Streaks in Digital Images](https://www.mdpi.com/2313-433x/6/5/33): moment-based subpixel edge/streak methods.
Joint line width/position estimation not novel. Exact convolution-factor swap derived for relaxed linear incoherent model; no novelty claim, no specified optical pupil or actual hardware. Diagnostic does not implement Steger or establish neural advantage. Full-text review remains open.

## v2.5 modern refinement and benchmark screen
See [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for checked primary links and evidence boundaries. Keypt2Subpx (ECCV 2024), Efficient LoFTR (CVPR 2024), CoMatch (ICCV 2025), RoMa v2 (ECCV 2026) and [Generalized Closed-Form Formulae for Feature-Based Subpixel Alignment in Patch-Based Matching (IJCV 2025)](https://doi.org/10.1007/s11263-025-02457-9) directly overlap. The last paper sec. 7.1 explicitly evaluates fixed-inlier subpixel refinement on Middlebury Q and fractional-phase pixel-locking bias. Reject novelty based on either evaluation idea alone, learned offsets, feature correlation or generic uncertainty. Proposed fixed-coarse relative correspondence track is a feasibility study; no reproduced paper scores, exhaustive full-text audit or established research gap.

## v3.3 validity and risk-calibration overlap
Verified current primary records/abstracts: [VALIDITY_PROTOCOL.md](VALIDITY_PROTOCOL.md). Existing stereo confidence (Hu/Mordohai, Poggi et al.), task-driven conformal UQ (ECCV 2024), Conformal Risk Control (ICLR 2024), Learn then Test and hierarchical conformal inference preclude novelty claims based solely on confidence, task-specific intervals or scene grouping. Physical feasible-set and certified registration literature review remains open. Prior v1.8–v2.5 source checks have not been independently reverified in this step; treat earlier screening descriptions as provisional until primary-source audit. No novelty established.

## v3.4 physical feasible sets overlap
[PHYSICAL_VALIDITY.md](PHYSICAL_VALIDITY.md) records checked search excerpts for CFNet CVPR 2021, possibility-theory stereo confidence intervals (arXiv:2404.06273), cost-curve ambiguity (ISPRS 2021), set-membership localization (2011). Exact continuous bounded photometric projection is equivalent to profiled L-infinity cost sublevel. Neither multimodal sets nor feasibility alone establishes novelty. No exhaustive review, no real verified bounds, no AI contribution.

## v3.5 calibrated motion and repeatability overlap
[VALIDITY_INTERVENTION.md](VALIDITY_INTERVENTION.md) records verified official Middlebury variant list and Baldi et al. (2022, DOI 10.1016/j.dib.2022.108156) primary indexed article, data repository DOI 10.17632/2423jdt345.1 directly opened; also iDICs and NIST DIC Challenge 2.0 records. Noise/interpolation bias, known-motion benchmarking and metrological efficiency already established. Repeatability vs common error decomposition is standard algebra. No claim of novelty in this distinction or ordinary intervention benchmarks. Data not acquired; pixel-scale/reference uncertainty require audit. No new AI method.

## v3.6 DIC calibration budget
[DIC_CALIBRATION_BUDGET.md](DIC_CALIBRATION_BUDGET.md) records indexed primary article sections 1/2.1–2.3 and dataset landing page plus prior-art abstracts on noise/interpolation bias, known-motion assessment and pre-deformed-reference correction. No novelty in fitting periodic bias or known-motion calibration. Target-label efficiency at matched tolerance and separately accounted source data is a candidate question, not established contribution. Actual DIC data not acquired.

## v3.8 transfer-information gate
[TRANSFER_INFORMATION.md](TRANSFER_INFORMATION.md) records primary indexed abstracts retrieved 2026-11-30: DIC speckle-spectrum interpolation-bias kernel, IC-GN spectrum predictor, noise-induced bias, StrainNet, Deep DIC, transfer CNN-SDM, unsupervised/physics-constrained DIC, and optimal linear calibration design. Generic texture-conditioned bias, transfer learning, calibration design and physics constraints are established. Residual phase-prior transfer at fixed target label tolerance remains an untested hypothesis. No exhaustive review or novelty claim.

## v3.9 post-calibration prior value
Current primary abstract records: Attia et al. (2018, arXiv:1802.06517), Konobeev et al. (ICML 2021, PMLR v139), Iwata et al. (AISTATS 2025, PMLR v258), and NeurIPS 2021 sample-efficient overparameterized meta-learning. [POST_CALIBRATION_VALUE.md](POST_CALIBRATION_VALUE.md) gives links and scope. Goal-directed design, covariance-aware meta-learning and few-shot regularization are established. Scale-eliminated post-calibration risk identity is a standard conditional expectation application; no general mathematical novelty or verified localization-specific empirical gain.

## v4.0 direct comparator recheck and contribution gate
[CALIBRATION_CONTRIBUTION_GATE.md](CALIBRATION_CONTRIBUTION_GATE.md): current indexed primary abstracts rechecked for frequency-domain bias, IC-GN spectrum prediction, upsampling, Gaussian prefilter, unsupervised Transformer DIC, and noise robustness; Liu et al. Applied Optics 2023 DOI 10.1364/AO.488797 and Iwata et al. AISTATS 2025 publisher abstracts directly opened. Several direct full pages returned 403/CAPTCHA or subscription restriction. No complete full-text audit or implemented reproduction. Require comparison to classical bias prevention as well as prior transfer. Earlier source checks not independently verified in full. Tolerance decision identity standard, no novelty claim.

## v4.3 learned interpolation comparator
[SYMMETRIC_COMPARATOR.md](SYMMETRIC_COMPARATOR.md): Liu et al. 2023 publisher abstract rechecked, full equations restricted; anti-symmetric bias and Gaussian filtering established. Wang & Lei TAML 2026 DOI 10.1016/j.taml.2025.100652 directly inspected publisher abstract; LIIF-S + IC-GN addresses learned continuous interpolation and bias, public SLIIF repository and external checkpoint link observed. Not reproduced; exact implementation and license/weights provenance pending. Reject novelty claims based solely on learned interpolation or midpoint symmetry.
