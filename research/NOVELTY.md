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
