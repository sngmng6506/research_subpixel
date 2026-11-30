# T7e — first real Middlebury Q development diagnostic (v2.9)
EMPIRICAL. User-uploaded Eval3 Q archives, no downloaded or fabricated benchmark labels. Archive SHA-256:
- data-Q a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09
- GT0-Q 489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45
- GTy-Q 65adf3aeecad9709852651fcfef3587ce31d477f36f607155bc31aa9dcd20c91
## Critical correction
All uploaded disparity PFM headers inspected in initial spot checks had -0.003922; raw floats are in pixel units, consistent with calibration disparity ranges (e.g. Adirondack raw 9.46..63.04, calibration vmin/vmax 8/65). Multiplying by abs(scale) erroneously reduced coordinates and admitted essentially every vertical-GT sample. Initial real-run results invalid, discarded. PFM loader now returns raw float samples and scale metadata; endian and row ordering unchanged. Added nonunit-scale tests, 18/18 passed in Node v22.16.0 and tool runtime; row patch cache preserves computation. Exact executed core Git blob 0be113973fa4257c37ca6127ef9c4ca04d665664. Previous scale=1 synthetic fixtures unaffected by unit correction.
## Configuration
Original v2.8 runner, Python/Pillow decode, Node 22.16.0, 10 preselected base development scenes, 5x5 grayscale ZNCC patch, stride 8, matched correction domain +/-0.5 Q px, nonoccluded mask=255, finite disparity, abs(vertical GT)<=.05 Q px scoring subset. No GT vertical warp at inference. No training. Both tracks completed after splitting frozen runs following execution timeout, identical settings. 53,979 sampled, 8,174 masked/invalid, 33,501 vertical exclusion, 12,304 eligible, oracle available 12,217 (99.29%), frozen 12,259 (99.63%), frozen fixed inliers 6,724 (54.85% of available). Motorcycle zero eligible; 9 nonempty physical scenes. 0.05 filter is restrictive and changes population; not perfect-rectification paper protocol or official leaderboard. 
## Results
All metrics in Q px, pooled by sample unless macro indicated.
| Method | Oracle MAE | Oracle RMSE | Frozen all MAE | Frozen all RMSE | Frozen inlier MAE | Frozen inlier RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Integer | .249512 | .288063 | 7.988033 | 20.365958 | .227455 | .266466 |
| Parabola | .212668 | .270870 | 7.925583 | 20.369212 | .163190 | .222125 |
| Equiangular | .223494 | .285945 | 7.929342 | 20.370104 | .177851 | .244572 |
| Feature | .234570 | .333433 | 7.908954 | 20.365339 | .150974 | .215519 |
Equal-scene macro MAE (integer/parabola/equiangular/feature): oracle .250285/.209914/.219860/.232681; frozen all 6.931419/6.865852/6.869339/6.848856; frozen inliers .228235/.167821/.183025/.153096. Scene paired bootstrap (NumPy default_rng 260130, 10,000 scene-resamples per contrast, 9 nonempty scenes, percentile, exploratory not independent confirmatory test): feature minus parabola oracle +.022768, interval [.000192,.046918], wins 3/9; frozen inliers -.014726, interval [-.023340,-.006428], wins 8/9. Oracle feature error >.5 px in 14.78%, versus parabola 4.25%; feature degrades 40.09% of samples versus integer, parabola 25.09%. Frozen inlier feature improves MAE 33.62% over integer, degrades 31.60% of samples; >.5 px errors 4.49%. Aggregate frozen errors dominated by coarse mismatches. 
| Scene | Oracle n | Oracle parabola MAE | Oracle feature MAE | Frozen inlier n | Frozen parabola MAE | Frozen feature MAE |
|---|---:|---:|---:|---:|---:|---:|
| Adirondack | 790 | .19525 | .18534 | 498 | .15222 | .14700 |
| Jadeplant | 2906 | .20146 | .22187 | 1690 | .15058 | .14054 |
| Motorcycle | 0 | NA | NA | 0 | NA | NA |
| Piano | 1784 | .20747 | .22381 | 1050 | .15415 | .15280 |
| Pipes | 271 | .12821 | .09818 | 220 | .08863 | .05616 |
| Playroom | 966 | .23870 | .30395 | 421 | .21288 | .21511 |
| Playtable | 233 | .26122 | .34908 | 68 | .23421 | .20339 |
| Recycle | 1710 | .21395 | .20884 | 1027 | .17817 | .14632 |
| Shelves | 1407 | .21003 | .22203 | 875 | .16116 | .15671 |
| Vintage | 2150 | .23292 | .28103 | 875 | .17841 | .15984 |
Phase-conditioned signed bias (bins [0,.1),...,[.9,1)): frozen inlier feature .0008,-.0317,-.0533,-.0820,-.1500,.1315,.0917,.0710,.0359,.0133. Parabola -.0174,-.0594,-.1042,-.1438,-.2020,.1979,.1471,.1098,.0745,.0260. Oracle feature bias decreases vs integer, but tail error increases: mean phase bias is not reliability. 
## Decision
Important actual-image failure mode: feature interpolation may improve conditional mean phase bias yet increase large errors, especially at oracle coarse inputs (which need not maximize integer ZNCC). Frozen and oracle are distinct sample sets; differences do not prove causal effect of coarse method. Hypothesis: model mismatch, local photometry/geometry and weak texture influence usefulness of feature refinement; not yet verified causal mechanisms. Next predeclare point-level diagnostics (coarse score margin, curvature/texture, forward-backward consistency, patch disparity variation for scoring only), matched-input classical confidence/gating and shrinkage baselines; vary vertical threshold/window only as explicitly named sensitivity, no GT at inference. Require risk-coverage curve including integer fallback, compare held-out scenes when available, exact perfect-Q reproduction and Shimizu–Okutomi still pending. No neural contribution or SOTA claim. Bootstrap small selected development set; no real test-set generalization or independent GT precision quantified. Complete per-scene JSON and manifest supplied as conversation artifact middlebury_q_v29_results.zip; compact numerical record here; raw dataset not committed.
