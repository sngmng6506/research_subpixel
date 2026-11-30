# Theory — v0.4 (2026-11-30)

## Scope
Continuous coordinate x from discrete image y = F(x, phi) + eps; phi denotes nuisance imaging physics. F may compose object, illumination, optics, aperture, sampling, response. Restrict initially to 1D isolated edge, local differentiability, calibrated coordinate units; extension to 2D/keypoints is open. Physical primitives define permissible interventions, not a requirement to discover the full camera.

## Local results (DERIVED; standard estimation/linear algebra, not novelty)
Let dy = j dx + D u + eps, j != 0, E eps = 0, Cov eps = Sigma > 0.
- Identifiability: simultaneous w^T j = 1 and D^T w = 0 is feasible iff j not in col(D). This is first-order, not a global identifiability theorem.
- For Gaussian noise with fixed covariance, whiten j and D by Sigma^(-1/2). Efficient information = ||(I-P_whitened_D) whitened_j||^2. Requires regularity for CRLB.
- Unweighted least-squares misspecification: Q = I - J_phi J_phi^+; dx_hat ≈ j^T Q(delta+eps)/(j^T Q j) when denominator > 0, local linearization valid. A discrepancy parallel to j can bias location without residual.
- Exact ambiguity: translated edge H_x convolved with translated PSF h_c depends on x+c; absolute position impossible without centering/calibration or extra observations.
- For deterministic ||u|| <= rho and fixed w independent of eps, risk = w^T C w, C = Sigma + rho^2 D D^T, subject to w^T j = 1. Oracle w* = C^-1 j/(j^T C^-1 j). Ellipsoidal uncertainty uses D Lambda D^T instead. No automatic guarantee for data-dependent w using the same noisy sample.
- With j known and C_hat > 0, excess risk = (w_hat-w*)^T C (w_hat-w*). Identical normalized C_hat^-1 j and C^-1 j iff equal estimators. If (1-eta)C <= C_hat <= (1+eta)C in Loewner order, risk ratio <= (1+eta)/(1-eta). Proof: compare objectives at w_hat and w*. This is a sufficient, loose bound.
- If j_hat = j+e and w^T j_hat=1, true displacement response error = -w^T e dx.
- For unseen delta = D u + delta_perp, |w^T delta| <= rho ||D^T w|| + ||w|| ||delta_perp||. No unrestricted OOD guarantee.

## Compositional physics (v0.4 DERIVED, elementary calculus)
Fix x and base phi=0. Let F(a,b) denote two physical perturbations; F is C^2 on a rectangle joining (0,0) to (a,b). Define isolated effects d_A(a)=F(a,0)-F(0,0), d_B(b)=F(0,b)-F(0,0). Mixed interaction
r_AB = F(a,b)-F(a,0)-F(0,b)+F(0,0)
     = integral_0^a integral_0^b partial_a partial_b F(s,t) dt ds.
If ||partial_a partial_b F|| <= M_AB throughout the rectangle, ||r_AB|| <= M_AB |ab|.
For a fixed local linear estimator w, |w^T(F(a,b)-F(0,0))| <= |w^T d_A| + |w^T d_B| + ||w|| M_AB |ab|.
A tighter task-specific bound replaces ||w|| M_AB by sup |w^T partial_a partial_b F|. Single-element invariance therefore leaves a potentially second-order interaction bias; it is not compositional invariance.
For k scalar perturbations t, sum the isolated effects. The remainder is bounded by sum_{i<j} M_ij |t_i t_j| on the parameter box, by telescoping along coordinates and applying the fundamental theorem of calculus to each change in partial_i F. This covers pairwise mixed derivative bounds at all intermediate configurations, not just at base.
Counterexample: F(x,a,b)=(x+ab,a,b), g(y)=y_1. Unit location response and exact invariance on either axis, but bias ab in the unseen composition. A separate estimator g=y_1-y_2 y_3 can remove it in this example; this does not imply all interactions are identifiable.
Imaging example: if z(a)=z0+a v and sensor response R_b(z)=z+b q(z), then interaction = b[q(z0+a v)-q(z0)] ≈ ab q'(z0) v (componentwise). Thus blur/response compositions can produce directions absent in isolated perturbations. Whether this projects onto location must be tested, not assumed.
Limits: fixed x, fixed w or local linearization; finite changes of a nonlinear estimator require its own mixed derivatives, and bounds need domain-wide smoothness. Clipping/saturation boundaries and unknown PSF shifts may violate assumptions.

## Learning principle (HYPOTHESIS)
Learn task-relevant geometry response and physical risk rather than reconstruct the full model. Geometry pairs with known dx, same-location physics pairs, repeat noise pairs, and independent absolute anchors may estimate relevant directional responses. Calibrate unit location response, penalize projected nuisance risk and noise amplification. Add mixed interventions or adversarial physically admissible combinations to address interactions. Do not claim that such losses uniquely identify latents or absolute location.
Potential contribution: interaction-aware, geometry-preserving learning with compositional holdouts, beyond ordinary augmentation. Novelty and feasibility unverified. No network architecture chosen.

## Open
1. Extend local results to finite/nonlinear coordinate estimation (path consistency, anchor/gauge).
2. Define physically admissible primitive families and acquisition protocol; distinguish optical image-plane coordinate from material boundary.
3. Derive identifiable conditions for learned sensitivities and sample-dependent estimators.
4. Establish what interaction-aware learning adds beyond robust estimation/Jacobian regularization, factorial augmentation and domain randomization.
5. Verify primary literature before claiming novelty; reproduce exploratory pilot before citing empirical numbers.
