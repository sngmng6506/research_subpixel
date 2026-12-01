# v15.0 empirical track — held-out nuisance combinations (2026-12-02)
EMPIRICAL conditional linear information audit, not new displacement scores. Preserve parallel C20 and prior negative v142 gate. Question: do three known-model efficient scores preserve localization under unmodeled combinations? Predeclared models from v148 (affine, vertical even2/4, full quadratic); test union (full quadratic + vertical quartic), odd3 (affine + vertical cubic), extended (union + all four cubic monomials). Same Star5 reference, 197 centers from pilot, 29x29 support, vertical spline derivative step .001, normalized offsets x/14,y/14, common brightness/contrast nuisance, iid unit intensity noise, SVD cutoff 1e-10 relative to raw nuisance scale. No target image or truth fit. Same scene and local reference-adaptive basis, not independent scenes or a fixed global encoder. Test model known to information evaluator, not necessarily to estimator. No claim of global nonlinear identifiability.

DERIVED: common j, whitened noise; B_U spans all allowed nuisance columns. An estimator w with unit location response and zero response to every model must annihilate B_U; minimum norm is w=s_U/||s_U||² if s_U=(I-P_B_U)j nonzero. Otherwise no common unbiased linear estimator. In a nested family its variance cost vs model-specific oracle is I_model/I_U, with I=||s||². Scalar summary w^T y preserves the union model's information, not each oracle's information. It has zero effective information for an unbounded new nuisance with nonzero scalar response. This is standard projected linear estimation, not a new theorem claim. If unknown model labels, oracle decoding and robust common estimation are distinct. Existing C18–C20 relevant; no novelty claimed.

EMPIRICAL: actual run OPENBLAS_NUM_THREADS=1 python heldout_information.py (imports information_audit.py). 7092 assertion checks passed (unit response, nuisance annihilation, information upper bound, extended scalar identity and union retention; additional uncounted rank checks). Median effective retention vs each raw model, percent:
model | known3 | union1 | union4 | extended1
affine |100|20.8288|100|20.4151
even4 |100|73.0231|100|71.3447
quadratic |100|73.5540|100|71.5556
union |~0|100|100|97.9048
odd3 |75.2208|0|86.3548|20.5450
extended |~0|0|~0|100
known3 = span of three normalized efficient scores; union1 = union efficient score; union4 = known3 plus union score; extended1 = extended-model oracle (uses test family design, NOT a blind generalization competitor). Known3 on union and extended, union1 on odd3 and extended, union4 on extended all 197/197 <1e-10. Raw union/affine information median .2082883, range .1388316-.2782777; extended/affine median .2041512, range .1373416-.2581460. Union scalar leakage to normalized vertical cubic coefficient absolute median .0182112, max .0754592; these are dimensionless sensitivity coefficients, not measured physical bias. Union construction removes known combination failure but extra assumed nuisances cost precision and cannot guarantee new-model robustness. Raw model still positive at all centers. Full image information is not a physical guarantee. These are fixed-Jacobian reference-based calculations, no nonlinear image estimator, actual tolerance score, independent metrology, or AI result.

Reproducibility: original TIFF hashes matched v13 input audit. Local /mnt/data/star5/ (sibling ../files reference TIFF):
heldout_information.py SHA256 0a84e4c19adee4273658a984e85f030b2819dc469149b64350449babfac8fe1d
heldout_information.json ff8dc19ab3b2af8c1a685fcafcdfee0ee99f95d4dc594bcd920938ac192476f1
information_audit.py 78a4b5d1344179d5b7232703d17527505026e811ccbfa0afdd17db2a1cb7a673
dimension_audit.py 058fc99646585564385d795c02bdcdde273d1c663a2d35ceec50afebd9bfee01
dimension_audit.json 6cbf4bb11da576c17c65ffd0cf336f04af9cefda2d0ffd52dfad3f0039d21e8b
These local files exist, not committed raw here. Relevant historical theory/roadmap and current principles inspected; not exhaustive or a new literature screen.

Decision: do not extend polynomial families indefinitely or treat known-model compression as AI contribution. Prioritize physically justified model/context uncertainty, independently measured bounds, and direct raw-image comparator; next actual tolerance-oriented comparison requires calibrated prior/noise and independent confirmation. No architecture escalation. C1–C20 and v124 unchanged.
