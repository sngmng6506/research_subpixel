# Research workflow
- Keep localization (continuous coordinates from discrete observations) central; target CVPR/ICCV/ECCV first. Theory before architecture or performance optimization.
- Read research/THEORY.md and research/ROADMAP.md before continuing. Record material results, decisions, assumptions, counterexamples, limitations, and next steps; no chat transcripts.
- Label results DERIVED (with assumptions/proof), KNOWN (with verified citation), HYPOTHESIS, or EMPIRICAL (with code, configuration, data provenance, metrics and seed). Never present hypotheses or unreproduced pilot numbers as validated.
- Distinguish relative displacement from absolute localization, local from global results, and predictive fit from physical identifiability.
- Check novelty against primary literature before claiming it. Keep exact citations for claims and avoid unsupported conference-readiness claims.
- Update the compact theory/roadmap on substantive changes; add separate notes only when derivations or experiments merit them. Do not change research direction silently.

## Common research principles
- Before each task, actually read [RESEARCH_PRINCIPLES.md](https://github.com/sngmng6506/Oh-My-Research/blob/main/RESEARCH_PRINCIPLES.md), [AI_RESEARCH_PRINCIPLES.md](https://github.com/sngmng6506/Oh-My-Research/blob/main/AI_RESEARCH_PRINCIPLES.md), and the applicable literature/theory/methodology/experiment/paper/log documents listed in the [Oh-My-Research README](https://github.com/sngmng6506/Oh-My-Research). Links alone do not load instructions; disclose inaccessible documents. Adopted 2026-12-01 at user's request.
- Read [RESEARCH_STATUS.md](RESEARCH_STATUS.md) as the current handoff; historical THEORY/ROADMAP remain evidence of earlier stages, not a replacement for current status. Update current status on substantive decisions; link detailed results instead of duplicating them.
- Define the research question, information budget, competing explanation, and falsification/stop criteria before scoring. Do not continue synthetic extensions merely because they are feasible. Distinguish exploratory evidence, confirmatory evidence, derived claims and hypotheses. Prioritize independent measured evidence when physical assumptions are uncalibrated.
- For code/Git work read applicable [Oh-My-System principles](https://github.com/sngmng6506/Oh-My-System); preserve history, include Assisted-by in AI-written commit messages, verify latest file versions and actual execution. Keep code, settings, results and hashes reproducible; do not claim unavailable artifacts are in GitHub.
- The ongoing documented research-note workflow uses main; preserve existing content and use current blob SHA for edits. No changes to frozen experiment inputs after scoring without a new exploratory record.
