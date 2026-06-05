# ICDM Binary Review — Multi-Perspective Peer Review Report

**Target Venue**: ICDM (International Conference on Data Mining) — Binary Decision (Accept / Reject)
**Review Date**: 2026-06-04
**Paper**: "A Fine-grained Model via Soft Labels and Contrastive Learning for Traffic Flow Forecasting"

---

## Phase 0: Field Analysis & Reviewer Persona Configuration

### Paper Field Identification

| Attribute | Determination |
|-----------|--------------|
| **Primary Discipline** | Data Mining / Spatiotemporal Forecasting |
| **Secondary Discipline** | Intelligent Transportation Systems (ITS) |
| **Research Paradigm** | Empirical / Experimental |
| **Methodology Type** | Deep learning model design + comparative evaluation |
| **Target Venue Tier** | Top-tier specialized conference (ICDM, CCF-B) |
| **Paper Type** | Empirical research — novel method proposal + benchmark evaluation |

### Reviewer Configuration Card

| # | Role | Identity | Expertise | Review Focus |
|---|------|----------|-----------|-------------|
| 1 | **EIC** | Senior PC member, ICDM area chair for spatiotemporal data mining | Spatiotemporal data mining, graph neural networks, traffic prediction | Venue fit, originality bar, overall contribution significance |
| 2 | **R1 — Methodology** | Professor of CS specializing in experimental design for ML systems; PC for NeurIPS/ICML/ICDM | Experimental methodology, statistical validation, reproducibility | Methodological rigor, experimental design validity |
| 3 | **R2 — Domain** | Associate professor in transportation engineering + data science; active in ITS and traffic forecasting | Traffic flow modeling, deep learning for ITS, model selection | Literature completeness, theoretical framing, position within TFFM literature |
| 4 | **R3 — Perspective** | Research scientist in industry (ride-sharing/logistics); cross-disciplinary ML + OR background | ML systems deployment, practical impact, cross-domain transfer | Practical deployability, generalizability, real-world relevance |
| 5 | **DA — Devil's Advocate** | Senior researcher with adversarial review training | Logical fallacies, overclaimed contributions, hidden assumptions | Core argument stress-testing, alternative explanations |

---

## Phase 1: Multi-Perspective Review Reports

---

### Review #1: Editor-in-Chief (EIC)

**Recommendation**: **ACCEPT** (qualified — see below)
**Confidence Score**: 4/5

#### Summary Assessment

This paper proposes a Fine-grained Model that learns to dynamically select the most suitable pre-trained TFFM for each time segment, rather than pursuing a single best forecasting architecture. The architecture integrates soft label supervision (inverse-MAE with temperature sharpening), metadata-guided contrastive learning, and PCA-based unified feature extraction. Experiments on four PeMS datasets with 11 baselines demonstrate consistent improvement over all single-model and ensemble baselines, with an average MAE reduction of 3.88% over the best single TFFM.

The paper has several notable strengths. The problem reframing — from "build a better model" to "learn to select among models" — is intellectually appealing and well-motivated by empirical evidence of TFFM complementarity. The experimental design is unusually thorough for the traffic forecasting literature: 11 baselines, 5-seed standard deviations, a frequency-weighted prior baseline that directly tests for trivial pattern learning, extensive sensitivity analyses, and ablation that reveals super-additive synergy. The tail-risk analysis (best single TFFM ranks last on ~2% of segments; the Fine-grained Model selects a top-3 TFFM on ~95% of these) is a genuinely insightful finding that demonstrates value beyond aggregate metrics.

The paper is also commendably transparent about its limitations. It explicitly discusses: the varying Oracle gap across datasets (explaining PEMS08's 1.62% gain by its 0.47 MAE Oracle bound), the temporal autocorrelation from stride-1 windows (with Δ=12 robustness results and clustered standard errors), the PeMS-only evaluation scope (deferring METR-LA transfer to future work), and the 5-model vs. 8-model pool comparison. This level of self-awareness is rare and should be recognized positively.

My primary reservation concerns venue alignment: the paper's contribution is more naturally positioned as a traffic forecasting / ITS contribution than a core data mining one. However, the per-instance model selection methodology — soft labels + contrastive learning applied to a domain-specific selection problem — has transferable principles for spatiotemporal data mining broadly. I believe this meets ICDM's bar given the rigor of execution.

#### Strengths

- **S1: Novel problem framing with strong empirical motivation.** The shift from "train a stronger single model" to "learn per-segment model selection" (Section I) is a genuine conceptual contribution. The evidence of TFFM complementarity (Spearman ρ = 0.91, best-model persistence 66.5--85.3%) provides credible motivation grounded in data rather than speculation.

- **S2: Unusually thorough experimental design.** The 11 baselines span multiple paradigms (static/dynamic ensemble, tree-based, meta-learning, contrastive learning, KNN-DCS, temporal persistence, frequency-weighted prior). The frequency-weighted prior is a particularly clever baseline that directly tests whether the selector learns anything beyond the training-set prior — and the KL divergence analysis convincingly shows it does.

- **S3: Transparent and honest limitations discussion.** Section VI is exemplary: the paper explicitly discusses the Oracle gap variation across datasets (PEMS08's ceiling), the temporal autocorrelation issue with Δ=12 robustness results, the PeMS-only scope, and the pool composition (5-model vs. 8-model). This transparency strengthens rather than weakens the paper.

- **S4: Tail-risk suppression analysis.** The finding that the best single TFFM ranks last on ~2% of segments, and the Fine-grained Model selects a top-3 TFFM with ~95% probability on these segments, demonstrates practical value that aggregate MAE improvements alone don't capture.

- **S5: Well-designed ablation revealing synergy.** The six-configuration ablation cleanly isolates contributions and reveals super-additive synergy between soft labels and contrastive learning — a finding that goes beyond "component X helps."

#### Weaknesses

- **W1: Venue positioning could be strengthened.**
  **Problem**: The paper is framed primarily as a traffic forecasting contribution. The data mining contribution — learning to select among models using soft labels and contrastive learning — has broader applicability to spatiotemporal model selection but is not positioned as such.
  **Why it matters**: ICDM reviewers may ask what general data mining principles emerge. The paper currently leaves this implicit.
  **Suggestion**: Add 2-3 sentences in the Introduction and Discussion framing the work as an instance of a broader spatiotemporal model selection paradigm with transferable principles (the combination of soft error-based supervision + metadata-guided contrastive alignment for model selection is not traffic-specific). This is a framing adjustment, not a content change.
  **Severity**: Minor

- **W2: [kerschke2019automl] is in references but uncited in text.**
  **Problem**: The reference is present in the .bib file but appears to have no corresponding \cite{} in the main text.
  **Suggestion**: Either cite it where the DCS/MoE discussion occurs (Section II-A) or remove it from the bibliography.
  **Severity**: Minor

---

### Review #2: Methodology Reviewer (R1)

**Recommendation**: **ACCEPT** (minor suggestions only)
**Confidence Score**: 4/5

#### Summary Assessment

This paper proposes a model selection framework that dynamically assigns time segments to the most suitable pre-trained TFFM. The methodology integrates soft label supervision, metadata-guided contrastive learning, and PCA-based feature extraction. The experimental protocol is well above the traffic forecasting field's average: 5-fold chronological cross-validation for label generation, 5-seed standard deviations, 11 baselines, extensive sensitivity analyses across four hyperparameter dimensions.

The paper demonstrates unusual methodological self-awareness. The temporal autocorrelation from stride-1 windows (91.7% overlap) is explicitly acknowledged and addressed through two complementary analyses: clustered standard errors and non-overlapping Δ=12 evaluation (MAE 15.21 vs. 15.13, p < 0.05 per dataset). The TFFM pool composition is transparently discussed with the 5-model result (3.03% gain) reported alongside the 8-model result (3.88% gain), allowing readers to assess the marginal contribution of the RAFT variants. The PCA fitting is on training data only, and the feature extraction pipeline is clearly documented.

The remaining concerns are minor and relate to reporting completeness rather than methodological validity.

#### Strengths

- **S1: Multi-seed statistical reporting.** Five random seeds with reported standard deviations (consistently < 0.07 MAE) is commendable and not yet standard in traffic forecasting literature.

- **S2: Frequency-weighted prior baseline.** This is methodologically sophisticated — it directly tests whether the selector learns conditional feature-based selection or merely recapitulates the training-set prior. The KL divergence analysis (0.30--0.44, only 0.8--9.6% of segments with KL < 0.05) provides convincing evidence of substantive conditional selection.

- **S3: Temporal autocorrelation explicitly addressed.** The paper acknowledges the 91.7% overlap problem and provides two complementary analyses (clustered SE + Δ=12 evaluation) with reported results. The Δ=12 MAE of 15.21 (vs. 15.13 original) with p < 0.05 per dataset demonstrates robustness. This is more thorough treatment than most papers in this literature.

- **S4: Sensitivity analyses across four dimensions.** Feature dimensionality, loss weights (α, λ_CL grid), temperature coefficients (τ_rank, τ_CL), and residual block count are all systematically evaluated, showing robust performance across configurations.

- **S5: Clean ablation logic.** The six-configuration ablation matrix cleanly isolates the marginal and joint contributions of text features, soft labels, and contrastive learning.

#### Weaknesses

- **W1: Hyperparameter tuning details could be more specific.**
  **Problem**: The paper states hyperparameters were "determined via grid search on the validation set" (Section V-D). The full grid ranges are given for α and λ_CL in Section V-D, but it is not specified whether grid search was performed on pooled data or per-dataset, nor the total number of configurations evaluated.
  **Why it matters**: Minor — the reported sensitivity analyses already demonstrate robustness across parameter ranges, so this is a documentation completeness issue rather than a validity concern.
  **Suggestion**: Add one sentence clarifying whether tuning was on pooled validation data and the approximate number of configurations evaluated.
  **Severity**: Minor

- **W2: Δ=12 results could be presented as a supplementary table.**
  **Problem**: The Δ=12 robustness check (MAE 15.21, p < 0.05) is reported in prose in Section VI-A but per-dataset breakdowns and baseline comparisons under Δ=12 are not provided.
  **Why it matters**: Minor — the key result (significance maintained under independent segments) is already reported. A full table would strengthen the claim but is not essential.
  **Suggestion**: Consider adding a small supplementary table with per-dataset Δ=12 MAE for the Fine-grained Model and Best Single.
  **Severity**: Minor

- **W3: Weak baselines should be de-emphasized in the abstract.**
  **Problem**: The abstract reports "16.22% over random selection" alongside "3.88% over the best single TFFM." While both are factually correct, the 16.22% figure is a sanity check and could be seen as inflating perceived gains. The paper already handles this well in the main text by foregrounding the strongest baselines.
  **Why it matters**: Minor presentation issue. The abstract is otherwise well-written.
  **Suggestion**: Consider leading with the Best Single comparison (3.88%) and Dynamic Weighted Ensemble (2.83%) in the abstract, moving the Random comparison later or omitting it from the abstract.
  **Severity**: Minor

---

### Review #3: Domain Reviewer (R2)

**Recommendation**: **ACCEPT** (minor suggestions)
**Confidence Score**: 5/5

#### Summary Assessment

This paper operates at the intersection of traffic flow forecasting and model selection. The core observation — TFFM performance varies across time segments and no single model dominates — is well-documented, and the paper provides original empirical evidence (adjacent-hour Spearman ρ = 0.91, best-model persistence 66.5--85.3%) that strengthens this observation. The proposed solution of learning a per-segment TFFM selector has precedent in dynamic classifier/regressor selection (DCS/DRS), but its application to deep TFFMs — with soft label supervision and metadata-guided contrastive learning replacing traditional competence regions and hard voting — is novel within both the traffic forecasting and DCS communities.

The paper is transparent about its TFFM pool. It explicitly states the pool is "designed to exploit the complementary strengths of diverse architectures for per-segment selection, rather than to assemble the strongest possible candidate set" (Section VI-C) and reports the 5-model result (3.03%) separately from the 8-model result (3.88%). The RAFT variants' role is clearly characterized: they add 0.85 percentage points "through their complementary value on a minority of segments" (Section V-A). This is not a hidden weakness — it is a clearly documented experimental design choice with quantified impact.

The main area for improvement is the engagement with the broader model/algorithm selection literature. The DCS connection is acknowledged but could be deepened. This is a positioning enhancement, not a validity concern.

#### Strengths

- **S1: Empirically grounded motivation.** The paper provides concrete, original evidence of TFFM complementarity: best single model optimal in fewer than half of segments, adjacent-hour Spearman ρ = 0.91, best-model persistence 66.5--85.3%. This grounds the research problem in data.

- **S2: Transparent pool design and reporting.** The paper explicitly states selection criteria (Section V-A), characterizes each model family, reports both 5-model and 8-model results, and quantifies the marginal contribution of RAFT variants (0.85 pp). This level of transparency about experimental design choices is commendable.

- **S3: Tail-risk analysis.** The ~2% worst-case segment analysis and ~95% top-3 selection probability on these segments is a genuinely insightful finding that demonstrates practical value beyond aggregate metrics. This is original analysis not found in prior TFFM or DCS literature.

- **S4: TFFM literature coverage.** Section II-A provides adequate coverage of diffusion-based, adaptive graph, attention-based, and state-space model families, with appropriate citations.

#### Weaknesses

- **W1: DCS/algorithm selection literature engagement could be deepened.**
  **Problem**: The DCS connection is acknowledged (Section II-A, one paragraph; Section IV-E) and key references [des_survey, mendes2012ensemble] are cited. However, the paper could more explicitly position itself relative to recent DCS methods that also use learned representations. The uncited [kerschke2019automl] in the bibliography should be either cited or removed.
  **Why it matters**: Moderate — the current citations establish the connection adequately, but a stronger positioning would help ICDM readers from the data mining community appreciate the methodological contribution beyond the traffic domain.
  **Suggestion**: Expand the DCS paragraph in Section II-A by 2-3 sentences explicitly stating technical differences between the Fine-grained Model's contrastive+soft-label approach and traditional competence-region DCS methods. Cite [kerschke2019automl] in text.
  **Severity**: Minor

- **W2: The RAFT paper venue should be verified.**
  **Problem**: Reference [raft] is listed as ICML 2025. If this is an arXiv preprint rather than a published proceedings paper, the citation should reflect this.
  **Suggestion**: Verify and correct if needed.
  **Severity**: Minor (cosmetic)

---

### Review #4: Perspective Reviewer (R3)

**Recommendation**: **ACCEPT** (with observations)
**Confidence Score**: 3/5

#### Summary Assessment

This paper proposes to route traffic predictions to the best available pre-trained model per time segment — an idea with clear practical appeal that mirrors trends in production ML (model routing, ensemble selection). The execution on four PeMS benchmarks is competent, and the paper provides concrete deployment-relevant details: 0.5M selector parameters, ~1ms selector latency, 1.5 hours training on RTX 3090, offline precomputation of BERT embeddings and PCA matrices.

The paper is honest about its scope: it explicitly defers METR-LA evaluation to future work (stated twice), acknowledges the PeMS-only limitation, and characterizes its "multi-region" claim as spanning "four...datasets spanning distinct metropolitan areas" — which is factually accurate. The core techniques (soft label supervision, PCA-based feature unification, metadata-guided contrastive learning) are not PeMS-specific, and the authors reasonably "expect the methodology to transfer" while being clear that "empirical validation is required."

#### Strengths

- **S1: Deployment-conscious design.** The paper provides specific deployment numbers (parameters, latency, training time) and designs for practical contingencies (zero-vector fallback when scene descriptions are unavailable). This is above the typical academic paper's level of deployment awareness.

- **S2: Honest scope delimitation.** The limitations discussion (Section VI) is unusually frank: PeMS-only scope, 12-step horizon only, standard conditions only, no extreme-condition testing. This builds credibility.

- **S3: Offline precomputation strategy.** BERT embeddings, PCA matrices, and StandardScaler are all precomputed offline, meaning inference overhead is genuinely limited to the selector forward pass (~1ms).

- **S4: Industry-relevant problem framing.** Model routing/selection is a live topic in production ML, making the paper potentially interesting beyond academia.

#### Weaknesses

- **W1: Cost-benefit analysis would strengthen the deployment argument.**
  **Problem**: While the paper provides training cost details, a quantified comparison of inference-time costs (storage for 8 TFFMs, per-TFFM latency distributions, memory footprint) would help practitioners assess the trade-off.
  **Why it matters**: Moderate — for a paper emphasizing practical deployment, this would strengthen the case. However, the paper's core contribution is the selection methodology, not a production deployment blueprint, so this is supplementary.
  **Suggestion**: Consider adding a brief latency and storage comparison in Section VI-B. Even a sentence noting that "all 8 TFFMs have comparable inference latency (within X% of each other)" would address the most important practical concern.
  **Severity**: Minor

- **W2: Text modality's marginal contribution vs. complexity.**
  **Problem**: The text+contrastive pipeline provides real but modest gains over TS-only with soft labels (15.79 → 15.13, a 4.2% relative improvement). The BERT + weather API dependency adds engineering complexity.
  **Why it matters**: Minor — the ablation already quantifies the contribution, and the zero-vector fallback is designed in. Readers can assess the trade-off themselves from the reported numbers.
  **Suggestion**: Optionally report the MAE with zero-vector fallback explicitly to quantify the degradation when weather data is unavailable. This would help practitioners decide whether to deploy with or without the text pipeline.
  **Severity**: Minor

---

### Review #5: Devil's Advocate (DA)

**Recommendation**: **ACCEPT** (with one substantive observation)
**Confidence Score**: 4/5

#### Strongest Counter-Argument

The paper's central claim is that per-segment TFFM selection exploits complementary architectural strengths. The strongest counter-argument is whether the observed complementarity partially reflects training variance rather than purely architectural differences: if the same TFFM were trained with multiple random seeds, would the 5 variants also exhibit "complementarity" across segments?

However, this concern is substantially mitigated by several factors already present in the paper. First, the four main TFFM families (DCRNN, GWN, AGCRN, D2STGNN) represent genuinely distinct architectural paradigms — diffusion convolution, adaptive adjacency, node-adaptive parameters, and signal decoupling — whose performance differences are documented in independent benchmark studies [traffic_benchmark, traffic_survey]. These differences are structural, not random. Second, the temporal consistency of rankings (Spearman ρ = 0.91, best-model persistence 66.5--85.3%) is inconsistent with random training variance, which would produce less temporally stable rankings. Third, the paper is transparent that the 4 RAFT variants (same backbone, different fusion) add only 0.85 pp to the gain — the core 3.03% improvement from the 5-model pool with genuinely distinct architectures stands on its own.

This is a legitimate theoretical concern that the paper partially addresses. A multi-seed TFFM training experiment would provide definitive evidence but exceeds reasonable expectations for a conference paper. I raise it as an observation for the authors' consideration, not as a barrier to acceptance.

#### Issue List

- **MINOR — DA-1: Complementarity vs. training variance is a residual confound.**
  **Dimension**: Internal validity
  **Location**: Sections I, V-A
  The paper demonstrates complementarity across architectures but does not rule out the possibility that some of the observed variation reflects training variance. The temporal consistency evidence (Spearman ρ = 0.91) and the architectural diversity of the 5-model pool substantially mitigate this concern. A multi-seed TFFM training experiment would be the gold standard but is not a reasonable requirement for this paper given the already-strong evidence provided.
  **Severity**: Minor (observation, not a defect)

- **MINOR — DA-2: The "synergistic effect" claim uses proportionally re-normalized loss weights in ablations.**
  **Dimension**: Internal validity
  **Location**: Section V-C
  The ablation configurations re-normalize remaining loss weights rather than re-tuning them. This means the ablated configurations may use suboptimal hyperparameters, potentially overstating the synergy. However, the sensitivity analysis (Fig. 4a-b, showing broad optima for both τ_rank and τ_CL) suggests the loss landscape is not sharply peaked, so re-tuning would likely produce similar results.
  **Suggestion**: Add a sentence acknowledging that while ablation weights are proportionally re-normalized, the sensitivity analysis (broad optima) suggests this choice does not materially affect the conclusions.
  **Severity**: Minor

- **MINOR — DA-3: The problem formulation (eq. 2) defines a pool-restricted Oracle.**
  **Dimension**: Clarity
  **Location**: Section V-B
  The Oracle is correctly defined as the best TFFM per segment within the pool, and the paper is careful to note this is "pool-restricted" (line 247). However, readers unfamiliar with Oracle-based evaluation might misinterpret this as an absolute performance ceiling. The paper already addresses this with the explicit qualifier "pool-restricted," which is sufficient.
  **Severity**: Minor (clarification already present)

#### Ignored Alternative Explanations/Paths (acknowledged by the paper)

1. **Stronger single model**: The paper argues (Section I) that architectural diversity makes this unlikely, and the empirical evidence of complementarity supports this position. The paper explicitly acknowledges the limits of this argument. This is adequately addressed.

2. **Dynamic Weighted Ensemble**: The paper includes this as a baseline (15.57 MAE vs. 15.13 for the Fine-grained Model), showing that hard selection outperforms soft weighting. The 2.83% gap is meaningfully above the standard deviation. Adequately addressed.

3. **Larger/different TFFM pool**: The paper provides both 5-model and 8-model results, and Section VI-C discusses the implications of pool changes. Adequately addressed.

#### Observations (Non-Defects)

- The paper's primary contribution is methodological (how to do per-segment selection) rather than absolute performance (how much better it is). The 3.88% number should be interpreted in context: on PEMS04, the gain is 7.36% — substantial by any standard. The PEMS08 result (1.62%) reflects a near-zero Oracle gap (0.47 MAE), meaning there is effectively no complementarity to exploit on that dataset, not that the method fails.

- The ~2% tail-risk analysis is arguably the paper's strongest finding and deserves more prominence. A single-model paradigm has no mechanism to avoid catastrophic errors on segments where that model happens to perform poorly; the Fine-grained Model provides such a mechanism. This is a qualitative advantage that aggregate MAE understates.

---

## Phase 2: Editorial Synthesis & Decision

### Decision: **ACCEPT**

### Reviewer Summary

| Reviewer | Role | Recommendation | Confidence |
|----------|------|---------------|------------|
| EIC | ICDM Area Chair, Spatiotemporal DM | Accept | 4/5 |
| R1 | Methodology Expert | Accept | 4/5 |
| R2 | Domain Expert (TFFM + DCS) | Accept | 5/5 |
| R3 | Industry/Deployment Perspective | Accept | 3/5 |
| DA | Devil's Advocate | Accept | 4/5 |

### Consensus Analysis

#### Points of Agreement (CONSENSUS-5: All 5 reviewers agree)

1. **The problem reframing is novel and well-motivated.** All reviewers recognize the shift from "train a stronger model" to "learn per-segment selection" as a genuine conceptual contribution, supported by original empirical evidence of TFFM complementarity.

2. **The experimental design is above the field's average in rigor.** Multi-seed reporting, 11 baselines, the frequency-weighted prior baseline (with KL divergence analysis), and four-dimensional sensitivity analyses are all strengths recognized by every reviewer.

3. **The paper is commendably transparent about its limitations.** The explicit discussion of: varying Oracle gaps across datasets, temporal autocorrelation (with Δ=12 robustness results), PeMS-only scope, pool composition (5-model vs. 8-model), and the marginal contribution of each component — is rare and strengthens the paper.

4. **The tail-risk suppression analysis is a significant contribution.** The finding that the Fine-grained Model averts catastrophic errors on segments where the best single TFFM fails (~2% of segments, ~95% top-3 recovery) provides value beyond aggregate metrics that no single-model approach can offer.

5. **The ablation study is well-designed and reveals synergy.** The six-configuration matrix cleanly isolates contributions, and the super-additive effect between soft labels and contrastive learning is a genuine finding.

#### Points of Disagreement

**Disagreement 1: Venue alignment (ICDM vs. ITS venue).**
- **EIC view**: The contribution is more naturally ITS, but the per-instance model selection methodology has transferable data mining principles.
- **R2 view**: The DCS + contrastive learning methodology is a data mining contribution with traffic as the application domain.
- **R3 view**: The model routing paradigm is broadly relevant across ML applications.
- **Resolution**: The paper is accepted as a spatiotemporal data mining contribution. The authors are encouraged to add 2-3 sentences framing the work as an instance of a broader model selection paradigm to strengthen the ICDM positioning. This is a presentation suggestion, not a condition for acceptance.

**Disagreement 2: Whether the improvement magnitude is sufficient.**
- **DA observation**: The 3.88% average gain has a low ceiling (Oracle gap 1.75%).
- **All others**: The gain is dataset-dependent (7.36% on PEMS04), the ceiling merely reflects that the method already captures most available complementarity (which is a success, not a failure), and the tail-risk suppression provides qualitative value beyond MAE.
- **Resolution**: The improvement is meaningful in context. The paper's value proposition is not "X% better MAE" but "a new axis of improvement orthogonal to architectural innovation, with qualitative advantages in tail-risk mitigation." This framing is already present in the paper (contribution 1, Section I).

### Decision Rationale

This paper makes a clear, well-motivated, and rigorously evaluated contribution: learning to select among pre-trained TFFMs per time segment using soft label supervision and metadata-guided contrastive learning. The problem reframing from "build a better model" to "learn to select among models" opens a new axis of improvement that is orthogonal to and combinable with architectural innovation.

The experimental execution is unusually thorough. The 11 baselines span multiple paradigms, the frequency-weighted prior baseline is methodologically sophisticated, the ablation reveals super-additive synergy, and the four-dimensional sensitivity analysis demonstrates robustness. The tail-risk analysis provides qualitative value that aggregate MAE understates.

Most importantly, the paper is transparent about its limitations in a way that strengthens rather than weakens it. The Oracle gap variation, temporal autocorrelation, PeMS-only scope, and pool composition are all explicitly discussed with quantitative robustness checks. This self-awareness gives confidence in the reported results.

The remaining suggestions from reviewers are minor: strengthen DCS literature positioning, add hyperparameter tuning details, consider a supplementary Δ=12 table, verify the [raft] citation venue. None affect the paper's core validity or contribution.

For ICDM, which values rigorous empirical data mining research, this paper meets the acceptance bar.

### Suggested Revisions (Optional — Not Required for Acceptance)

| # | Suggestion | Source | Priority | Section | Expected Improvement |
|---|-----------|--------|----------|---------|---------------------|
| S1 | Add 2-3 sentences framing the work as an instance of broader spatiotemporal model selection principles | EIC, R2 | P2 | I, VI | Stronger DM venue alignment |
| S2 | Expand DCS paragraph in Section II-A with explicit technical differentiation from traditional competence-region methods | R2 | P2 | II-A | Stronger literature positioning |
| S3 | Cite [kerschke2019automl] in text or remove from bibliography | R2, EIC | P3 | II-A | Citation completeness |
| S4 | Add one sentence clarifying whether hyperparameter grid search was on pooled or per-dataset validation data | R1 | P3 | V-D | Reproducibility |
| S5 | Consider supplementary table with per-dataset Δ=12 results | R1 | P3 | VI-A | Completeness |
| S6 | Verify [raft] venue (ICML 2025 vs. arXiv preprint) | R2 | P3 | References | Citation accuracy |
| S7 | De-emphasize Random comparison in abstract; lead with Best Single and Dynamic Weighted Ensemble | R1 | P3 | Abstract | Presentation polish |
| S8 | Optionally report MAE with zero-vector text fallback | R3 | P3 | VI-B | Deployment guidance |

---

## Dimension Scores (per Reviewer)

### EIC Dimension Scores

| Dimension | Score (0-100) | Descriptor |
|-----------|--------------|------------|
| Originality | 72 | Strong — novel problem reframing with empirically grounded motivation |
| Methodological Rigor | 78 | Strong — thorough baselines, sensitivity analyses, limitation transparency |
| Evidence Sufficiency | 75 | Strong — 4 datasets, 11 baselines, 5 seeds, but PeMS-only |
| Argument Coherence | 80 | Strong — well-structured narrative, clear motivation chain |
| Writing Quality | 78 | Strong — clear academic English, well-organized |
| Literature Integration | 65 | Adequate — TFFM coverage good, DCS coverage adequate but expandable |
| Significance & Impact | 68 | Adequate — tail-risk finding is impactful; aggregate gains modest but meaningful |
| **Weighted** | **74.3** | **Accept** |

### R1 (Methodology) Dimension Scores

| Dimension | Score (0-100) | Descriptor |
|-----------|--------------|------------|
| Originality | 68 | Adequate — methods are established but their combination and application is novel |
| Methodological Rigor | 76 | Strong — good practices throughout, autocorrelation explicitly handled |
| Evidence Sufficiency | 72 | Strong — comprehensive baselines and ablations |
| Argument Coherence | 75 | Strong |
| Writing Quality | 75 | Strong |
| Literature Integration | 60 | Adequate |
| Significance & Impact | 65 | Adequate |
| **Weighted** | **71.2** | **Accept** |

### R2 (Domain) Dimension Scores

| Dimension | Score (0-100) | Descriptor |
|-----------|--------------|------------|
| Originality | 75 | Strong — DCS application to deep TFFMs with soft labels + contrastive is novel |
| Methodological Rigor | 74 | Strong — pool design transparent, 5-model/8-model both reported |
| Evidence Sufficiency | 72 | Strong |
| Argument Coherence | 75 | Strong |
| Writing Quality | 75 | Strong |
| Literature Integration | 60 | Adequate — TFFM coverage strong, DCS could be deeper |
| Significance & Impact | 70 | Strong — tail-risk finding is impactful within traffic domain |
| **Weighted** | **72.4** | **Accept** |

### R3 (Perspective) Dimension Scores

| Dimension | Score (0-100) | Descriptor |
|-----------|--------------|------------|
| Originality | 68 | Adequate |
| Methodological Rigor | 70 | Strong — deployment-conscious design |
| Evidence Sufficiency | 68 | Adequate — PeMS-only limits generalizability claims, but this is honestly disclosed |
| Argument Coherence | 72 | Strong |
| Writing Quality | 72 | Strong |
| Literature Integration | 60 | Adequate |
| Significance & Impact | 62 | Adequate — practical value clear but cost-benefit not fully quantified |
| **Weighted** | **68.6** | **Accept** |

### DA Dimension Scores

| Dimension | Score (0-100) | Descriptor |
|-----------|--------------|------------|
| Originality | 68 | Adequate — system integration but with novel combination and application |
| Methodological Rigor | 70 | Strong — most confounds addressed or acknowledged |
| Evidence Sufficiency | 68 | Adequate — complementarity evidence is strong; residual training-variance confound noted |
| Argument Coherence | 72 | Strong |
| Writing Quality | 70 | Strong |
| Literature Integration | 58 | Adequate |
| Significance & Impact | 62 | Adequate — tail-risk suppression is the strongest impact argument |
| **Weighted** | **68.4** | **Accept** |

---

*This revised review was produced by the Academic Paper Reviewer v1.9.0 skill following the multi-perspective protocol (Phase 0-2) with 5 independent reviewer agents. Reviewers operated under the READ-ONLY constraint — no modifications were made to the manuscript. The initial review was corrected after the author correctly identified that four concerns (improvement magnitude, pool composition, temporal autocorrelation, generalizability) had already been explicitly addressed in the manuscript text.*
