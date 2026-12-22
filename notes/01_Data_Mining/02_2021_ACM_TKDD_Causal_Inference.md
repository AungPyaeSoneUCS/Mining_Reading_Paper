# A Survey on Causal Inference

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.pdf)

- **Authors:** Liuyi Yao, Zhixuan Chu, Sheng Li, Yaliang Li, Jing Gao, Aidong Zhang
- **Publisher & Venue:** ACM — ACM Transactions on Knowledge Discovery from Data (TKDD), 2021 (the PDF is a February 2020 arXiv preprint)
- **Subject:** Data Mining — Causal Inference and Observational Treatment-Effect Estimation
- **Category:** Data Mining
- **Paper Type:** Survey
- **Pattern Used / Mined:** Causal treatment effects (ATE, ATT, CATE, ITE), counterfactual outcomes, and causal relations under the potential-outcome framework
- **Primary Method(s) Used:** Potential-outcome framework; reweighting, stratification, matching, tree-based, representation-learning, multitask, and meta-learning estimators; assumption-relaxing methods

---

## 1. Learning Outcomes
After studying this paper, you will be able to:
- [ ] Define units, treatments, factual and counterfactual outcomes, and the ATE, ATT, CATE, and ITE estimands.
- [ ] Explain why observational data are biased and state the three core assumptions of the potential-outcome framework.
- [ ] Compare reweighting, stratification, matching, tree, representation-learning, multitask, and meta-learning estimators.
- [ ] Explain how methods relax SUTVA, unconfoundedness, and positivity, and identify the survey's benchmark datasets and tools.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** Causal inference sits at the intersection of data mining, statistics, machine learning, and experimental design. It provides the conceptual and algorithmic tools for estimating intervention effects from observational data, and it connects to recommendation, advertising, medicine, public policy, economics, education, and reinforcement learning.

- **Plain-English Intuition:** Causal inference asks what would have happened to the same person or population under a different action, not merely whether two variables move together. In observational data, we see only the outcome of the treatment actually taken, and treatment is usually chosen for reasons—some measured, some hidden—that also affect the outcome. The potential-outcome framework makes this missing-counterfactual problem precise and shows what assumptions are needed to estimate a treatment effect from observational data. This survey organizes classical statistical and modern machine-learning estimators around those assumptions and around the situations where the assumptions break.

## 3. What Is the Problem?
- **Core Research Problem:** How can we estimate the causal effect of a treatment from observational data when each unit reveals only its factual outcome, the counterfactual outcome is missing, and treatment assignment is not randomized?
- **Why Traditional / Earlier Approaches Fail:** Randomized controlled trials (RCTs) identify causal effects but are expensive, slow, sometimes unethical, often limited to a small and potentially unrepresentative sample, and usually report only population averages. A naive difference between treated and control averages mixes the treatment effect with pre-existing differences caused by confounders, and may even reverse the conclusion through confounding or Simpson's paradox. More data alone improves precision but does not remove systematic selection bias.
- **Why It Matters:** Reliable causal estimates support decisions in medicine, advertising, recommender systems, public policy, economics, education, and reinforcement learning. A decision maker needs to know whether an intervention caused an improvement before changing a policy, treatment, recommendation, or resource allocation.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Observational tabular records containing pre-treatment covariates, a treatment assignment, and a factual outcome for each unit. The survey also covers networked observational data, time-series/longitudinal data, multiple treatments and continuous dosages, and settings that combine limited experimental data with observational data. Benchmarks include `IHDP`, `Jobs`, `Twins`, the `ACIC` challenges, the `IBM Causal Inference Benchmark`, `BlogCatalog`, `Flickr`, `News`, `MVICU`, `TCGA`, the yeast cell-cycle time series, `STAR`, and `FERTIL2`.

- **Data Representation & Input Format:** Each row represents a unit `i` with background variables/covariates `X_i`, treatment `W_i`, and observed factual outcome `Y_i^F`. The unobserved potential outcome under the alternative treatment is the missing counterfactual. Network extensions add adjacency structure; representations and generative models map high-dimensional covariates or network features into latent spaces. Software tools accept these tabular or graph-structured inputs for ATE/CATE/ITE estimation.

- **How Data Is Used in the Pipeline:** The analyst defines the estimand, checks SUTVA, unconfoundedness, and positivity, adjusts for observed confounders, and estimates the treatment effect. Because true counterfactuals are unavailable, benchmark datasets are often semi-synthetic or simulated with known ground-truth effects (or built from randomized studies with artificial selection bias). The survey is a methodological review; it does not prescribe one train/test split or report a single leaderboard, and it discusses benchmark datasets and open-source packages to enable evaluation.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** The central quality problem is confounding/selection bias: treated and control groups differ systematically in covariates, and some confounders may be hidden. The counterfactual outcome is missing by design. Additional issues include poor covariate overlap/positivity violations in high-dimensional data, spillover/interference and non-i.i.d. network observations, time dependence, multiple treatment versions or dosages, small samples, imbalanced treated/control groups, and benchmarks that only approximate real observational conditions.

- **How the Paper Handles Data Quality:** Methods reduce observed confounding through reweighting (IPW, DR, CBPS, overlap weights, trimming), stratification, matching, tree ensembles, balanced representations, multitask sharing, and meta-learners. Doubly robust and balancing-score methods mitigate model misspecification; overlap/trimming methods address positivity; network GCN/GAT encoders, time-series deconfounders, proxies, instrumental variables, and combined experimental/observational data relax unconfoundedness or SUTVA. The paper also documents benchmark datasets and open-source tools so experiments can be reproduced and compared.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Pattern:** The target is not a frequent itemset but a causal effect: the difference between potential outcomes under different treatments, at the population (ATE), treated-population (ATT), subgroup/covariate-conditional (CATE), or individual (ITE) level. The survey also models heterogeneous treatment effects, dose-response effects, and dynamic treatment regimes.

- **Why This Pattern Matters:** A predictive association can suggest the wrong action when confounding is present. Treatment-effect patterns answer the intervention question—"what changes if we treat this unit or group?"—which is what clinical, policy, advertising, and recommendation decisions actually need. They also reveal which subgroups benefit, not just whether an average effect exists.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** The survey works within the Neyman–Rubin potential-outcome framework. It splits methods into two broad groups: those requiring all three assumptions—SUTVA, ignorability/unconfoundedness, and positivity—and those that relax one or more assumptions. The first group is divided by confounder handling into reweighting, stratification, matching, tree-based, representation-learning, multitask-learning, and meta-learning methods.

- **Why This Method Was Chosen:** The potential-outcome framework explicitly represents the missing counterfactual and makes identification assumptions transparent. Classical adjustment methods create comparable treated/control groups; machine-learning methods add flexible nonlinear outcome modeling, balanced latent representations, shared structure, and heterogeneous effect estimation. When an assumption is implausible, dedicated relaxations change the identification strategy rather than silently applying an invalid estimator.

- **Step-by-Step How the Paper Solves It:**
  1. **Define the causal problem.** Specify the unit, treatment(s), factual outcome, potential outcomes, pre-treatment covariates, and target estimand (ATE, ATT, CATE, or ITE).
  2. **Check identification assumptions.** SUTVA rules out interference and treatment-version ambiguity; unconfoundedness says treatment is independent of potential outcomes given observed covariates; positivity says both treatments have positive probability in relevant covariate regions.
  3. **Adjust for confounders.** Reweighting creates a pseudo-population with balanced covariates; stratification compares units in homogeneous blocks; matching builds counterfactuals from similar opposite-treatment units; tree/forest methods partition outcome or effect structure; representation learning projects covariates into a balanced latent space.
  4. **Use a flexible outcome or effect model.** Multitask networks share a representation across treated and control groups with separate outcome heads. Meta-learners first estimate conditional outcomes and then derive CATE, including T-, S-, X-, U-, and R-learners.
  5. **Relax assumptions if needed.** Networked data methods (including GCN/GAT encoders) address dependence and interference; time-series deconfounders and recurrent models address sequential settings; instrumental variables, proxies, and combined experimental/observational data address hidden confounding; trimming and overlap methods address positivity violations.
  6. **Evaluate on suitable benchmarks.** Because counterfactuals are unobserved, the survey lists semi-synthetic datasets with simulated ground-truth effects, networked benchmarks, and open-source toolboxes.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Classical causal adjustment<br/>(RCT, difference/regression, stratification, matching, propensity/IPW)"]
    A --> B["Stage 2: ML-enhanced estimation<br/>(DR/CBPS, causal trees, BART, forests)"]
    B --> C["Stage 3: Deep representation and meta-learning<br/>(CFR-MMD/WASS, SITE, CTAM, DRNet, T/S/X/R-learners)"]
    C --> D["Stage 4: Relaxed-assumption causal ML<br/>(network GCN/GAT, deconfounders, IV, time series, experimental + observational)"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | RCT, unadjusted difference/regression, stratification, matching, propensity-score IPW, BART/causal trees | From naive association to explicit counterfactual adjustment | Strong selection-bias reduction, but depends on overlap, propensity/outcome model correctness, and observed confounders |
| Intermediate | Doubly robust/AIPW, CBPS, causal forests, multitask Gaussian processes | Combine weighting and outcome modeling; estimate heterogeneous effects with uncertainty | More robust to one model's misspecification, but still relies on unconfoundedness and good overlap; tuning grows |
| Modern (Paper Focus) | Balanced representation learning (CFR-MMD/WASS), SITE, CTAM, propensity-dropout, DRNet, T/S/X/R meta-learners, GANITE | Learn nonlinear balanced representations and modular CATE estimators | Handles high-dimensional nonlinear confounding and imbalance, but representations can lose predictive information and adversarial training can be unstable |
| Emerging Future Trend | Networked causal inference with GCN/GAT, time-series deconfounders, proxy variables, instrumental variables, combined experimental + observational data, dynamic treatment regimes | Relax SUTVA, unconfoundedness, and positivity; move to real deployment settings | Broader applicability, but requires stronger modeling or design assumptions that are difficult to verify |

## 7. Compare with Baseline
This survey does not report a single new model's accuracy on one leaderboard. The comparison below contrasts the classical baselines and the modern/deep-learning families reviewed, using the mechanisms and trade-offs described in the paper.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| Unadjusted difference / regression | Classical baseline | Compare observed outcomes between treated and control groups directly | Simple and interpretable; unbiased in a randomized experiment | Confounding from nonrandom treatment assignment produces selection bias and possibly wrong conclusions |
| Randomized controlled trial (RCT) | Gold-standard baseline | Randomly assign treatment so groups are comparable in expectation | Removes observed and unobserved confounding by design | Expensive, slow, sometimes unethical, limited sample size and representativeness; often only average effects |
| Propensity-score reweighting (IPW, DR, CBPS) | Traditional-to-modern statistical | Estimate treatment probability and weight units to balance treated and control distributions; DR also uses outcome regression | Creates a pseudo-population; DR is consistent if either propensity or outcome model is correct; CBPS directly targets balance | Relies on model correctness, overlap, and stable weights; extreme propensity scores cause high variance and trimming sensitivity |
| Stratification and matching (PSM, NNM, caliper, kernel, CEM) | Classical covariate adjustment | Compare units within homogeneous strata or matched counterfactual peers | Interpretable; mimics RCT comparisons in well-matched regions | High-dimensional/sparse overlap produces poor matches; bias-variance tradeoff; chooses distance, variables, and caliper carefully |
| Tree-based estimators (causal trees, BART, causal forests) | Modern statistical / ML | Partition outcomes or treatment effects with trees; BART uses a regularized Bayesian sum-of-trees ensemble | Flexible nonlinear effects, heterogeneous effects, uncertainty intervals; the survey notes BART performed better than PSM, weighting, and regression adjustment in the nonlinear simulations examined | Computation and tuning; extrapolation and interpretation of tree ensembles need care |
| Representation-learning estimators (balanced representations, CFR-MMD/WASS, SITE, CTAM) | Modern deep learning | Learn latent features that balance treated/control distributions while predicting factual outcomes | Handles nonlinear confounding, high-dimensional input, and distribution mismatch; SITE preserves local similarity; CTAM addresses text features and near-instrumental variables | Balancing can discard predictive information; training can be unstable; hard to interpret; performance depends on overlap and representation design |
| Multitask and meta-learners (propensity-dropout, DRNet, T/S/X/R-learners) | Modern ML | Share layers across treatment groups with separate heads, or estimate outcome models first and derive CATE | Modular and flexible; X-learner uses cross-group information for unbalanced groups; R-learner uses Robinson transformation; DRNet handles multiple treatments and dosage | Base-model quality and positivity matter; T/S-learners struggle with severe group imbalance; causal heterogeneity can be hard to validate |
| Assumption-relaxing methods (networked GCN/GAT, deconfounder, IV, proxies, experimental + observational) | Modern extension | Use graph structure, latent-variable models, instruments, proxies, or limited experiments to weaken SUTVA/ignorability/positivity | Expands causal inference to networked, sequential, high-dimensional, and hidden-confounding settings | Requires stronger modeling or design assumptions that are difficult to verify; may need multiple treatments, experiments, or specialized data |

**Baseline Takeaway:** When treatment groups overlap well and confounding is low-dimensional, matching, stratification, and propensity reweighting remain transparent and often strong choices. When effects are nonlinear and heterogeneous in high dimensions, tree ensembles, balanced representations, and meta-learners are better matched to the problem. No method dominates everywhere: if SUTVA, unconfoundedness, or positivity fails, the right move is a relaxation or a different identification design, not simply a more flexible predictor.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - Causal inference is about intervention effects, not correlation; the fundamental challenge is the missing counterfactual outcome.
  - Potential outcomes require three identifying assumptions: SUTVA, unconfoundedness/ignorability, and positivity/common support.
  - The survey's taxonomy separates methods requiring all three assumptions (seven families, organized by confounder handling) from methods that relax them.
  - Reweighting, stratification, matching, tree models, representation learning, multitask learning, and meta-learners represent distinct ways to adjust for observed confounding.
  - DR estimators combine propensity weighting and outcome regression; they are robust to misspecification of one model, not both.
  - Real assumptions are hard to test; networked interference, hidden confounders, time dependence, continuous doses, and poor overlap require specialized methods.
  - More observational data improve precision, not correctness; benchmark datasets are often semi-synthetic because true counterfactuals are unavailable.

- **Essential Terminology:**
  - **Potential outcome (factual vs. counterfactual):** For each unit and treatment, the outcome that would occur; the observed one is factual and the others are counterfactual.
  - **Treatment-effect estimands (ATE/ATT/CATE/ITE):** Population average, average on the treated, subgroup-conditional average, and individual treatment effect.
  - **Confounder:** A variable affecting both treatment assignment and outcome, creating spurious association and selection bias.
  - **Three core assumptions:** SUTVA (no interference and consistent treatment versions), ignorability (treatment independent of potential outcomes given covariates), and positivity (both treatments have positive probability across relevant covariate regions).
  - **Propensity score and IPW:** The probability of treatment given covariates; inverse propensity weighting reweights observations to resemble a randomized/comparable population.
  - **Doubly robust (DR/AIPW) estimator:** Combines an outcome regression with propensity weighting so the estimate remains consistent if either model is correct; it fails if both are wrong.

- **Notable Datasets & Evaluation Metrics:** `IHDP`, `Jobs`, `Twins`, the `ACIC` 2016–2019 challenges, the `IBM Causal Inference Benchmark`, `BlogCatalog`, `Flickr`, `News`, `MVICU`, `TCGA`, the yeast cell-cycle time series, `STAR`, and `FERTIL2`. Evaluation focuses on estimating ATE, ATT, CATE, or ITE and treatment policies rather than only predictive accuracy. The survey lists open-source packages such as `DoWhy`, `CausalML`, `EconML`, `causalToolbox`, BART packages, `MatchIt`, and `CFR` implementations.

## 9. Limitations & Open Challenges
The main unresolved problem is that the identifying assumptions are not testable in general. SUTVA breaks under interference, social-network influence, time-series dependence, multiple treatment versions, continuous dosages, and dynamic treatment regimes. Unconfoundedness fails whenever important confounders are hidden, and proxy-variable, deconfounder, network, and instrumental-variable approaches still need strong assumptions of their own. Positivity becomes especially restrictive in high-dimensional data, where many covariate regions may contain only treated or only control units.

The survey also highlights practical challenges: lack of ground-truth counterfactuals, semi-synthetic benchmarks that may not reflect real deployment, sensitivity to model misspecification, unstable weights and trimming, and the need for methods that handle multi-treatment, longitudinal, networked, and textual or unstructured covariates. Combining limited experimental data with large observational datasets, developing more interpretable and robust representations, obtaining calibrated uncertainty for individual effects, and integrating causal reasoning into recommender systems and reinforcement learning remain active directions.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **Why is causal inference harder than standard predictive modeling when using observational data?**
   <details><summary>Show Answer</summary>Predictive modeling estimates associations between covariates and outcomes, while causal inference asks what would happen under an intervention. Each unit reveals only the outcome for the treatment actually received, so the outcome under the alternative treatment is a missing counterfactual, and treatment assignment is typically influenced by confounders.</details>

2. **Distinguish the ATE, ATT, CATE, and ITE estimands.**
   <details><summary>Show Answer</summary>ATE is the average treatment effect over the population, ATT is the average effect on the treated, CATE is the conditional average treatment effect for a subgroup defined by covariates, and ITE is the individual-level treatment effect. They answer progressively more granular questions about who benefits from an intervention.</details>

3. **Why can a naive difference between treated and control outcomes give a wrong causal conclusion even with a large sample?**
   <details><summary>Show Answer</summary>Treated and control units may differ systematically in pre-treatment characteristics that also affect the outcome. The observed difference therefore mixes the treatment effect with selection bias from confounders; collecting more observational data improves precision but does not remove that systematic bias and may even hide reversal through Simpson's paradox.</details>

4. **State the three core assumptions of the potential-outcome framework and what each rules out.**
   <details><summary>Show Answer</summary>SUTVA says a unit's potential outcomes do not depend on other units' treatments and that treatment versions are well-defined, ruling out interference and ambiguous versions. Ignorability/unconfoundedness says treatment is independent of potential outcomes given covariates, ruling out hidden confounding. Positivity says both treatments have positive probability across relevant covariate values, ensuring comparable units exist.</details>

5. **Why is a randomized controlled trial (RCT) a strong causal baseline, and why does the survey still study observational estimators?**
   <details><summary>Show Answer</summary>Random assignment makes treatment independent of both observed and unobserved covariates in expectation, removing confounding by design. However, RCTs are expensive, slow, sometimes unethical, often small or unrepresentative, and usually estimate only population averages. Observational methods aim to estimate effects from abundant real-world data without those design costs.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **What does each row of an observational causal-inference dataset contain, and which part is unobserved?**
   <details><summary>Show Answer</summary>Each row contains a unit `i`, pre-treatment covariates `X_i`, a treatment assignment `W_i`, and the observed factual outcome `Y_i^F`. The outcome that would have occurred under the alternative treatment is the unobserved counterfactual; network, time-series, or multi-treatment extensions add graph edges, temporal order, or additional treatment/dose information.</details>

7. **Why do causal-inference benchmarks often use semi-synthetic or simulated data, and how does this affect evaluation?**
   <details><summary>Show Answer</summary>True counterfactuals are unavailable in real observational data, so benchmarks such as `IHDP` are built from randomized or real datasets with simulated outcomes and known ground-truth effects, or add artificial selection bias to randomized studies. Evaluation therefore targets ATE, ATT, CATE, or ITE recovery rather than ordinary held-out predictive accuracy, and no universal train/test split applies.</details>

8. **List four data-quality problems beyond ordinary noise that are central to causal inference.**
   <details><summary>Show Answer</summary>Key problems include confounding and hidden confounders, the missing counterfactual, poor covariate overlap/positivity violations, and interference or dependence across units in networks or time series. The survey also discusses multiple treatment versions or continuous dosages, imbalanced treated/control groups, small samples, and benchmarks that only approximate real observational conditions.</details>

9. **How do causal estimators try to protect estimate quality when confounders are observed, hidden, or overlap is poor?**
   <details><summary>Show Answer</summary>For observed confounding, methods use reweighting, doubly robust estimation, stratification, matching, tree ensembles, balanced representations, multi-task learning, and meta-learners. Poor overlap is addressed with overlap weights, trimming, or exclusion of non-overlap regions; hidden confounding or interference motivates instrumental variables, proxies, network representations, deconfounders, or combining experimental and observational data.</details>

10. **Name the main benchmark datasets discussed by the survey and explain why several are needed.**
    <details><summary>Show Answer</summary>The survey discusses `IHDP`, `Jobs`, `Twins`, the `ACIC` challenges, the `IBM Causal Inference Benchmark`, `BlogCatalog`, `Flickr`, `News`, `MVICU`, `TCGA`, the yeast cell-cycle time series, `STAR`, and `FERTIL2`. They cover tabular semi-synthetic effects, combined experimental/observational data, networks, time series, and different treatment settings; no single dataset validates every assumption or estimand.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **What "pattern" does causal inference mine instead of a frequent itemset or cluster?**
    <details><summary>Show Answer</summary>It estimates a causal treatment effect: the contrast between potential outcomes under different treatments at the population (ATE), treated (ATT), covariate-conditional (CATE), or individual (ITE) level. The survey also covers heterogeneous effects, dose-response effects, and dynamic treatment regimes.</details>

12. **How does propensity-score reweighting work, and how does a doubly robust estimator differ from plain IPW?**
    <details><summary>Show Answer</summary>Propensity-score reweighting estimates the probability of treatment given covariates and weights units so treated and control covariate distributions resemble a randomized population. A doubly robust/AIPW estimator combines that weighting with an outcome-regression model, remaining consistent if either the propensity model or the outcome model is correct, rather than relying only on the propensity model.</details>

13. **Contrast stratification and matching as confounder-adjustment strategies.**
    <details><summary>Show Answer</summary>Stratification divides units into homogeneous covariate blocks and compares treated and control units within each block. Matching constructs a counterfactual comparison for each unit by finding similar opposite-treatment units using a distance, nearest neighbors, caliper, kernel, or exact/coarsened criteria. Both mimic randomized comparisons but degrade when overlap is sparse or covariates are high-dimensional.</details>

14. **What does a balanced representation-learning estimator such as CFR-MMD/WASS, SITE, or CTAM try to achieve, and what is its main risk?**
    <details><summary>Show Answer</summary>These methods learn a latent representation used for outcome prediction while balancing the treated and control distributions—for example with MMD/Wasserstein discrepancy, local similarity preservation, or treatment-adversarial filtering of near-instrumental information. The risk is that enforcing balance can discard outcome-predictive information, training can be unstable, and the learned representation is hard to interpret.</details>

15. **Compare meta-learners (T-, S-, X-, U-, and R-learners) and multi-task architectures such as DRNet for heterogeneous effect estimation.**
    <details><summary>Show Answer</summary>Meta-learners modularly estimate conditional outcomes or pseudo-outcomes and then derive CATE: T- and S-learners fit separate or shared outcome models, X-learner uses cross-group information for unbalanced groups, and R-learner uses the Robinson transformation. Multi-task networks such as DRNet share layers across treatment groups with separate heads and can handle multiple treatments or dosage. Both depend on strong base models and adequate overlap; T/S-learners can struggle under severe group imbalance.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **What is the key weakness of unadjusted difference or regression adjustment as a classical causal baseline?**
    <details><summary>Show Answer</summary>It is simple and interpretable and is unbiased in a randomized experiment, but in observational data it assumes that adjustment removes confounding. If treatment assignment depends on unobserved factors or the functional form is wrong, it remains biased and can support the wrong policy conclusion.</details>

17. **What advantage do doubly robust, tree-based, representation-learning, and meta-learning methods offer over classical adjustment?**
    <details><summary>Show Answer</summary>Doubly robust methods gain protection against misspecification of one nuisance model; BART and causal forests capture nonlinear and heterogeneous effects with uncertainty; balanced representations handle high-dimensional nonlinear confounding; and meta-learners provide modular CATE/ITE estimation. For example, the survey notes BART performed better than PSM, weighting, and regression adjustment in the nonlinear simulations it examined.</details>

18. **When are simpler classical methods such as matching, stratification, or propensity reweighting still preferable?**
    <details><summary>Show Answer</summary>When treatment groups overlap well and confounding is low-dimensional, matching, stratification, and propensity weighting remain transparent and often perform strongly. In a well-run randomized trial, simple difference or regression is unbiased and easy to communicate. Sophisticated nonlinear methods add tuning and interpretation costs without guaranteeing better identification.</details>

19. **Summarize the evolution from classical causal adjustment to modern causal machine learning.**
    <details><summary>Show Answer</summary>The progression moves from RCTs, naive differences/regression, stratification, matching, and IPW toward doubly robust/CBPS estimators, causal trees, BART, and causal forests, then to balanced representation learning (CFR-MMD/WASS, SITE, CTAM), propensity-dropout, DRNet, GANITE, and T/S/X/R meta-learners, and finally to assumption-relaxing methods for networks, time series, hidden confounding, and combined data.</details>

20. **Why are the three core assumptions difficult to verify, and what future directions follow from that?**
    <details><summary>Show Answer</summary>SUTVA, unconfoundedness, and positivity cannot generally be tested from observed data alone: interference, hidden confounders, and overlap violations are latent threats. The survey therefore highlights networked and time-series causal inference, proxy and instrumental-variable methods, deconfounders, dynamic treatment regimes, combining limited experiments with observational data, robust representations, calibrated individual-effect uncertainty, and causal recommender/reinforcement-learning integration.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] Collecting much more observational data removes hidden confounding because larger samples make the treated and control groups comparable.**
    <details><summary>Show Answer</summary>**False** — More data improve precision but do not fix systematic selection bias from unmeasured confounders. Identification requires an assumption or design such as randomization, unconfoundedness given measured covariates, instrumental variables, proxies, or combining experimental data.</details>

22. **[True / False] A doubly robust estimator remains consistent even when both the propensity-score model and the outcome-regression model are misspecified.**
    <details><summary>Show Answer</summary>**False** — Double robustness means the estimator is consistent if either the propensity model or the outcome model is correctly specified, not if both are wrong. Poor overlap and extreme weights can also destabilize it even when one model is correct.</details>

23. **[MCQ] A product team wants to know which user subgroups benefit most from a new recommendation policy, not just the overall average effect. Which estimand and method family fit best?**
    - A) ATE with a naive treated-versus-control difference
    - B) CATE or ITE with meta-learners, causal forests, or balanced representation models
    - C) ATT only with a randomized trial average
    - D) Predictive accuracy on held-out users only
    <details><summary>Show Answer</summary>**Correct: B** — Subgroup or individual benefit is a CATE/ITE question, so heterogeneous-effect estimators such as meta-learners, causal forests, or balanced representation methods are appropriate. A naive difference targets neither confounding-adjusted heterogeneity nor valid causal identification, and predictive accuracy alone does not answer a counterfactual question.</details>

24. **[MCQ] In a high-dimensional observational dataset, some covariate regions contain only treated units and others only control units. Which issue is this, and what is a grounded response?**
    - A) Positivity/overlap violation; use trimming, overlap weighting, or exclude non-overlap regions
    - B) SUTVA; add more units to the same region
    - C) Perfect unconfoundedness; report the unadjusted difference
    - D) Treatment-version ambiguity; ignore the treatment definition
    <details><summary>Show Answer</summary>**Correct: A** — Regions with only one treatment group violate positivity/common support. The survey discusses overlap weights, trimming, and excluding non-overlap records (as well as instrumental-variable adjustments) because there are no comparable opposite-treatment units there. Adding more units of the same kind would not create overlap.</details>

25. **[Applied Design] A company has large observational logs and a small randomized experiment for a new ranking policy, and worries about hidden confounding and user-to-user interference. Outline a paper-grounded causal study design.**
    <details><summary>Show Answer</summary>Define the unit, treatment, outcome, and estimand (for example ATE and CATE by user subgroup). Assess SUTVA, unconfoundedness, and positivity: interference violates SUTVA, so model network/spillover effects or design cluster/randomized exposure; hidden confounding motivates combining the limited experimental data with observational data, proxies, or an instrumental variable if justified. Use the randomized data as an anchor and adjust observational estimates with doubly robust, balanced-representation, tree, or meta-learners while checking overlap and trimming extreme weights. Evaluate on the experiment where possible, report uncertainty, and treat untestable assumptions explicitly rather than relying on predictive accuracy.</details>
