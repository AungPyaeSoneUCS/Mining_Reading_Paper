# A Survey on Causal Inference

- **Authors:** Liuyi Yao, Zhixuan Chu, Sheng Li, Yaliang Li, Jing Gao, Aidong Zhang
- **Venue & Year:** ACM Transactions on Knowledge Discovery from Data; 2021 (preprint 2020)
- **Category:** Data Mining — causal inference and treatment-effect estimation
- **Source PDF:** `papers/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.pdf`

## 1. The Big Picture (Plain-English Intuition)

Causal inference asks what happens if we change a variable, rather than merely noticing that two variables move together. In observational data, however, people or systems choose treatments for reasons we can only partly observe, so the resulting treatment and control groups are not automatically comparable. This survey explains how the potential-outcome framework formalizes treatment effects and how a broad family of methods estimates the missing counterfactual outcomes. It also connects causal inference with machine learning methods that balance confounded distributions, represent outcomes, or separate factual and counterfactual estimation.

## 2. What Is the Problem?

- **Core Research Problem:** How can we estimate the effect of a treatment from observational data when only the factual outcome for the treatment actually taken is observed, and treatment assignment may be biased?
- **Why Older / Traditional Methods Fail:** Randomized controlled trials are the strongest common solution but are expensive, slow, and sometimes unethical or impractical. Directly comparing observed treated and control averages can be wrong because confounders affect both treatment choice and outcome. This can produce a spurious effect or Simpson's paradox. It also creates selection bias, known as covariate shift, because the control and treated populations have different observed feature distributions.
- **Why It Matters:** Reliable causal estimates are needed in medicine, advertising, recommender systems, public policy, education, reinforcement learning, and any setting where a decision maker asks whether an intervention caused an improvement rather than merely correlating with it.

## 3. How Does the Paper Solve It?

- **Core Idea / Framework:** Under the potential-outcome framework, each unit has a potential outcome for each possible treatment. The observed outcome is the potential outcome corresponding to the treatment actually taken; all other potential outcomes are counterfactual. The paper organizes estimation methods around identifying and adjusting confounders under SUTVA, ignorability/unconfoundedness, and positivity.

- **Step-by-Step Breakdown:**
  1. **Define units, treatments, factual outcomes, and counterfactual outcomes.** A unit is one object or individual. The observed outcome is factual, while the outcome under another treatment is counterfactual.
  2. **Choose the target effect.** Average treatment effect (ATE) compares the whole population, average treatment effect on the treated (ATT) focuses on the treated group, CATE conditions on covariates or subgroups, and ITE estimates effect for one unit.
  3. **Check identification assumptions.** SUTVA says units do not interfere and treatment versions are consistent. Ignorability says treatment assignment is independent of potential outcomes conditional on observed background variables. Positivity says every relevant covariate region has a positive chance of receiving each treatment.
  4. **Adjust for confounders.** Stratify, reweight, match, use trees or representation learning, or learn separate outcome models so that differences in treatment choice do not masquerade as treatment effects.
  5. **Estimate effects.** Difference estimators, imputed counterfactual outcomes, and weighted averages convert adjusted factual observations into ATE, ATT, CATE, or ITE estimates.

- **Why This Solution Works:** Confounder adjustment makes treated and control observations more comparable or creates a pseudo-population whose treatment assignment is less dependent on covariates. Matching directly uses similar opposite-treatment units as proxy counterfactuals, while IPW, doubly robust estimators, balancing representations, and meta-learners reduce the covariate or model misspecification biases responsible for misleading differences.

- **Key Comparison Table:**

| Method category | Core idea | Strengths | Limitations |
|---|---|---|---|
| Re-weighting / propensity scores | Assign weights so treated and control covariate distributions resemble one another | Directly addresses selection bias; inverse weighting and doubly robust estimators are widely used | Propensity model misspecification, extreme weights, trimming sensitivity |
| Stratification | Divide covariates into relatively homogeneous blocks and compare within blocks | Interpretable; directly removes within-block covariate imbalance | Choosing blocks can lose information or create insufficient overlap |
| Matching | Pair units with similar covariates across treatment groups | Counterfactual interpretation is direct and interpretable | Matching depends on distance metric and support; poor matches create bias |
| Tree and forest methods | Partition or ensemble trees to estimate heterogeneous effects | Handle nonlinear relationships and interactions | Honest estimation and uncertainty require careful design |
| Representation learning | Learn latent features that balance control and treatment distributions | Can model complex nonlinear covariate shift | Balancing can discard predictive or causal information; harder to interpret |
| Multi-task and meta-learning | Share outcome structure or derive CATE from learned conditional outcomes | Meta-learners are modular; multi-task models share limited data | Depends on base learner quality; imbalanced groups remain difficult |

## 4. Key Points & Must-Know Concepts

- **Unit:** The atomic object of analysis, such as a patient or individual at a given time.
- **Treatment:** An action or intervention applied to a unit.
- **Factual outcome:** The outcome observed for the treatment actually assigned.
- **Counterfactual outcome:** The outcome that would have occurred under a different treatment.
- **ATE:** Average treatment effect for the whole population.
- **ATT:** Average treatment effect for the population that received the treatment.
- **CATE:** Conditional average treatment effect within a subgroup or covariate-defined group.
- **ITE:** Difference between treated and control potential outcomes for one unit.
- **Confounder:** A variable affecting both treatment assignment and outcome, creating spurious association.
- **Selection bias/covariate shift:** Systematic differences between observed treatment groups that prevent direct comparability.
- **SUTVA:** Potential outcomes are not affected by other units' treatments and each treatment has a consistent form.
- **Ignorability/unconfoundedness:** Conditional on observed covariates, treatment assignment is independent of potential outcomes.
- **Positivity/common support:** For each relevant covariate value, both treatment assignments remain possible.
- **Propensity score:** Probability of receiving treatment conditional on observed background variables.
- **Inverse propensity weighting:** Reweights observations to create a population more representative of the target treatment assignment distribution.
- **Doubly robust estimator:** Combines outcome regression and propensity weighting so consistency is retained if either model is correct, though not if both fail.
- **Benchmark datasets:** The paper discusses IHDP, Jobs, Twins, ACIC challenge datasets, IBM causal benchmark, network datasets such as BlogCatalog and Flickr, News, TCGA, and several study datasets.

## 5. Limitations & Open Challenges

The strongest assumptions are difficult to verify. SUTVA can fail under interference, network effects, time-series dependencies, or multiple dosage versions of a treatment. Ignorability can fail when hidden confounders affect both treatment and outcome; the paper discusses latent-variable and network proxies, but these approaches still depend on design assumptions. Positivity becomes particularly challenging in high-dimensional data, where many covariate regions may contain only treated or only control observations.

The survey also emphasizes that more observational data improve estimation precision but do not by themselves remove systematic bias. Future work can improve robustness to unobserved confounding, hidden interference, dynamic treatments, continuous dosages, and longitudinal settings. Combining experimental and observational data, learning better proxies, creating interpretable representations, and producing calibrated uncertainty estimates remain active directions.

## 6. Quick Self-Check (Test My Understanding)

1. **Why can a direct difference in observed treatment and control averages be misleading?**
   <details><summary>Answer</summary>Confounders can affect who receives treatment and the outcome. The difference then mixes treatment effect with differences in the composition of the two groups. A variable may even reverse the aggregate conclusion, as in Simpson's paradox.</details>

2. **What problem does propensity-score reweighting solve, and what is its main weakness?**
   <details><summary>Answer</summary>It creates a pseudo-population in which treatment groups have more similar covariate distributions, reducing selection bias. Its reliability depends on the propensity model and can fail if probabilities are estimated incorrectly or become extremely close to zero or one.</details>

3. **How is causal inference different from ordinary supervised prediction?**
   <details><summary>Answer</summary>Supervised prediction estimates observed outcomes under the observed distribution. Causal inference estimates the change in outcome under an intervention and must address the missing counterfactual outcome and confounder-induced selection bias.</details>
