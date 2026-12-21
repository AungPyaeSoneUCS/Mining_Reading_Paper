# A Survey on Bias and Fairness in Machine Learning

- **Authors:** Ninareh Mehrabi, Fred Morstatter, Nripsuta Saxena, Kristina Lerman, Aram Galstyan
- **Venue & Year:** ACM Computing Surveys; 2021 (preprint 2022)
- **Category:** Data Mining — algorithmic bias, discrimination, and fair machine learning
- **Source PDF:** `papers/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_F_Fairness_in_ML.pdf`

## 1. The Big Picture (Plain-English Intuition)

Machine-learning systems can be statistically accurate while still being unfair to a person or population. This survey explains that unfairness may enter through data, through model design, or through interactions between users and deployed systems. It organizes bias into a feedback loop, defines many incompatible notions of fairness, and summarizes preprocessing, in-processing, and post-processing mitigation methods across classification, representation learning, natural-language processing, clustering, and causal inference.

## 2. What Is the Problem?

- **Core Research Problem:** How can we identify, measure, and reduce bias and discrimination in machine-learning systems that make decisions affecting real people?
- **Why Older / Traditional Methods Fail:** A model can optimize accuracy on historically biased data and learn the same unfair patterns that produced the labels. It can also introduce bias through the choice of features, objective, regularizer, optimization, or evaluation benchmark. Even well-measured average accuracy may hide a much larger error for underrepresented subgroups.
- **Why It Matters:** The survey discusses decisions in criminal justice, hiring, lending, medicine, facial recognition, search, advertising, and recommender systems. In these settings, an error is not only a loss in benchmark accuracy; it can affect freedom, employment, healthcare, access to credit, or exposure to opportunities.

## 3. How Does the Paper Solve It?

- **Core Idea / Framework:** The paper analyzes the data–algorithm–user feedback loop. It maps bias types across data collection and sampling, algorithmic choices, user interaction, presentation and ranking, historical social conditions, and future data generation. It then distinguishes individual, group, and subgroup fairness and organizes mitigation into preprocessing, in-processing, and post-processing methods.

- **Step-by-Step Breakdown:**
  1. **Identify protected attributes and harm.** Protected attributes include race, color, national origin, religion, sex, disability, marital status, age, and other attributes named in housing or credit law.
  2. **Diagnose the source of bias.** Check whether it comes from measurement, missing variables, nonrepresentative samples, aggregation, selection, historical practices, ranking, presentation, popularity, or model design.
  3. **Choose a fairness notion.** Equal opportunity uses equal true-positive rates. Equalized odds requires equal true-positive and false-positive rates. Demographic parity requires the same positive-outcome probability across groups. Individual fairness requires similar predictions for similar people. Counterfactual fairness compares outcomes across a counterfactual protected attribute.
  4. **Apply mitigation at a suitable stage.** Preprocessing transforms or resamples data, in-processing adds fairness constraints or adversarial objectives to training, and post-processing adjusts the trained model's decisions using a holdout set.
  5. **Evaluate multiple dimensions.** Measure parity, error rates, calibration, subgroup accuracy, utility, stability, and long-term impact rather than reporting only overall accuracy.

- **Why This Solution Works:** Each mitigation stage addresses a different source. Preprocessing removes illegal or proxy discrimination before a model sees it. In-processing forces the model to trade off utility and fairness during learning. Post-processing makes a trained model's decisions satisfy a chosen criterion after an initial score or label is produced. Causal and representation methods try to prevent sensitive attributes or their proxies from controlling outcomes.

- **Key Comparison Table:**

| Method category | Core idea | Strengths | Limitations |
|---|---|---|---|
| Preprocessing and data unbiasing | Reweight, resample, relabel, remove discriminatory attributes or paths | Can be model-independent and address data bias early | May reduce utility or preserve hidden indirect discrimination |
| In-processing fairness constraints | Add constraints or regularizers to the learning objective | Directly optimizes a fairness criterion during training | Different definitions may conflict; constraint selection is application-dependent |
| Post-processing | Adjust scores or labels after training | Works with a black-box model and a holdout set | Requires access to a holdout set and may change accuracy for all groups |
| Fair representations / VAEs | Encode data while removing sensitive information | Can support many downstream tasks | A representation may hide rather than remove bias or lose useful structure |
| Adversarial fairness | An adversary predicts the sensitive variable while the predictor maximizes task accuracy | Flexible across demographic parity and equalized-odds-style objectives | Training is unstable and sensitive-variable information may remain indirectly |
| Causal fairness | Use causal graphs to identify permissible and prohibited pathways | Supports direct, indirect, and counterfactual reasoning | Requires causal assumptions that may be difficult to validate |

## 4. Key Points & Must-Known Concepts

- **Measurement bias:** Proxy variables can poorly measure the construct they represent, such as using arrests as a direct proxy for dangerousness.
- **Representation and sampling bias:** The collected population is not representative of the target population.
- **Aggregation bias / Simpson's paradox:** Combined trends can reverse or disappear after the data is split into subgroup-specific relationships.
- **Historical bias:** The world and institutions already contain unequal conditions that enter even a perfectly sampled dataset.
- **Population, self-selection, and popularity bias:** Platform users differ from the general population, choose participation, or interact more with already-popular items.
- **Emergent, presentation, ranking, and feedback bias:** Interfaces and outcomes change users' behavior, which creates future data that reinforces the original pattern.
- **Direct discrimination:** A protected attribute explicitly produces a less favorable decision.
- **Indirect discrimination:** A seemingly neutral attribute correlates with protected status and reproduces unequal treatment, such as a residential zip code correlated with race.
- **Equal opportunity:** Equal true-positive rates across protected groups.
- **Equalized odds:** Equal true-positive and false-positive rates across protected groups.
- **Demographic parity:** Equal positive-prediction probability regardless of protected-group membership.
- **Fairness through awareness:** Similar individuals receive similar outcomes according to a task-specific distance.
- **Counterfactual fairness:** The outcome is unchanged if the person's protected attribute were changed while the person's other causal context is held appropriately.
- **Subgroup fairness:** A group fairness constraint is tested over a large collection of potentially intersecting subgroups.
- **Well-known datasets:** UCI Adult, German Credit, COMPAS, Communities and Crime, WinoBias, Pilot Parliaments Benchmark, Diversity in Faces, and recidivism datasets.
- **Tools:** Aequitas and AI Fairness 360 provide fairness audit and mitigation functionality.

## 5. Limitations & Open Challenges

The paper emphasizes that fairness definitions are not fully compatible and that improving one criterion can worsen another. It cites the conflict between calibration and equal error-rate conditions and warns against assuming a fairness solution is universally appropriate. Fairness also has temporal effects: a criterion can be satisfied at one point while producing worse outcomes for a group over time.

The survey identifies the need to move beyond equality, in which identical resources or outcomes are assigned, toward equity, in which people receive what they need. It also identifies underexamined areas, such as subgroup fairness in community detection, and calls for common frameworks that make fairness results comparable across domains.

## 6. Quick Self-Check (Test My Understanding)

1. **Why can deleting a protected attribute not guarantee fairness?**
   <details><summary>Answer</summary>Protected attributes can be indirectly encoded in other variables, so a neutral-looking feature such as postal code may proxy race or another protected characteristic. This is indirect discrimination.</details>

2. **What is the difference between equal opportunity and equalized odds?**
   <details><summary>Answer</summary>Equal opportunity requires equal true-positive rates. Equalized odds is stricter: it requires equal true-positive and false-positive rates across protected groups.</details>

3. **Why might an overall highly accurate model still be unfair?**
   <details><summary>Answer</summary>Overall accuracy can be dominated by majority groups. A model may perform much worse for a minority subgroup, while a benchmark or aggregate metric hides that disparity.</details>
