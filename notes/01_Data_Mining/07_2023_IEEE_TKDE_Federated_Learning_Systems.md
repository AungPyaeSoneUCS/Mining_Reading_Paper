# A Survey on Federated Learning Systems: Vision, Hype and Reality for Data Privacy and Protection

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.pdf)

- **Authors:** Qinbin Li, Zeyi Wen, Zhaomin Wu, Sixu Hu, Naibo Wang, Yuan Li, Xu Liu, Bingsheng He
- **Publisher & Venue:** IEEE — IEEE Transactions on Knowledge and Data Engineering (TKDE), 2023 (the PDF is a December 2021 arXiv preprint, arXiv:1907.09693v7)
- **Subject:** Data Mining — Federated Learning Systems and Privacy-Preserving Collaborative Machine Learning
- **Category:** Data Mining
- **Paper Type:** Survey
- **Pattern Used / Mined:** Federated learning system (FLS) design patterns—data partitioning, machine-learning model, privacy mechanism, communication architecture, scale, and motivation—plus interoperability, efficiency, and privacy trade-offs
- **Primary Method(s) Used:** System-view survey and six-aspect taxonomy; comparative synthesis of existing studies; design-factor analysis; benchmark and open-source system review; deployment case studies

---

## 1. Learning Outcomes
After studying this paper, you will be able to:
- [ ] Define a federated learning system and identify its three components: parties, manager, and computation–communication framework.
- [ ] Explain how horizontal, vertical, and hybrid data partitioning differ and why non-IID data, party instability, and privacy threats challenge FL.
- [ ] Compare model families and privacy mechanisms, including FedAvg, model-specialized FL, differential privacy, and cryptographic methods.
- [ ] Apply the six-aspect taxonomy and evaluation dimensions to design and assess a practical FLS.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** Federated learning sits at the intersection of distributed systems, machine learning, and privacy. The survey takes a system view: it defines FLSs, compares them with federated databases and federated clouds, analyzes parties, manager, and communication–computation frameworks, and categorizes existing work by data distribution, model type, privacy mechanism, communication architecture, federation scale, and federation motivation. It also reviews benchmarks, open-source systems, design factors, real-world case studies, and future research directions.

- **Plain-English Intuition:** Many organizations and devices own useful data, but privacy rules, business boundaries, and regulations turn this data into isolated "data islands." Each island alone may be too small or too biased to train an accurate model, yet pooling raw records in one place is often illegal or untrusted. Federated learning lets these parties keep raw data locally and exchange only model parameters, gradients, or intermediate results. The paper argues that algorithms alone are not enough: reusable systems and infrastructure—covering coordination, model support, privacy, communication, scalability, and incentives—are needed to make FL practical in the real world.

## 3. What Is the Problem?
- **Core Research Problem:** How can multiple autonomous parties collaboratively train one or more machine-learning models without exchanging raw data, while achieving better performance than isolated local training and satisfying constraints on effectiveness, efficiency, privacy, and autonomy?

- **Why Earlier Approaches Fail:** Centralized machine learning requires collecting raw data, which conflicts with privacy regulations such as GDPR and with organizational boundaries. Ordinary distributed learning assumes manageable communication and relatively benign participants, while conventional federated database and cloud systems focus on data management or resource scheduling rather than secure distributed model training. Existing FL studies are often algorithm-centric: most use horizontal partitioning, exchange model parameters without privacy guarantees, and rely on a centralized server; there is no mature system infrastructure or comprehensive benchmark covering all algorithms, privacy needs, and application types.

- **Why It Matters:** Hospitals, banks, insurers, mobile keyboard users, and edge networks can benefit from shared models only if cooperation preserves privacy. For example, hospitals can train a chest-radiography classifier or COVID-19 detector across institutions without moving patient data, and mobile devices can improve next-word prediction while keeping input history local. At the same time, private data can leak through exchanged parameters or gradients, and malicious parties can poison updates; a practical FLS must therefore balance accuracy, communication and computation cost, privacy, and robustness.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Data remain distributed across parties. In horizontal FL, parties share the same feature space with different or little-overlapping samples; in vertical FL, parties share the same or similar sample space but hold different features and often need entity alignment; hybrid FL combines both. Data may come from mobile devices, banks, hospitals, IoT/edge nodes, recommender logs, or transaction records. The survey also documents benchmark datasets: `LEAF` (six datasets spanning image classification, sentiment analysis, and next-character prediction), a real-world street-camera dataset from 26 cameras with 7 object categories, and `federated EMNIST` for backdoor-attack experiments.

- **Data Representation & Input Format:** Model families include neural networks (NNs), decision trees such as GBDTs and random forests, linear/logistic models, and ensembles. Parties train on local tabular, image, text, or transaction data; shared artifacts are model parameters, gradients, tree structures, or split results. Vertical and hybrid settings require aligning entities across parties and protecting the exchanged intermediate values.

- **How Data Is Used in the Pipeline:** Each party computes local updates on its own records; the manager or peers aggregate updates into a global model, which is sent back for further rounds. Some designs train local trees sequentially or in parallel (SimFL, SecureBoost), share gradients in split neural networks, or use W=knowledge distillation. The system is evaluated either on a global dataset for the final global model or on each party's non-IID local dataset for personalized models.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** The defining data challenge is non-IID distribution: parties differ in sample distributions, label proportions, feature spaces, and data volume, which pulls local optima apart and can degrade the averaged global model. Additional issues include heterogeneous hardware and connectivity, party drop-out, unequal contribution, inconsistent privacy requirements, and malicious updates. Moreover, even though raw data are not exchanged, model parameters and gradients may leak sensitive information through membership inference, model inversion, or gradient-based image reconstruction; poisoning, backdoor, and Byzantine attacks can degrade the global model.

- **How the Paper Handles Data Quality:** FedProx adds a proximal term, SCAFFOLD uses variance reduction, FedNova normalizes local updates, personalized/clustering/meta-learning methods adapt to local data, and FedDF uses knowledge distillation for heterogeneous models. Robust aggregation rules such as Krum and Bulyan, plus RSA and model-poisoning defenses, target malicious participants. Differential privacy and secure multiparty computation protect updates, while compression reduces communication. For benchmarks, the survey notes that most studies split a single dataset and there is no consensus on splitting method or a non-IID-ness metric; realistic partitioning in FedML and OARF may help, but collecting multi-source data remains difficult.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Pattern:** The paper mines system design patterns and architectural regularities across FL implementations: how data are partitioned, which model family is trained, which privacy mechanism protects updates, how parties communicate, how large and stable the federation is, and what motivates participation. It summarizes these patterns in a taxonomy and a reusable design reference.

- **Why This Pattern Matters:** FL is not only an optimization problem; effectiveness, efficiency, privacy, and autonomy interact. Without a system-level classification, developers duplicate algorithms, choose incompatible privacy methods, or overlook communication and trust bottlenecks. Organizing existing work along shared abstractions helps practitioners select algorithms and identify underdeveloped areas such as vertical FL, fairness, incentives, and privacy evaluation.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** The survey first defines an FLS as multiple parties jointly training models without exchanging raw data; its output is a model for each party, and a practical system should outperform local training under the same architecture on a metric such as test accuracy. It identifies three system components—parties, manager, and communication–computation framework—and classifies FLSs along six axes: horizontal/vertical/hybrid data partitioning; linear models, decision trees, neural networks, and ensembles; privacy mechanisms such as differential privacy and cryptographic methods; centralized or decentralized communication; cross-silo or cross-device scale; and regulation or incentive motivation.

- **Why This Method Was Chosen:** Reviewing published studies through these six axes exposes common building blocks and system trade-offs, rather than comparing algorithms on one metric. The paper filters to published computer-science studies found by searching "Federated Learning" in Google Scholar, excludes scale and motivation from cross-study comparison because they are problem-dependent, and maps each design choice to concrete algorithm and privacy options.

- **Step-by-Step How the Paper Solves It:**
  1. **Define the FLS and components.** Distinguish it from federated databases and clouds; identify parties (data owners and beneficiaries), the manager (central server, a dominant party, or decentralized peers), and the computation–communication framework.
  2. **Identify parties and the task.** The entities determine communication architecture, data partitioning, and scale; the task determines suitable machine-learning models.
  3. **Choose the algorithm by partitioning.** For same features but different samples, use FedAvg for NNs or SimFL for trees; for same samples but different features, use FedBCD for NNs or SecureBoost for trees.
  4. **Choose communication architecture.** Centralized designs rely on a manager and symmetric/asymmetric flows; decentralized designs use P2P, graph, or blockchain topologies and must consider fairness and overhead.
  5. **Match privacy to trust.** With an honest, non-curious manager, the basic FL framework may suffice; with an honest-but-curious manager, use differential privacy or secure multiparty computation; if the manager is untrusted, consider trusted execution environments or blockchain.
  6. **Address efficiency and autonomy.** If computation is the bottleneck, use hardware acceleration; if communication is the bottleneck, use compression. Tolerate drop-out and provide incentive mechanisms for participation.
  7. **Evaluate comprehensively.** Assess model performance (global and local), system security (attacks and guarantees), efficiency (time per round or to target performance), and robustness (tolerated disconnections).

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Federated optimization foundations<br/>(FedSGD, FedAvg, horizontal partitioning, centralized server)"]
    A --> B["Stage 2: Model-specialized and non-IID FL<br/>(FedProx, SCAFFOLD, FedNova, PFNM/FedMA, SimFL, SecureBoost, FedBCD)"]
    B --> C["Stage 3: Privacy, security and efficiency<br/>(differential privacy, SMC/HE, secure aggregation, compression, robust aggregation)"]
    C --> D["Stage 4: Complete systems and autonomy<br/>(FATE, TFF, PySyft, PaddleFL, FedML; benchmarks; blockchain; heterogeneity-aware design)"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | FedSGD, FedAvg, horizontal partitioning, centralized server | Local SGD steps followed by parameter averaging reduce communication rounds and establish a simple, widely reused baseline | Efficient and general, but degrades under non-IID data, ignores model heterogeneity, and provides no privacy guarantee for exchanged parameters |
| Intermediate | FedProx, SCAFFOLD, FedNova, PFNM/FedMA, FedDF, SimFL, SecureBoost, FedBCD, split learning | Move beyond plain averaging toward model-specific training, vertical and tree-based FL, and heterogeneity handling | Higher accuracy or broader model support, but specialized protocols add complexity; vertical FL still lacks well-developed algorithms |
| Modern (Paper Focus) | Differential privacy, SMC/homomorphic encryption, secure aggregation, structured/sketched updates, STC, Krum/Bulyan/RSA | Treat privacy, robustness, and communication as first-class system objectives | DP reduces model quality; cryptography is expensive in computation and communication; robust aggregation addresses malicious updates but not all inference risks |
| Emerging Future Trend | Open-source systems and benchmarks, decentralized P2P/graph/blockchain designs, dynamic scheduling, heterogeneous privacy, model markets, data life cycles, regulation compliance | Build complete, autonomous, reproducible, and legally compliant FLSs rather than isolated algorithms | Decentralization improves trust and fairness but complicates topology, fairness, and overhead; benchmarks and regulation-ready systems remain immature |

## 7. Compare with Baseline
Because this is a survey, the table compares baseline and reviewed method families using the mechanisms and findings reported in the paper rather than a single new leaderboard.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| FedSGD / FedAvg | Classical baseline | FedSGD computes one batch gradient per round; FedAvg performs multiple local SGD steps and averages local weights at the server | Simple, general, and reduces communication rounds versus FedSGD; benchmark results report FedAvg achieving the highest accuracy among FedAvg, FedSVRG, and CO-OP in both IID and non-IID setups | Assumes comparable models and good averaging; non-IID data pull local optima apart, and exchanged parameters have no privacy guarantee |
| FedProx / SCAFFOLD / FedNova | Non-IID improvements | FedProx adds a proximal term limiting local drift; SCAFFOLD corrects local updates via variance reduction/control variates; FedNova normalizes heterogeneous local updates before averaging | Explicitly targets non-IID heterogeneity while keeping the FedAvg structure | Still rely on SGD-trainable models and add tuning or algorithmic complexity |
| FedMA / PFNM / FedDF | Model- and architecture-aware FL | PFNM matches neurons probabilistically; FedMA performs layer-wise matched averaging for CNNs and LSTMs; FedDF aggregates heterogeneous local models with knowledge distillation | PFNM outperforms FedAvg on IID and non-IID experiments; FedMA outperforms FedAvg and FedProx on CNNs and LSTMs and can reduce communication size | Requires architecture-aware matching, a public server dataset for FedDF, or specialized design; not a drop-in replacement for arbitrary models |
| Tree-based FL: Tree-based FL, SimFL, Federated Forest, SecureBoost | Specialized non-SGD models | Parties train trees locally or sequentially; SimFL uses locality-sensitive hashing and peer-to-peer updates; Federated Forest and SecureBoost target vertical FL with encryption and entity alignment | Efficient, interpretable, small models; useful when SGD cannot directly train trees; vertical GBDTs enable cross-organization cooperation | Less mature than horizontal NN systems; vertical methods need entity alignment, encryption, and careful protocol design |
| Linear/logistic FL (ridge regression, PPRR, vertical logistic FL) | Specialized classical models | Privacy-preserving ridge regression and logistic regression use combinations of homomorphic encryption, secret sharing, secure summation, and garbled circuits | Tailored privacy and communication analysis for well-understood models | Restricted model family; cryptographic overhead and additional evaluators or setup complexity |
| Differential privacy (DP) | Modern privacy mechanism | Inject calibrated noise into updates or gradients to give statistical guarantees against inference attacks | Provides provable statistical privacy for individual records and is emphasized for practical, efficient systems | Noise tends to produce less accurate models; privacy budget and utility must be balanced |
| SMC / homomorphic encryption / secure aggregation | Modern cryptographic privacy | Encrypt or secret-share messages so parties compute without revealing inputs; secure aggregation computes sums of vectors | Strong confidentiality for exchanged values; SMC guarantees parties learn nothing beyond the output | High computation and communication overhead; SMC does not protect the final model from inference; key/setup and scalability challenges |
| Secure aggregation + DP / hybrid FL | Combined privacy | Combine MPC/encryption with DP noise; hybrid systems add both cryptographic and differential-privacy protections | Layers defenses and can address both message exposure and inference concerns | Adds complexity and overhead; DP still affects accuracy |
| Compression and topology design | Efficiency improvements | Structured/sketched updates, sparse ternary compression, federated distillation, and throughput-optimal cross-silo topology | Can cut communication cost substantially—structured/sketched updates reduce cost by up to two orders of magnitude with slight convergence slowdown | Compression may slow convergence; topology and distillation add design complexity |
| Decentralized systems (SimFL, graph/P2P, blockchain) | Architectural alternative | Remove or reduce the central server; parties exchange models/gradients directly or through blockchain | Avoids concentrating trust and information; blockchain can provide transparency and rewards | Communication and computation overhead rise; fairness, topology, and robustness need careful design |
| Open-source systems and benchmarks (FATE, TFF, PySyft, PaddleFL, FedML; FedEval, OARF, LEAF) | Evaluation and infrastructure | Reusable frameworks, APIs, reference implementations, and benchmark datasets | Lower development cost and enable comparison across algorithms and settings | Coverage is incomplete; TFF lacks privacy mechanisms and only simulates on one machine; most benchmarks lack consensus on realistic partitioning and security evaluation |

**Baseline Takeaway:** FedAvg is a strong, simple baseline and was reported as the most accurate among three compared algorithms across IID and non-IID partitions, but it is not sufficient when data or models are heterogeneous, privacy must be guaranteed, or features are vertically partitioned. Modern families improve one or more dimensions—FedProx/SCAFFOLD/FedNova for non-IID training, model-specialized FL for trees and architecture-aware aggregation, DP and SMC for privacy, and compression/decentralization for efficiency and autonomy—yet each introduces clear trade-offs. No single family dominates; system design should choose according to partitioning, model type, trust model, efficiency bottleneck, and evaluation requirements, not accuracy alone.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - Federated learning systems coordinate multiple autonomous data owners to train models without exchanging raw data; they should outperform isolated local training under the same architecture.
  - FLSs have three components: parties, manager, and computation–communication framework, with horizontal, vertical, and hybrid data partitioning.
  - The survey's six-axis taxonomy covers data distribution, machine-learning model, privacy mechanism, communication architecture, federation scale, and motivation.
  - Most existing works focus on horizontal partitioning, plain parameter exchange without privacy guarantees, and centralized architectures—leaving vertical FL, decentralized designs, fairness, and incentives underdeveloped.
  - Privacy mechanisms include differential privacy, cryptographic methods such as SMC and homomorphic encryption, secure aggregation, and trusted execution environments; they can be combined.
  - Evaluation must cover model performance, system security, system efficiency, and system robustness, not just accuracy.

- **Essential Terminology:**
  - **Federated learning system (FLS):** Multiple parties collaboratively train ML models without exchanging raw data; each party receives a model, and performance should exceed local training under the same architecture.
  - **Parties:** Data owners and beneficiaries, such as organizations in cross-silo FL or mobile devices in cross-device FL.
  - **Manager:** Coordinates training and aggregation; may be a central server, a dominant party with labels in vertical FL, or replaced by peers/blockchain in decentralized designs.
  - **Cross-silo vs. cross-device:** Cross-silo FL has fewer, more stable, well-resourced organizations; cross-device FL has many resource-constrained, unstable mobile/IoT devices.
  - **Horizontal FL:** Parties share the same feature space but have different samples; FedAvg is the canonical framework.
  - **Vertical FL:** Parties share overlapping samples but hold different features; requires entity alignment and encrypted or secure training.
  - **Hybrid FL:** Data are partitioned both horizontally and vertically; often addressed with transfer learning or multi-task approaches.
  - **Non-IID data:** Local data distributions differ across parties, causing local optima to diverge and degrading averaged global models.
  - **FedAvg / FedProx / SCAFFOLD / FedNova:** Local-SGD averaging baseline; proximal-term, control-variate, and normalized-update non-IID variants, respectively.
  - **Differential privacy (DP):** Adds noise so a single record has limited influence, providing statistical privacy against inference attacks at a cost to model quality.
  - **Secure multiparty computation (SMC) / homomorphic encryption (HE):** Cryptographic techniques that protect exchanged gradients or parameters; strong confidentiality but high computation/communication overhead.
  - **Trusted execution environment (TEE):** Hardware-protected execution such as Intel SGX that can increase trust in the manager.
  - **Poisoning / backdoor / Byzantine attack:** Malicious parties corrupt data, upload poisoned updates, or behave arbitrarily to degrade the global model or implant backdoors.
  - **Incentive mechanism:** Rewards, reputation, or fair payment (e.g., Shapley-value ideas) designed to encourage participation.

- **Notable Datasets, Benchmarks & Evaluation Metrics:** `LEAF` (six datasets including image classification, sentiment analysis, and next-character prediction), the street-camera dataset (26 cameras, 7 object categories), and `federated EMNIST` are named in the paper. Benchmarks include general-purpose `FedML`, `FedEval` (accuracy, communication, time, privacy, robustness; simulated up to 100 clients; supports FedSGD and FedAvg with MLP and LeNet), `OARF`, and `Edge AIBench`; targeted benchmarks include `PerfEval`, `FedReID`, a semi-supervised FL benchmark, and a non-IID benchmark. Open-source systems are `FATE`, `TFF`, `PySyft`, `PaddleFL`, and `FedML`. Evaluation metrics include global and local model accuracy, attack success ratio for membership-inference or model-inversion probes, time per round or time/rounds to reach target performance, and the maximum number of disconnected parties tolerated.

## 9. Limitations & Open Challenges
The paper identifies heterogeneity as a central unresolved challenge: parties differ in accessibility, privacy requirements, contribution, computation, and reliability. It calls for dynamic scheduling when parties join or leave, support for diverse privacy restrictions (for example, heterogeneous differential privacy), and fair, computation-efficient incentive mechanisms. System development also needs more general architectures for heterogeneous models and aggregation methods, model-market platforms, comprehensive benchmarks with realistic representative datasets and strict privacy/security evaluation, and FL-aware data life-cycle governance covering creation, storage, sharing, archiving, and deletion.

Domain-specific challenges remain in IoT and edge settings, where computation and energy constraints limit costly privacy mechanisms, and in regulation compliance: it is unclear how GDPR-style data-transfer limits apply to models and gradients, how to provide explainability for an averaged global model, or how to handle user deletion requests and retraining. Technical gaps include immature vertical FL, few studies on modern architectures such as ResNeXt and EfficientNet, high communication overhead, the accuracy cost of differential privacy, the high cost of cryptographic methods, limited protection of final models against inference attacks, and the absence of consensus on non-IID metrics and realistic partitioning. Benchmarks for security and privacy evaluation are still at an early stage, and few existing FLSs support incentives.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **What is a federated learning system as defined in the paper, and what performance constraint should it satisfy?**
   <details><summary>Show Answer</summary>It is a system in which multiple parties collaboratively train one or more machine-learning models without exchanging their raw data, producing a model for each party. Under an evaluation metric such as test accuracy, the federated model should perform better than a model trained locally with the same architecture.</details>

2. **What are the three major components of an FLS, and what does each do?**
   <details><summary>Show Answer</summary>The parties are data owners and beneficiaries—organizations in cross-silo FL or devices in cross-device FL—that train on local data. The manager coordinates training and aggregates updates; it may be a central server, a dominant party with labels, or replaced by decentralized peers. The communication–computation framework defines how local training and exchange of models or gradients proceed.</details>

3. **Why does conventional centralized machine learning fail in many real-world FL settings?**
   <details><summary>Show Answer</summary>Centralized training requires moving raw data to one place, which violates privacy regulations, confidentiality agreements, and organizational boundaries, and creates data islands. Even where pooling is allowed, some organizations cannot trust a central party or are constrained by business and legal rules.</details>

4. **Why is FL described as more than an optimization problem?**
   <details><summary>Show Answer</summary>A workable FLS must satisfy effectiveness, efficiency, privacy, and autonomy. Parties differ in hardware, data distribution, trust, and availability; communication and computation costs span multiple rounds; and exchanged parameters can leak information. System architecture, privacy mechanisms, and incentives therefore shape success as much as the learning algorithm.</details>

5. **What makes a practical FLS with a central server difficult, and what alternatives does the paper discuss?**
   <details><summary>Show Answer</summary>A central server must be reliable and trusted; finding such a trusted manager is difficult, especially in cross-silo federations. Alternatives include decentralized P2P designs such as SimFL, graph-based communication design, and blockchain platforms that store information or provide rewards—though these bring communication overhead, fairness, and topology challenges.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Distinguish horizontal, vertical, and hybrid data partitioning.**
   <details><summary>Show Answer</summary>In horizontal FL, parties have the same feature space but different or little-overlapping samples. In vertical FL, parties share the same or similar samples but hold different features, usually requiring entity alignment and encryption. Hybrid FL combines both horizontal and vertical partitioning, for example when hospitals serve different patient groups with different examination features.</details>

7. **What is non-IID data, and why does it harm FedAvg?**
   <details><summary>Show Answer</summary>Non-IID means local datasets on parties are not identically distributed—for example, different label proportions or feature distributions. Each party updates its local model toward its own local optimum, so after averaging, the global model can lie far from a good global optimum, degrading accuracy and convergence.</details>

8. **Why is keeping raw data local not sufficient to guarantee privacy?**
   <details><summary>Show Answer</summary>Exchanged model parameters and gradients still encode information about training data. Attackers or an honest-but-curious manager can run membership-inference or model-inversion attacks, and shared gradients can enable reconstruction of training images. The survey therefore discusses differential privacy, secure multiparty computation, homomorphic encryption, and TEEs to protect exchanged values.</details>

9. **List four data-quality or system-quality threats other than noise that arise in FL.**
   <details><summary>Show Answer</summary>Key threats include non-IID and skewed local data; party drop-out and unstable connections, especially on mobile devices; malicious participants performing data poisoning, model poisoning, backdoor, or Byzantine attacks; and unequal party contributions or inconsistent privacy requirements. Benchmarks also face inconsistent dataset-splitting methods and no agreed non-IID metric.</details>

10. **What benchmark datasets are named in the survey, and what data-quality limitation do current benchmarks share?**
    <details><summary>Show Answer</summary>The survey names `LEAF` (six datasets covering image classification, sentiment analysis, and next-character prediction), a street-camera dataset from 26 cameras with 7 object categories, and `federated EMNIST` in attack experiments. It notes that most benchmark studies split a single dataset, with no consensus on splitting method or non-IID-ness metric, and that security/privacy benchmarks are still immature.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **What are the six aspects of the paper's FLS taxonomy?**
    <details><summary>Show Answer</summary>Data partitioning (horizontal, vertical, hybrid); machine-learning model (linear models, decision trees, neural networks, and others); privacy mechanism (for example differential privacy and cryptographic methods); communication architecture (centralized or decentralized); scale of federation (cross-silo or cross-device); and motivation of federation (regulation or incentive).</details>

12. **How does the paper's design reference match data partitioning and model type to algorithms?**
    <details><summary>Show Answer</summary>If parties have the same features but different samples, use FedAvg for neural networks or SimFL for trees. If they have the same sample space but different features, use FedBCD for neural networks or SecureBoost for trees.</details>

13. **How should privacy mechanism choice depend on trust in the manager?**
    <details><summary>Show Answer</summary>If the manager is honest and not curious, no additional privacy technique may be needed because raw data are not exchanged. If it is honest but curious, adopt differential privacy or secure multiparty computation to protect updates. If the manager is not trusted at all, use a trusted execution environment for the code or a blockchain-based manager design.</details>

14. **How does the paper recommend handling computation and communication bottlenecks?**
    <details><summary>Show Answer</summary>Deal with the actual bottleneck. If computation is limiting, use hardware acceleration such as GPUs or TPUs; if communication is limiting, apply compression or other communication-reduction techniques. The paper notes that DP is preferred when efficiency matters more than model performance compared with SMC.</details>

15. **How do FedProx, SCAFFOLD, and FedNova each address non-IID data?**
    <details><summary>Show Answer</summary>FedProx adds a proximal term to the local objective so local updates stay closer to the global model. SCAFFOLD uses variance reduction/control variates to correct local updates rather than only limiting their size. FedNova changes the aggregation stage by normalizing heterogeneous local updates before averaging.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **What is the main weakness of plain FedAvg as a federated baseline?**
    <details><summary>Show Answer</summary>FedAvg is simple and general and was reported as most accurate among three compared algorithms in IID and non-IID settings, but it assumes compatible model structures, averages weights directly, and provides no privacy guarantee for exchanged parameters. Under strongly non-IID data, client drift can move the averaged model away from a good global optimum.</details>

17. **How do model-specialized FL methods such as FedMA, SimFL, and SecureBoost differ from SGD-based FedAvg?**
    <details><summary>Show Answer</summary>FedMA exploits neural-network architecture through layer-wise matched averaging; PFNM maps neurons probabilistically, and experiments report gains over FedAvg on IID and non-IID data, while FedMA outperforms FedAvg and FedProx on CNNs and LSTMs. SimFL trains decision trees sequentially in a decentralized way using locality-sensitive hashing, since trees cannot be directly optimized by SGD. SecureBoost trains vertical GBDTs using entity alignment, additively homomorphic encryption, and a label-owning party.</details>

18. **Contrast differential privacy and secure multiparty computation as privacy mechanisms.**
    <details><summary>Show Answer</summary>DP injects calibrated noise so one record has limited influence, providing statistical privacy against inference attacks, but it tends to reduce model accuracy. SMC encrypts/secret-shares messages so parties learn nothing beyond the output, giving strong confidentiality for exchanged values, but it is computationally expensive and does not protect the final model from inference attacks.</details>

19. **Summarize the survey's four-stage evolution of FL systems research.**
    <details><summary>Show Answer</summary>The paper starts from federated optimization foundations such as FedSGD and FedAvg; moves to model-specialized and non-IID methods such as FedProx, SCAFFOLD, FedNova, PFNM/FedMA, SimFL, SecureBoost, and FedBCD; adds privacy, security, and efficiency work such as DP, SMC/HE, secure aggregation, compression, and robust aggregation; and points toward complete systems and autonomy, including open-source frameworks, benchmarks, blockchain, dynamic scheduling, and regulation-aware data lifecycles.</details>

20. **Why does the survey say no single benchmark or system is sufficient today?**
    <details><summary>Show Answer</summary>No implemented benchmark covers all FL algorithms, application types, or evaluation dimensions; even comprehensive systems lack support for some algorithms and metrics. Most studies split one dataset, realistic multi-source partitioning is hard at large scale, and security/privacy evaluation is immature. Open-source systems also differ in coverage—for example, TFF lacks privacy mechanisms and only simulates on a single machine, while FATE is algorithm-oriented and supports many models.</details>

### Part E: True/False, Multiple-Choice & Applied Design (Q21–Q25)
21. **[True / False] In vertical federated learning, parties typically share the same feature space but hold different samples.**
    <details><summary>Show Answer</summary>**False** — Shared feature space with different samples describes horizontal FL. Vertical FL has parties sharing the same or similar sample space but holding different features, usually requiring entity alignment and encrypted computation.</details>

22. **[True / False] Differential privacy can offer statistical protection against inference attacks, but the injected noise tends to reduce model accuracy.**
    <details><summary>Show Answer</summary>**True** — The survey states that DP protects individual records and final models against inference, but systems using DP tend to produce less accurate models; this privacy–utility trade-off is one reason it recommends DP when efficiency matters more than model performance relative to SMC.</details>

23. **[MCQ] Several banks serve overlapping customers but hold different feature sets, and one party owns the labels. Which FL design best matches the survey?**
    - A) Horizontal FL with FedAvg on shared feature columns
    - B) Vertical FL with entity alignment and secure GBDT training such as SecureBoost
    - C) Centralized training after pooling raw records
    - D) Cross-device FL with mobile phones as parties
    <details><summary>Show Answer</summary>**Correct: B** — Overlapping samples with different features is vertical partitioning, and the survey explicitly matches vertical NN training to FedBCD and vertical trees to SecureBoost, which uses privacy-preserving entity alignment, additively homomorphic encryption, and a label-owning party. Pooling raw data conflicts with the privacy premise, while horizontal and cross-device designs do not fit complementary features across banks.</details>

24. **[MCQ] According to the survey's evaluation section, which set of metrics covers its four evaluation aspects?**
    - A) Accuracy only, measured once on the server
    - B) Global/local model accuracy, attack success ratio, time per round or to target performance, and the number of disconnected parties tolerated
    - C) Only communication size and number of parameters
    - D) Only privacy budget and GitHub stars
    <details><summary>Show Answer</summary>**Correct: B** — The paper evaluates model performance on global or local non-IID datasets, security via privacy guarantees or attack success ratio, efficiency via computation/communication time (time per round or time/rounds to a target), and robustness via how many disconnected parties the system tolerates. Accuracy alone or communication size alone omits the other required dimensions.</details>

25. **[Applied Design] A group of hospitals wants to jointly train a diagnosis model. They serve different patient groups, hold different examination features, do not fully trust a central coordinator, and need to choose among a basic framework, extra privacy, and incentives. Outline a paper-grounded design.**
    <details><summary>Show Answer</summary>Treat the setting as cross-silo, hybrid-partitioned FL with relatively few well-resourced but autonomous parties: first identify the parties, task, labels, and common/overlapping entities so the horizontal and vertical components are explicit. Because a central server may be hard to trust, consider a decentralized architecture or a coordinator protected by TEE/blockchain rather than assuming an honest server. Apply entity alignment and secure methods such as SMC and DP for the vertical/hybrid training—recognizing that SMC has high overhead and DP may reduce accuracy—and protect any shared model outputs against inference attacks. Choose model-appropriate algorithms, for example SecureBoost/Federated Forest for vertical trees or FedBCD/split learning for vertical neural networks, and use transfer/multi-task ideas for the hybrid mismatch. Add incentive or governance mechanisms for participation, and evaluate global and local accuracy, attack success ratio, training time per round or to target, and robustness to drop-out; document that regulation compliance, explainability, and deletion/retraining remain open challenges.</details>
