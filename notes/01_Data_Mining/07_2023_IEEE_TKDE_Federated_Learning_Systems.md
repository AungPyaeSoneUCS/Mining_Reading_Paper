# A Survey on Federated Learning Systems: Vision, Hype and Reality for Data Privacy and Protection

- **Authors:** Qinbin Li, Zeyi Wen, Zhaomin Wu, Sixu Hu, Naibo Wang, Yuan Li, Xu Liu, Bingsheng He
- **Venue & Year:** IEEE Transactions on Knowledge and Data Engineering; 2023 (preprint 2021)
- **Category:** Data Mining — federated learning systems and privacy-preserving distributed data mining
- **Source PDF:** `papers/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.pdf`

## 1. The Big Picture (Plain-English Intuition)

Federated learning (FL) is a way for many organizations or devices to train a shared model without moving their raw data to a central store. This matters because data is often protected by law or business policy, yet data owners would benefit from learning from the larger population. The paper treats FL as a system problem rather than only an optimization problem: parties, manager, communication, privacy mechanism, model type, scale, and incentives all shape whether an FL implementation can work. It explains how horizontal, vertical, centralized, decentralized, and hybrid designs differ and why a successful system must balance effectiveness, efficiency, privacy, and autonomy.

## 2. What Is the Problem?

- **Core Research Problem:** How can independent data owners collaboratively train one or multiple machine-learning models while keeping raw data local and achieving better performance than isolated local training?
- **Why Older / Traditional Methods Fail:** Centralizing data for ordinary machine learning conflicts with privacy regulations and organizational data boundaries. Plain distributed optimization assumes reliable parties, manageable communication, and usually a common data space. Federated environments instead face non-IID data, heterogeneous devices, unstable connections, model leaks, poisoning, and potentially untrusted managers.
- **Why It Matters:** FL can connect hospitals, banks, mobile devices, supply chains, and edge systems where useful patterns exist but sharing records is restricted or impossible. It can improve model quality and enable cross-silo cooperation while preserving more control over personal or proprietary data.

## 3. How Does the Paper Solve It?

- **Core Idea / Framework:** A federated learning system has parties, a manager, and a computation–communication framework. Parties own data and benefit from learning; the manager coordinates training or is replaced in a decentralized topology. The survey proposes six axes of design: data partitioning, machine-learning model, privacy mechanism, communication architecture, federation scale, and federation motivation.

- **Step-by-Step Breakdown:**
  1. **Partition or align data.** Horizontal FL shares a feature space with different samples, vertical FL shares a sample space with different features, and hybrid FL combines both.
  2. **Choose a model and algorithm.** Neural networks, decision trees, linear models, ensembles, and other specialized learners require different aggregation methods. FedAvg averages local model parameters, whereas tree and vertical settings use split, sequential, or encrypted computations.
  3. **Control privacy exposure.** Cryptographic methods protect exchanged values; differential privacy injects calibrated noise; trusted execution environments and blockchain may increase trust or decentralization.
  4. **Choose centralized or decentralized communication.** In FedAvg, a server distributes and averages models. In P2P, graph, or blockchain designs, parties update or exchange models directly.
  5. **Handle heterogeneity and autonomy.** FedProx, SCAFFOLD, and FedNova address non-IID or inconsistent local updates. Personalized, clustering, multi-task, and meta-learning variants adapt to local parties.
  6. **Evaluate and motivate participation.** The system measures global or local model quality, communication and computation cost, attack resilience, robustness to dropout, fairness, and incentives.

- **Why This Solution Works:** Parties reuse a local model or feature computation, while the manager or peer topology combines only model updates or encrypted intermediate values. This reduces raw-data movement and lets algorithms exploit common model structure. Privacy mechanisms, robust aggregation, compression, and personalized training further address leakage, non-IID behavior, and limited communication.

- **Key Comparison Table:**

| System design | Core idea | Strengths | Limitations |
|---|---|---|---|
| Horizontal FedAvg | Selected parties train one shared architecture and server averages weights | Simple, widely implemented, reusable across many models | Non-IID drift, communication rounds, parameter leakage, poor support for heterogeneous models |
| Vertical FL / SecureBoost | Align entities, then train over partitioned features with encryption or party-specific computation | Useful for cooperation across organizations with complementary features | Entity alignment, encryption, and intermediate communication are complex |
| Tree-based FL / SimFL | Train or share trees/gradients sequentially or through peers | Efficient and interpretable; suitable for GBDTs | Specialized protocols and model aggregation are not as general as FedAvg |
| Differential privacy | Inject noise into updates or client-level gradients | Statistical privacy against record or membership inference | Reduces model quality and requires careful privacy-budget tuning |
| Secure aggregation / homomorphic encryption | Encrypt or secret-share gradients and intermediate values | Strong confidentiality for exchanged values | Encryption and communication overhead can be very high |
| Decentralized P2P / blockchain | Remove or reduce dependence on a central trusted manager | Better autonomy and transparency, natural peer participation | Topology, fault tolerance, fairness, and consensus add complexity |

## 4. Key Points & Must-Known Concepts

- **Federated learning system:** A system in which parties collaboratively train machine-learning models without exchanging raw data and ideally outperform isolated local training.
- **Cross-silo FL:** Few, powerful, stable parties such as hospitals or data centers.
- **Cross-device FL:** Many unreliable parties with limited data and computation, usually mobile devices.
- **Horizontal FL:** Same feature space, overlapping or distinct samples.
- **Vertical FL:** Similar samples with disjoint or complementary features.
- **FedAvg:** Repeated local updates followed by server averaging of model weights.
- **Non-IID data:** Local parties have different sample distributions or label proportions.
- **FedProx:** Adds a proximal term to keep local updates close to the global model.
- **SCAFFOLD:** Corrects local drift using control variates.
- **FedNova:** Normalizes heterogeneous local updates before aggregation.
- **Differential privacy:** A noisy mechanism prevents a single record or client from strongly changing the result.
- **SMC / homomorphic encryption:** Securely aggregate or compute on encrypted values.
- **Poisoning and Byzantine attacks:** Malicious parties corrupt data or updates or behave arbitrarily.
- **Incentive mechanisms:** Rewards or contracts encourage useful and fair participation.
- **Open systems:** FATE, TensorFlow Federated, PySyft, PaddleFL, and FedML support different combinations of APIs, models, and privacy mechanisms.

## 5. Limitations & Open Challenges

The paper identifies heterogeneity as an unavoidable challenge: parties differ in data, hardware, availability, privacy expectations, and incentives. Vertical and hybrid partitioning remain less mature than horizontal FL. Cryptographic protocols are often too expensive for weak devices, while differential privacy can noticeably reduce accuracy. Decentralized systems avoid trust concentration but face topology, synchronization, fairness, and communication problems.

Future work includes dynamic membership, heterogeneous privacy restrictions, model markets, representative benchmarks, data-life-cycle governance, IoT constraints, regulation, explainability, deletion requests, and fair incentives. Practical evaluation must cover model quality, security, computation, communication, and robustness rather than one accuracy number.

## 6. Quick Self-Check (Test My Understanding)

1. **Why is FedAvg vulnerable to non-IID parties?**
   <details><summary>Answer</summary>Each party updates toward its own local optimum. Averaging divergent local updates can move the shared model away from the global optimum. FedProx, SCAFFOLD, FedNova, personalization, and clustering are proposed to address this.</details>

2. **What is the difference between horizontal and vertical FL?**
   <details><summary>Answer</summary>Horizontal FL parties share a feature space but have different samples. Vertical FL parties share overlapping samples but hold different feature columns and often require entity alignment and encrypted computation.</details>

3. **Why is exchanged-model privacy not guaranteed just because raw data stays local?**
   <details><summary>Answer</summary>Gradients or model parameters can reveal membership or reconstruct training information. Differential privacy, secure aggregation, encryption, or trusted execution may be needed depending on the threat model.</details>
