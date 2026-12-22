# A Comprehensive Survey on Graph Anomaly Detection with Deep Learning

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.pdf)

- **Authors:** Xiaoxiao Ma, Jia Wu, Shan Xue, Jian Yang, Chuan Zhou, Quan Z. Sheng, Hui Xiong, Leman Akoglu
- **Publisher & Venue:** IEEE — IEEE Transactions on Knowledge and Data Engineering (TKDE), 2023 (preprint 2022)
- **Subject:** Data Mining — Deep Graph Anomaly Detection
- **Category:** Data Mining
- **Paper Type:** Survey Paper
- **Pattern Used / Mined:** Anomalous nodes (global, structural, community), anomalous edges (link likelihood / temporal change), anomalous sub-graphs (collusive dense blocks), and anomalous graphs (unusual graph snapshots or database graphs)
- **Primary Method(s) Used:** Task-driven taxonomy by anomalous object (node, edge, sub-graph, graph) × graph type (plain, attributed, dynamic, heterogeneous, graph database); deep autoencoders, GCN/GAT/graph embeddings, GANs, reinforcement learning, one-class/hypersphere learning, dense-region detection, plus a compiled resource catalog of algorithms, datasets, and metrics

---

## 1. Learning Outcomes
After studying this survey, you will be able to:
- [ ] Define graph anomaly detection and distinguish it from feature-space outlier detection.
- [ ] Describe the task-driven taxonomy by anomalous object (node, edge, sub-graph, graph) and graph type (plain, attributed, dynamic, heterogeneous, graph database).
- [ ] Explain how reconstruction loss, homophily, residual/distance/density scoring, one-class hyperspheres, and dense-region detection produce anomaly signals.
- [ ] Match representative deep methods (DONE, DOMINANT, AnomalyDAE, CARE-GNN/FraudRE, DeepFD, UPFD, OCGIN, DeepSphere) to the anomalies they detect.
- [ ] Discuss the seven data challenges, four technique challenges, twelve future directions, and appropriate evaluation metrics for imbalanced anomaly detection.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** The survey provides a "one-stop-shop" for deep-learning-based graph anomaly detection (GADL), organizing methods by **what is anomalous** rather than by algorithm, and compiling open-source implementations, public datasets, synthetic anomaly-injection strategies, and evaluation metrics alongside 12 future research directions.

- **Plain-English Intuition:** Ordinary anomaly detection looks for isolated feature vectors that differ from the majority. Graph anomaly detection looks for unusual objects *embedded in relationships*: a suspicious account, an unexpected link, a collusive fraud group, or an entire unusual graph. A node can look perfectly normal in its attributes yet be anomalous because of whom it connects to; conversely, individual members of a fraudulent ring may each look normal while their shared connections form a suspicious dense block. Deep graph models learn normal structure and attribute distributions (via autoencoders, GCNs, GANs, or one-class hyperspheres) and score how hard an object is to reconstruct or how far it lies from the learned normal region. The survey's central message: anomaly-aware objectives, domain knowledge, and careful handling of imbalance, camouflage, and interpretability matter as much as the backbone architecture.

## 3. What Is the Problem?
- **Core Research Problem:** How can we identify anomalous graph objects (nodes, edges, sub-graphs) within a single graph, or anomalous graphs within a graph database, when both relational structure and attributes matter and graphs may be static, dynamic, attributed, or heterogeneous?
- **Why Traditional / Earlier Approaches Fail:** Feature-only anomaly detectors discard relationships. Statistical graph methods rely heavily on handcrafted features and expert domain knowledge. Matrix factorization and SVM approaches may not scale to large graphs or capture nonlinear dependencies. Graphs have irregular structures, relational dependencies, typed/weighted/directed edges, node/edge attributes, dynamics, high dimensionality, and extreme class imbalance. GNN neighborhood aggregation can even **smooth anomalies toward normal nodes**, making rare patterns harder to see.
- **Why It Matters:** Anomalies correspond to fraudsters, bot accounts, social spammers, network intrusions, malware, fake news/rumors, colluding review groups, abnormal road interactions, unusual molecules, and abnormal brain graphs. The FBI's 2014 Internet Crime Report cited in the survey notes financial losses due to social-media crime exceeding $60 million, showing the practical stakes of early detection.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** The survey formalizes **plain graphs** `G = {V, E}` with adjacency `A`; **attributed graphs** `G = {V, E, X}` with node attribute matrix `X = [x_i]_{n×k}`; **dynamic graphs** `G(t) = {V(t), E(t), X_v(t), X_e(t)}` evolving over time; **heterogeneous/bipartite graphs** with multiple node/edge types; and **graph databases** `G = {G_i = (V_i, E_i, X_v(i), X_e(i))}_{i=1}^N`. Table 5 catalogs datasets by application domain including Enron, Twitter Sybil, Disney, Amazon, Elliptic, Yelp, ACM, Cora, Citeseer, Pubmed, DBLP, Digg, Wikipedia, UCI message, New York City taxi, plus eight graph-classification datasets usable via downsampling.
- **Data Representation & Input Format:** Structure is encoded as adjacency/link matrices or neighborhood sets, attributes as node/edge feature vectors, and temporal evolution as sequences of graph snapshots (e.g., LSTM hidden states per snapshot). Deep models map these into node, edge, sub-graph, or graph embeddings; anomaly scores come from reconstruction errors, residuals, distance/density in embedding space, link probabilities, or one-class hypersphere membership.
- **How Data Is Used in the Pipeline:** (1) Define the graph type and target anomaly level; (2) learn normal/anomaly-aware representations with autoencoders, GCN/GAT, GANs, network embeddings, or RL; (3) compute anomaly scores (structure/attribute reconstruction, homophily/community deviation, link likelihood, dense-block similarity, hypersphere distance); (4) rank top-k objects or classify normal vs. anomalous; (5) evaluate with task-appropriate metrics. Because labeled anomalies are scarce, the survey also reviews **three synthetic anomaly-generation strategies** (injecting anomalies into citation networks and other graphs).

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** **Scarce ground truth**—only Enron, Twitter Sybil, Disney, Amazon, Elliptic, and Yelp provide labeled anomalies in Table 5; **class imbalance** (anomalies are rare, causing poor separation or overfitting on the few anomaly examples); **varied graph and anomaly types** (plain/attributed/dynamic/heterogeneous; global, structural, community anomalies); **high dimensionality and scale** (many deep GAD methods are transductive and require loading the full graph); **interdependencies and dynamics**; **unknown anomaly patterns** (no prior knowledge of how anomalies deviate); **camouflage/adversarial evasion** (fraudsters disguise attributes or local structure); and **evaluation sensitivity** (false negatives are critical in intrusion prevention while false positives dominate auditor-budget scenarios).
- **How the Paper Handles Data Quality:** It explicitly separates seven data challenges and four technique challenges (anomaly-aware objectives, interpretability, training cost, hyperparameter tuning), compiles real and synthetic resources, and recommends application-aware metric selection (Precision for auditor budgets, Recall for intrusion prevention), anomaly-aware loss weighting, and preventing GNN over-smoothing so anomalous features stay distinguishable.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Patterns:** **Global node anomalies** (attributes unlike all other nodes), **structural node anomalies** (unusual connection patterns), **community anomalies** (node differs from its local community—attributes matching another community, links crossing communities, or structural/attribute community mismatch), **anomalous edges** (unexpected links or temporally changing relations), **anomalous sub-graphs** (collusive dense blocks of users/items in bipartite graphs), and **anomalous graphs** (unusual molecules, brain-graph snapshots, fake-news propagation trees).

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** Task-driven by anomalous object:
  1. **Anomalous node detection (ANOS ND)** on plain graphs (network representation, reinforcement learning), attributed graphs (**DONE** with two autoencoders and a five-term anomaly-aware loss for `o_i^a`, `o_i^s`, `o_i^{com}` scores; **DOMINANT** with GCN encoder + structure/attribute decoders; **AnomalyDAE**, **ONE**, **MADAN**, **FRAUDRE**, **CARE-GNN**, **GraphConsis**, **SemiGNN**, **GLOD**, **OCAN**), and dynamic graphs (network representation / GAN-based).
  2. **Anomalous edge detection (ANOS ED)** on static graphs (FCN, GCN, edge embeddings) and dynamic graphs (GRU/attention, network representation, GCN-based).
  3. **Anomalous sub-graph detection (ANOS SGD)**—bipartite embeddings plus dense-region detection; **DeepFD** embeds users/items so collusive groups form dense blocks, using reconstruction loss `L_res`, behavior-similarity loss `L_sim` (percentage of shared reviewed items), and density loss.
  4. **Anomalous graph detection (ANOS GD)**—graph databases via **UPFD** (text + user-engagement embeddings for fake-news propagation trees) or **GIN + DeepSVDD one-class hypersphere (OCGIN)**; dynamic graph snapshots via **DeepSphere** (LSTM autoencoder hidden states + hypersphere learning).
- **Why This Taxonomy Was Chosen:** Anomalies at different levels require different definitions and_scores—a node's deviation from its peers is not the same pattern as a dense collusive group or an abnormal graph snapshot—so organizing by **anomalous object** and **graph type** links each method to the exact signal it is built to detect and exposes the imbalance in research effort (most work targets nodes).
- **Step-by-Step How the Survey Frames the Pipeline:**
  1. **Specify graph type** (plain, attributed, dynamic, heterogeneous, or graph database) and anomaly level (node/edge/sub-graph/graph).
  2. **Learn representations** with autoencoders, GCN/GAT, GANs, network embeddings, or RL, optionally injecting anomaly-aware loss terms (reconstruction + homophily + community consistency).
  3. **Compute anomaly score** from reconstruction/residual error, distance to normal cluster/hypersphere center, low density, link probability, or discriminator confidence.
  4. **Aggregate at the right level** (node scores, edge scores, dense-region/density detection, or graph pooling/hidden states) and output top-k rankings or normal/anomalous labels.
  5. **Evaluate** with Accuracy, Precision, Recall, F1, AUC-ROC, and AUC-AP, choosing the metric according to application costs (false negatives vs. false positives).

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Feature-Space & Classical Graph Anomaly Detection<br/>Statistical/handcrafted features, matrix factorization, SVM, graph scan statistics"] --> B["Stage 2: Deep Representation & Autoencoder Methods<br/>DONE, DOMINANT, AnomalyDAE, ONE, network embeddings, GANs, RL"]
    B --> C["Stage 3: GNN & Task-Specific Deep GAD<br/>GCN/GAT, CARE-GNN, FraudRE, SemiGNN, DeepFD dense blocks, UPFD, OCGIN, DeepSphere"]
    C --> D["Stage 4: Robust, Unified & Explainable GAD<br/>Camouflage/adversarial robustness, imbalance-aware losses, inductive large-scale, multi-task, interpretable evidence, systematic benchmarks"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | Statistical outlier detection, handcrafted graph features, matrix factorization, SVM, graph scan statistics, graph kernels/motifs | From feature-space outliers to structural graph anomalies | Interpretable and lightweight, but ignores attributes/nonlinear dependencies, relies on domain expertise, and scales poorly |
| Intermediate | Network embeddings, autoencoders (DONE, ONE, AnomalyDAE), GANs, reinforcement learning | From shallow features to learned structure+attribute representations and explicit anomaly-aware objectives (global/structural/community scores) | Detects hidden attribute–structure mismatches, but reconstruction losses are noisy, hyperparameters are hard to tune without labels, and most models are transductive |
| Modern (Survey Focus) | GCN/GAT-based DOMINANT, FRAUDRE, CARE-GNN, GraphConsis, GLOD; bipartite dense-block DeepFD; UPFD, OCGIN (GIN+DeepSVDD), DeepSphere (LSTM autoencoder) | From generic embeddings to task- and anomaly-level-specific GNN architectures, one-class hyperspheres, and dynamic-snapshot modeling | Stronger detection of collusion, fake news, and abnormal graphs, but GNN smoothing can erase anomalies, training is costly, and edge/sub-graph/graph research remains sparse |
| Emerging Future Trend | Camouflage/adversarial robustness, imbalance-aware losses, inductive large-scale models, multi-view/multi-task, interpretable evidence, systematic benchmarks, unified multi-anomaly frameworks | From node-centric accuracy to robust, explainable, scalable, and unified detection across all anomaly types | Interpretability adds computation; unified frameworks avoid reloading the graph but need complex shared neural layers; labeled benchmarks remain scarce |

## 7. Compare with Baseline
This is a survey; the table compares **baseline families and representative methods** described in its taxonomy rather than reporting a single new model's leaderboard.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| Feature-only outlier detection (statistical, MF, SVM) | Classical baseline | Detect outlying points in feature space, ignoring graph structure | Simple, interpretable, works when attributes alone suffice | Discards relational information; misses structural/community and collective anomalies; handcrafted features and scaling limits |
| Network representation / shallow graph methods | Classical graph baseline | Embed topology (matrix factorization, random walks, graph kernels, scan statistics, motifs) | Captures communities, roles, and structural deviation without deep training | No joint attribute+structure learning; often transductive; handcrafted similarity or motif choices |
| Deep NN / autoencoder methods (DONE, ONE, AnomalyDAE, MADAN) | Deep attributed-node family | Separate or joint structure and attribute autoencoders; anomaly-aware losses combining reconstruction, homophily, and community consistency | Quantifies global `o_i^a`, structural `o_i^s`, and community `o_i^{com}` anomalies; DONE's five-term loss down-weights anomalous nodes during training to reduce their adverse impact | Reconstruction errors can be noisy; sensitive to hyperparameters; mainly unsupervised/transductive |
| GCN/GAT/RGNN-based node detection (DOMINANT, FRAUDRE, CARE-GNN, GraphConsis, SemiGNN, GLOD) | Modern node family | Graph convolutional encoder + structure/attribute decoders; relation-aware/camouflage-resistant aggregation and consistency losses | Jointly uses neighborhood structure and attributes; CARE-GNN/GraphConsis target camouflaged fraudsters with relation-aware/consistency mechanisms | Neighbor aggregation can over-smooth anomalies into normal representations; class imbalance and scarce labels hinder supervised variants; scalability limited by full-graph loading |
| Anomalous edge methods (FCN/GCN/edge embeddings, dynamic GRU-attention) | Edge-level family | Model link probability, edge embeddings, or temporal edge-distance changes | Detects unexpected or newly emerging links and changing relations that node scores miss | Fewer deep works; edges are sparse and camouflaged; difficult to scale |
| Anomalous sub-graph methods (DeepFD bipartite embeddings + dense-region detection) | Collective family | Embed source (user) and sink (item) nodes so similar-behavior fraudsters cluster into dense blocks; `L_res` + `L_sim` + density loss | Finds collusive fraud/review groups whose individual members may look normal | Requires defining similarity and dense regions; sub-graphs vary in size/structure; still few deep methods |
| Anomalous graph / snapshot methods (UPFD, OCGIN/GIN+DeepSVDD, DeepSphere) | Graph-level family | Propagation-tree or graph-level embeddings + neural classifier or one-class hypersphere; LSTM autoencoder hidden states + hypersphere for snapshots | Detects fake-news propagation graphs, unusual molecules, brain-disorder snapshots, and abnormal dynamic snapshots | Very few works/datasets; graph-level ground truth limited; two-staged Graph2Vec/FGSD + outlier detector can underperform because embeddings are not anomaly-aware |

**Baseline Takeaway:** Classical feature-space and shallow graph methods remain valid baseline sanity checks, but they miss relational and collective anomalies. Autoencoder and GCN families dominate node detection by explicitly modeling structure–attribute consistency; edge, sub-graph, and graph-level deep detection remain underdeveloped. Across all families, **anomaly-aware objectives, imbalance handling, camouflage resistance, and interpretability** are the decisive practical differentiators.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - The survey's taxonomy is **task-driven by anomalous object** (node, edge, sub-graph, graph) and graph type, not by neural architecture.
  - Graph anomalies cannot be found by feature-space outlier detection alone because relational ties carry independent evidence.
  - DONE's anomaly-aware five-term loss and DOMINANT's dual decoders exemplify explicit structure+attribute anomaly scoring.
  - Collusive sub-graph anomalies require dense-region detection in anomaly-aware embeddings; graph-level anomalies require graph embeddings/hyperspheres or snapshot hidden states.
  - Most deep GAD work targets anomalous nodes; edge/sub-graph/graph detection and dynamic/heterogeneous/large-scale/inductive settings are open.
  - Metric choice must reflect application costs: false negatives dominate intrusion prevention, while false positives consume auditor budgets.
- **Essential Terminology:**
  - **Global / structural / community node anomaly:** attribute deviation from all nodes; unusual connection pattern; deviation from local community (or structural membership in one community with attributes of another).
  - **Reconstruction anomaly score:** high structure/attribute reconstruction error indicates violation of learned normal patterns.
  - **Homophily loss:** encourages connected nodes to have similar representations, so homophily-violating nodes get higher anomaly scores.
  - **One-class classification / DeepSVDD:** learn a hypersphere (centroid `a`, radius `r`) around normal objects; points outside are anomalous.
  - **Dense-region detection:** DBSCAN-like/density or block detection in embedding space to locate suspicious collusive groups.
  - **Camouflaged anomaly:** an anomalous entity that disguises its attributes or local structure to evade detection.
- **Notable Datasets & Evaluation Metrics:** Labeled anomaly datasets: `Enron`, `Twitter Sybil`, `Disney`, `Amazon`, `Elliptic`, `Yelp`; other cited datasets: `ACM`, `Cora`, `Citeseer`, `Pubmed`, `DBLP`, `Digg`, `Wikipedia`, `UCI message`, `New York City taxi`; plus eight graph-classification datasets usable via downsampling and synthetic anomaly injection. Metrics (Table 6): **Accuracy**, **Precision**, **Recall**, **F1**, **AUC-ROC**, **AUC-AP (Average Precision)**. Open-source resource hub: `https://github.com/XiaoxiaoMa-MQ/Awesome-Deep-Graph-Anomaly-Detection/`.

## 9. Limitations & Open Challenges
The survey identifies **seven data challenges** (scarce ground truth, varied graph/anomaly types, high dimensionality and scale, interdependencies and dynamics, class imbalance, unknown anomaly patterns, camouflage) and **four technique challenges** (anomaly-aware training objectives without prior knowledge of anomaly patterns, interpretability for lawful evidence, high training cost of anomaly-aware D(G)NNs, and hyperparameter tuning without labels in unsupervised settings). It further lists **12 future directions**: (1) anomalous edge/sub-graph/graph detection; (2) dynamic graphs; (3) heterogeneous graphs; (4) large-scale/inductive methods; (5) multi-view graphs; (6) camouflaged/adversarial anomalies (e.g., high-order/hypergraph co-relations); (7) imbalanced detection (majority under-sampling, anomaly-weighted losses, preventing GNN over-smoothing); (8) multi-task detection (jointly with community detection, link prediction, recommendation); (9) interpretability (lawful evidence, visualization, cost trade-off); (10) new anomaly identification strategies (residual, reconstruction, distance/density, scan statistics, one-class—each sensitive to noise or separation assumptions); (11) systematic benchmarking; and (12) unified frameworks detecting multiple anomaly types in one pass. The survey also notes transductive full-graph loading limits industrial scalability and that no single generic detector should be trusted without domain knowledge.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **How does graph anomaly detection differ from ordinary tabular outlier detection?**
   <details><summary>Show Answer</summary>Tabular outlier detection examines isolated feature vectors for deviation from the majority, whereas graph anomaly detection incorporates **relational structure**: a node, edge, sub-graph, or whole graph can be anomalous because of whom/what it connects to, its community role, or its collective dense pattern, not only its attributes.</details>

2. **What is the survey's task-driven taxonomy, and why is it organized that way?**
   <details><summary>Show Answer</summary>Methods are categorized by the **anomalous graph object**—anomalous node detection (ANOS ND), anomalous edge detection (ANOS ED), anomalous sub-graph detection (ANOS SGD), and anomalous graph detection (ANOS GD)—crossed with graph type (plain, attributed, dynamic, heterogeneous, graph database). Because each level requires different definitions, features, and scores, this organization links methods to the exact anomaly pattern they can detect and exposes where research is scarce.</details>

3. **Formally define a plain graph, an attributed graph, and a dynamic graph as in the survey's preliminaries.**
   <details><summary>Show Answer</summary>**Plain:** `G = {V, E}` with adjacency `A = [a_ij]_{n×n}` (`a_ij = 1` if connected). **Attributed:** `G = {V, E, X}` with node attribute matrix `X = [x_i]_{n×k}`. **Dynamic:** `G(t) = {V(t), E(t), X_v(t), X_e(t)}` with nodes, edges, and optional node/edge attributes changing over time `t`.</details>

4. **Distinguish global, structural, and community node anomalies.**
   <details><summary>Show Answer</summary>**Global anomaly:** node attributes differ significantly from all nodes. **Structural anomaly:** node has unusual connection patterns. **Community anomaly:** node differs from its local community—e.g., attributes similar to a different community, links to other communities, or belonging structurally to one community while its attributes follow another's pattern (`o_i^a`, `o_i^s`, `o_i^{com}` in DONE).</details>

5. **Why is graph anomaly detection important in practice, and what real-world harm statistic does the survey cite?**
   <details><summary>Show Answer</summary>It detects financial fraudsters, social spammers/bots, network intruders/malware, fake news and rumors, colluding review groups, abnormal road interactions, unusual molecules, and brain disorders. The survey cites the FBI's 2014 Internet Crime Report showing financial loss from social-media crime exceeded **$60 million**.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Which public datasets in the survey actually have labeled ground-truth anomalies?**
   <details><summary>Show Answer</summary>Only **Enron, Twitter Sybil, Disney, Amazon, Elliptic, and Yelp** provide labeled anomalies. Other cited datasets (ACM, Cora, Citeseer, Pubmed, DBLP, Digg, Wikipedia, UCI message, NYC taxi) are raw or unlabeled and are commonly turned into graphs with **synthetic injected anomalies**; eight graph-classification datasets can be downsampled for anomaly detection.</details>

7. **What are the three synthetic dataset generation strategies the survey reviews, and why are they needed?**
   <details><summary>Show Answer</summary>The survey reviews three strategies for injecting synthetic anomalies (e.g., into well-known citation networks with varying anomaly counts) because real-world datasets with reliable anomaly ground truth are scarce. Synthetic injection enables controlled evaluation of detectors, though the injected pattern may not reflect real adversaries.</details>

8. **List the seven data-specific challenges and four technique-specific challenges identified in the survey.**
   <details><summary>Show Answer</summary>**Data:** scarce ground truth, varied graph and anomaly types, high dimensionality and scale, interdependencies and dynamics, class imbalance, unknown anomaly patterns, camouflage. **Technique (Tech-CH1–4):** anomaly-aware training objectives, anomaly interpretability, high training cost, hyperparameter tuning (especially without labels in unsupervised settings).</details>

9. **Why is class imbalance especially problematic for GNN-based anomaly detectors, and what mitigations does the survey suggest?**
   <details><summary>Show Answer</summary>Normal nodes dominate training, and neighborhood aggregation can **over-smooth** anomalies toward normal neighbors, erasing distinguishing features; too few anomaly examples also risk overfitting. Suggested directions include under-sampling the majority class, penalizing misclassified anomalies more heavily in the loss, and explicitly preventing over-smoothing in GCN/GraphSAGE-style aggregation.</details>

10. **How should evaluation metrics be chosen for different anomaly-detection applications, and which six metrics does Table 6 define?**
    <details><summary>Show Answer</summary>Table 6 defines **Accuracy, Precision, Recall, F1, AUC-ROC, and AUC-AP (area under the precision–recall curve)**. Metric choice must follow application costs: network intrusion prevention is sensitive to **false negatives** (recall), while auditing has a fixed budget to inspect flagged anomalies and needs high **precision** (few false positives).</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **How does DONE detect three kinds of node anomalies in attributed graphs, and what are its five loss terms?**
    <details><summary>Show Answer</summary>DONE trains a **structure autoencoder** and an **attribute autoencoder** while learning anomaly scores `o_i^a` (attribute), `o_i^s` (structural), and `o_i^{com}` (community mismatch). Its five-term anomaly-aware loss combines structure reconstruction `L_Rec^str`, attribute reconstruction `L_Rec^attr`, structure homophily `L_Hom^str`, attribute homophily `L_Hom^attr`, and community consistency `L_Com = Σ log(1/o_i^{com})‖h_i^s − h_i^a‖²`, each weighted by `log(1/o_i)` so anomalies are down-weighted during training and yield higher reconstruction errors; top-k scores are flagged.</details>

12. **How does DOMINANT use a GCN to score attributed-graph node anomalies?**
    <details><summary>Show Answer</summary>DOMINANT has three parts: a **graph convolutional encoder** producing node embeddings, a **structure reconstruction decoder**, and an **attribute reconstruction decoder**. Anomaly scores combine structure and attribute reconstruction errors, so nodes whose neighborhood or features deviate from learned normal patterns rank highest.</details>

13. **What signals do unsupervised graph anomaly identification strategies use, and what are their limitations?**
    <details><summary>Show Answer</summary>Strategies include **residual analysis, reconstruction loss, distance-based statistics, density-based statistics, graph scan statistics, and one-class classification**. Residual/reconstruction/one-class methods are sensitive to noisy training data (noisy nodes/edges also have high residuals and reconstruction errors); distance/density methods work only when anomalies and normals are well separated in a lower-dimensional space.</details>

14. **How do deep methods detect anomalous sub-graphs, and what is DeepFD's key idea?**
    <details><summary>Show Answer</summary>Individual nodes/edges in a collusive group may each look normal, so methods learn **anomaly-aware embeddings** in which suspicious members cluster and form **dense blocks**, then apply dense-region detection. DeepFD models shopping networks as **bipartite user–item graphs**, measures user behavior similarity `sim_ij` as the percentage of shared reviewed items, and trains an autoencoder with reconstruction loss `L_res`, similarity-preservation loss `L_sim`, and density loss so fraud groups form dense regions.</details>

15. **How do deep methods detect anomalous graphs in a graph database or dynamic graph snapshots?**
    <details><summary>Show Answer</summary>For a **graph database**, UPFD models fake news as tree-structured propagation graphs and concatenates text (word2vec/BERT) and user-engagement embeddings for neural classification; OCGIN uses a **GIN encoder + mean-pooling + DeepSVDD one-class hypersphere** loss so graphs outside the learned hypersphere are anomalous. For **dynamic snapshots**, DeepSphere feeds each snapshot's adjacency matrix plus previous hidden states into an **LSTM autoencoder** and learns a hypersphere (centroid `a`, radius `r`) that anomalous snapshots fall outside.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **Why do feature-only outlier detectors and classical graph methods remain useful baselines, and what do they miss?**
    <details><summary>Show Answer</summary>Feature-only detectors (statistical, matrix factorization, SVM) are simple, interpretable, and effective when attributes alone suffice; classical graph methods (handcrafted features, graph kernels, scan statistics, motifs) capture structural roles. They miss nonlinear attribute–structure dependencies, community/collection anomalies, and large-scale patterns without extensive domain engineering.</details>

17. **Compare autoencoder-based and GCN/GAT-based anomalous node detection families, with representative methods.**
    <details><summary>Show Answer</summary>**Autoencoder/Deep NN** (DONE, ONE, AnomalyDAE, MADAN) explicitly disentangle structure/attribute reconstruction and homophily/community scores, often with anomaly-aware weighting; **GCN/GAT-based** (DOMINANT, FRAUDRE, CARE-GNN, GraphConsis, SemiGNN, GLOD) aggregate neighborhood context end-to-end and add relation-aware or consistency mechanisms to resist camouflage. GCNs capture richer neighborhood semantics but risk over-smoothing anomalies; both incur noisy reconstruction losses and hyperparameter sensitivity.</details>

18. **What is the research gap between anomalous node detection and edge/sub-graph/graph detection, and why does it matter?**
    <details><summary>Show Answer</summary>The survey notes that deep GAD studies predominantly focus on nodes (comparing Tables 2 and 3), while edge, sub-graph, and graph-level detection have received much less attention despite real needs—abnormal relationships, collusive fraud groups, fake-news propagation graphs, unusual molecules, and brain-disorder snapshots. These levels require distinct anomaly-aware embeddings and domain knowledge rather than reusing node scores.</details>

19. **What is a camouflaged anomaly, and which survey directions address it?**
    <details><summary>Show Answer</summary>Camouflaged anomalies are malicious entities that disguise their attributes or local structure to blend in with benign objects. Directions include jointly analyzing **attributes and higher-order co-relations** (triadic, tetradic, hypergraph relationships), adding dedicated camouflage-detection modules (as in relation-aware CARE-GNN/GraphConsis), and adversarial-robust training; very few existing studies handle camouflage well.</details>

20. **What is the survey's vision for systematic benchmarking and unified anomaly detection frameworks?**
    <details><summary>Show Answer</summary>Systematic benchmarking requires standard datasets, baseline implementations, and application-aware metrics because reported performance varies with setting and public anomalies/baselines are scarce. Unified frameworks aim to detect coexisting node, edge, and sub-graph anomalies in **one pass**—avoiding reloading and reprocessing the same large graph multiple times—by designing shared neural layers and learning strategies that capture all needed signals simultaneously.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] A node whose attributes are perfectly normal and whose local connections look ordinary can still be part of an anomalous sub-graph.**
    <details><summary>Show Answer</summary>**True** — the survey emphasizes that in suspicious sub-graphs each individual node and edge may appear normal, but collectively (e.g., users co-reviewing the same items to form a dense collusive block) the structure is anomalous, requiring sub-graph-level dense-region detection.</details>

22. **[True / False] In unsupervised graph anomaly detection, hyperparameter tuning is straightforward because labeled anomalies are readily available for grid search.**
    <details><summary>Show Answer</summary>**False** — Tech-CH4 states that unsupervised anomaly detection has **no accessible labeled data** to judge performance across hyperparameter settings, making tuning a serious obstacle despite deep models' sensitivity to layer sizes, learning rate, weight decay, and epochs.</details>

23. **[MCQ] A bank must flag suspicious accounts and provide lawful evidence for every blocked account. Which combination best addresses the survey's guidance?**
    - A) Top-k ranking from a single reconstruction-loss autoencoder with no explanation output
    - B) An anomaly-aware GNN/autoencoder combined with dedicated interpretation mechanisms or visualizations that surface the structural/attribute evidence behind each flag, balancing interpretability cost
    - C) Accuracy-only optimization since the normal class dominates
    - D) Train only on labeled anomalies without handling class imbalance
    <details><summary>Show Answer</summary>**Correct: B** — Tech-CH2 and Section 11.9 stress that financial risk departments need convincing, lawful evidence; top-k ranking and simple scores cannot provide solid explanations, so interpretation algorithms or human-friendly visualizations should be integrated while balancing extra computational cost and detection performance.</details>

24. **[MCQ] Which metric emphasis is most appropriate for (i) a network intrusion prevention system and (ii) an auditing team with a fixed budget to inspect flagged anomalies?**
    - A) (i) Precision; (ii) Recall
    - B) (i) Recall (low false negatives); (ii) Precision (low false positives)
    - C) (i) Accuracy only; (ii) AUC-ROC only
    - D) (i) F1 only; (ii) Accuracy only
    <details><summary>Show Answer</summary>**Correct: B** — the survey explicitly notes intrusion prevention is sensitive to **false negatives** (risky connections should be shut down), whereas auditing wants high **precision** so a limited number of flagged cases make good use of auditor time.</details>

25. **[Applied Design] Design a deep graph anomaly detection system for an e-commerce platform facing individual fake accounts, collusive review rings, and fake-product promotion trees, with scarce labels, camouflage, and a need for explanations. Ground choices in the survey.**
    <details><summary>Show Answer</summary>Represent the platform as an **attributed, heterogeneous/bipartite user–item–review graph** (plus propagation trees for promotional content) with dynamic snapshots over time. Deploy a **multi-level detector** rather than one generic model: (1) **node level**—an anomaly-aware autoencoder/GNN (DONE- or DOMINANT-style with structure + attribute reconstruction, homophily, and community-consistency losses; CARE-GNN/GraphConsis-style relation-aware aggregation with camouflage-resistant consistency) to score global, structural, and community node anomalies; (2) **sub-graph level**—bipartite user–item embeddings with behavior-similarity (`sim_ij` shared reviewed items) and **dense-region detection** (DeepFD-style) to expose collusive review blocks whose members look normal individually; (3) **graph level**—propagation-tree embeddings + neural/one-class hypersphere scoring (UPFD/OCGIN-style) for suspicious promotion trees, and LSTM-autoencoder + hypersphere snapshots (DeepSphere-style) for abrupt temporal shifts. Handle **scarce labels/imbalance** with synthetic anomaly injection, majority under-sampling, anomaly-weighted losses, and preventing GNN over-smoothing; use **multi-task** signals (community detection, link prediction) for extra supervision. Provide **explanations** via interpretable evidence (which attributes, cross-community links, shared items, or dense block drove a flag) plus visualization dashboards, and validate with Precision/Recall/F1/AUC-ROC/AUC-AP chosen to the platform's false-positive vs. false-negative costs. Track scalability (avoid repeated full-graph loading; aim for a unified framework), camouflage/adversarial drift, hyperparameter stability without labels, and systematic benchmark evaluation.</details>