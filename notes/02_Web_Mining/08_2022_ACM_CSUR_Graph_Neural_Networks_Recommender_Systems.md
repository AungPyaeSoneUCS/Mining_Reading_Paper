# Graph Neural Networks in Recommender Systems: A Survey

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.pdf)

- **Authors:** Shiwen Wu, Fei Sun, Wentao Zhang, Xu Xie, Bin Cui (Peking University, Alibaba Group)
- **Publisher & Venue:** ACM — ACM Computing Surveys (CSUR), Vol. 37, No. 4, Article 111, April 2022
- **Subject:** Web Mining — Graph-Based Recommender Systems & Web Usage Mining
- **Category:** Web Mining
- **Paper Type:** Survey Paper
- **Pattern Used / Mined:** Multi-hop user–item collaborative signals, item-transition/sequential patterns, social influence ties, and knowledge-graph entity–relation semantics
- **Primary Method(s) Used:** Taxonomy of GNN-based recommendation by information type/task (user-item CF, sequential, social, knowledge-graph, other tasks) with graph construction, neighbor aggregation, information update, and representation pairing; representative architectures include GCN, GraphSAGE, GAT, PinSage, NGCF, LightGCN, SR-GNN, DiffNet, KGAT, KGCN, plus open directions in SSL, robustness, privacy, fairness, and explainability

---

## 1. Learning Outcomes
After studying this survey, you will be able to:
- [ ] Formulate recommendation as preference scoring from learned user/item representations and explain why recommendation data is inherently graph-structured.
- [ ] Describe the generic GNN propagation step (aggregate → update) and the graph types (directed/undirected, homogeneous/heterogeneous, hypergraph) used in recommendation.
- [ ] Compare the five taxonomy categories—user-item CF, sequential, social, knowledge-graph, and other tasks—by graph construction, aggregation/update, and key challenges.
- [ ] Select appropriate public datasets and evaluation metrics (HR, Precision/Recall/F1, NDCG, MAP, AUC) for each task.
- [ ] Discuss the nine open issues: diverse/uncertain representations, scalability, dynamic graphs, receptive field, self-supervision, robustness, privacy, fairness, and explainability.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** This CSUR surveys recent GNN-based recommender systems, providing a taxonomy organized by the *type of information used and recommendation task*, analyzing challenges per data type, cataloging datasets/metrics/applications, and outlining future research directions. It accompanies an open-source paper/model list at `https://github.com/wusw14/GNN-in-RS`.

- **Plain-English Intuition:** Recommender systems fight information overload on e-commerce, video, music, and social platforms by learning representations of users and items and scoring `y_{u,i} = f(h*_u, h*_i)`. Almost every signal they use is naturally a graph: user–item interactions form a bipartite graph; click sequences become item-transition graphs; friendships form social graphs; item attributes form knowledge graphs. GNNs iteratively pass messages across these graphs, so a user's embedding absorbs not just directly clicked items (1-hop) but also items liked by similar users (multi-hop collaborative signal). The survey's central contribution is a *unified graph view* plus a practical taxonomy: each task differs mainly in **how the graph is built**, **how neighbors are aggregated/updated**, and **how the final user, item, or sequence representation is formed**.

## 3. What Is the Problem?
- **Core Research Problem:** How can we learn effective user, item, and session representations from interactions and side information—capturing multi-hop collaborative signals, sequential transitions, social influence, and semantic relations—while scaling to industrial graphs with billions of nodes/edges and remaining robust to noise and sparse data?
- **Why Traditional / Earlier Approaches Fail:** Classical matrix factorization and preference scoring learn user/item embeddings from pairwise data but struggle to encode high-hop connectivity and heterogeneous side information in a unified way. Earlier graph-flavored methods capture only limited hops: **SVD++** enriches user vectors with interacted items (effectively 1-hop), while **ItemRank** builds an item–item graph and uses random walks (2-hop). Directly applying vanilla GNNs to the raw user–item bipartite graph brings two problems: **effectiveness** (the original structure may lack sufficient signal for sparse nodes) and **efficiency** (full-neighborhood aggregation is too expensive at web scale). Sequential data is ordered rather than graph-structured, social ties are noisy and unequal in strength, and knowledge graphs require relation-aware heterogeneity.
- **Why It Matters:** Accurate preference modeling underlies product suggestions (Amazon, Taobao), playlists (YouTube, Netflix, Spotify), and POI/multimedia/bundle recommendation. Multi-hop GNN propagation explicitly models the collaborative signal that drives recommendation quality, but real deployments must balance effectiveness against sampling loss, over-smoothing, and privacy/fairness constraints.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Four primary graph/data families plus auxiliary tasks: (1) **user–item interactions** (click, watch, read, purchase; implicit/explicit ratings), often a bipartite graph; (2) **sequential behaviors** with timestamps or ordered sessions (converted into sequence/item-transition graphs); (3) **social networks** (friendship/trust edges); (4) **knowledge graphs** (item entities, attributes, relations); and (5) other information such as POI check-ins, multimedia features, and bundles. Public datasets cataloged in Table 2 include **MovieLens-100K/1M/10M/20M**, **Amazon** ( Books, Instant Video, Electronics), **Yelp**, **Gowalla**, **Book-Crossing**, **Yoochoose1/64 & 1/4**, **Diginetica**, **RetailRocket**, **LastFM**, **Epinions**, **Ciao**, plus Dianping, Taobao, Flickr, Douban.
- **Data Representation & Input Format:** A graph is `G = (V, E)`, with node/edge types (homogeneous, heterogeneous, bipartite, sequence graph, hypergraph). Generic GNN propagation at layer `l` is `n_v^(l) = Aggregator^l({h_u^l : u ∈ N_v})` and `h_v^(l+1) = Updater^l(h_v^l, n_v^(l))`; final user/item vectors `h*_u, h*_i` feed a scoring function `f` (dot product, cosine, MLP). Representative operators: **GCN** degree-normalized Laplacian aggregation `Σ_{j∈N_v} d_v^{-1/2} ã_vj d_jj^{-1/2} h_j^(l)` + `δ(W n_v)`; **GraphSAGE** fixed-size neighbor sampling with mean/sum/max pooling + concatenation `δ(W [h_v ⊕ n_v])`; **GAT** attention weights; **LightGCN/LR-GCCF** simplified propagation that removes transformations/nonlinearities; **PinSage** random-walk visit-count sampling.
- **How Data Is Used in the Pipeline:** (1) **Construct/augment/sample the graph** (raw bipartite, add two-hop user-user/item-item edges, hyperedges, virtual intent or star nodes, cluster-coarsened nodes, or random-walk neighbor sampling); (2) **propagate** with mean/degree-normalized/attention/visit-count aggregation and update via sum, concat+nonlinear, or GRU; (3) **form representations** (node pairs for CF, sequence/global preference via attention/positional embeddings for sequential, separate or unified social+interaction graphs, relation-aware GAT for KGs); (4) **score and evaluate** with HR, Precision, Recall, F1, NDCG, MAP, or AUC.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** (1) **Sparsity and cold/low-degree nodes**—sparse interactions produce weak neighborhoods; two-hop edges, hyperedges, virtual nodes, and subgraph enrichment help; (2) **Short/noisy sequences**—e.g., average preprocessed Yoochoose1/4 sequence length is only **5.71**, so single-sequence graphs have too few nodes/edges; methods augment with other behavior types, user history, or global/similar sessions; (3) **Noisy and incomplete social ties**—explicit friends may have no influence and relationships may be missing, motivating attention-weighted influence, autoencoder relationship refinement (ESRF), and implicit local influence (DiffNetLG); (4) **Heterogeneous KG entities/relations**—require relation-aware aggregation and expensive subgraph construction (AKGE shortest paths via TransR embeddings, ATBRG multi-layer search + pruning single-link entities); (5) **Degree long-tail / over-smoothing**—active users/popular items have huge neighborhoods while cold nodes need deeper propagation; uniform propagation depth can inject noise; (6) **Industrial scale**—billions of nodes/edges and millions of features per node force sampling or decoupled precomputation; (7) **Unreliable implicit feedback**—accidental clicks and shilling attacks.
- **How the Paper Handles Data Quality:** The survey organizes concrete mitigations per category: graph enrichment/sampling for CF; cross-session and virtual-star graph augmentation plus attention/positional embeddings for sequential; attention and autoencoder/implicit-tie repair for social; unified vs. user-item subgraph plus relation-aware GAT scoring `a(e_i, e_j, r_{e_i,e_j}, u)` for KG; and highlights future solutions including SSL for sparsity, GraphRf for fraudster detection, FedGNN/PPGRec for privacy, FairGNN/NISER for bias, and adaptive receptive fields.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Patterns:**
  - **Multi-hop collaborative filtering patterns**—user→item→user→item high-order connectivity in the bipartite interaction graph.
  - **Sequential transition patterns**—consecutive and multi-step item-to-item transitions within and across sessions, plus relative order/position.
  - **Social influence patterns**—friend influence and social homophily under social influence theory, with unequal tie strength.
  - **KG semantic patterns**—entity–relation paths linking user history to target items through attributes and shared entities.
  - **Other structural patterns**—POI check-in transitions, multimedia modality graphs, and user–item–bundle relations.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** The survey's five-category taxonomy:
  1. **User-item CF:** four design stages (graph construction → neighbor aggregation → information update → final representation); methods GC-MC, SpectralCF, STAR-GCN, NGCF, LR-GCCF, LightGCN, AGCN, DHCF, DGCF, Multi-GCCF, NIA-GCN, PinSage, HashGNN, Bi-HGNN. Mean/degree normalization is simple; attention suits heterogeneous neighbors; simplifying GCN (removing feature transform & nonlinearity) often performs better (LightGCN).
  2. **Sequential recommendation:** sequence-graph construction (consecutive edges, extra sessions, star/coarsened nodes), propagation (GNN variants), and preference integration (attention over last item, positional embeddings, self-attention stacks, GRU+attention). Methods SR-GNN, GC-SAN, NISER, FGNN, GCE-GNN, DAT-MDI, TASRec, DGTN, SGNN-HN, MA-GNN, LESSR, DHCN, COTREC, SURGE.
  3. **Social recommendation:** model friend influence (mean-pooling DiffNet vs. attention DGRec/DANSER; reliability filtering ESRF; implicit ties DiffNetLG) and integrate preferences from separate interaction/social graphs or a unified graph with hierarchical aggregation (DiffNet++, GraphRec, KCGN, MHCN).
  4. **Knowledge-graph recommendation:** graph construction (unify user nodes as KG entities—KGAT, MKGAT, CKAN—or user-item subgraphs—AKGE, ATBRG—or use user representations to weight relations—KGCN, KGNN-LS) and relation-aware GAT-style aggregation `a(e_i, e_j, r, u)`.
  5. **Other tasks:** POI, multimedia, and bundle recommendation.
- **Why This Taxonomy Was Chosen:** Graph structure depends on the information type (social = homogeneous, user–item = bipartite or two homogeneous graphs, KG = heterogeneous multi-type entities/relations), which in turn dictates aggregation/update design, network depth, and the recommendation task itself. Organizing by information/task therefore unifies GNN mechanics with recommender-system practice.
- **Step-by-Step How the Survey Frames the Pipeline:**
  1. **Choose the information source/task** (CF, sequential, social, KG, or other) and define nodes/edges accordingly.
  2. **Construct or enrich the graph**—raw bipartite/consecutive-item edges, two-hop/hyperedge/virtual-node additions, cross-session augmentation, or user-item KG subgraphs; apply neighbor sampling for scale.
  3. **Propagate** via GNN aggregate + update (`GCN`, `GraphSAGE`, `GAT`, `PinSage`, simplified LightGCN-style propagation, or relation-aware GAT).
  4. **Build the final representation**—user/item node vectors, sequence/global preference via attention and positional embeddings, or multi-source social/CF integration.
  5. **Score** `y_{u,i} = f(h*_u, h*_i)` and evaluate with task-appropriate top-K/ranking metrics.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Matrix Factorization & Shallow Graph Methods<br/>SVD++, ItemRank random walk, MF/neural CF"] --> B["Stage 2: Deep GNN Recommendation<br/>GCN/GraphSAGE/GAT, NGCF, PinSage, SR-GNN, DiffNet, KGAT, LightGCN"]
    B --> C["Stage 3: Simplified, Scalable & Multi-Signal GNNs<br/>decoupled propagation, cross-session graphs, relation-aware KG, multi-task & SSL (COTREC, DHCN)"]
    C --> D["Stage 4: Trustworthy & Adaptive GNN RecSys<br/>dynamic graphs (GraphSAIL), robustness (GraphRf), federated/DP privacy (FedGNN, PPGRec), fairness (FairGNN), explainability"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | MF, SVD++ (1-hop item enrichment), ItemRank (item-item graph + random walk) | From pairwise factorization to leveraging neighbor connectivity | Simple and scalable, but limited to low-order hops and no unified handling of side information |
| Intermediate | GCN/GraphSAGE/GAT-based GC-MC, NGCF, PinSage, SR-GNN, DiffNet, KGAT/KGCN, LightGCN | From shallow CF to multi-hop, task-specific GNNs over bipartite, sequence, social, and KG data | Captures high-order collaborative/semantic signals, but full-neighborhood aggregation and deep propagation are costly and risk over-smoothing |
| Modern (Survey Focus) | Simplified propagation (LR-GCCF, LightGCN), cross-session/global transition graphs (GCE-GNN, TASRec, DGTN), attention/positional integration, relation-aware subgraph KGs, SSL (COTREC, DHCN) | From heavier coupled GNNs to streamlined propagation, richer graph augmentation, and self-supervised signals for sparsity | Better accuracy/efficiency, but sampling loses information; subgraph construction is time-consuming; no consensus on optimal propagation or sequence integration |
| Emerging Future Trend | Dynamic/incremental GNN (GraphSAIL), adaptive receptive fields, disentangled/Gaussian user representations, robustness (GraphRf), privacy (FedGNN, PPGRec), fairness (NISER, FairGNN), explainability | From static accuracy-driven graphs to adaptive, trustworthy, privacy-aware, and interpretable RecSys | Privacy noise and fairness constraints can reduce accuracy; dynamic graph maintenance and explanation remain under-explored |

## 7. Compare with Baseline
This is a survey; the table compares **baseline families and representative GNN methods** described in its taxonomy (no single new model is proposed).

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| SVD++ / ItemRank (non-graph / shallow graph precursors) | Classical baseline | SVD++ adds interacted-item vectors to user vectors (1-hop); ItemRank builds item-item graph + random walk (2-hop) | Establishes that neighbor information improves CF; simple and relatively efficient | Cannot flexibly model multi-hop connectivity or heterogeneous side information |
| GCN / GraphSAGE / GAT / PinSage | General GNN building blocks | Degree-normalized Laplacian aggregation; fixed-size sampling + pooling; attention weights; random-walk visit-count sampling | Unified message-passing framework; PinSage scales to large graphs via sampling and visit-count importance | Full-neighborhood GNN is expensive; sampling trades information for efficiency; homogeneous assumptions break on heterogeneous KGs |
| NGCF / LR-GCCF / LightGCN / Multi-GCCF / DHCF / DGCF | User-item CF family | Bipartite propagation; enrich with two-hop user-user/item-item edges, hypergraphs, virtual intent nodes; simplify by removing transform/nonlinearity | Explicitly encodes multi-hop collaborative signal; simplified LightGCN-style propagation can outperform heavier GCN variants with lower cost | Original bipartite graph may be insufficient for sparse nodes; sampling choice is sensitive; over-smoothing on high-degree nodes |
| SR-GNN / GC-SAN / GCE-GNN / TASRec / LESSR / DHCN | Sequential recommendation family | Sequence graph from consecutive clicks; enrich with cross-session/global or similar-session transitions; attention/positional embeddings/self-attention/GRU for preference | Captures item-transition patterns that pure sequential RNNs miss; global+local preference via attention; SSL (COTREC/DHCN) uses contrastive/mutual-information signals | Short sequences (Yoochoose1/4 avg 5.71) yield sparse graphs; graph construction loses some order info; complex propagation (LESSR) costs more computation; no consensus on best strategy |
| DiffNet / DGRec / ESRF / DiffNetLG / GraphRec | Social recommendation family | Mean-pooling friend influence, RNN+graph attention with dynamic interests, autoencoder relation filtering, implicit local influence; separate-graph or unified hierarchical integration | Uses social influence theory to improve user representations; attention beats equal-weight mean-pooling; handles noisy/missing social ties | Social relations are often unreliable or incomplete; equal influence assumption fails; combining two graphs requires careful integration |
| KGAT / KGCN / KGNN-LS / AKGE / ATBRG / MKGAT | Knowledge-graph family | Unified user+KG graph or user-item subgraph (TransR shortest paths, multi-layer search/pruning); relation-aware GAT scoring `a(e_i,e_j,r,u)` | Injects item semantics and entity–relation paths into item/user representations | Subgraph pretraining/search/pruning is time-consuming and depends on distance metrics; heterogeneous aggregation is complex |
| GraphSAIL / GraphRf / FedGNN / PPGRec / FairGNN / NISER | Trustworthiness-oriented extensions | Incremental embedding constraints; joint rating prediction + fraudster detection; local GNN + pseudo items + LDP/central DP; normalization/adversarial debiasing | Addresses dynamic graphs, shilling attacks, GDPR privacy, and popularity/sensitive-attribute bias | Privacy noise (LDP) lowers accuracy; local data lacks high-order links without expansion; robustness and fairness trade off with raw accuracy |

**Baseline Takeaway:** Non-graph MF/SVD++ and ItemRank remain useful low-cost baselines capturing 1–2 hop signals, but GNNs unify and extend them to arbitrary multi-hop, heterogeneous graphs. Within GNNs, simpler propagation (LightGCN-style) and careful graph augmentation often beat heavier architectures; the main operational caveats are sampling loss, subgraph construction cost, over-smoothing, and privacy/noise degradation.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - Recommendation is `y_{u,i} = f(h*_u, h*_i)`; user–item, sequential, social, and KG data all have graph structure, so one GNN paradigm can address them.
  - GNN propagation is aggregate + update; high-hop collaborative signals are demonstrated to be effective for recommendation.
  - Taxonomy by information/task: user-item CF, sequential, social, knowledge-graph, and other tasks (POI, multimedia, bundle).
  - CF design centers on graph construction (enrich/sample), neighbor aggregation (mean/degree/attention/visit-count), information update (preserve original node; simplification helps), and final representation.
  - Short sequences require cross-session graph enrichment; social ties require weighting and reliability filtering; KGs require relation-aware aggregation.
  - Open directions span diverse/uncertain representations, scalability, dynamic graphs, receptive fields, SSL, robustness, privacy, fairness, and explainability.
- **Essential Terminology:**
  - **Bipartite user–item graph:** nodes are users and items, edges are interactions; links encode collaborative signals.
  - **Sequence graph:** items as nodes with edges between consecutive (or augmented) items, enabling flexible item-to-item transitions.
  - **Hypergraph:** generalized graph where a hyperedge joins any number of vertices, used to capture high-order correlations (DHCF, hypergraph session models).
  - **Receptive field:** node itself + neighbors reachable within `K` hops (`K` = propagation iterations/layers); long-tail degrees make uniform `K` suboptimal and can cause **over-smoothing**.
  - **Relation-aware aggregation:** GAT-style weighting `a(e_i, e_j, r_{e_i,e_j}, u)` over KG entities and relations.
  - **Sampling (GraphSAGE/PinSage):** fixed-size neighbor subset or random-walk top-visit-count neighbors to scale to industrial graphs.
  - **Hit Ratio (HR):** fraction of users with at least one ground-truth item in top-K; **NDCG** discounts by rank position; **MAP** averages precision over users; **AUC** is the probability a clicked item outranks a non-clicked item.
- **Notable Datasets & Evaluation Metrics:** `MovieLens-100K/1M/10M/20M`, `Amazon`, `Yelp`, `Gowalla`, `Book-Crossing`, `Yoochoose1/64 & 1/4`, `Diginetica`, `RetailRocket`, `LastFM`, `Epinions`, `Ciao`; metrics = **Recall, MAP, NDCG, HR, Precision, F1, AUC** mapped by task in Table 3 (e.g., CF: Recall/NDCG/HR/MAP; sequential: Precision/MRR/HR/Recall/NDCG; social: HR/NDCG/AUC/Precision/Recall; KG: AUC/F1/Recall/NDCG/HR).

## 9. Limitations & Open Challenges
The survey outlines nine open issues. **(1) Diverse/uncertain representations:** a single point vector cannot express users' multiple or uncertain interests; multi-vector/disentangled/capsule and Gaussian density embeddings are preliminary. **(2) Scalability:** billion-node graphs need sampling (losing information) or decoupled precomputation (less flexible aggregators/updaters). **(3) Dynamic graphs:** users, items, and edges evolve; GraphSAIL is an early incremental-learning attempt, but dynamic GNNs are largely unexplored. **(4) Receptive field:** long-tail node degrees make fixed propagation depth suboptimal—low-degree nodes need deeper propagation while high-degree nodes risk noise and **over-smoothing**. **(5) Self-supervised learning:** promising for sparsity (COTREC, DHCN), but designing effective pretext signals aligned with the main task is hard. **(6) Robustness:** GNNs are vulnerable to small graph perturbations, accidental clicks, missing social ties, and shilling attacks; GraphRf is an early defense. **(7) Privacy:** GDPR concerns motivate federated learning (local data has only first-order interactions, needing pseudo items and graph expansion) and differential privacy (FedGNN's LDP noise reduces accuracy; PPGRec moves noise to aggregated global gradients). **(8) Fairness:** demographic performance gaps and item-exposure bias motivate normalization (NISER) and adversarial debiasing (FairGNN). **(9) Explainability:** instance-level and model-level GNN explanations are underdeveloped in recommendation; most current work uses KG semantics for post-hoc interpretation. The survey also notes methodological limitations: no consensus on optimal graph construction/propagation, and complex methods (e.g., LESSR, AKGE/ATBRG) trade significant computation for modest gains.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **Write the formal preference-scoring objective of a recommender system and explain the role of GNNs in it.**
   <details><summary>Show Answer</summary>The task is to estimate preference `y_{u,i} = f(h*_u, h*_i)` from learned user and item representations, where `f` can be a dot product, cosine, or MLP. GNNs learn `h*_u` and `h*_i` by propagating information over graph-structured interaction/side data, explicitly capturing multi-hop connectivity and collaborative signals.</details>

2. **Why does the survey argue that GNNs are a natural fit for recommender systems, and how do SVD++ and ItemRank relate to this idea?**
   <details><summary>Show Answer</summary>Most recommendation data is essentially graph-structured: user–item interactions form a bipartite graph, sequences become sequence graphs, and social networks/knowledge graphs are natural graphs. SVD++ can be seen as using **one-hop** neighbors (interacted items) to enrich user vectors, and ItemRank uses **two-hop** item-item connectivity via random walk; GNNs generalize this flexibly to multi-hop propagation and unified side information.</details>

3. **List the four graph types defined in the survey's GNN background and the five recommendation categories in its taxonomy.**
   <details><summary>Show Answer</summary>Graph types: **directed/undirected**, **homogeneous/heterogeneous**, and **hypergraph**. Taxonomy categories: **user-item collaborative filtering, sequential recommendation, social recommendation, knowledge-graph-based recommendation, and other tasks** (POI, multimedia, bundle).</details>

4. **What are the two generic GNN propagation operations, and how do aggregation and update choices differ?**
   <details><summary>Show Answer</summary>`Aggregation: n_v^(l) = Aggregator^l({h_u^l : u ∈ N_v})` and `Update: h_v^(l+1) = Updater^l(h_v^l, n_v^(l))`. Aggregation can treat neighbors equally (mean-pooling), weight by structure (degree normalization `1/√(|N_u||N_i|)`), differentiate with attention, or use random-walk visit counts (PinSage). Update can combine central and neighbor representations via GRU, concatenation + nonlinear transformation, or sum.</details>

5. **Why does the survey group session-based and sequential recommendation together?**
   <details><summary>Show Answer</summary>Session-based recommendation is a subtype of sequential recommendation with anonymous users and session segmentation assumptions; the survey argues these differences are negligible for analyzing *GNN contributions*, so it uses the broader term "sequential recommendation" for both.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Name the public datasets used for each of the four main GNN recommendation tasks.**
   <details><summary>Show Answer</summary>**User-item CF:** MovieLens-100K/1M/10M, Amazon, Gowalla, Yelp. **Sequential:** Yoochoose1/64 & 1/4, Diginetica, RetailRocket, Amazon, LastFM, Gowalla. **Social:** Yelp, Flickr, Ciao, Epinions, LastFM, Douban. **KG-based:** MovieLens-1M/10M/20M, Book-Crossing, LastFM, Dianping, Yelp, Amazon, Taobao. (Details: Book-Crossing has 1M ratings 0–10; Gowalla has check-ins + social links; Yoochoose is 6 months of e-commerce clicks, commonly split 1/64 and 1/4; Diginetica is CIKM Cup 2016 transactional data; Epinions/Ciao include 1–5 ratings, reviews, and directed trust ties.)</details>

7. **Why is short sequence length a data-quality problem for sequential GNNs, and how do methods compensate?**
   <details><summary>Show Answer</summary>The average preprocessed Yoochoose1/4 sequence length is only **5.71**, so a single-sequence graph has few nodes/edges (some with one neighbor), insufficient to reflect dynamic preferences. Methods enrich transitions using other behavior types (HetGNN), the user's historical sequences (A-PGNN), all/similar sessions in the dataset (GCE-GNN, DAT-MDI, DGTN, TASRec), or add multi-step/virtual "star" nodes (MA-GNN, SGNN-HN).</details>

8. **What makes social-network data unreliable, and which models attempt to repair or weight it?**
   <details><summary>Show Answer</summary>Social graphs often lack tie strength, explicit friends may have no influence, and relationships may be incomplete. **DiffNet** uses equal-weight mean-pooling; attention-based methods (Song et al. DGRec, DANSER, KCGN) differentiate influence; **ESRF** uses an autoencoder to filter irrelevant relations and investigate new neighbors; **DiffNetLG** predicts unobserved implicit local influence and combines explicit + implicit ties.</details>

9. **How do KG-based recommenders construct graphs to link user-item collaborative signals with KG semantics, and what is the cost?**
   <details><summary>Show Answer</summary>One direction adds user nodes as entities with "interaction" relations into a unified graph (KGAT, MKGAT, CKAN) or builds a **user–item subgraph** linking the target pair to historical items and KG semantics—AKGE pretrains TransR embeddings and keeps the `K` shortest Euclidean-distance paths, while ATBRG searches multi-layer neighbors and prunes single-link entities. Another direction uses user representations as queries to weight relations (KGCN, KGNN-LS). Subgraph pretraining/search/pruning is time-consuming and sensitive to distance metrics.</details>

10. **Define HR, Precision@K, Recall@K, F1@K, NDCG@K, MAP@K, and AUC in the survey's evaluation section.**
    <details><summary>Show Answer</summary>**HR@K** = fraction of users with at least one ground-truth item in top-K. **Precision@K** = `|R_K(u) ∩ T(u)| / K`; **Recall@K** = `|R_K(u) ∩ T(u)| / |T(u)|`; **F1@K** = harmonic mean of the two, averaged over users. **NDCG@K** weights hits by `1/log(k+1)` and divides by ideal DCG. **MAP@K** averages Precision@k over hit positions and users. **AUC** = probability that a clicked item is ranked above a non-clicked item.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **Describe the four design stages of user-item collaborative-filtering GNNs and give methods for each.**
    <details><summary>Show Answer</summary>(1) **Graph construction:** original bipartite graph (GC-MC, NGCF, LightGCN), enrich with two-hop user/user + item/item edges (Multi-GCCF, DGCF), hyperedges (DHCF), virtual intent nodes (DGCF), coarsened clusters (HiGNN), or sampling (PinSage random walk, Multi-GCCF/NIA-GCN random sampling). (2) **Neighbor aggregation:** mean-pooling, degree normalization, visit-count weighting, or attention. (3) **Information update:** preserve original + aggregated representation (concat/GRU/sum) or simplify by removing transform/nonlinearity (LR-GCCF, LightGCN). (4) **Final node representation** for scoring.</details>

12. **Why does the survey say simplifying GCN by removing transformation and nonlinearity can improve recommendation performance?**
    <details><summary>Show Answer</summary>In user–item CF, the summary states that recent works show removing the transformation and nonlinear operation from traditional GCN achieves better performance than the original, motivating simplified propagation (e.g., LightGCN/LR-GCCF); it also reduces computation and lets neighbor-averaged features be precomputed once for scalability.</details>

13. **What three issues define sequential GNN recommendation, and how does each address a limitation of plain sequence data?**
    <details><summary>Show Answer</summary>(1) **Graph construction:** consecutive-item directed edges plus cross-session/similar-session enrichment or star/multi-step nodes to overcome short/sparse sequences. (2) **Information propagation:** GNN variants over the sequence graph; complex methods like LESSR gain accuracy at higher computation cost. (3) **Sequential preference:** attention (last-item + global preference, GC-SAN self-attention stacks), positional embeddings (NISER, GCE-GNN), or GRU+attention (FGNN) to recover order/long-range dependencies lost when converting sequences to graphs and limited GNN iterations.</details>

14. **Compare the two strategies for integrating social and user-item information, and the two directions for KG graph construction.**
    <details><summary>Show Answer</summary>**Social integration:** learn user representations separately from interaction and social graphs then combine (DiffNet, GraphRec), or unify into one graph with hierarchical aggregation (DiffNet++). **KG construction:** treat user nodes as another entity type in a unified graph or user–item subgraph (KGAT, MKGAT, AKGE, ATBRG), or implicitly use user representations to weight relation importance (KGCN, KGNN-LS).</details>

15. **Why is relation-aware aggregation needed in KG recommenders, and what score function characterizes it?**
    <details><summary>Show Answer</summary>KGs contain multiple entity and relation types, so both linked entities `e_i, e_j` and the relation `r_{e_i,e_j}` (and possibly the user `u`) must influence propagation. Existing works use GAT variants that compute attention weights via a score function `a(e_i, e_j, r_{e_i,e_j}, u)`; designing an effective score function is the key challenge.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **How do SVD++ and ItemRank foreshadow GNN-based collaborative filtering?**
    <details><summary>Show Answer</summary>SVD++ incorporates representations of a user's interacted items into the user vector—effectively **1-hop** neighbor aggregation—while ItemRank builds an item-item graph and applies random-walk ranking—effectively **2-hop** neighbor use. GNNs generalize this to arbitrary multi-hop connectivity in a unified propagation framework.</details>

17. **Compare mean-pooling, degree normalization, attention, and PinSage visit-count aggregation in CF.**
    <details><summary>Show Answer</summary>Mean-pooling treats all neighbors equally and is simple but fails when neighbor importance varies; degree normalization `1/√(|N_u||N_i|)` weights by graph structure; attention assigns learned importance suited to heterogeneous neighbors/modeling influence among neighbors; PinSage uses normalized random-walk visit counts as importance for sampled neighbors. Explicitly modeling neighbor influence or central-node affinity may add benefits but needs more validation.</details>

18. **How do GraphSAGE and PinSage address industrial-scale graph recommendation, and what is the trade-off?**
    <details><summary>Show Answer</summary>GraphSAGE samples a fixed-size neighbor set and uses mean/sum/max pooling; PinSage uses random-walk sampling to select fixed-size neighborhoods with the highest visit counts (which can include non-adjacent nodes). Sampling reduces memory/computation but loses some graph information; effectiveness depends on the sampling strategy, and designing better samplers remains open. Decoupled models that precompute neighbor-averaged features once offer another scalable route with less flexibility.</details>

19. **What trend does the survey identify from early CF/graph methods to modern GNN RecSys, and what remains unresolved?**
    <details><summary>Show Answer</summary>The field moves from MF/SVD++/ItemRank (pairwise and 1–2 hop) to task-specific GNNs over bipartite, sequence, social, and KG graphs (NGCF, SR-GNN, DiffNet, KGAT), then to simplified scalable propagation (LightGCN), cross-session/SSL augmentation, and trustworthy/adaptive systems (dynamic graphs, robustness, privacy, fairness, explainability). Unresolved: no consensus on best graph construction or propagation, sampling vs. information loss, adaptive receptive fields, and privacy/robustness/accuracy trade-offs.</details>

20. **How does the receptive-field analysis explain over-smoothing and the need for adaptive propagation depth?**
    <details><summary>Show Answer</summary>A node's receptive field is itself plus neighbors reachable in `K` hops (`K` = propagation layers). Recommendation graphs have long-tail degrees: cold users/items need deeper propagation to gather enough neighborhood information, while active users/popular items have huge receptive fields that introduce noise and **over-smoothing**. Applying the same `K` to all nodes is suboptimal, motivating adaptive per-node propagation steps and graph-diffusion decoupling of aggregation from update.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] In social recommendation, assigning equal influence to all friends (as in DiffNet's mean-pooling) is generally optimal because tie strength is unobservable.**
    <details><summary>Show Answer</summary>**False** — the survey states equal influence does not accord with reality (a user's influence is not simply friend count), attention-based differentiation of friend influence boosts overall performance, and even social relations themselves can be noisy/incomplete (motivating ESRF and DiffNetLG).</details>

22. **[True / False] Self-supervised learning in GNN-based recommender systems is already mature and has eliminated the data-sparsity problem.**
    <details><summary>Show Answer</summary>**False** — the survey calls SSL an emerging, promising direction with only few attempts in GNN-based recommendation (e.g., COTREC, DHCN), noting that designing an effective self-supervised signal aligned with the main recommendation task remains the key challenge and that sparsity is still prevalent.</details>

23. **[MCQ] A large e-commerce platform has billions of user–item edges, many one-click accidental interactions, and strict GDPR privacy requirements. Which combination best reflects the survey's directions?**
    - A) Full-neighborhood GCN on the raw graph with all interaction data centralized
    - B) Neighbor sampling or decoupled precomputation for scale, robustness mechanisms such as fraudster/noise-aware learning, and privacy-preserving federated/local GNN with differential privacy
    - C) Exhaustive user–item KG subgraph search for every pair without pruning
    - D) Ignore sampling and rely solely on deeper propagation to enlarge every node's receptive field
    <details><summary>Show Answer</summary>**Correct: B** — the survey recommends sampling (GraphSAGE/PinSage) or decoupled precomputation for billion-scale graphs, robustness methods such as GraphRf for noisy/fraudulent interactions, and privacy approaches such as FedGNN (local GNN + pseudo items + graph expansion, LDP) and PPGRec (central DP noise on aggregated gradients). Full-neighborhood, exhaustive subgraph search, or uniform deep propagation would be too costly/noisy.</details>

24. **[MCQ] Which evaluation metric is defined as "the probability that the model ranks a clicked item more highly than a non-clicked item"?**
    - A) Hit Ratio (HR@K)
    - B) NDCG@K
    - C) AUC
    - D) MAP@K
    <details><summary>Show Answer</summary>**Correct: C** — the survey defines `AUC(u) = Σ_{i∈T(u)}Σ_{j∈I\T(u)} I(ŕ_i > ŕ_j) / (|T(u)||I\T(u)|)`, averaged over users. HR@K checks at least one hit in top-K; NDCG discounts hits by rank; MAP averages precision at hit positions.</details>

25. **[Applied Design] Design a GNN-based recommender for a web video platform with anonymous short sessions, noisy click data, popularity bias, and a need to explain recommendations. Ground each choice in the survey.**
    <details><summary>Show Answer</summary>Build a **sequence graph** per session (consecutive-item edges) and enrich it with **global/cross-session and similar-session item transitions** plus a virtual "star" node to combat short anonymous sequences; apply a GNN encoder (SR-GNN/GCE-GNN/DGTN-style) with **attention** over items and **positional embeddings** to form global + local session preference. Add **SSL** (COTREC-style agreement between last-clicked and predicted items, or DHCN-style mutual information) to alleviate sparsity, and robustness filtering/noise-aware training for accidental clicks. Mitigate **popularity bias** via representation normalization (NISER-style) or adversarial debiasing (FairGNN-style), monitor demographic performance and item exposure fairness, and use sampling/decoupled propagation to scale. For **explainability**, leverage KG semantics (item attributes/entity–relation paths) or instance-level GNN explanations to highlight the influential transition/neighbor paths behind a recommendation. Evaluate with Precision@K, MRR, Recall@K, HR@K, and NDCG@K on session benchmarks such as Yoochoose/Diginetica, and watch latency, over-smoothing, and dynamic-graph freshness.</details>
