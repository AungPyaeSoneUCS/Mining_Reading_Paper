# A Comprehensive Survey on Graph Neural Networks

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.pdf)

- **Authors:** Zonghan Wu, Shirui Pan, Fengwen Chen, Guodong Long, Chengqi Zhang, Philip S. Yu
- **Publisher & Venue:** IEEE — IEEE Transactions on Neural Networks and Learning Systems (TNNLS), 2021 (the PDF is a 2019 arXiv preprint)
- **Subject:** Data Mining — Graph Neural Networks and Graph Representation Learning
- **Category:** Data Mining
- **Paper Type:** Survey
- **Pattern Used / Mined:** Graph topology and node/edge attributes; predictive patterns at node, edge, whole-graph, and spatial-temporal levels (node labels, links, graph labels, graph structure, temporal graph signals)
- **Primary Method(s) Used:** Recurrent GNNs, spectral and spatial convolutional GNNs, graph autoencoders, and spatial-temporal GNNs

---

## 1. Learning Outcomes
After studying this paper, you will be able to:
- [ ] Explain why graphs violate the regularity and independence assumptions of standard deep-learning models.
- [ ] Describe message passing and graph convolution in both spectral and spatial forms.
- [ ] Distinguish recurrent GNNs, convolutional GNNs, graph autoencoders, and spatial-temporal GNNs.
- [ ] Match node-, edge-, and graph-level tasks to suitable GNN architectures and identify major evaluation pitfalls.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** Graph neural networks belong to graph representation learning, deep learning, and data mining. They extend neural architectures from Euclidean grids to non-Euclidean relational data, connecting to network science, graph signal processing, knowledge graphs, molecular modeling, recommender systems, computer vision, natural language processing, and spatio-temporal forecasting.

- **Plain-English Intuition:** Images, audio, and text have regular, ordered structure that convolutional and recurrent networks exploit naturally. Many real datasets are instead graphs: citation networks, molecules, road sensors, social networks, and knowledge graphs, where nodes are unordered, neighborhoods have different sizes, and objects depend on one another through edges. Graph neural networks (GNNs) bring deep learning to this setting by letting each node aggregate information from its neighbors and learn an end-to-end representation. This survey organizes the field into four families and explains how those representations support node, edge, and whole-graph prediction.

## 3. What Is the Problem?
- **Core Research Problem:** How can we learn useful representations and predictions from graph-structured data whose nodes and edges are irregular, unordered, variable-sized, and mutually dependent?
- **Why Traditional / Earlier Approaches Fail:** Standard neural networks assume Euclidean grids or independent instances, so they cannot directly apply convolution to a node with an arbitrary unordered neighborhood. Historically dominant graph kernels compare graphs pairwise with deterministic similarity functions, which is computationally expensive. Non-deep network embedding (matrix factorization or random walks) learns low-dimensional node vectors for downstream classifiers but is not an end-to-end deep model and may not jointly use rich node features and task supervision.
- **Why It Matters:** GNNs enable node classification, link prediction, graph classification, network embedding, graph generation, and spatial-temporal forecasting in domains such as recommender systems, chemistry and drug discovery, traffic prediction, computer vision, natural-language processing, and knowledge discovery.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Graphs with optional node and edge features: citation networks (`Cora`, `Citeseer`, `Pubmed`, `DBLP`), biochemical and molecular graphs (`PPI`, `NCI-1`, `MUTAG`, `D&D`, `PROTEIN`, `PTC`, `QM9`, `Alchemy`), social networks (`Reddit`, `BlogCatalog`), and others such as `MNIST` represented as graphs, `METR-LA` traffic sensor graphs, and `NELL`. STGNNs use time-varying graph signals such as traffic speed or human-joint sequences.

- **Data Representation & Input Format:** A graph is represented by an adjacency matrix `A`, node feature matrix `X`, and optionally edge features `Xe`. A spatial-temporal graph adds a sequence of graph signals over time. Spectral methods use the normalized graph Laplacian `L` and its eigenbasis or polynomial filters; spatial methods operate directly on adjacency and neighbor sets. Graph-level tasks add pooling/readout layers to obtain one vector per graph.

- **How Data Is Used in the Pipeline:** The paper distinguishes node-level classification/regression, edge-level classification/link prediction, and graph-level classification. Training can be semi-supervised (only part of one graph's nodes are labeled), supervised (many graphs with graph-level labels), or unsupervised (network embedding/graph generation via reconstruction or contrastive objectives). Node classification commonly uses standard train/validation/test splits on citation and social benchmarks; graph classification often uses 10-fold cross-validation. The survey warns that splits and tuning protocols are not uniform across papers.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** Graph data are irregular, unordered, variable-degree, and non-i.i.d.; nodes are dependent through edges. Large graphs create scalability and neighbor-explosion problems; sampling or clustering loses graph completeness and possibly influential neighbors or distinctive structure. Real graphs are increasingly heterogeneous (multiple node/edge types, mixed text/image features) and dynamic (nodes, edges, and features change). Deep GNN stacks can over-smooth representations, and inconsistent evaluation splits, hyperparameter tuning, and model-selection leakage can make reported results unreliable.

- **How the Paper Handles Data Quality:** Spatial message passing and permutation-invariant aggregation handle irregular unordered neighborhoods; spectral approximations (ChebNet, GCN) make graph convolution tractable; sampling/clustering, attention, and efficient layers address large graphs; negative sampling and random walks/permutations create useful learning signals for embeddings; pooling/readout handles variable graph sizes; STGNNs model time dependence. The survey also recommends rigorous evaluation protocols and points to consistent implementations (PyTorch Geometric, DGL) and benchmark reviews.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Pattern:** Graph-structure patterns and learned relational representations: node embeddings and labels, edge/link structure, whole-graph embeddings or labels, latent graph generative distributions, and spatial-temporal dependencies across connected nodes over time.

- **Why This Pattern Matters:** Relational structure often carries information that isolated feature vectors cannot. A node's class may depend on its neighbors; a molecule's property depends on atoms and bonds; a road sensor's future speed depends on neighboring roads and recent time steps. GNNs learn these patterns directly rather than relying on handcrafted graph features or deterministic kernels.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** Four families: recurrent graph neural networks (RecGNNs), convolutional graph neural networks (ConvGNNs, split into spectral and spatial), graph autoencoders (GAEs), and spatial-temporal graph neural networks (STGNNs). The unifying concept is information propagation/message passing: a node's representation is updated from its own features and messages from its neighbors.

- **Why This Method Was Chosen:** Graph convolution generalizes 2D convolution from fixed grids to arbitrary graphs, and permutation-invariant aggregation makes the result independent of node ordering. Learned filters are task-specific and end-to-end, unlike deterministic graph kernels. Spectral filters provide a graph-signal-processing foundation, while spatial message passing is efficient, flexible, and general enough for inductive and large-graph settings. GAEs suit unsupervised embedding/generation, and STGNNs jointly model spatial and temporal dependencies.

- **Step-by-Step How the Paper Solves It:**
  1. **Represent the graph.** Provide adjacency `A`, node features `X`, optional edge features `Xe`; STGNNs also use a time-varying sequence of graph signals.
  2. **Pass messages / apply graph convolution.** For node `v`, aggregate its own state and neighbors' states through a permutation-invariant sum, mean, or learned attention mechanism, then apply a learnable transformation and nonlinearity.
  3. **Choose how depth is handled.** RecGNNs apply recurrent parameters until a stable fixed point (or fixed steps). ConvGNNs stack distinct graph convolutional layers, so each layer extends the receptive field by another hop.
  4. **Learn without labels if needed.** GAEs encode nodes or entire graphs into a latent space and reconstruct the adjacency/PPMI matrix or a graph-generation distribution.
  5. **Model time jointly.** STGNNs combine graph convolutions for spatial dependency with RNNs or CNNs for temporal dependency.
  6. **Produce task output.** Node-level outputs use a classifier/regressor on node embeddings; edge-level outputs compare two node embeddings; graph-level outputs apply pooling/readout to form a whole-graph vector.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Classical graph learning<br/>(Graph kernels, handcrafted features, matrix-factorization/random-walk network embedding)"]
    A --> B["Stage 2: Early recurrent GNNs<br/>(GNN*, GraphESN, GGNN, SSE; fixed-point message passing)"]
    B --> C["Stage 3: Modern ConvGNNs, GAEs and STGNNs<br/>(ChebNet, GCN, GraphSAGE, GAT, GIN, VGAE, diffusion/graph-temporal models)"]
    C --> D["Stage 4: Emerging directions<br/>(Deep GNNs, scalable yet complete, heterogeneous and dynamic graphs)"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | Graph kernels; network embedding via matrix factorization and random walks; handcrafted features | From deterministic graph similarity to learned vector representations | Kernels are computationally expensive and not end-to-end; plain embeddings may ignore features or graph-level tasks |
| Intermediate | RecGNNs: GNN*, GraphESN, GGNN, SSE | Recurrent message passing over nodes until equilibrium or fixed steps | Handles cycles and general graphs, but repeated states and convergence/storage costs limit scale |
| Modern (Paper Focus) | Spectral ConvGNNs (Spectral CNN, ChebNet, GCN, AGCN, DGCN); spatial ConvGNNs (NN4G, DCNN, MPNN, GraphSAGE, GAT, GIN, DiffPool, ClusterGCN); GAEs (DNGR, SDNE, GAE/VGAE, ARVGA, GraphRNN, GraphVAE, MolGAN); STGNNs | Stacked graph convolution, attention, sampling, pooling, autoencoding, and joint spatial-temporal modeling | Over-smoothing with depth; sampling/clustering loses graph completeness; memory and computation grow with neighbors and temporal horizon |
| Emerging Future Trend | Deeper GNNs, scalable inductive GNNs, heterogeneous GNNs, dynamic GNNs, graph transformers, self-supervised/pretrained GNNs | From static homogeneous graphs to dynamic, multi-type, large-scale, feature-rich relational data | Model depth vs. discriminability; scalability vs. graph integrity; new convolutions for dynamic spatial relations |

## 7. Compare with Baseline
This is a survey, so the table compares the pre-GNN baselines discussed by the authors with the modern GNN families they review. The paper does not run one unified benchmark; it also cautions that published node- and graph-classification numbers are not necessarily rigorous head-to-head comparisons.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| Graph kernels | Classical baseline | Deterministic kernel similarity between pairs of graphs, followed by a kernel method such as an SVM | Well-established for graph classification; gives a principled similarity measure | Pairwise similarity is computationally expensive; mapping is fixed rather than learned; does not provide rich end-to-end node representations |
| Network embedding (matrix factorization, random walks) | Classical baseline | Learn low-dimensional node vectors preserving topology or proximity; apply an external classifier | Simple and efficient for pure topology/embedding tasks | Usually not end-to-end with task supervision; may ignore node features or graph-level tasks |
| Recurrent GNNs (GNN*, GraphESN, GGNN, SSE) | Early modern | Repeatedly exchange neighborhood messages until equilibrium or for fixed recurrent steps | Conceptually clean message passing; handles cyclic, directed, and general graphs in principle | Repeated state updates and stored intermediate states can be expensive; convergence or fixed-step constraints |
| Spectral ConvGNNs (Spectral CNN, ChebNet, GCN, AGCN, DGCN) | Modern | Define graph convolution through the normalized Laplacian eigenspace, Chebyshev approximations, or simplified polynomial filters | Strong graph-signal-processing foundation; GCN gives a simple, efficient first-order neighborhood aggregation | Original spectral filters depend on eigenbasis or a fixed graph; eigen-decomposition is expensive; deeper GCN stacks can over-smooth |
| Spatial ConvGNNs (NN4G, DCNN, PATCHY-SAN, MPNN, GraphSAGE, GAT, GIN, DiffPool, ClusterGCN) | Modern | Propagate and aggregate neighbor information directly in graph space; use sampling, attention, or pooling variants | Efficient, flexible, and often inductive; supports mini-batching, attention weighting, and deep architectures | Sampling or clustering can lose influential neighbors or structural patterns; neighbor explosion and scalability remain challenging |
| Graph autoencoders (DNGR, SDNE, GAE/VGAE, ARVGA, GraphRNN, GraphVAE, MolGAN) | Modern unsupervised | Encode nodes/graphs into latent vectors and reconstruct PPMI/adjacency structure or generate graphs | Learns embeddings and generative distributions without labels; supports link prediction and molecular graph generation | Reconstruction can overfit; graph generation is hard to scale and ensure structural validity; encoder may lose structure |
| Spatial-temporal GNNs (graph convolution + RNN/CNN/attention) | Modern temporal | Combine spatial graph convolutions with recurrent or convolutional temporal modules | Jointly captures spatial dependency and temporal dynamics for traffic, action, and sensor forecasting | High training cost; many models assume relatively fixed spatial structure; dynamic graph relations remain open |

**Baseline Takeaway:** Graph kernels are still reasonable for small graph-classification datasets where a reliable similarity function is available, and classical network embedding is still useful when topology alone dominates. GNNs clearly win when node features, task supervision, and relational structure must be learned jointly, especially for large or inductive graphs. Within GNNs, spectral methods suit fixed undirected graphs with strong signal-processing motivation, spatial methods are generally the practical default for scalability and flexibility, GAEs fit unsupervised embedding or generation, and STGNNs are needed when the graph signal evolves over time.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - Graph data break the grid regularity and independence assumptions behind standard CNNs, RNNs, and autoencoders.
  - The survey's taxonomy contains RecGNNs, ConvGNNs, GAEs, and STGNNs.
  - Message passing / graph convolution aggregates a node's own features with neighbors using permutation-invariant operations.
  - RecGNNs repeatedly update states; ConvGNNs stack layers with separate weights for increasing receptive fields.
  - Spectral ConvGNNs use Laplacian filters; spatial ConvGNNs directly propagate neighborhood information and are generally more efficient and flexible.
  - GNN outputs can be node-, edge-, or graph-level, trained semi-supervised, supervised, or unsupervised.
  - The paper flags model depth/over-smoothing, scalability-integrity trade-offs, heterogeneity, dynamicity, and inconsistent benchmarking as open issues.

- **Essential Terminology:**
  - **Message passing:** Updating a node's hidden state by aggregating transformed information from its neighbors.
  - **Graph convolution:** A neighborhood aggregation operation on a graph, generalizing grid convolution to irregular topology.
  - **Spectral convolution:** Graph convolution defined using filters in the Laplacian eigenbasis or polynomial approximations of that basis.
  - **Spatial convolution:** Graph convolution defined directly through neighbor propagation in graph space.
  - **Graph pooling / readout:** Coarsening nodes and/or summarizing node states into a graph-level representation.
  - **Graph autoencoder (GAE):** An unsupervised encoder–decoder that maps graph data to a latent space and reconstructs structure or a generative distribution.

- **Notable Datasets & Evaluation Metrics:** Citation networks: `Cora`, `Citeseer`, `Pubmed`, `DBLP`; biochemical/molecular graphs: `PPI`, `NCI-1`, `MUTAG`, `D&D`, `PROTEIN`, `PTC`, `QM9`, `Alchemy`; social networks: `Reddit`, `BlogCatalog`; others: `MNIST` as graphs, `METR-LA`, and `NELL`. Node classification typically reports accuracy or F1, while graph classification commonly uses 10-fold cross-validation. The survey warns that inconsistent splits, hyperparameter tuning, and model-selection leakage can make published comparisons unreliable.

## 9. Limitations & Open Challenges
The authors highlight four core directions. **Model depth:** stacking many graph convolutional layers pushes connected nodes' representations toward a single point, so performance can drop sharply after a small number of layers; going deeper is not automatically better. **Scalability trade-off:** sampling and clustering make GNNs tractable on large graphs but sacrifice graph completeness—sampling can miss influential neighbors and clustering can erase distinctive structural patterns. **Heterogeneity:** most GNNs assume homogeneous graphs, while real graphs may have different node/edge types and mixed inputs such as images and text. **Dynamicity:** nodes, edges, and features change over time; new convolutions are needed for dynamic spatial relations, which STGNNs only partly address.

Additional open issues mentioned in the survey include theoretical universal approximation, graph-isomorphism/WL discrimination, permutation equivariance and invariance, graph pooling, latent spatial dependencies, memory-efficient training, and rigorous evaluation standards. Open-source libraries such as PyTorch Geometric and DGL are singled out as useful infrastructure.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **Why can a standard 2D CNN or RNN not be applied directly to an arbitrary graph?**
   <details><summary>Show Answer</summary>CNNs and RNNs assume Euclidean grids or sequences with fixed, ordered neighborhoods and independent instances. Graph nodes are unordered, have variable degrees, and depend on one another through edges, so convolution must be replaced by a **permutation-invariant neighborhood aggregation** (message passing).</details>

2. **What four GNN families does the survey's taxonomy contain, and what is their unifying concept?**
   <details><summary>Show Answer</summary>(1) **Recurrent GNNs (RecGNNs)**, (2) **Convolutional GNNs (ConvGNNs: spectral and spatial)**, (3) **Graph Autoencoders (GAEs)**, and (4) **Spatial-Temporal GNNs (STGNNs)**. Their unifying concept is **information propagation / message passing**: a node's representation is updated from its own features and aggregated neighbor messages.</details>

3. **What are the three prediction levels the survey maps GNN outputs to, with an example task for each?**
   <details><summary>Show Answer</summary>**Node-level** (node classification/regression, e.g., classifying paper topics in Cora), **edge-level** (link prediction or edge classification, e.g., predicting interactions in a social/knowledge graph), and **graph-level** (graph classification, e.g., predicting molecule properties via pooling/readout over MUTAG or PROTEIN graphs).</details>

4. **How is a graph represented as input, and what extra component does a spatial-temporal graph require?**
   <details><summary>Show Answer</summary>An adjacency matrix `A`, a node feature matrix `X`, and optionally an edge feature matrix `Xe`. A spatial-temporal graph additionally has a **sequence of time-varying graph signals** over the fixed or dynamic topology (e.g., traffic speed readings on road sensors over time).</details>

5. **Why does relational structure carry information that isolated feature vectors cannot?**
   <details><summary>Show Answer</summary>A node's class often depends on its neighbors (homophily/citation links), a molecule's property depends on atoms and bonds, and a road sensor's future speed depends on neighboring roads and recent time steps. GNNs learn these relational dependencies end-to-end instead of relying on handcrafted graph features or deterministic kernels.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Name representative datasets in the survey for citation, biochemical/molecular, social, and spatial-temporal settings.**
   <details><summary>Show Answer</summary>**Citation:** Cora, Citeseer, Pubmed, DBLP. **Biochemical/molecular:** PPI, NCI-1, MUTAG, D&D, PROTEIN, PTC, QM9, Alchemy. **Social:** Reddit, BlogCatalog. **Other/ST:** MNIST as graphs, METR-LA traffic sensor graphs, NELL, plus human-joint sequences for STGNNs.</details>

7. **How do semi-supervised, supervised, and unsupervised training settings differ in GNN tasks?**
   <details><summary>Show Answer</summary>**Semi-supervised:** only part of one graph's nodes are labeled (typical node classification on citation networks). **Supervised:** many graphs with graph-level labels (typical graph classification, often with 10-fold cross-validation). **Unsupervised:** network embedding or graph generation via GAE reconstruction or contrastive objectives without task labels.</details>

8. **Why are graph data non-i.i.d., and what consequences does that have for data splitting and evaluation?**
   <details><summary>Show Answer</summary>Nodes are connected by edges, so their features and labels are dependent; random node splits can leak information across train/test through edges. The survey warns that inconsistent splits, hyperparameter tuning, and model-selection leakage make published comparisons unreliable, and calls for rigorous, consistent evaluation protocols.</details>

9. **What scalability and information-loss trade-off arises from sampling and clustering on large graphs?**
   <details><summary>Show Answer</summary>Sampling/clustering (e.g., GraphSAGE-style sampling, ClusterGCN) controls neighbor explosion and memory cost, but sacrifices **graph completeness**: sampling can miss influential neighbors and clustering can erase distinctive structural patterns. The survey lists this scalability-vs-integrity tension as a core open challenge.</details>

10. **What real-world graph properties beyond static homogeneous structure challenge current GNNs?**
    <details><summary>Show Answer</summary>Large-scale dynamicity (nodes, edges, and features change over time), heterogeneity (multiple node/edge types and mixed text/image attributes), over-smoothing in deep stacks, latent spatial dependencies, and memory-efficient training. These motivate scalable inductive GNNs, heterogeneous GNNs, and dynamic GNN convolutions.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **Describe the message-passing step in words and explain why the aggregation function must be permutation-invariant.**
    <details><summary>Show Answer</summary>For each node `v`, gather transformed states/messages from its neighbors, combine them with an order-insensitive operator (sum, mean, max, or attention-weighted sum), and update `v`'s own representation with a learnable transformation and nonlinearity. Because graph nodes have no canonical ordering, the result must not change when neighbor order is permuted.</details>

12. **What distinguishes spectral from spatial ConvGNNs, and how did ChebNet and GCN make spectral convolution practical?**
    <details><summary>Show Answer</summary>**Spectral** convolutions define filters in the normalized graph Laplacian eigenbasis (or its polynomial approximations), with a graph-signal-processing foundation; early versions required expensive eigen-decomposition and a fixed graph. **Spatial** convolutions aggregate directly in graph space. ChebNet approximates spectral filters with Chebyshev polynomials of the Laplacian (localized, avoiding eigen-decomposition), and GCN simplifies this to a first-order localized neighborhood aggregation.</details>

13. **How do RecGNNs differ from ConvGNNs in handling propagation depth and parameters?**
    <details><summary>Show Answer</summary>RecGNNs (GNN*, GraphESN, GGNN, SSE) repeatedly apply **shared recurrent parameters** until a fixed-point equilibrium or a fixed number of steps, storing intermediate states. ConvGNNs stack distinct graph convolutional layers with **separate weights per layer**, so each layer extends the receptive field by one hop and training uses standard backpropagation.</details>

14. **What do graph autoencoders (GAEs) encode and reconstruct, and name three GAE/graph-generation families in the survey?**
    <details><summary>Show Answer</summary>GAEs encode nodes or entire graphs into latent vectors and reconstruct graph structure—typically the adjacency or PPMI matrix—or learn a generative distribution of graphs for unsupervised embeddings/link prediction/generation. Examples: **DNGR, SDNE, GAE/VGAE, ARVGA** (autoencoder embedding), and **GraphRNN, GraphVAE, MolGAN** (graph generation).</details>

15. **Why do graph-level tasks need pooling/readout, and how do STGNNs combine spatial and temporal modeling?**
    <details><summary>Show Answer</summary>Node embeddings vary in number across graphs, so pooling/readout (sum/mean/max or hierarchical pooling such as DiffPool) aggregates node states into a single fixed-size graph vector for classification. STGNNs combine **graph convolutions** for spatial dependency with **RNNs, CNNs, or attention** for temporal dependency, enabling traffic, action, and sensor forecasting.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **How do graph kernels compare with learned GNN representations for graph classification?**
    <details><summary>Show Answer</summary>Graph kernels compute deterministic pairwise similarity between graphs and feed it to a kernel method such as an SVM; they are principled and reasonable on small datasets but computationally expensive (pairwise comparisons), fixed rather than learned, and do not produce rich end-to-end node representations. GNNs learn task-specific representations jointly with features and labels.</details>

17. **What is the role of classical network embedding via matrix factorization and random walks, and what does it miss?**
    <details><summary>Show Answer</summary>These methods learn low-dimensional node vectors preserving topology/proximity for downstream classifiers; they are simple and efficient when structure alone dominates. However, they are usually not end-to-end with task supervision and may ignore rich node features or graph-level tasks.</details>

18. **Why do deep GNN stacks suffer from over-smoothing, and what implications does this have for depth?**
    <details><summary>Show Answer</summary>Each graph convolutional layer mixes a node's representation with its neighbors'. Stacking many layers repeatedly smooths representations of connected nodes toward a common point, erasing discriminative information and causing sharp performance drops. Therefore deeper is not automatically better; model depth and receptive field must be controlled (and relate to the graph-isomorphism/WL discrimination limit).</details>

19. **What trend does the survey trace from RecGNNs to modern spatial ConvGNNs and what practical considerations drive it?**
    <details><summary>Show Answer</summary>Early RecGNNs iterated shared parameters to equilibrium; modern ConvGNNs stack specialized layers using Chebyshev/polynomial filters (ChebNet, GCN), neighbor sampling (GraphSAGE), attention (GAT), and pooling (GIN, DiffPool, ClusterGCN). The shift is toward efficiency, flexibility, inductive generalization, and mini-batching on large graphs, at the cost of sampling/completeness trade-offs.</details>

20. **Which open theoretical and infrastructure issues does the survey highlight for future GNN research?**
    <details><summary>Show Answer</summary>Universal approximation theory, graph-isomorphism/WL-test discrimination power, permutation equivariance/invariance, graph pooling design, latent spatial dependencies, memory-efficient training, rigorous evaluation standards, and support for heterogeneous/dynamic graphs. PyTorch Geometric and DGL are highlighted as useful open-source infrastructure.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] Stacking more graph convolutional layers always improves node classification because each layer expands the receptive field.**
    <details><summary>Show Answer</summary>**False** — the survey explicitly warns that deep GNN stacks cause **over-smoothing**, pushing connected nodes' representations toward a single point so performance can drop sharply after a small number of layers.</details>

22. **[True / False] Spatial ConvGNNs generally offer better scalability and flexibility than original eigenbasis-based spectral ConvGNNs, particularly for inductive settings.**
    <details><summary>Show Answer</summary>**True** — spatial methods propagate directly in graph space and support sampling, mini-batching, and new/unseen nodes, whereas original spectral filters depend on the Laplacian eigenbasis of a fixed graph and expensive eigen-decomposition (later simplified by ChebNet/GCN).</details>

23. **[MCQ] You need to classify papers in a large, evolving citation network where only 5% of nodes are labeled and new papers arrive monthly. Which GNN strategy best fits the survey's taxonomy?**
    - A) Pairwise graph kernels over the whole graph recomputed each month
    - B) Fixed eigen-decomposition Spectral CNN on a static adjacency matrix
    - C) Inductive spatial ConvGNN with neighbor sampling/attention (GraphSAGE/GAT-style), semi-supervised node classification, and periodic retraining for dynamic updates
    - D) A standard 2D CNN over an arbitrary permutation of the adjacency matrix
    <details><summary>Show Answer</summary>**Correct: C** — semi-supervised node classification with an inductive, sampling/attention-based spatial ConvGNN handles partial labels, scale, and newly arriving nodes; the survey flags fixed-graph spectral methods, expensive pairwise kernels, and grid-based CNNs as poor fits for large dynamic irregular graphs (and notes dynamicity as an open challenge requiring periodic graph/convolution updates).</details>

24. **[MCQ] Which pairing of task and GNN output level is correct according to the survey?**
    - A) Link prediction → graph-level readout; node classification → edge-level comparison
    - B) Node classification → node embeddings; link prediction → comparing two node embeddings; graph classification → pooling/readout over node states
    - C) Graph classification → node embeddings only; link prediction → Laplacian eigen-decomposition only
    - D) Node classification → reconstructing the adjacency matrix only
    <details><summary>Show Answer</summary>**Correct: B** — node-level tasks apply a classifier/regressor to node embeddings, edge-level tasks (link prediction) compare two node embeddings, and graph-level tasks pool/read out node states into one graph vector. A and C swap levels; D describes a GAE reconstruction objective rather than node classification.</details>

25. **[Applied Design] Design a GNN system for citywide traffic-speed forecasting from road sensors with irregular topology, noisy/missing readings, and hourly evolution. Ground choices in the survey and name the main risks.**
    <details><summary>Show Answer</summary>Represent sensors as a **graph** (nodes = sensors, edges = road connectivity or learned proximity) with node features = speed/time series and optionally edge features (road type, distance), and form a **sequence of graph signals** over time. Choose an **STGNN** that combines a **GraphCNN** (or graph recurrent model such as DCRNN with bidirectional random walks and an encoder–decoder with scheduled sampling) for spatial propagation with **RNN/LSTM/GRU, ConvLSTM, or temporal attention** for temporal dynamics; add residual/attention blocks (ST-ResNet-style) and fuse external sources (weather, holidays, POIs) where useful. Handle missing/noisy readings via masking/imputation or denoising autoencoder pretraining, and consider an ST weighted graph plus scalable graph RNN for sparsity. Evaluate multi-step prediction with task-appropriate error metrics on held-out time windows, not random node splits, to avoid temporal leakage. Main risks: **over-smoothing** with depth, neighbor explosion/scalability vs. sampling loss, graph-construction quality and dynamic road changes, black-box interpretability (attention only partially helps), and inconsistent benchmark protocols.</details>
