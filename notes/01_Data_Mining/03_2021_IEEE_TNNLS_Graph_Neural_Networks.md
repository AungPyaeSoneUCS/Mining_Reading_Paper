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

## 10. Quick Self-Check
1. **Why can a standard 2D CNN not be applied directly to an arbitrary graph?**
   <details><summary>Show Answer</summary>A CNN relies on a regular grid with a fixed, ordered neighborhood for each position. Graph nodes have variable-degree, unordered neighborhoods and irregular topology, so convolution must be replaced by a permutation-invariant neighborhood aggregation.</details>

2. **What is the practical difference between spectral and spatial ConvGNNs, and how does data scale affect the choice?**
   <details><summary>Show Answer</summary>Spectral methods define filters through the graph Laplacian eigenspace and often depend on a fixed graph; ChebNet/GCN simplify this to local polynomial or first-order neighborhood operations. Spatial methods define convolution directly as message passing from neighbors and are generally more scalable, flexible, and suited to inductive settings, though sampling/clustering can lose graph information.</details>

3. **Why does adding more graph convolutional layers eventually hurt performance?**
   <details><summary>Show Answer</summary>Each layer mixes representations of adjacent nodes. After many layers, repeated smoothing makes different nodes' representations converge and lose discriminative information, causing over-smoothing and a sharp performance drop.</details>
