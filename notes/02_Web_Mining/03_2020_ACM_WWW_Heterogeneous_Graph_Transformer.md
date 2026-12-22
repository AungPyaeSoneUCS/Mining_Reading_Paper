# Heterogeneous Graph Transformer

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.pdf)

- **Authors:** Ziniu Hu, Yuxiao Dong, Kuansan Wang, Yizhou Sun
- **Publisher & Venue:** ACM — Proceedings of The Web Conference 2020 (WWW '20), April 20–24, 2020, Taipei, Taiwan
- **Subject:** Web Mining — Heterogeneous Graph Representation Learning, Graph Neural Networks, and Web-Scale Structured Data Modeling
- **Category:** Web Mining
- **Paper Type:** Method Paper
- **Pattern Used / Mined:** Meta relations `⟨τ(s), φ(e), τ(t)⟩` (source node type, edge type, target node type) and the implicit, automatically learned "soft" meta paths that matter for downstream tasks; node- and edge-type-aware attention weights over heterogeneous neighborhoods
- **Primary Method(s) Used:** Heterogeneous Graph Transformer (HGT) with heterogeneous mutual attention, heterogeneous message passing, target-specific aggregation, Relative Temporal Encoding (RTE), and the Heterogeneous Mini-Batch Graph Sampling algorithm (HGSampling) with inductive timestamp assignment

---

## 1. Learning Outcomes
After studying this paper, you will be able to:
- [ ] Define heterogeneous graphs, meta relations, meta paths, and dynamic heterogeneous graphs.
- [ ] Explain why homogeneous GNNs (GCN, GAT) and earlier heterogeneous GNNs (RGCN, HetGNN, HAN) fail to model Web-scale, typed, dynamic graphs.
- [ ] Describe how HGT decomposes attention and message matrices by the meta relation triplet and how RTE and HGSampling handle dynamics and scale.
- [ ] Report the datasets, tasks, metrics, baselines, and gains stated in the paper, and explain the ablation findings.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** Heterogeneous graph representation learning sits in Web mining, graph mining, and graph neural networks. It studies graphs whose nodes and edges belong to multiple types — academic graphs, entity graphs, economic graphs, and IoT networks — with the goal of learning contextualized node representations for downstream tasks such as node classification and link prediction. The paper targets the Open Academic Graph (OAG), a Web-scale heterogeneous academic network with papers, authors, institutions, venues, and fields.

- **Plain-English Intuition:** Real-world Web graphs are not plain "friends-of-friends" networks: a paper links to an author, a venue, and a field, and each of these objects has a different meaning, a different feature distribution, and a different time of appearance. A homogeneous GNN treats every node and edge as if they were the same kind of object with one shared weight matrix, so it blurs these distinctions. HGT keeps a Transformer-style attention mechanism but makes the query, key, message, and output projections depend on the node and edge types present in each edge's meta relation. Like a Transformer reading a sentence, it lets every target node attend over typed neighbors, and stacking layers lets it learn multi-hop "meta paths" implicitly instead of hand-designing them. Time is handled by encoding the relative time gap between connected nodes, and scale is handled by sampling balanced, dense subgraphs around a batch of nodes so training fits on Web-scale graphs.

## 3. What Is the Problem?
- **Core Research Problem:** How can a graph neural network learn node- and edge-type dependent representations on a dynamic, Web-scale heterogeneous graph — without hand-crafted meta paths, and while remaining trainable on hundreds of millions of nodes and billions of edges?
- **Why Traditional / Earlier Approaches Fail:** The paper identifies four issues in existing heterogeneous GNNs. First, meta-path-based paradigms (PathSim, metapath2vec) and meta-path-based GNNs such as HAN require designing meta paths for each graph type, which needs domain knowledge. Second, existing GNNs either assume all node/edge types share the same feature and representation space (GCN, GAT use one weight matrix) or keep separate non-sharing weights for node type or edge type alone (RGCN per edge type, HetGNN per node type); nodes and edges in OAG have different feature distributions (papers have text, institutions have features from affiliated scholars), and rare relations cannot learn accurate relation-specific weights. Third, most ignore the dynamic nature of graphs: publication volume doubles roughly every 12 years, and venues such as KDD or WWW change topics over time. Fourth, their design and implementation cannot handle Web-scale graphs: OAG has hundreds of millions of nodes and billions of edges, and simply applying homogeneous samplers such as GraphSAGE, FastGCN, or LADIES yields mini-batch subgraphs that are severely imbalanced across node and edge types.
- **Why It Matters:** Heterogeneous graphs abstract many complex real systems (academic graphs, Facebook entity graph, LinkedIn economic graph, IoT networks). A model that respects type differences, captures evolution, and scales to Web-sized graphs enables large-scale applications such as predicting a paper's field or venue and disambiguating authors, and makes representation learning practical on the largest public heterogeneous academic dataset.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Three heterogeneous academic graphs derived from the Open Academic Graph (OAG): the full `OAG` (178,663,927 nodes and 2,236,196,802 edges; the abstract rounds this to 179 million nodes and 2 billion edges; 89,606,257 papers, 88,364,081 authors, 615,228 fields, 53,073 venues, 25,288 institutes), plus two domain-specific subgraphs, `CS` (11,732,027 nodes, 107,263,811 edges) and `Med` (51,044,324 nodes, 451,468,375 edges). Papers span 1900–2019. There are five node types — Paper, Author, Field, Venue, Institute — and typed edges P–A, P–F, P–V, A–I, and P–P (citations), plus inverse relation types and a symmetric `Self` self-loop type. Field nodes are organized in a six-level hierarchy (L0–L5); author orders (first, last, others) and venue types (journal, conference, preprint) are differentiated as distinct relation types.

- **Data Representation & Input Format:** A directed heterogeneous graph `G = (V, E, A, R)` with node type mapping `τ(v)` and edge type mapping `ϕ(e)`. Each edge `e = (s, t)` carries a meta relation `⟨τ(s), ϕ(e), τ(t)⟩` and a timestamp `T`; a plain node (e.g., the venue "WWW") can receive multiple timestamps, while an event node (e.g., a paper) has an explicit publication timestamp. Input features are type-specific: paper titles are encoded with a pre-trained XLNet (word representations averaged with attention weights), author features are the average of their papers' representations, and field/venue/institute nodes use `metapath2vec` embeddings. For fair comparison, all baselines get an adaptation layer with different linear projections per node type.

- **How Data Is Used in the Pipeline:** Mini-batches are built by HGSampling, which samples neighbor nodes per node type under a per-type budget and reconstructs the sampled adjacency matrix; target prediction links (e.g., the Paper–Field link used as the label) are removed from the subgraph to avoid data leakage. Temporal split: papers published before 2015 for training, 2015–2016 for validation, and 2016–2019 for testing. Four tasks are evaluated: Paper–Field (L1) and Paper–Field (L2) and Paper–Venue node classification (softmax over paper representations), and Author Disambiguation as link prediction between papers and candidate authors with the same name using a Neural Tensor Network. Every model is trained 5 times and the mean and standard deviation of NDCG and MRR are reported.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** (1) Heterogeneous feature distributions across node and edge types, where a single shared weight or feature space is misleading. (2) Type imbalance and rarity: node/edge counts differ greatly by type, and relations with few occurrences cannot learn accurate relation-specific weights. (3) Missing timestamps for plain nodes that are not tied to a single event. (4) Mini-batch sampling bias: direct use of homogeneous samplers produces subgraphs highly imbalanced in node and edge types and prone to fragmentation. (5) Label leakage from target links and temporal leakage across years.

- **How the Paper Handles Data Quality:** Meta-relation parameterization shares source, edge, and target projections across relation triplets, so frequently and rarely occurring relations share parameters while keeping type-specific representations. HGSampling keeps a separate node budget `B[τ]` per node type to sample a similar number of nodes per type, uses importance sampling proportional to the squared cumulative normalized degree to avoid dominance by high-degree nodes, and keeps sampled subgraphs dense to reduce information loss and sampling variance. Inductive timestamp assignment lets plain nodes inherit the timestamp of linked event nodes during sampling. Time-based train/validation/test splits, removal of the predicted links, type-specific feature extraction with an adaptation layer for baselines, and 5-run mean ± standard deviation reporting further control quality and comparability.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Pattern:** The mined pattern is the meta relation `⟨τ(s), φ(e), τ(t)⟩` and the multi-hop meta-path-like structures that emerge from stacking HGT layers over typed neighborhoods. Attention weights over meta relations reveal which implicit paths (e.g., PVP, PFP, IAP for a paper's representation) matter for each task, and relative temporal encodings capture how venues' positions and relations shift over time (e.g., WWW's nearest conferences in 2000 vs. 2020).

- **Why This Pattern Matters:** In heterogeneous graphs, the meaning of a message depends jointly on who sends it, what kind of edge connects it, and who receives it. Encoding this triplet explicitly (a) avoids the domain-knowledge cost of hand-designing meta paths, (b) allows parameter sharing so rare relations still generalize, and (c) preserves type-specific distribution spaces while still letting different types exchange information. Time gaps encode graph evolution that is otherwise lost when graphs are sliced into separate snapshots.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** HGT has three main components: (1) Heterogeneous Mutual Attention, where each target node is projected into a Query, each source node into a Key using source-type-specific `K-Linear^i_{τ(s)}` and target-type-specific `Q-Linear^i_{τ(t)}`; an edge-type matrix `W^ATT_{φ(e)}` mixes Query and Key, a prior tensor `µ ∈ R^{|A|×|R|×|A|}` scales the attention of each meta relation, and `h` heads are concatenated and softmax-normalized over each target's neighbors; (2) Heterogeneous Message Passing, where source features are projected with `M-Linear^i_{τ(s)}` and multiplied by an edge-type matrix `W^MSG_{φ(e)}`; (3) Target-Specific Aggregation, where attention weights average messages, followed by `A-Linear_{τ(t)}`, a nonlinearity, and a residual connection. Relative Temporal Encoding (RTE) uses a fixed set of sinusoid functions of the relative time gap `ΔT(t, s) = T(t) − T(s)` passed through a tunable linear projection, added to the source representation so it can generalize to unseen and future timestamps. HGSampling provides per-type node budgets, normalized-degree importance sampling, and inductive timestamp assignment for mini-batch training.

- **Why This Method Was Chosen:** HGT is a midpoint between the vanilla Transformer (one set of projections) and per-meta-relation matrices: decomposing matrices into source, edge, and target components maximizes parameter sharing while retaining relation specificity. The paper states this gives competitive modeling capacity with fewer resources — on OAG, HGT uses 8.20M parameters versus 8.80M for RGCN, 8.41M for HetGNN, and 9.45M for HAN. Compared with meta-path GNNs, high-order multi-type neighborhood information is incorporated automatically across layers, and compared with static GNNs, RTE adds temporal dependency without slicing the graph by timestamp. HGSampling is needed because existing homogeneous samplers produce type-imbalanced subgraphs.

- **Step-by-Step How the Paper Solves It:**
  1. **Represent the graph schema.** Define node types (Paper, Author, Field, Venue, Institute), relation types (including field levels, author orders, venue types, inverse relations, and `Self`), and their meta relations.
  2. **Sample a mini-batch subgraph.** HGSampling initializes budgets from output nodes, adds neighbors with normalized degree weights (`Add-In-Budget`), samples `n` nodes per type with probability proportional to the squared cumulative normalized degree for `L` depths, and reconstructs the adjacency matrix; plain nodes inherit timestamps inductively during sampling.
  3. **Compute heterogeneous mutual attention.** Project source/target nodes by type into multi-head Keys and Queries, apply the edge-type matrix `W^ATT_{φ(e)}`, scale by `µ` and the dimension factor, concatenate heads, and softmax over neighbors.
  4. **Pass heterogeneous messages.** Project source nodes by type, apply `W^MSG_{φ(e)}`, and concatenate heads.
  5. **Aggregate target-specifically.** Weight messages by the attention vectors, apply `A-Linear_{τ(t)}` and a residual connection to produce the layer's output.
  6. **Inject relative time.** Add `RTE(ΔT(t, s))` (sinusoid basis plus linear projection) to source representations when timestamps differ.
  7. **Stack layers and attach task heads.** Stack `L` HGT layers for contextualized representations `H^(L)`; use softmax for node classification and a Neural Tensor Network for author-disambiguation link prediction.
  8. **Train and evaluate.** Use AdamW with cosine annealing, 3 layers, hidden size 256, 8 heads, 200 epochs, model selection by lowest validation loss; report NDCG and MRR (mean ± std over 5 runs) and run ablations and case studies.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Homogeneous GNNs<br/>(GCN, GraphSAGE, GAT — one shared weight space)"]
    A --> B["Stage 2: Heterogeneous GNNs<br/>(RGCN per edge type, HetGNN per node type, HAN meta-path attention)"]
    B --> C["Stage 3: HGT for Web-scale dynamic graphs<br/>(meta-relation attention, RTE, HGSampling on 179M nodes / 2B edges)"]
    C --> D["Stage 4: Future directions stated by the paper<br/>(heterogeneous graph generation, pre-training for scarce labels)"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | GCN (neighbor averaging), GraphSAGE, GAT (multi-head additive attention) | Message passing on homogeneous graphs with a single shared projection/feature space | Simple and general, but assumes same feature distribution and treats all node/edge types alike; heterogeneous features must be forced into one space by an adaptation layer |
| Intermediate | RGCN (distinct weight per edge type), HetGNN (different RNNs per node type), HAN (meta-path attention + semantic attention) | Introduce type awareness into GNNs | RGCN/HetGNN use edge type or node type alone so rare relations learn poor weights; HAN depends on hand-designed meta paths and still trails HGT (the best baseline in most cases) |
| Modern (Paper Focus) | HGT with meta-relation parameterization + RTE + HGSampling | Decompose projections into source, edge, and target parts of the meta relation; learn implicit soft meta paths; add relative time encoding; type-balanced subgraph sampling | Better generalization with fewer parameters than heterogeneous baselines (8.20M vs 8.80M/8.41M/9.45M) and 9%–21% reported gains, but requires a defined schema and per-type budgets; a full per-relation weight matrix is infeasible in GPU memory |
| Emerging Future Trend | Heterogeneous graph generation (e.g., predicting new papers and titles) and pre-training HGT for tasks with scarce labels | Move from representation and prediction to generation and transfer with limited supervision | Stated only as future work; no experiments or evidence in the paper |

## 7. Compare with Baseline
The paper compares HGT against two classes of GNN baselines (all implemented in PyTorch Geometric, trained with HGSampling on the large OAG graph) plus ablations of HGT itself. Values below are from Table 2 (mean ± standard deviation over 5 runs) for the full `OAG` graph.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline / Reported Result | Limitations / Trade-offs |
|---|---|---|---|---|
| GCN | Homogeneous baseline | Averages one-hop neighbors, then linear projection and nonlinearity | Simple; OAG Paper–Field (L1): NDCG .508±.141, MRR .556±.136 | Assumes one shared weight/feature space; ignores node and edge types; lowest scores |
| GAT | Homogeneous baseline | Multi-head additive attention with one shared weight matrix `W` | Assigns different importance within a neighborhood; OAG Paper–Field (L1): NDCG .534±.103, MRR .610±.096 | Still assumes source and target share one feature distribution; no edge-type specificity |
| RGCN | Heterogeneous baseline | Keeps a distinct linear projection weight per edge type | Models typed relations; OAG Paper–Field (L1): NDCG .511±.128, MRR .565±.105; 8.80M parameters | Uses edge type alone; rare relations get insufficient training; more parameters than HGT (8.80M vs. 8.20M) |
| HetGNN | Heterogeneous baseline | Different Bi-LSTMs/RNNs per node type for aggregating multi-modal neighbor features | Handles node-type-specific features; OAG Paper–Field (L1): NDCG .543±.084, MRR .616±.076; 8.41M parameters | Uses node type alone; ignores relation/edge-type distinctions and graph dynamics |
| HAN | Heterogeneous baseline | Hierarchical node-level and semantic-level attention over meta-path-defined neighbors | Best baseline for most cases; OAG Paper–Field (L1): NDCG .544±.096, MRR .622±.092; 9.45M parameters; batch time 2.27s | Requires meta-path design; more parameters and slower batches than HGT; paper reports HGT beats HAN on average NDCG by 11% (CS), 10% (Med), 8% (OAG) |
| HGT−RTE−Heter | Ablated proposed model | No meta-relation parameterization and no relative temporal encoding | 3.12M parameters; OAG Paper–Field (L1): NDCG .571±.089, MRR .649±.081 | Removing both components lowers all results; batch time 1.11s |
| HGT+RTE−Heter | Ablated proposed model | Keeps RTE but uses the same weights for all meta relations | 3.88M parameters; paper reports a 4% performance drop versus the full model | Shows heterogeneous weight parameterization is the larger contributor |
| HGT−RTE+Heter | Ablated proposed model | Keeps heterogeneous parameterization but drops RTE | 7.44M parameters; OAG Paper–Field (L1): NDCG .595±.089, MRR .675±.082; paper reports a 2% drop | Without RTE, dynamic/temporal structure is not modeled |
| HGT (HGT+RTE+Heter) | Proposed method | Meta-relation-deduplicated heterogeneous attention and messages, RTE, HGSampling | Best on every task and dataset; OAG Paper–Field (L1): NDCG .615±.084, MRR .702±.081; OAG Paper–Venue: NDCG .355±.062, MRR .247±.061; OAG Author Disambiguation: NDCG .852±.048, MRR .688±.054; 8.20M parameters, 1.50s batch time | Requires schema/meta relations; a unique weight matrix per relation was too large for available GPU memory; 8.20M parameters is still far more than GCN/GAT (1.69M each) and batch time (1.50s) exceeds RGCN, HetGNN, GCN, and GAT |

**Baseline Takeaway:** HGT consistently outperforms both homogeneous GNNs (GCN, GAT) and dedicated heterogeneous GNNs (RGCN, HetGNN, HAN) on all four tasks across CS, Med, and OAG, with the paper summarizing gains of 9%–21% overall, average 20% over the five baselines, and on OAG Paper–Field (L1) relative gains of 15–19% NDCG and 18–21% MRR. It does so with fewer parameters than all heterogeneous baselines and comparable batch time, while ablations show both heterogeneous weight parameterization (4% drop if removed) and RTE (2% drop if removed) matter. The trade-off is that gains come from a more structured, schema-aware design and balanced sampling, not simply from a larger model.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - HGT parameterizes attention and message matrices by the meta relation `⟨τ(s), φ(e), τ(t)⟩`, sharing weights across source, edge, and target components while keeping type-specific projections.
  - It requires only one-hop edges as input; stacking layers lets it learn important meta paths ("soft" meta paths) implicitly — the paper's attention visualization highlights PVP, PFP, and IAP for paper representations.
  - Relative Temporal Encoding encodes the gap `ΔT(t, s)` with sinusoid basis functions plus a tunable linear projection, generalizing to unseen/future timestamps without slicing the graph by time.
  - HGSampling keeps per-type node budgets, samples with squared normalized-degree probabilities, keeps subgraphs dense, and assigns timestamps inductively to plain nodes.
  - On OAG (178,663,927 nodes, 2,236,196,802 edges), CS, and Med, HGT is best on Paper–Field (L1/L2), Paper–Venue, and Author Disambiguation; reported gains are 9%–21% over state-of-the-art GNN baselines.
  - Ablation: removing heterogeneous weight parameterization costs 4% and removing RTE costs 2%; a per-relation weight matrix was too memory-heavy to train.
  - Case study: with timestamps 2000/2010/2020, WWW's nearest conferences shift from SIGMOD, VLDB, NSDI, GLOBECOM, SIGIR (2000) toward KDD, GLOBECOM, SIGIR, WSDM, SIGMOD (2020); NeurIPS in 2020 links to the newer ICLR.

- **Essential Terminology:**
  - **Heterogeneous graph:** A directed graph `G = (V, E, A, R)` with node type mapping `τ(v)` and edge type mapping `ϕ(e)`.
  - **Meta relation:** For edge `e = (s, t)`, the triplet `⟨τ(s), ϕ(e), τ(t)⟩`; a meta path is a sequence of such meta relations.
  - **Dynamic heterogeneous graph:** A heterogeneous graph where each edge has a creation timestamp `T`, and nodes may carry multiple timestamps.
  - **Heterogeneous mutual attention:** Transformer-style attention where Query/Key projections depend on target/source node type, an edge-type matrix `W^ATT_{φ(e)}` mixes them, and a prior tensor `µ` scales each meta relation.
  - **Relative Temporal Encoding (RTE):** Sinusoid functions of `T(t) − T(s)` passed through a linear layer and added to source representations.
  - **HGSampling:** Heterogeneous mini-batch subgraph sampling with per-node-type budgets and normalized-degree importance sampling.
  - **Plain node vs. event node:** A plain node has no fixed timestamp (e.g., a venue/conference); an event node has an explicit timestamp (e.g., a paper) and its timestamp is inherited by linked plain nodes.

- **Notable Datasets & Evaluation Metrics:** `OAG` (178,663,927 nodes, 2,236,196,802 edges; 89.6M papers; 1900–2019), `CS` (11,732,027 nodes, 107,263,811 edges), and `Med` (51,044,324 nodes, 451,468,375 edges). Tasks: Paper–Field (L1), Paper–Field (L2), Paper–Venue, Author Disambiguation. Metrics: `NDCG` and `MRR`, reported as mean ± standard deviation over 5 runs; temporal split before 2015 / 2015–2016 / 2016–2019. Code and dataset: `https://github.com/acbull/pyHGT`.

## 9. Limitations & Open Challenges
The paper does not include a dedicated limitations section; its stated open challenges appear in the conclusion as future work: whether HGT can generate heterogeneous graphs (for example, predicting new papers and their titles) and whether HGT can be pre-trained to benefit tasks with scarce labels. Beyond those, the scope of the evaluation bounds what the paper establishes: experiments cover only academic graphs derived from OAG (OAG, CS, Med) and four tasks (Paper–Field L1/L2, Paper–Venue, Author Disambiguation), with default hyperparameters and no tuning. The temporal case study is a qualitative illustration on 3 of 100 high-citation CS conferences using top-5 Euclidean-nearest venues, not a quantitative dynamic-link benchmark. The ablation isolates only the heterogeneous parameterization and RTE components; the contribution of HGSampling versus other samplers is not separately ablated, and a baseline with a unique weight matrix per relation could not be trained because it exceeded available GPU memory. The model also assumes a defined heterogeneous schema with meta relations, inherits feature dependence on pre-trained XLNet and metapath2vec embeddings, and requires type-specific budgets and timestamp assignment during sampling. Homogeneous baselines still have far fewer parameters (1.69M vs. 8.20M) and faster batches (GCN 0.46s, GAT 0.97s vs. HGT 1.50s), and the paper's relative-gain claims are summary percentages over the reported baselines rather than evidence on graphs outside the academic domain.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **What is a heterogeneous graph, and what is a meta relation?**
   <details><summary>Show Answer</summary>A heterogeneous graph is a directed graph `G = (V, E, A, R)` in which each node `v` has a type `τ(v): V → A` and each edge `e` has a type `ϕ(e): E → R`. For an edge `e = (s, t)` from source `s` to target `t`, the meta relation is the triplet `⟨τ(s), ϕ(e), τ(t)⟩`; a meta path is a sequence of such meta relations.</details>

2. **Why are homogeneous GNNs such as GCN and GAT unsuitable for graphs like OAG?**
   <details><summary>Show Answer</summary>They are designed for homogeneous graphs where all nodes and edges have one type and use a single shared weight/feature space. OAG has five node types and many edge types with different feature distributions (e.g., papers have text features, institutions have features from affiliated scholars; coauthorship differs from citation), so one shared projection blurs type-specific structure and GAT's assumption that source and target share a feature distribution is incorrect.</details>

3. **What four limitations of earlier heterogeneous GNNs does the paper use to motivate HGT?**
   <details><summary>Show Answer</summary>(1) They often require manually designing meta paths for each graph type, needing domain knowledge; (2) they either share one feature/representation space or keep non-sharing weights for node type or edge type alone, missing heterogeneous properties; (3) most ignore the dynamic nature of graphs; (4) their design and implementation do not scale to Web-scale heterogeneous graphs.</details>

4. **What is a dynamic heterogeneous graph as defined in the paper, and how does it differ from a static graph?**
   <details><summary>Show Answer</summary>Each edge `e = (s, t)` is assigned a timestamp `T` when `s` connects to `t`; the edge timestamp is unchanged, and a node can carry multiple timestamps if it builds connections over time (for instance, the venue WWW can be considered at 1994 or 2020 with different topics). A static graph has no such temporal attributes.</details>

5. **Why does the paper argue that OAG is a harder and more realistic testbed than Cora, Citeseer, or Pubmed?**
   <details><summary>Show Answer</summary>OAG contains 178,663,927 nodes and 2,236,196,802 edges spanning 1900–2019, with five node types and rich relation types; the CS and Med subgraphs each have tens of millions of nodes and hundreds of millions of edges — at least an order of magnitude larger than DBLP/Pubmed-style academic datasets and far larger than citation graphs like Cora, Citeseer, and Pubmed that contain only thousands of nodes.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Name the three datasets and the five node types used in the experiments.**
   <details><summary>Show Answer</summary>The datasets are `OAG` (178,663,927 nodes, 2,236,196,802 edges), `CS` (11,732,027 nodes, 107,263,811 edges), and `Med` (51,044,324 nodes, 451,468,375 edges). The node types are Paper, Author, Field, Venue, and Institute. Edge types include P–A, P–F, P–V, A–I, and P–P citations, with field levels L0–L5, author orders, venue types, inverse relations, and a symmetric `Self` relation.</details>

7. **How are input features built for each node type, and how is fairness kept when comparing with homogeneous GNNs?**
   <details><summary>Show Answer</summary>Paper titles are encoded with pre-trained XLNet; word representations are averaged weighted by attention. Author features are the average of their published papers' representations. Field, venue, and institute nodes use `metapath2vec` embeddings. Because homogeneous baselines assume one feature distribution, an adaptation layer with different linear projections per node type is added between input features and every GNN for fair comparison.</details>

8. **What data-quality problems does HGSampling target, and how does it address them?**
   <details><summary>Show Answer</summary>Directly using homogeneous samplers (GraphSAGE, FastGCN, LADIES) on heterogeneous graphs yields mini-batches highly imbalanced in node and edge types, and can lose information or add variance. HGSampling keeps a separate node budget `B[τ]` per node type so a similar number of nodes per type is sampled, uses importance sampling with probability proportional to the squared cumulative normalized degree so high-degree nodes do not dominate, and keeps sampled subgraphs dense to reduce information loss and sampling variance.</details>

9. **How does the paper assign timestamps to nodes that have none, and why is this needed?**
   <details><summary>Show Answer</summary>Nodes are split into event nodes (e.g., a paper with an explicit publication year) and plain nodes (e.g., the WWW conference, held in many years). During `Add-In-Budget`, if a candidate source node has no timestamp, it inductively inherits the timestamp of the target event node it is linked to. This gives plain nodes a time context, such as a conference's research focus in the year of a paper.</details>

10. **How are the training/validation/test splits and evaluation protocol designed to avoid leakage and report reliable results?**
    <details><summary>Show Answer</summary>Papers before 2015 form the training set, 2015–2016 the validation set, and 2016–2019 the test set, so evaluation is on future papers. Links being predicted (such as the Paper–Field link used as the label) are removed from the sampled subgraph to avoid data leakage. All models are trained 5 times and the mean and standard deviation of NDCG and MRR are reported; the checkpoint with the lowest validation loss is selected.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **What "pattern" does HGT mine, and how does it relate to meta paths?**
    <details><summary>Show Answer</summary>HGT mines meta relations `⟨τ(s), φ(e), τ(t)⟩` and attention-weighted multi-hop structures. It takes only one-hop edges as input, but stacking layers lets nodes incorporate high-order neighbors across different types, so the model automatically learns "soft" meta paths important for each task. The paper's visualization shows PVP, PFP, and IAP as the most important meta-relation sequences for a paper's representation in the first layers.</details>

12. **Explain how heterogeneous mutual attention differs from GAT's attention.**
    <details><summary>Show Answer</summary>GAT uses one shared weight matrix `W` and additive attention over neighbors, assuming source and target share a feature distribution. HGT maps the target to a Query with `Q-Linear^i_{τ(t)}` and the source to a Key with `K-Linear^i_{τ(s)}` (projections indexed by node type), multiplies them through an edge-type-specific matrix `W^ATT_{φ(e)}`, scales by a learnable prior tensor `µ` over meta relation triplets and a dimension factor, concatenates `h` heads, and applies softmax over each target's neighbors.</details>

13. **How does HGT compute messages and aggregate them into the target node?**
    <details><summary>Show Answer</summary>For each edge, the source representation is projected with `M-Linear^i_{τ(s)}` and multiplied by edge-type matrix `W^MSG_{φ(e)}`; heads are concatenated. The target's updated vector is the attention-weighted sum of neighbor messages (the softmax makes attention weights sum to one), followed by a target-type-specific linear layer `A-Linear_{τ(t)}` and a residual connection to the previous layer's target representation.</details>

14. **What is Relative Temporal Encoding (RTE), and why use sinusoid functions?**
    <details><summary>Show Answer</summary>RTE computes the time gap `ΔT(t, s) = T(t) − T(s)` and builds a relative temporal encoding using fixed sinusoid functions of this gap passed through a tunable linear projection, which is added to the source node's representation before HGT. The sinusoid basis lets the encoding generalize to unseen times and gaps (including future timestamps) rather than learning an embedding for each discrete gap, and it avoids constructing separate graphs per time slot.</details>

15. **Describe the HGSampling algorithm and how inductive timestamp assignment integrates with it.**
    <details><summary>Show Answer</summary>Starting from output nodes, HGSampling maintains a budget of candidate nodes per node type scored by additive normalized degree. For `L` depth steps, it computes sampling probability proportional to the squared cumulative normalized degree for each node type, samples `n` nodes per type, adds them to the output set, adds their neighbors to the budget, removes sampled nodes, and finally reconstructs the sampled adjacency matrix. While adding a candidate whose neighbor is an event node with a timestamp, a timestamp-less plain node inherits that timestamp (`s.time = t.time`), so time context is assigned during sampling.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **List the seven baselines and ablation variants compared in Table 2.**
    <details><summary>Show Answer</summary>Homogeneous GNNs: GCN and GAT. Heterogeneous GNNs: RGCN, HetGNN, and HAN. Ablation variants of HGT: `HGT−RTE−Heter`, `HGT+RTE−Heter`, `HGT−RTE+Heter`, and the full `HGT+RTE+Heter` (referred to as HGT). `−Heter` means the same weights for all meta relations and `−RTE` means no relative temporal encoding.</details>

17. **What performance gains does the paper claim for HGT over the baselines?**
    <details><summary>Show Answer</summary>The abstract states HGT consistently outperforms state-of-the-art GNN baselines by 9%–21% on various downstream tasks. For OAG Paper–Field (L1), the paper reports relative gains over baselines of 15–19% NDCG and 18–21% MRR. Compared with HAN (best baseline for most cases), average relative NDCG improvements on CS, Med, and OAG are 11%, 10%, and 8%. Overall, HGT outperforms GCN, GAT, RGCN, HetGNN, and HAN by 20% on average for the four tasks on all three datasets.</details>

18. **What does the ablation study show about heterogeneous parameterization and RTE, and what happened with a per-relation weight-matrix baseline?**
    <details><summary>Show Answer</summary>Removing heterogeneous weight parameterization (`HGT+RTE−Heter`) drops performance by 4% compared with the full model, and removing RTE (`HGT−RTE+Heter`) causes a 2% drop. The paper also tried a baseline with a unique weight matrix for each relation, but it had too many parameters to fit in the available GPU memory, suggesting the meta-relation decomposition reaches competitive performance with fewer resources.</details>

19. **Compare HGT's parameter count and batch time with the heterogeneous baselines.**
    <details><summary>Show Answer</summary>HGT has 8.20M parameters and 1.50s batch time, versus RGCN 8.80M/1.24s, HetGNN 8.41M/1.35s, and HAN 9.45M/2.27s. So HGT has fewer parameters than all heterogeneous baselines with comparable batch time (faster than HAN, slower than RGCN and HetGNN). Homogeneous GCN and GAT have 1.69M parameters and 0.46s/0.97s batch times. The ablation variants have 3.12M, 3.88M, and 7.44M parameters.</details>

20. **What do the temporal and attention case studies demonstrate about the learned patterns?**
    <details><summary>Show Answer</summary>For 100 high-citation CS conferences at timestamps 2000, 2010, and 2020, Euclidean distances between learned representations show topics evolving: WWW's top-5 neighbors move from SIGMOD, VLDB, NSDI, GLOBECOM, SIGIR (2000) toward KDD, GLOBECOM, SIGIR, WSDM, SIGMOD (2020); KDD in 2020 relates to NeurIPS, SIGMOD, WWW, AAAI, EMNLP; NeurIPS in 2020 relates to the newer ICLR. The meta-relation attention hierarchy shows HGT automatically emphasizes sequences such as PVP, PFP, and IAP without hand-designed meta paths.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] HGT handles heterogeneous node types by letting every node type share one set of query, key, and message projection weights while keeping only the message-passing step unchanged.**
    <details><summary>Show Answer</summary>**False** — HGT does the opposite: Query/Key and message projections are indexed by node type (`Q-Linear_{τ(t)}`, `K-Linear_{τ(s)}`, `M-Linear_{τ(s)}`), aggregation uses `A-Linear_{τ(t)}`, and edge-type matrices `W^ATT_{φ(e)}` and `W^MSG_{φ(e)}` together with a meta-relation prior `µ` provide relation specificity. This decomposition keeps type-specific representation spaces while sharing parameters across the components of a meta relation.</details>

22. **[True / False] HGT's relative temporal encoding can handle arbitrary time gaps, including gaps not seen during training, because it uses a fixed sinusoid basis with a learnable linear projection.**
    <details><summary>Show Answer</summary>**True** — RTE encodes the gap `ΔT(t, s) = T(t) − T(s)` using fixed sine/cosine functions at multiple frequencies, then applies a tunable linear projection `T-Linear`. Because the basis is fixed and defined for any real-valued gap, the encoding is defined for unseen durations and future timestamps instead of relying on discrete lookup embeddings.</details>

23. **[MCQ] On the full OAG graph for Paper–Field (L1) classification, which model has the highest NDCG in Table 2, and what is its score?**
    - A) GCN with NDCG .508
    - B) HAN with NDCG .544
    - C) HGT (HGT+RTE+Heter) with NDCG .615
    - D) RGCN with NDCG .511
    <details><summary>Show Answer</summary>**Correct: C** — In Table 2 on OAG Paper–Field (L1), GCN scores .508±.141, RGCN .511±.128, GAT .534±.103, HetGNN .543±.084, HAN .544±.096, and full HGT .615±.084. HAN is the strongest baseline but still below HGT, consistent with the paper's claim that HGT outperforms all baselines on every task and dataset.</details>

24. **[MCQ] Why does the paper argue that a unique weight matrix per relation is impractical, and what does HGT use instead?**
    - A) It is too slow to converge; HGT uses only one shared weight matrix like GAT
    - B) It has too many parameters to fit in GPU memory; HGT decomposes matrices into source-node, edge-type, and target-node parts of the meta relation
    - C) It requires meta-path sampling; HGT uses random-walk meta paths
    - D) It cannot handle timestamps; HGT drops temporal information
    <details><summary>Show Answer</summary>**Correct: B** — The paper states a baseline keeping a unique weight matrix for each relation contains too many parameters for their experimental setting's GPU memory. HGT instead parameterizes matrices via the triplet `⟨τ(s), φ(e), τ(t)⟩` with source, edge, and target components, enabling parameter sharing so rare relations generalize and the full model uses 8.20M parameters.</details>

25. **[Applied Design] A digital-library team has a new Web-scale heterogeneous graph with paper, author, venue, and topic nodes, mixed edge types, and publication timestamps, and wants to predict paper topics for future years on limited GPU memory. Outline a grounded HGT-based design, including data preparation, model, training, evaluation, and what to watch out for.**
    <details><summary>Show Answer</summary>Define the node/edge schema and meta relations (including field/topic hierarchy levels, author order, venue type, inverse relations, and `Self`); build type-specific features (e.g., XLNet title embeddings for papers averaged into author features, `metapath2vec` for venue/topic) and remove target links from subgraphs to avoid leakage. Use HGSampling with per-type budgets and normalized-degree importance sampling to build balanced dense mini-batches, and inductive timestamp assignment so nodes without a fixed time inherit the time of linked event nodes. Use HGT with heterogeneous mutual attention, heterogeneous message passing, target-specific aggregation, and RTE on relative time gaps so learned topic patterns can reflect temporal evolution. Split by time (train on earlier papers, validate and test on later papers), train with AdamW and cosine annealing for a few epochs/layers/heads as in the paper, and evaluate ranking quality with NDCG and MRR over multiple runs (mean ± std). Watch out for memory (favor meta-relation parameter sharing over per-relation matrices), unbalanced sampling, and schema/feature quality; for scarce labels consider the paper's future direction of pre-training HGT, and check that the deployment graph lies within the academic-graph setting where the paper validated the method.</details>
