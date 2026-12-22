<div align="center">

  <img src="https://capsule-render.vercel.app/api?type=waving&amp;color=0:0b1120,45:064e3b,100:10b981&amp;height=230&amp;section=header&amp;text=Data%20%26%20Web%20Mining%20Research&amp;fontSize=40&amp;fontColor=ffffff&amp;animation=fadeIn&amp;fontAlignY=36&amp;desc=20%20IEEE%20%26%20ACM%20Papers%20(2020-2024)%20%7C%20PDFs%20%2B%20Deep%20Notes%20%2B%20500%20Self-Check%20Questions&amp;descAlignY=64&amp;descSize=15" width="100%" />

  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&amp;weight=600&amp;size=18&amp;pause=1000&amp;color=34D399&amp;center=true&amp;vCenter=true&amp;width=960&amp;lines=20+Curated+IEEE+%26+ACM+Research+Papers+(2020-2024);Subject+%E2%86%92+Data+Quality+%E2%86%92+Pattern+%E2%86%92+Method+%E2%86%92+Trends+%E2%86%92+Baselines;Deep+Paper-Grounded+Notes+%2B+500+Collapsible+Self-Check+Answers;Data+Mining+%2B+Web+Mining+%7C+Theory+%E2%86%92+Practice" alt="Animated Typing SVG" />

  <br/>

  <img src="https://img.shields.io/badge/Total%20Papers-20-10b981?style=for-the-badge&amp;logo=semanticscholar&amp;logoColor=white" alt="Total Papers" />
  <img src="https://img.shields.io/badge/Data%20Mining-10%20Papers-065f46?style=for-the-badge&amp;logo=databricks&amp;logoColor=white" alt="Data Mining" />
  <img src="https://img.shields.io/badge/Web%20Mining-10%20Papers-0f766e?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Web Mining" />
  <img src="https://img.shields.io/badge/Self--Check%20Bank-500%20Questions-1d4ed8?style=for-the-badge&amp;logo=checkmarx&amp;logoColor=white" alt="Self-Check Bank" />
  <img src="https://img.shields.io/badge/Publishers-IEEE%20%26%20ACM-b91c1c?style=for-the-badge&amp;logo=ieee&amp;logoColor=white" alt="Publishers" />
  <img src="https://img.shields.io/badge/Years-2020--2024-7c3aed?style=for-the-badge&amp;logo=calendar&amp;logoColor=white" alt="Years" />

  <br/>
  <sub>✨ A structured, fully interconnected study workspace — every PDF has a matching 10-section note and 25 answer-reveal questions.</sub>
</div>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🧭 Navigation

| Section | What You'll Find |
|---|---|
| [🎯 Learning Outcomes](#-learning-outcomes) | 20 track-specific study objectives |
| [🧭 Cross-Paper Trend Show](#-cross-paper-trend-show-20202024) | Interactive 2020–2024 evolution map |
| [🔗 Connected Knowledge Graph](#-connected-knowledge-graph) | How Data Mining and Web Mining papers link together |
| [🗂️ Project Structure](#-project-structure) | Complete 44-file directory tree |
| [📑 Interactive Paper Index](#-interactive-paper-index) | All 20 notes + original PDFs in two tables |
| [🛣️ Study Roadmap](#-study-roadmap) | 3-stage clickable learning path |
| [✅ Verification](#-verification--maintenance) | Integrity check and contribution notes |

> **Status:** ✅ **20/20 complete** — 20 PDFs · 20 ten-section notes · 500 collapsible self-check questions · 0 broken links.

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🎯 Learning Outcomes

A structured study workspace for 20 IEEE/ACM papers (2020–2024), pairing each original PDF with a deep, paper-grounded Markdown note built from the same 10-section template:

`Learning Outcomes → Big Picture → Problem → Data and Quality → Pattern and Method → Trends → Baselines → Key Points → Limitations → 25 Self-Check Questions`

<details>
<summary><b>📘 Data Mining Track — 10 Outcomes</b></summary>

- [ ] Understand utility-oriented pattern mining and why utility breaks support-style pruning assumptions.
- [ ] Explain causal inference foundations, assumptions, and treatment-effect estimation from observational data.
- [ ] Compare graph neural network families for representation learning on non-Euclidean data.
- [ ] Analyze bias/fairness sources and mitigation strategies across the ML lifecycle.
- [ ] Evaluate transfer learning settings, adaptation methods, and negative-transfer risks.
- [ ] Interpret deep learning models for spatio-temporal data and their data-representation choices.
- [ ] Assess federated learning system designs for privacy, heterogeneity, and communication efficiency.
- [ ] Detect graph anomaly patterns and compare classical vs. deep anomaly-detection methods.
- [ ] Reason about deep learning trade-offs on tabular data versus strong tree-based baselines.
- [ ] Understand self-supervised learning paradigms for time-series representation and downstream tasks.

</details>

<details>
<summary><b>🌐 Web Mining Track — 10 Outcomes</b></summary>

- [ ] Explain neural passage retrieval and late-interaction efficiency/effectiveness trade-offs (ColBERT).
- [ ] Map fake-news theories, signals, datasets, and detection methods across content and propagation.
- [ ] Understand heterogeneous graph transformers for web-scale typed nodes/edges.
- [ ] Analyze simplified GCN design for collaborative filtering (LightGCN).
- [ ] Compare deep learning architectures for text classification and representation.
- [ ] Model session-based recommendation from short-term, anonymous behavior sequences.
- [ ] Understand deep NER pipelines, tagging schemes, datasets, and evaluation.
- [ ] Compare GNN-based recommender systems by graph type, propagation, and training objective.
- [ ] Decompose aspect-based sentiment analysis tasks, methods, and challenge settings.
- [ ] Evaluate self-supervised recommendation methods for sparse and noisy interaction data.

</details>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🧭 Cross-Paper Trend Show (2020–2024)

```mermaid
flowchart LR
    A["Classical / Statistical Era<br/>Rule mining, hand-crafted features,<br/>matrix factorization, shallow models"] --> B["Deep Learning Era<br/>CNN/RNN/attention, dense representations,<br/>task-specific neural architectures"]
    B --> C["Graph and Transformer Era<br/>GNN message passing, heterogeneous graphs,<br/>BERT/Transformers, contextual matching"]
    C --> D["Frontier Era (2020–2024)<br/>Self-supervised learning, fairness-aware mining,<br/>federated/privacy-preserving systems, robust adaptation"]

    A -.-> A1["Data Mining: Apriori/FPM, classical causal/stats baselines"]
    A -.-> A2["Web Mining: lexical retrieval, TF-IDF/BoW, CF baselines"]
    D -.-> D1["Data Mining: SSL time series, tabular DL, federated systems"]
    D -.-> D2["Web Mining: LightGCN/SSL RecSys, HGT, neural IR, ABSA"]

    click A1 href "notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md" "Utility-Oriented Pattern Mining"
    click A2 href "notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md" "ColBERT"
    click D1 href "notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md" "SSL for Time Series"
    click D2 href "notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md" "SSL for Recommender Systems"
```

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🔗 Connected Knowledge Graph

The two tracks are designed to be read **together**. Follow these concept bridges to see how a method in one domain answers a related problem in the other:

| Concept Bridge | Data Mining Note(s) | Web Mining Note(s) | Shared Idea |
|---|---|---|---|
| **Graph Representation** | [GNN Survey](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md) · [Graph Anomaly Detection](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md) | [HGT](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md) · [LightGCN](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) · [GNN RecSys](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md) | Message passing from homogeneous → heterogeneous / typed user–item graphs |
| **Self-Supervised Learning** | [SSL Time Series](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md) | [SSL RecSys](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md) | Pretext tasks fight label scarcity and sparse observations |
| **Trust, Fairness and Risk** | [Bias and Fairness](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md) · [Causal Inference](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md) | [Fake News Survey](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md) · [ABSA](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md) | Bias, causal signals, and opinion/propagation evidence in web content |
| **Deep Sequence and Context** | [Spatio-Temporal DL](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md) · [Transfer Learning](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md) | [ColBERT](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md) · [Text Classification](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md) · [Deep NER](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md) | CNN/RNN/attention encoders and contextual representations |
| **Sequential and Sparse Behavior** | [Federated Learning](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md) · [Tabular DL](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md) | [Session-Based RecSys](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md) · [LightGCN](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) | Privacy/structure constraints and strong classical baselines |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🗂️ Project Structure

Every paper follows a **1:1 mirror**: `papers/<track>/<name>.pdf` ↔ `notes/<track>/<name>.md`.

```text
DataMining/
├── .gitignore
├── README.md
├── download.py
├── verify_repo.py
├── notes/
│   ├── 01_Data_Mining/
│   │   ├── 01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md
│   │   ├── 02_2021_ACM_TKDD_Causal_Inference.md
│   │   ├── 03_2021_IEEE_TNNLS_Graph_Neural_Networks.md
│   │   ├── 04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md
│   │   ├── 05_2021_IEEE_Proc_Transfer_Learning.md
│   │   ├── 06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md
│   │   ├── 07_2023_IEEE_TKDE_Federated_Learning_Systems.md
│   │   ├── 08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md
│   │   ├── 09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md
│   │   └── 10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md
│   └── 02_Web_Mining/
│       ├── 01_2020_ACM_SIGIR_ColBERT_Passage_Search.md
│       ├── 02_2020_ACM_CSUR_Survey_of_Fake_News.md
│       ├── 03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md
│       ├── 04_2020_ACM_SIGIR_LightGCN_Recommendation.md
│       ├── 05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md
│       ├── 06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md
│       ├── 07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md
│       ├── 08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md
│       ├── 09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md
│       └── 10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md
└── papers/
    ├── 01_Data_Mining/
    │   ├── 01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.pdf
    │   ├── 02_2021_ACM_TKDD_Causal_Inference.pdf
    │   ├── 03_2021_IEEE_TNNLS_Graph_Neural_Networks.pdf
    │   ├── 04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.pdf
    │   ├── 05_2021_IEEE_Proc_Transfer_Learning.pdf
    │   ├── 06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.pdf
    │   ├── 07_2023_IEEE_TKDE_Federated_Learning_Systems.pdf
    │   ├── 08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.pdf
    │   ├── 09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.pdf
    │   └── 10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.pdf
    └── 02_Web_Mining/
        ├── 01_2020_ACM_SIGIR_ColBERT_Passage_Search.pdf
        ├── 02_2020_ACM_CSUR_Survey_of_Fake_News.pdf
        ├── 03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.pdf
        ├── 04_2020_ACM_SIGIR_LightGCN_Recommendation.pdf
        ├── 05_2021_ACM_CSUR_Deep_Learning_Text_Classification.pdf
        ├── 06_2021_ACM_CSUR_Session_Based_Recommender_Systems.pdf
        ├── 07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.pdf
        ├── 08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.pdf
        ├── 09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.pdf
        └── 10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.pdf
```

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 📑 Interactive Paper Index

### 📘 Data Mining (10 Papers · 250 Questions)

| # | Paper Title | Venue / Year | Subject | Pattern and Method Used | Baseline vs. Modern Shift | Links |
|---|---|---|---|---|---|---|
| 1 | [A Survey of Utility-Oriented Pattern Mining](notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md) | IEEE TKDE 2021 | Utility-oriented pattern mining | High-utility itemsets/rules/sequences; Apriori/tree/projection/utility-list UPM | Frequent support mining → utility-driven mining | [Study Note (25 Qs)](notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md) · [PDF](papers/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.pdf) |
| 2 | [A Survey on Causal Inference](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md) | ACM TKDD 2021 | Causal inference / treatment effects | Potential outcomes; matching/weighting/DR/representation/meta-learners | Correlation/RCT-only thinking → observational causal ML | [Study Note (25 Qs)](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md) · [PDF](papers/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.pdf) |
| 3 | [A Comprehensive Survey on Graph Neural Networks](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md) | IEEE TNNLS 2021 | Graph representation learning | Node/edge/graph patterns; GCN/GAT/GAE/spatial-spectral GNNs | Shallow graph embeddings → deep message passing GNNs | [Study Note (25 Qs)](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md) · [PDF](papers/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.pdf) |
| 4 | [A Survey on Bias and Fairness in Machine Learning](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md) | ACM CSUR 2021 | Fairness in ML | Bias/fairness patterns; pre/in/post-processing and causal/fair representations | Accuracy-only ML → fairness-aware ML auditing/mitigation | [Study Note (25 Qs)](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md) · [PDF](papers/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.pdf) |
| 5 | [A Comprehensive Survey on Transfer Learning](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md) | IEEE Proc. 2021 | Transfer learning / domain adaptation | Domain/task transfer patterns; instance/feature/parameter/adversarial transfer | Isolated supervised learning → cross-domain knowledge transfer | [Study Note (25 Qs)](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md) · [PDF](papers/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.pdf) |
| 6 | [Deep Learning for Spatio-Temporal Data Mining: A Survey](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md) | IEEE TKDE 2022 | Spatio-temporal data mining | ST trajectories/events/rasters; CNN/RNN/GCN/ConvLSTM/attention | Feature-engineered ST models → deep ST representation learning | [Study Note (25 Qs)](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md) · [PDF](papers/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.pdf) |
| 7 | [A Survey on Federated Learning Systems: Vision, Hype and Reality for Data Privacy and Protection](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md) | IEEE TKDE 2023 | Federated learning systems | Distributed/privacy-preserving learning patterns; FL system taxonomy | Centralized data collection → privacy-preserving federated training | [Study Note (25 Qs)](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md) · [PDF](papers/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.pdf) |
| 8 | [A Comprehensive Survey on Graph Anomaly Detection with Deep Learning](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md) | IEEE TKDE 2023 | Graph anomaly detection | Node/edge/subgraph anomalies; deep GNN/AE/GAN/RL detectors | Rule/statistical anomaly detection → deep graph anomaly learning | [Study Note (25 Qs)](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md) · [PDF](papers/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.pdf) |
| 9 | [Deep Neural Networks and Tabular Data: A Survey](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md) | IEEE TNNLS 2024 | Deep learning for tabular data | Tabular feature/interaction patterns; specialized DNNs + transformers | Tree-based tabular baselines → neural tabular architectures | [Study Note (25 Qs)](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md) · [PDF](papers/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.pdf) |
| 10 | [Self-Supervised Learning for Time Series Analysis: Taxonomy, Progress, and Prospects](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md) | IEEE TPAMI 2024 | Time-series SSL | Temporal representation patterns; generative/contrastive/adversarial SSL | Supervised TS models → self-supervised pretraining for TS | [Study Note (25 Qs)](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md) · [PDF](papers/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.pdf) |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

### 🌐 Web Mining (10 Papers · 250 Questions)

| # | Paper Title | Venue / Year | Subject | Pattern and Method Used | Baseline vs. Modern Shift | Links |
|---|---|---|---|---|---|---|
| 1 | [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md) | ACM SIGIR 2020 | Web content / neural IR | Query-passage relevance patterns; late-interaction BERT | BM25/early interaction → contextual late interaction retrieval | [Study Note (25 Qs)](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md) · [PDF](papers/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.pdf) |
| 2 | [A Survey of Fake News: Fundamental Theories, Detection Methods, and Opportunities](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md) | ACM CSUR 2020 | Web content trust mining | Fake-news content/propagation patterns; theory-driven detection methods | Manual fact-checking cues → multi-modal/propagation-aware detection | [Study Note (25 Qs)](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md) · [PDF](papers/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.pdf) |
| 3 | [Heterogeneous Graph Transformer](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md) | ACM WWW 2020 | Web structure / heterogeneous graphs | Typed graph relation patterns; HGT attention over node/edge types | Homogeneous GNNs → type-aware graph transformers | [Study Note (25 Qs)](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md) · [PDF](papers/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.pdf) |
| 4 | [LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) | ACM SIGIR 2020 | Web usage / recommendation | User-item collaborative signals; simplified neighborhood propagation | Heavy GCN stacks → lightweight CF graph propagation | [Study Note (25 Qs)](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) · [PDF](papers/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.pdf) |
| 5 | [Deep Learning Based Text Classification: A Comprehensive Review](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md) | ACM CSUR 2021 | Web content / text mining | Text category/semantic patterns; CNN/RNN/attention/transformer models | BoW/TF-IDF + linear models → deep text representation learning | [Study Note (25 Qs)](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md) · [PDF](papers/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.pdf) |
| 6 | [A Survey on Session-based Recommender Systems](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md) | ACM CSUR 2021 | Web usage / session mining | Sequential session patterns; Markov/RNN/GNN/attention SBRS | Long-term profile CF → short-term session-aware recommendation | [Study Note (25 Qs)](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md) · [PDF](papers/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.pdf) |
| 7 | [A Survey on Deep Learning for Named Entity Recognition](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md) | IEEE TKDE 2022 | Web content / information extraction | Entity mention/span patterns; BiLSTM-CRF/transformer NER | Feature-engineered NER → deep contextual sequence labeling | [Study Note (25 Qs)](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md) · [PDF](papers/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.pdf) |
| 8 | [Graph Neural Networks in Recommender Systems: A Survey](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md) | ACM CSUR 2022 | Web usage / graph recommendation | User-item-knowledge graph patterns; GNN-based recommendation | Matrix factorization/sequence models → graph-structured recommendation | [Study Note (25 Qs)](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md) · [PDF](papers/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.pdf) |
| 9 | [A Survey on Aspect-Based Sentiment Analysis: Tasks, Methods, and Challenges](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md) | IEEE TKDE 2023 | Web opinion mining | Aspect-opinion-sentiment patterns; ABSA task/method taxonomy | Document sentiment → aspect-level sentiment structure | [Study Note (25 Qs)](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md) · [PDF](papers/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.pdf) |
| 10 | [Self-Supervised Learning for Recommender Systems: A Survey](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md) | IEEE TKDE 2024 | Web usage / recommender systems | Interaction/sequence/graph SSL signals; contrastive/generative/predictive SSR | Sparse supervised RecSys → self-supervised recommendation pretraining | [Study Note (25 Qs)](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md) · [PDF](papers/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.pdf) |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🛣️ Study Roadmap

A progressive 3-stage path through all 20 papers — click any title to open its note.

| Stage | Focus | Papers |
|---|---|---|
| **🟢 Stage 1** | **Foundations and Core Paradigms** — problem formulations and classical-to-modern transitions | [Utility-Oriented Pattern Mining](notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md) · [Causal Inference](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md) · [Bias and Fairness in ML](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md) · [Session-based Recommender Systems](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md) · [Aspect-Based Sentiment Analysis](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md) |
| **🔵 Stage 2** | **Deep Learning, Transformers and Graph Methods** — representation learning and web-scale neural architectures | [Graph Neural Networks](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md) · [Transfer Learning](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md) · [Spatio-Temporal DL](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md) · [Graph Anomaly Detection](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md) · [Heterogeneous Graph Transformer](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md) · [LightGCN](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) |
| **🟣 Stage 3** | **Frontier Privacy, Fairness and Self-Supervised Systems** — modern system and learning-paradigm papers | [Federated Learning Systems](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md) · [Deep Neural Networks and Tabular Data](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md) · [SSL for Time Series](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md) · [ColBERT](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md) · [Fake News Survey](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md) · [Deep Text Classification](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md) · [Deep Learning for NER](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md) · [GNNs in Recommender Systems](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md) · [SSL for Recommender Systems](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md) |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## ✅ Verification / Maintenance

Run the local integrity check before committing updates:

```bash
python verify_repo.py
```

It validates 20 non-empty PDFs, 20 matching notes with all 10 required sections and 25 `<details>` answers each, all relative links in notes and this README, `.gitignore` safety, and large-file warnings.

<div align="center">
  <img src="https://img.shields.io/badge/Status-20%2F20%20Complete-10b981?style=flat-square&amp;logo=checkmarx&amp;logoColor=white" alt="Complete" />
  <img src="https://img.shields.io/badge/Notes-10%20Sections%20Each-065f46?style=flat-square&amp;logo=markdown&amp;logoColor=white" alt="10 Sections" />
  <img src="https://img.shields.io/badge/Questions-500%20Grounded-1d4ed8?style=flat-square&amp;logo=quiz&amp;logoColor=white" alt="500 Questions" />
</div>

<img src="https://capsule-render.vercel.app/api?type=waving&amp;color=0:10b981,50:065f46,100:0b1120&amp;height=130&amp;section=footer&amp;text=Keep%20Mining%20Insights&amp;fontColor=ffffff&amp;fontSize=22&amp;animation=fadeIn" width="100%" />
