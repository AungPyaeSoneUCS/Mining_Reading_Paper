<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:065f46,100:10b981&height=210&section=header&text=Data%20%26%20Web%20Mining%20Research&fontSize=38&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=20%20IEEE%20%26%20ACM%20Papers%20(2020-2024)%20%7C%20PDFs%20%2B%20Study%20Notes%20%2B%20Self-Check%20Qs&descAlignY=62&descSize=15" width="100%" />

  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&pause=1000&color=10B981&center=true&vCenter=true&width=920&lines=20+Curated+IEEE+%26+ACM+Research+Papers+(2020-2024);Subject+%E2%86%92+Data+Quality+%E2%86%92+Pattern+%E2%86%92+Method+%E2%86%92+Trends+%E2%86%92+Baselines;Deep+Study+Notes+with+Grounded+Collapsible+Self-Check+Answers;Data+Mining+%2B+Web+Mining+%7C+Theory+to+Practice" alt="Animated Typing SVG" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Total%20Papers-20-10b981?style=for-the-badge&logo=semanticscholar&logoColor=white" alt="Total Papers" />
  <img src="https://img.shields.io/badge/Data%20Mining-10%20Papers-065f46?style=for-the-badge&logo=databricks&logoColor=white" alt="Data Mining" />
  <img src="https://img.shields.io/badge/Web%20Mining-10%20Papers-0f766e?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Web Mining" />
  <img src="https://img.shields.io/badge/Self--Check%20Bank-500%20Questions-1d4ed8?style=for-the-badge&logo=checkmarx&logoColor=white" alt="Self-Check Bank" />
  <img src="https://img.shields.io/badge/Publishers-IEEE%20%26%20ACM-b91c1c?style=for-the-badge&logo=ieee&logoColor=white" alt="Publishers" />
  <img src="https://img.shields.io/badge/Years-2020--2024-7c3aed?style=for-the-badge&logo=calendar&logoColor=white" alt="Years" />
</p>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 📚 Repository Learning Outcomes

A structured study workspace for 20 IEEE/ACM papers (2020–2024), pairing original PDFs with deep, paper-grounded Markdown notes.

### Data Mining Track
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

### Web Mining Track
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

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🧭 Cross-Paper Research Trend Show (2020–2024)

```mermaid
flowchart LR
    A["Classical / Statistical Era<br/>Rule mining, hand-crafted features,<br/>matrix factorization, shallow models"] --> B["Deep Learning Era<br/>CNN/RNN/attention, dense representations,<br/>task-specific neural architectures"]
    B --> C["Graph & Transformer Era<br/>GNN message passing, heterogeneous graphs,<br/>BERT/Transformers, contextual matching"]
    C --> D["Frontier Era (2020–2024)<br/>Self-supervised learning, fairness-aware mining,<br/>federated/privacy-preserving systems, robust adaptation"]

    A -.-> A1["Data Mining: Apriori/FPM, classical causal/stats baselines"]
    A -.-> A2["Web Mining: lexical retrieval, TF-IDF/BoW, CF baselines"]
    D -.-> D1["Data Mining: SSL time series, tabular DL, federated systems"]
    D -.-> D2["Web Mining: LightGCN/SSL RecSys, HGT, neural IR, ABSA"]
```

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🗂️ Complete File Structure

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

> **Status note:** ✅ Complete — all 20 original PDFs and all 20 paper-grounded 10-section study notes are available, with **500 collapsible self-check questions** (25 per note) and zero broken relative links.

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 📑 Interactive Paper Index

### Data Mining (10 Papers)

| # | Paper Title | Subject | Pattern & Method Used | Baseline vs. Modern Shift | Links |
|---|---|---|---|---|---|
| 1 | [A Survey of Utility-Oriented Pattern Mining](notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md) | Utility-oriented pattern mining | High-utility itemsets/rules/sequences; Apriori/tree/projection/utility-list UPM | Frequent support mining → utility-driven mining | [Study Note (25 Qs)](notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md) · [PDF](papers/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.pdf) |
| 2 | [A Survey on Causal Inference](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md) | Causal inference / treatment effects | Potential outcomes; matching/weighting/DR/representation/meta-learners | Correlation/RCT-only thinking → observational causal ML | [Study Note (25 Qs)](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md) · [PDF](papers/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.pdf) |
| 3 | [A Comprehensive Survey on Graph Neural Networks](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md) | Graph representation learning | Node/edge/graph patterns; GCN/GAT/GAE/spatial-spectral GNNs | Shallow graph embeddings → deep message passing GNNs | [Study Note (25 Qs)](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md) · [PDF](papers/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.pdf) |
| 4 | [A Survey on Bias and Fairness in Machine Learning](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md) | Fairness in ML | Bias/fairness patterns; pre/in/post-processing and causal/fair representations | Accuracy-only ML → fairness-aware ML auditing/mitigation | [Study Note (25 Qs)](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md) · [PDF](papers/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.pdf) |
| 5 | [A Comprehensive Survey on Transfer Learning](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md) | Transfer learning / domain adaptation | Domain/task transfer patterns; instance/feature/parameter/adversarial transfer | Isolated supervised learning → cross-domain knowledge transfer | [Study Note (25 Qs)](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md) · [PDF](papers/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.pdf) |
| 6 | [Deep Learning for Spatio-Temporal Data Mining: A Survey](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md) | Spatio-temporal data mining | ST trajectories/events/rasters; CNN/RNN/GCN/ConvLSTM/attention | Feature-engineered ST models → deep ST representation learning | [Study Note (25 Qs)](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md) · [PDF](papers/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.pdf) |
| 7 | [A Survey on Federated Learning Systems: Vision, Hype and Reality for Data Privacy and Protection](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md) | Federated learning systems | Distributed/privacy-preserving learning patterns; FL system taxonomy | Centralized data collection → privacy-preserving federated training | [Study Note (25 Qs)](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md) · [PDF](papers/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.pdf) |
| 8 | [A Comprehensive Survey on Graph Anomaly Detection with Deep Learning](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md) | Graph anomaly detection | Node/edge/subgraph anomalies; deep GNN/AE/GAN/RL detectors | Rule/statistical anomaly detection → deep graph anomaly learning | [Study Note (25 Qs)](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md) · [PDF](papers/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.pdf) |
| 9 | [Deep Neural Networks and Tabular Data: A Survey](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md) | Deep learning for tabular data | Tabular feature/interaction patterns; specialized DNNs + transformers | Tree-based tabular baselines → neural tabular architectures | [Study Note (25 Qs)](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md) · [PDF](papers/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.pdf) |
| 10 | [Self-Supervised Learning for Time Series Analysis: Taxonomy, Progress, and Prospects](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md) | Time-series SSL | Temporal representation patterns; generative/contrastive/adversarial SSL | Supervised TS models → self-supervised pretraining for TS | [Study Note (25 Qs)](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md) · [PDF](papers/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.pdf) |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

### Web Mining (10 Papers)

| # | Paper Title | Subject | Pattern & Method Used | Baseline vs. Modern Shift | Links |
|---|---|---|---|---|---|
| 1 | [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md) | Web content / neural IR | Query-passage relevance patterns; late-interaction BERT | BM25/early interaction → contextual late interaction retrieval | [Study Note (25 Qs)](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md) · [PDF](papers/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.pdf) |
| 2 | [A Survey of Fake News: Fundamental Theories, Detection Methods, and Opportunities](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md) | Web content trust mining | Fake-news content/propagation patterns; theory-driven detection methods | Manual fact-checking cues → multi-modal/propagation-aware detection | [Study Note (25 Qs)](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md) · [PDF](papers/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.pdf) |
| 3 | [Heterogeneous Graph Transformer](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md) | Web structure / heterogeneous graphs | Typed graph relation patterns; HGT attention over node/edge types | Homogeneous GNNs → type-aware graph transformers | [Study Note (25 Qs)](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md) · [PDF](papers/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.pdf) |
| 4 | [LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) | Web usage / recommendation | User-item collaborative signals; simplified neighborhood propagation | Heavy GCN stacks → lightweight CF graph propagation | [Study Note (25 Qs)](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md) · [PDF](papers/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.pdf) |
| 5 | [Deep Learning Based Text Classification: A Comprehensive Review](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md) | Web content / text mining | Text category/semantic patterns; CNN/RNN/attention/transformer models | BoW/TF-IDF + linear models → deep text representation learning | [Study Note (25 Qs)](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md) · [PDF](papers/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.pdf) |
| 6 | [A Survey on Session-based Recommender Systems](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md) | Web usage / session mining | Sequential session patterns; Markov/RNN/GNN/attention SBRS | Long-term profile CF → short-term session-aware recommendation | [Study Note (25 Qs)](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md) · [PDF](papers/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.pdf) |
| 7 | [A Survey on Deep Learning for Named Entity Recognition](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md) | Web content / information extraction | Entity mention/span patterns; BiLSTM-CRF/transformer NER | Feature-engineered NER → deep contextual sequence labeling | [Study Note (25 Qs)](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md) · [PDF](papers/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.pdf) |
| 8 | [Graph Neural Networks in Recommender Systems: A Survey](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md) | Web usage / graph recommendation | User-item-knowledge graph patterns; GNN-based recommendation | Matrix factorization/sequence models → graph-structured recommendation | [Study Note (25 Qs)](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md) · [PDF](papers/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.pdf) |
| 9 | [A Survey on Aspect-Based Sentiment Analysis: Tasks, Methods, and Challenges](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md) | Web opinion mining | Aspect-opinion-sentiment patterns; ABSA task/method taxonomy | Document sentiment → aspect-level sentiment structure | [Study Note (25 Qs)](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md) · [PDF](papers/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.pdf) |
| 10 | [Self-Supervised Learning for Recommender Systems: A Survey](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md) | Web usage / recommender systems | Interaction/sequence/graph SSL signals; contrastive/generative/predictive SSR | Sparse supervised RecSys → self-supervised recommendation pretraining | [Study Note (25 Qs)](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md) · [PDF](papers/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.pdf) |

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## 🛣️ Recommended Study Roadmap

### Stage 1 — Foundations & Core Paradigms
Start with the core problem formulations and classical-to-modern transitions.
- [Utility-Oriented Pattern Mining](notes/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.md)
- [Causal Inference](notes/01_Data_Mining/02_2021_ACM_TKDD_Causal_Inference.md)
- [Bias and Fairness in Machine Learning](notes/01_Data_Mining/04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.md)
- [Session-based Recommender Systems](notes/02_Web_Mining/06_2021_ACM_CSUR_Session_Based_Recommender_Systems.md)
- [Aspect-Based Sentiment Analysis](notes/02_Web_Mining/09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.md)

### Stage 2 — Deep Learning, Transformers & Graph Methods
Move into representation learning and web-scale neural architectures.
- [Graph Neural Networks](notes/01_Data_Mining/03_2021_IEEE_TNNLS_Graph_Neural_Networks.md)
- [Transfer Learning](notes/01_Data_Mining/05_2021_IEEE_Proc_Transfer_Learning.md)
- [Deep Learning for Spatio-Temporal Data Mining](notes/01_Data_Mining/06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.md)
- [Graph Anomaly Detection with Deep Learning](notes/01_Data_Mining/08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.md)
- [Heterogeneous Graph Transformer](notes/02_Web_Mining/03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.md)
- [LightGCN Recommendation](notes/02_Web_Mining/04_2020_ACM_SIGIR_LightGCN_Recommendation.md)

### Stage 3 — Frontier Privacy, Fairness & Self-Supervised Systems
Finish with modern system and learning-paradigm papers.
- [Federated Learning Systems](notes/01_Data_Mining/07_2023_IEEE_TKDE_Federated_Learning_Systems.md)
- [Deep Neural Networks and Tabular Data](notes/01_Data_Mining/09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.md)
- [Self-Supervised Learning for Time Series Analysis](notes/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.md)
- [ColBERT Passage Search](notes/02_Web_Mining/01_2020_ACM_SIGIR_ColBERT_Passage_Search.md)
- [Fake News Survey](notes/02_Web_Mining/02_2020_ACM_CSUR_Survey_of_Fake_News.md)
- [Deep Learning Text Classification](notes/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.md)
- [Deep Learning for NER](notes/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.md)
- [GNNs in Recommender Systems](notes/02_Web_Mining/08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.md)
- [Self-Supervised Learning for Recommender Systems](notes/02_Web_Mining/10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.md)

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" />

## ✅ Verification / Maintenance

Run the local integrity check:

```bash
python verify_repo.py
```

The script checks PDF/note presence, required section headings, Section 10 answer-block counts, relative link resolution, `.gitignore` safety, and large-file warnings.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:10b981,50:065f46,100:0d1117&height=120&section=footer" width="100%" />

