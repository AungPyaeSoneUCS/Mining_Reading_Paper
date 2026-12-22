# Self-Supervised Learning for Time Series Analysis: Taxonomy, Progress, and Prospects

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/01_Data_Mining/10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.pdf)

- **Authors:** Kexin Zhang, Qingsong Wen, Chaoli Zhang, Rongyao Cai, Ming Jin, Yong Liu, James Y. Zhang, Yuxuan Liang, Guansong Pang, Dongjin Song, Shirui Pan
- **Publisher & Venue:** IEEE — IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2024 (arXiv 2023)
- **Subject:** Data Mining — Self-Supervised Representation Learning for Time Series
- **Category:** Data Mining
- **Paper Type:** Survey (with quantitative performance comparisons across tasks)
- **Pattern Used / Mined:** Self-generated supervision from temporal structure—future-window predictability, reconstruction of masked/noisy signals, positive/negative view or prototype agreement, and adversarial realism; learned representations transferred to forecasting, anomaly detection, classification, clustering, imputation, and generation
- **Primary Method(s) Used:** Three-paradigm / ten-subcategory taxonomy: **generative** (autoregressive forecasting, autoencoder reconstruction, diffusion generation), **contrastive** (sampling, prediction, augmentation, prototype, expert-knowledge contrast), and **adversarial** (generation/imputation, auxiliary representation enhancement) with pre-training + fine-tuning

---

## 1. Learning Outcomes
After studying this survey, you will be able to:
- [ ] Explain why self-supervised learning (SSL) reduces dependence on labels and why CV/NLP pretext tasks cannot simply be copied to time series.
- [ ] Distinguish univariate, multivariate, and multiple multivariate time series and the four downstream task families (anomaly detection, forecasting, classification, clustering).
- [ ] Recite the three-paradigm, ten-subcategory taxonomy and match representative methods (THOC, USAD, ImDiffusion, TS-TCC, TS2Vec, TNC, CPC, ShapeNet, ExpCLR, TimeGAN, CRLI) to their subcategory.
- [ ] Explain how positive/negative sample construction, data augmentation, and inductive bias govern SSL quality, including sampling bias and representation bias.
- [ ] Select an SSL family appropriate to a given time-series task and discuss limitations, benchmark datasets, and open research directions.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** The paper fills a gap left by SSL surveys focused on CV/NLP and by time-series surveys focused only on contrastive learning or specific tasks. It reviews prior SSL/time-series surveys, proposes a **three-perspective taxonomy with ten subcategories**, compiles applications, datasets, and quantitative comparisons, and outlines future directions. Resource hub: `https://github.com/qingsongedu/Awesome-SSL4TS`.

- **Plain-English Intuition:** Deep learning extracts hidden temporal patterns well, but labeled time series are expensive to obtain (human activity labeling, industrial fault diagnosis, healthcare). SSL creates its own supervision from the data via **pretext tasks**—predict the future window, reconstruct a masked or corrupted input, generate realistic series, or pull two consistent "views" together while pushing inconsistent ones apart. The resulting encoder is pre-trained once and fine-tuned with few labels on downstream tasks. The crucial catch is that time series are **not images**: seasonality, trend, frequency content, temporal dependency, and informative-subset-of-variables structure mean rotations/crops can destroy the very semantics a model should learn, so augmentations, positive/negative sampling, and inductive biases must be time-series-specific.

## 3. What Is the Problem?
- **Core Research Problem:** How can informative, transferable time-series representations be learned from **unlabeled** data, so that downstream tasks (anomaly detection, forecasting, classification, clustering) achieve strong performance with few labels?
- **Why Traditional / Earlier Approaches Fail:** Supervised deep models need large labeled datasets, which are time-consuming and costly for time series. Directly transferring CV/NLP pretext tasks fails because: (1) time series have **seasonality, trend, and frequency-domain semantics** that image/language pretexts ignore; (2) common image augmentations such as **rotation and crop can break temporal dependency**; (3) most series are multivariate yet useful signal often resides in **only a few dimensions**, making cross-modal pretexts hard to reuse. Classical unlabeled methods (e.g., plain reconstruction) may also lack high-level semantic information.
- **Why It Matters:** Applications include human activity recognition, industrial fault diagnosis, smart building management, healthcare, server/system anomaly detection (PSM, SMD, MSL, SMAP), water treatment (SWaT, WADI), electricity/weather/traffic forecasting, and UCR/UEA classification and clustering.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** **Univariate** `X = (x_0, x_1, ..., x_t)` (one variable indexed by time, usually regular intervals); **multivariate** `X = [X_0, ..., X_p]` (p interrelated variables); **multiple multivariate** `X = {X_0, ..., X_n}` (e.g., weather from different cities). Table 2 catalogs widely used datasets: **anomaly detection** PSM (132,481/87,841, 26 dims, 27.80% anomaly ratio), SMD (708,405/708,405, 38 dims, 4.16%), MSL (58,317/73,729, 55 dims, 10.72%), SMAP (135,183/427,617, 25 dims, 13.13%), SWaT (475,200/449,919, 51 dims, 12.98%), WADI (1,048,571/172,801, 103 dims, 5.99%); **forecasting** ETTh (17,420, 7 dims, 1h), ETTm (69,680, 7 dims, 15min), Wind (10,957, 28), Electricity (26,304, 321), ILI (966, 7), Weather (52,696, 21), Traffic (17,544, 862), Exchange (7,588, 8), Solar (52,560, 137); **classification/clustering** HAR (173,056, 9 dims, 6 classes), UCR 128 archive (1D, variable size M), UEA 30 archive (multivariate, variable size M, dim D).
- **Data Representation & Input Format:** Windows, timestamps, masked series, augmented views, context–target pairs, prototype/cluster assignments, or prior-knowledge-guided pairs (e.g., DTW similarity). Models encode these with RNNs, CNNs/TCNs, Transformers, autoencoders, diffusion models, and GANs into point-wise or instance-wise embeddings consumed by a downstream head.
- **How Data Is Used in the Pipeline:** (1) Define the time-series data level and downstream task; (2) construct a **pretext task** that derives pseudo-supervision from unlabeled series (generate, reconstruct, predict, or contrast); (3) pre-train an encoder with a generative/contrastive/adversarial objective; (4) fine-tune or fit a lightweight classifier/detector/forecaster on a small labeled set; (5) evaluate on task-specific metrics (Precision/Recall/F1 for anomaly detection, MSE/MAE for forecasting, accuracy for classification/clustering).

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** **Label scarcity** (motivating SSL), **non-stationarity** (neighboring windows are not always similar, causing false negative pairs), **anomaly rarity/imbalance** (PSM 27.80% down to SMD 4.16% anomaly ratios; rare extreme points are hard for autoregressive forecasting), **missing/irregular/sparse measurements** (interpolation adds noise and overhead that worsen with sparsity), **noise from augmentation** (jitter/permutation/warping can destroy temporal semantics), **sampling bias** (wrong negative pairs) and **representation bias** (pretext goal differs from downstream goal), and **prior-knowledge reliability** (misleading domain priors bias representations).
- **How the Paper Handles Data Quality:** TNC uses an **augmented Dickey–Fuller (ADF) stationarity test** plus **positive-unlabeled (PU) learning** to weight potentially false negative samples; NCL and supervised contrastive methods inject limited labels to correct pair selection; expert-knowledge contrast (DTW distance, ExpCLR continuous normalized distance, SleepPriorCL sleep priors) guides pair selection; TS2Vec uses random time-step masking; hybrid generative/contrastive and adversarial auxiliary objectives (USAD, AnomalyTrans, DAEMON) amplify normal-vs-anomaly separation; LGnet uses adversarial training to mitigate missing values in forecasting; and Section 7 proposes SSL directly on irregular/sparse series without interpolation.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Patterns:** Temporal dependencies and slow features across multiple steps; seasonality, periodicity, trend, and frequency-domain structure; normal-vs-abnormal predictability and reconstruction behavior; cross-view invariance under label-preserving augmentations; cluster/prototype structure in embedding space; cross-variable correlations in multivariate series; and realistic synthetic or imputed series.

### Which Method(s) Are Used & Why
- **Core Taxonomy (3 paradigms / 10 subcategories):**
  1. **Generative-based** (pretext = generate expected data from a view):
     - *Autoregressive-based forecasting (ARF):* `x̂[t+1:t+K] = f(x[1:t])`, minimized with MSE; RNN-based; examples THOC, GDN, SSTSC; preserves temporal dynamics but can mispredict extremes and accumulate long-horizon error.
     - *Autoencoder-based reconstruction:* `z = E(x)`, `x̃ = D(z)`, `L = ‖x − x̃‖²`; basic (BAE), denoising (DAE), masking (MAE), variational (VAE); examples TimeNet, Autowarp, PT-LSTM-SAE, RANSynCoders, USAD, OmniAnomaly, TARNet, LaST; flexible and robust but weaker at complex temporal dependencies.
     - *Diffusion-based generation:* forward noise-injection Markov chain + learned reverse denoising (DDPM, score matching, score SDE); examples CSDI, TimeGrad, D3VAE, SSSD, ImDiffusion, DiffLoad, DiffSTG; flexible generation/imputation but slow sampling/likelihood estimation and weaker explicit semantics.
  2. **Contrastive-based** (pull positive pairs together, push negatives apart; 5 subcategories by how pairs are formed):
     - *Sampling contrast:* neighboring windows positive, distant windows negative (USRL, TNC with ADF+PU weighting, NCL with supervised attributes).
     - *Prediction contrast:* context `c_t` vs. future `x_{t+k}` via InfoNCE/CPC (CPC, LNT, TRL-CPC, TS-CP2, Skip-CPC, CMLF multi-granularity, TS-TCC/CA-TCC cross-prediction).
     - *Augmentation contrast:* two views of the same sample positive, other batch samples negative (SimCLR-style; TS-TCC weak jitter+scale / strong permutation+jitter, TS2Vec masking, CoST, TF-C, TimeCLR, CLOCS, CLUDA).
     - *Prototype contrast:* contrast samples against cluster centers/prototypes (ShapeNet implicit shapelet cluster triplet, TapNet learnable class prototypes, DVSL virtual sequences, MHCCL hierarchical upward/downward masking).
     - *Expert knowledge contrast:* prior knowledge selects/weights pairs (SSP-TSC DTW-based positive selection, ExpCLR continuous normalized distance pair loss, SleepPriorCL sleep prior).
  3. **Adversarial-based** (GAN generator vs. discriminator minimax):
     - *Generation and imputation:* C-RNN-GAN, TimeGAN (GAN + autoregressive model preserving static and temporal features), TTS-GAN, E2GAN, COSCI-GAN, PSA-GAN, GT-GAN, GRUI, SSGAN.
     - *Auxiliary representation enhancement:* `L = L_base + L_adv` (USAD two autoencoders in adversarial min–max to amplify reconstruction error, AnomalyTrans prior-association vs. series-association KL divergence, DUBCNs retrieval, CRLI clustering, BeatGAN ECG, Activity2vec, AST/ACT forecasting).
- **Why This Taxonomy Was Chosen:** It mirrors the dominant SSL learning paradigms while making the **pretext-task and pair-construction mechanisms** explicit for time series, allowing each method's advantages and limitations to be compared within a common framework (Tables 4 and 5) and mapped to downstream tasks (Table 2, Appendix I).
- **Step-by-Step How the Survey Frames the Pipeline:**
  1. Identify the time-series data level and downstream task (anomaly detection, forecasting, classification, clustering).
  2. Choose an SSL paradigm and pretext task matched to that task: generative forecasting/reconstruction/diffusion, contrastive positive–negative/prediction/augmentation/prototype/prior pairs, or adversarial generation/auxiliary regularization (hybrids often work best).
  3. Design time-series-aware augmentation or sampling (respecting temporal and variable dependencies; avoid CV rotations/crops; use ADF/PU or expert priors to reduce false negatives).
  4. Pre-train the encoder with the self-generated objective (`MSE`, `InfoNCE`, `SimCLR` contrastive loss, reconstruction error, KL association divergence, or GAN minimax).
  5. Fine-tune on the small labeled downstream dataset and evaluate with task-appropriate metrics; use decomposition (seasonality/trend), adversarial regularization, or hybrid SSL where beneficial.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Supervised Deep Time Series & Classical Unlabeled Baselines<br/>Label-hungry RNN/CNN/Transformer, plain reconstruction/autoencoders"] --> B["Stage 2: Generative & Predictive SSL<br/>ARF (THOC, GDN), AE/VAE (USAD, OmniAnomaly), GAN generation (TimeGAN)"]
    B --> C["Stage 3: Contrastive & Adversarial-Enhanced SSL<br/>CPC/TNC, TS-TCC/TS2Vec/CoST, prototype/prior contrast (ShapeNet, ExpCLR), USAD/AnomalyTrans/CRLI"]
    C --> D["Stage 4: Diffusion, Hybrids & Foundations<br/>ImDiffusion/DiffSTG, seasonality-trend decomposition (CoST, MICN), SSL + federated/privacy, large pretrained TS models, rigorous benchmarks"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Baseline | Supervised RNN/CNN/Transformer; basic autoencoder reconstruction | From fully supervised feature engineering to unlabeled representation learning | Simple and flexible, but reconstruction lacks high-level semantics and struggles with complex temporal dependencies |
| Intermediate | ARF forecasting (THOC, GDN), VAE/AE (OmniAnomaly, RANSynCoders), GAN generation (C-RNN-GAN, TimeGAN), CPC/TNC | From generic reconstruction to **temporal prediction** and **positive/negative pair** objectives that preserve slow features and stationarity | Preserves temporal dynamics, but extreme points are hard to forecast, long-horizon error accumulates, and false negative pairs cause sampling bias |
| Modern (Survey Focus) | TS-TCC, TS2Vec, CoST, TF-C, CLOCS, MHCCL, ShapeNet, TapNet, ExpCLR, USAD, AnomalyTrans, CRLI, BeatGAN | From single pretexts to **time-series-aware augmentations**, prototype/prior-guided contrast, and **adversarial auxiliary amplification** across anomaly detection, classification, clustering, forecasting | Strong few-label performance and encoder-only lightweight inference, but augmentation choice has no one-size-fits-all rule; contrastive models suffer sampling bias and representation bias; GANs are unstable |
| Emerging Future Trend | Diffusion generation/imputation (CSDI, ImDiffusion, DiffSTG), hybrid SSL, decomposition + SSL (CoST, MICN), irregular/sparse SSL, federated SSL, large pretrained TS models, robust/adversarial-evaluated benchmarks | From task-specific encoders to **hybrid, structured, privacy-aware, and foundation-scale** pretraining with rigorous evaluation | Better realism and transfer, but diffusion sampling is inefficient, large models lack data/scale, inductive biases require domain knowledge, and adversarial robustness of pretraining is poorly understood |

## 7. Compare with Baseline
This is a survey; the table compares **baseline families and reported cross-method results** (Tables 4, 5, 6, and 8) rather than introducing one new model.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| End-to-end supervised deep model | Classical supervised baseline | Trains task head directly on labeled series | Strong when abundant labeled data exist; no pretext/downstream mismatch | Requires large labeled sets; poor label efficiency and generalization when labels are scarce |
| Generative — autoregressive forecasting (THOC, GDN) | Generative baseline family | Predict future `K` steps from history; MSE loss | Preserves inherent temporal dependencies and dynamic features; natural for anomaly detection and forecasting | Inaccurate on extreme points; error accumulation in long-term forecasting (Table 4) |
| Generative — autoencoder reconstruction (USAD, OmniAnomaly, RANSynCoders, TARNet) | Generative family | Encode–decode reconstruction error as anomaly score or representation | Flexible (BAE/DAE/MAE/VAE); robust low-dimensional representations; USAD amplifies errors via adversarial dual-AE | Difficulty extracting temporal dependencies; struggles with complex series; sensitivity to rare instances (Tables 4–5) |
| Generative — diffusion (CSDI, ImDiffusion, TimeGrad, DiffSTG) | Modern generative family | Forward noise injection + learned reverse denoising | Concise, flexible generation/imputation; integrates with other models; ImDiffusion achieves strong anomaly F1 (e.g., 97.81 on PSM, 94.88 on SMD in Table 6) | Inefficient sampling and likelihood estimation; limited explicit semantic information (Table 4) |
| Contrastive — sampling/prediction (TNC, NCL, CPC, TS-CP2, Skip-CPC) | Contrastive family | Temporal neighborhood or context–future InfoNCE pairs | Captures slow features and local semantics; Skip-CPC reaches 98.55 F1 on PSM and 94.46 on SMD (Table 6) | Non-stationarity creates false negative samples; sampling bias; TS-CP2 is notably weaker (80.35 F1 PSM, 75.38 SMD) |
| Contrastive — augmentation/prototype/prior (TS-TCC, TS2Vec, CoST, ShapeNet, MHCCL, ExpCLR, SSP-TSC) | Modern contrastive family | View consistency, cluster prototypes, DTW/expert priors | Lightweight encoder-only; strong classification/clustering (e.g., SSP-TSC 100.0 on Coffee, 89.1 on Yoga; TS2Vec 99.8 on Wafer in Table 8); prior contrast reduces pair bias | Augmentation uncertainty; needs reliable prior knowledge; instance discrimination yields uniform feature distribution unless clustering constraints are added (Tables 5, 8) |
| Adversarial — generation/imputation & auxiliary enhancement (TimeGAN, USAD, AnomalyTrans, CRLI, BeatGAN) | Adversarial family | GAN minimax for realistic data or `L_base + L_adv` | Strong sample generation and robust/enhanced representations; AnomalyTrans F1 97.89/96.69/94.07 on PSM/SMAP/SWaT (Table 6) | Unstable training, easy collapse; rarely used alone for feature extraction (Table 5) |
| Hybrid SSL strategies (e.g., VGCRN combining ARF+AE; seasonality–trend decomposition in CoST/MICN) | Emerging comparative winner | Combine complementary pretexts or decompose before SSL | Appendix I explicitly notes hybrid mixing of multiple SSL strategies is often a better choice, and SSL pretraining has outperformed end-to-end forecasting models on ETTh/ETTm/Electricity/Weather | Adds design complexity; evaluation frameworks for augmentation and hybrids are not standardized |

**Baseline Takeaway:** Generative and contrastive methods are the preferred choices for anomaly detection; contrastive methods dominate classification and clustering; forecasting benefits from ARF pretraining, seasonality–trend decomposition, and adversarial imputation when values are missing. Across all families, **hybrid strategies** and **time-series-aware pretext/augmentation design** consistently outperform naive transfers of CV/NLP recipes, while augmentation choice, sampling bias, and unstable adversarial training remain decisive failure modes.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - SSL is a subset of unsupervised learning that derives supervision from **pretext tasks** without manual labels, enabling strong downstream performance with small labeled sets via pre-training + fine-tuning.
  - The survey's taxonomy is **3 paradigms × 10 subcategories**: generative (ARF, AE reconstruction, diffusion), contrastive (sampling, prediction, augmentation, prototype, expert knowledge), adversarial (generation/imputation, auxiliary enhancement).
  - Time series require **domain-specific augmentations** and pair construction; rotations/crops can break temporal dependency, and non-stationarity makes naive temporal-neighborhood negatives unreliable.
  - Table 4/5 trade-offs: generative preserves temporal dynamics but lacks high-level semantics and mispredicts extremes; contrastive is lightweight and strong on classification but suffers sampling/augmentation bias; adversarial generates realistic samples and amplifies anomaly scores but trains unstably.
  - Hybrid SSL and decomposition (seasonality/trend) are repeatedly highlighted as effective; Appendix I reports SSL pretraining outperforming end-to-end forecasting models on ETTh, ETTm, Electricity, and Weather.
- **Essential Terminology:**
  - **Pretext task:** self-generated challenge (forecasting, reconstruction, masking, contrastive pair discrimination, GAN game) that yields pseudo-labels for representation learning.
  - **ARF / InfoNCE / SimCLR loss:** autoregressive future forecasting with MSE; contrastive predictive coding density-ratio objective; temperature-scaled multi-view contrastive loss.
  - **Sampling bias / representation bias:** wrong positive–negative pair selection vs. pretext representations misaligned with the downstream task.
  - **Positive-unlabeled (PU) learning / ADF test:** TNC's tools for weighting suspect negatives and locating stationary regions.
  - **Prototype contrast / expert knowledge contrast:** clustering around learned cluster centers vs. using priors such as DTW distance, sleep stages, or continuous normalized distances to construct pairs.
  - **Auxiliary adversarial objective:** `L = L_base + L_adv`, where an adversarial module improves robustness without being required to extract representations on its own.
- **Notable Benchmarks & Resources:** Anomaly detection: `PSM`, `SMD`, `MSL`, `SMAP`, `SWaT`, `WADI` (Precision/Recall/F1; e.g., Dcdetector F1 97.94/96.60/97.02 on PSM/MSL/SMAP, AnomalyTrans 94.07 on SWaT, ImDiffusion 97.81 on PSM). Forecasting: `ETTh`, `ETTm`, `Electricity`, `Weather`, `Wind`, `Traffic`, `Solar`, `ILI`, `Exchange` (MSE/MAE). Classification/clustering: `HAR`, `UCR 128`, `UEA 30` (e.g., 30 selected datasets in Appendix I). Resource list: `https://github.com/qingsongedu/Awesome-SSL4TS`.

## 9. Limitations & Open Challenges
Section 7 outlines seven future directions: (1) **selection and combination of data augmentation**—no one-size-fits-all rule; combinations like permutation+rotation+time warping can beat single transforms, but evaluations disagree (Iwana et al. tested 12 augmentations on 128 UCR datasets with 6 networks), so a principled evaluation framework is needed; (2) **inductive bias for time series SSL**—inject seasonality, periodicity, trend, and frequency-domain priors rather than purely data-driven learning; (3) **SSL for irregular and sparse time series**—avoid interpolation, which adds noise and overhead that worsen with sparsity; (4) **pretraining and large models for time series**—large-scale pretrained TS models remain underexplored compared with LLMs/vision foundation models; (5) **adversarial attacks and robust analysis**—white-box (FGSM, IGSM, C&W, DeepFool) and gray/black-box (UAP, SPSA, random noise) attacks exist mostly for forecasting/classification, and their impact on **SSL pretext tasks is unknown**; (6) **benchmark evaluation for time series SSL**—most papers optimize downstream scores without evaluating SSL properties themselves; (7) **SSL in collaborative systems**—combining time-series SSL with **federated learning** for distributed, privacy-sensitive sensors and control systems. Additional limitations in Tables 4–5 include sensitivity to rare instances, lack of high-level semantics, inefficient diffusion sampling, unstable GAN training, sampling bias, and unreliable expert priors.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **What is self-supervised learning, and how does pre-training + fine-tuning reduce label dependence?**
   <details><summary>Show Answer</summary>SSL is a subset of unsupervised learning that uses **pretext tasks** to derive supervisory signals from unlabeled data itself. An encoder is pre-trained on these self-generated objectives to learn transferable representations, then fine-tuned (or paired with a small head) on a small amount of labeled downstream data, achieving high performance with few labels.</details>

2. **Why can CV/NLP pretext tasks and augmentations not be copied directly to time series?**
   <details><summary>Show Answer</summary>Time series exhibit **seasonality, trend, and frequency-domain semantics** that image/language pretexts ignore; augmentations like **rotation and crop can destroy temporal dependency**; and multivariate series often concentrate useful information in only a few dimensions, so cross-modal recipes from other domains fail.</details>

3. **Define univariate, multivariate, and multiple multivariate time series as in the survey.**
   <details><summary>Show Answer</summary>**Univariate:** `X = (x_0, x_1, …, x_t)`, one variable indexed by time (usually regular intervals). **Multivariate:** `X = [X_0, …, X_p]`, p interrelated variables over time. **Multiple multivariate:** `X = {X_0, …, X_n}`, several sets of multivariate series analyzed independently and relationally (e.g., weather from different cities).</details>

4. **What four downstream time-series application areas organize the survey's datasets, and why are classification and clustering listed together?**
   <details><summary>Show Answer</summary>**Anomaly detection, forecasting, classification, and clustering** (Table 2). Classification and clustering are listed together because their goal is similar: identifying the true category to which a time-series sample belongs (with labels vs. without).</details>

5. **What are the survey's three main contributions?**
   <details><summary>Show Answer</summary>(1) A **new taxonomy** of time-series SSL organized into 3 paradigms and 10 subcategories with frameworks, mathematical expressions, advantages and disadvantages; (2) a **collection of applications and datasets** with data sources and characteristics; (3) **abundant future directions** analyzing causes and possible solutions from applicative and methodological perspectives.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Name the six anomaly-detection datasets in Table 2 with their anomaly ratios, and what do the ratios imply?**
   <details><summary>Show Answer</summary>**PSM** 27.80%, **SMD** 4.16%, **MSL** 10.72%, **SMAP** 13.13%, **SWaT** 12.98%, **WADI** 5.99%. The wide imbalance range (from severe 4.16% to 27.80%) makes rare anomalies hard to learn and shows why unsupervised/self-supervised frameworks with reconstruction or prediction scores dominate this task.</details>

7. **Which forecasting and classification/clustering datasets does the survey highlight, and what are their key characteristics?**
   <details><summary>Show Answer</summary>**Forecasting:** ETTh (17,420, 7 dims, 1h), ETTm (69,680, 7 dims, 15min), Wind (10,957, 28, 1 day), Electricity (26,304, 321, 1h), ILI (966, 7), Weather (52,696, 21, 10min), Traffic (17,544, 862, 1h), Exchange (7,588, 8), Solar (52,560, 137, 10min). **Classification/clustering:** HAR (173,056, 9 dims, 6 classes), UCR 128 archive (univariate, variable size/dimension), UEA 30 archive (multivariate, variable size/dimension).</details>

8. **How does TNC address sampling bias caused by non-stationarity, and how does NCL address it?**
   <details><summary>Show Answer</summary>**TNC** uses the **augmented Dickey–Fuller (ADF) statistical test** to identify stationary regions and **positive-unlabeled (PU) learning** that treats negative samples as unknown and weights them by the probability `w` of being false negatives. **NCL** combines contextual sampling with **supervised signals** (shared predefined attributes imply the same neighborhood) to select positive/negative pairs.</details>

9. **Why can interpolation hurt irregular and sparse time series, and what does the survey propose instead?**
   <details><summary>Show Answer</summary>Interpolation-based models estimate missing values but introduce **undesirable noise and extra overhead** that worsen as sparsity increases. Since labeled irregular/sparse data are also expensive, Section 7.3 proposes building **SSL models directly on irregular and sparse series without interpolation**.</details>

10. **How do expert priors and adversarial objectives improve data quality and anomaly separation?**
    <details><summary>Show Answer</summary>Expert priors (DTW distance in SSP-TSC, continuous normalized distance in ExpCLR, sleep prior in SleepPriorCL) reduce **sampling bias** by selecting correct positive/negative pairs, at the cost of requiring reliable priors. Adversarial auxiliary objectives such as **USAD** (AE1 generator vs. AE2 discriminator amplifying reconstruction error) and **AnomalyTrans** (KL divergence between prior- and series-association) widen the gap between normal and anomalous data, though incorrect priors can bias representations.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **List the survey's three paradigms and ten subcategories of time-series SSL.**
    <details><summary>Show Answer</summary>**Generative (3):** autoregressive-based forecasting, autoencoder-based reconstruction, diffusion-based generation. **Contrastive (5):** sampling contrast, prediction contrast, augmentation contrast, prototype contrast, expert knowledge contrast. **Adversarial (2):** time series generation and imputation, auxiliary representation enhancement.</details>

12. **Write the autoregressive forecasting and autoencoder reconstruction pretext objectives, and name one method for each.**
    <details><summary>Show Answer</summary>**ARF:** `x̂[t+1:t+K] = f(x[1:t])`, loss `L = (1/K) Σ_{k=1..K} (x̂[t+k] − x[t+k])²` (MSE), e.g., THOC or GDN. **Autoencoder:** `z = E(x)`, `x̃ = D(z)`, loss `L = ‖x − x̃‖²`, e.g., TimeNet, Autowarp, USAD, OmniAnomaly; the encoder becomes the downstream feature extractor.</details>

13. **How do the five contrastive subcategories differ in how positive and negative samples are constructed?**
    <details><summary>Show Answer</summary>**Sampling:** nearby windows/timestamps positive, distant ones negative (USRL, TNC, NCL). **Prediction:** context `c_t` with future `x_{t+k}` as positive and proposal-distribution samples as negative under InfoNCE/CPC (CPC, TS-CP2, Skip-CPC, TS-TCC cross-prediction). **Augmentation:** two views of one sample positive, other batch samples negative (TS-TCC weak/strong views, TS2Vec masking). **Prototype:** contrast samples with learned cluster centers (ShapeNet implicit, TapNet/DVSL/MHCCL explicit). **Expert knowledge:** priors such as DTW distance, ExpCLR normalized distance, or sleep prior determine/weight pairs (SSP-TSC, ExpCLR, SleepPriorCL).</details>

14. **What distinguishes adversarial generation/imputation from auxiliary representation enhancement, with representative methods?**
    <details><summary>Show Answer</summary>**Generation/imputation** uses the GAN generator to synthesize realistic complete series or fill missing values (C-RNN-GAN, TimeGAN combining GAN + autoregressive model, TTS-GAN, COSCI-GAN, SSGAN). **Auxiliary enhancement** adds `L_adv` to a base objective (`L = L_base + L_adv`) so the model learns more robust representations; the base model can still work without `L_adv` (USAD dual-AE min–max, AnomalyTrans KL association divergence, CRLI clustering, BeatGAN ECG, Activity2vec).</details>

15. **How should an SSL family be matched to downstream tasks according to the survey?**
    <details><summary>Show Answer</summary>**Anomaly detection:** generative (ARF forecasting because anomalies are unpredictable; AE reconstruction) and contrastive are preferred, with adversarial amplification (USAD, AnomalyTrans, DAEMON) and hybrids (VGCRN). **Forecasting:** ARF pretext models (Informer, Pyraformer, Timesnet), seasonality–trend decomposition (MICN, CoST), and adversarial training for missing values (LGnet). **Classification and clustering:** contrastive methods are most suitable (TS-TCC, TS2Vec, MHCCL), optionally with adversarial regularization (DTCR). Across tasks, **hybrid SSL** is often better than a single strategy.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **What are the main advantages and disadvantages of the three generative submethods (Table 4)?**
    <details><summary>Show Answer</summary>**ARF:** preserves inherent temporal dependencies and dynamic features, but mispredicts extreme points and accumulates error in long-term forecasting. **AE reconstruction:** flexible structures (BAE/DAE/MAE/VAE) and robust low-dimensional representations, but struggles to extract temporal dependencies and handle complex time series. **Diffusion:** concise, flexible workflow integrable with other models, but has difficulty obtaining semantic information and inefficient sampling/likelihood estimation.</details>

17. **Summarize the three-paradigm comparison in Table 5 (characteristics and limitations).**
    <details><summary>Show Answer</summary>**Generative:** learns the original data distribution and compressed representations, but is sensitive to rare instances and lacks high-level semantics. **Contrastive:** strong classification performance and lightweight encoder-only models, but suffers negative-sample sampling bias and augmentation uncertainty. **Adversarial:** useful auxiliary strategy for robust representations and strong sample generation, but training is unstable/easy to collapse and it is rarely used directly for feature extraction.</details>

18. **Cite representative quantitative results from Tables 6 and 8 showing cross-family performance.**
    <details><summary>Show Answer</summary>**Anomaly detection (F1):** ImDiffusion (diffusion) 97.81 on PSM and 94.88 on SMD; Skip-CPC (prediction contrast) 98.55 on PSM and 94.46 on SMD; Dcdetector (augmentation contrast) 97.94 PSM / 96.60 MSL / 97.02 SMAP / 96.33 SWaT; AnomalyTrans (adversarial) 97.89 PSM / 96.69 SMAP / 94.07 SWaT; TS-CP2 weaker at 80.35 PSM / 75.38 SMD. **Classification:** SSP-TSC (expert contrast) 100.0 on Coffee, 89.1 on Yoga; TS2Vec 99.8 on Wafer; ShapeNet 40.0 on AF (UEA) vs. USRL 20.0 and MVTS-Trans 6.7. These show no single family dominates every dataset.</details>

19. **What evolutionary trajectory does the survey trace from supervised deep time-series models to current SSL trends?**
    <details><summary>Show Answer</summary>Label-hungry supervised RNN/CNN/Transformer models → generative SSL (ARF forecasting, AE/VAE reconstruction, GAN generation) → contrastive SSL with time-aware sampling/prediction/augmentation and prototype/prior guidance, plus adversarial auxiliary enhancement → diffusion-based generation/imputation, seasonality–trend decomposition, **hybrid SSL**, and emerging large-scale pretraining, federated/collaborative SSL, and rigorous benchmarks.</details>

20. **Why does the survey argue for hybrid SSL strategies and inductive bias rather than purely data-driven pretexts?**
    <details><summary>Show Answer</summary>Appendix I explicitly notes that mixing multiple SSL strategies is often a better choice because pretexts capture complementary signals (e.g., VGCRN combines forecasting and reconstruction; CoST decomposes seasonality/trend before contrastive learning). Purely data-driven models generalize broadly but need substantial data; injecting **time-series inductive biases** (seasonality, periodicity, trend, frequency domain) reduces data demands and aligns pretext objectives with downstream tasks.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] Rotation and random cropping, two standard image augmentations, are safe default augmentations for time-series contrastive learning.**
    <details><summary>Show Answer</summary>**False** — the survey explicitly warns that rotation and crop may **break temporal dependency** of series data; time-series augmentations must consider both temporal and variable dependencies (e.g., jitter, scaling, permutation, warping, masking), and their combination must be validated per task.</details>

22. **[True / False] In sampling contrast, non-stationarity can turn distant windows into semantically valid positives and nearby windows into false negatives, which motivates ADF-based stationarity testing and PU weighting.**
    <details><summary>Show Answer</summary>**True** — the survey notes that neighboring windows are assumed similar, but non-stationary series violate this assumption, causing sampling bias; TNC addresses it with the ADF test to find stationary regions and PU learning to down-weight probable false negatives.</details>

23. **[MCQ] You must detect rare anomalies in high-dimensional server telemetry (SMD-like, 4.16% anomalies) with almost no anomaly labels and want to amplify normal-vs-abnormal differences. Which combination best matches the survey?**
    - A) Pure supervised classifier trained on the few anomaly labels
    - B) Unsupervised reconstruction/forecasting SSL (e.g., ARF+AE) optionally strengthened with an adversarial auxiliary objective such as USAD or AnomalyTrans, evaluated by Precision/Recall/F1
    - C) Image-style rotation+crop augmentation contrast with InfoNCE
    - D) A GAN trained only to generate new telemetry with no encoder or anomaly score
    <details><summary>Show Answer</summary>**Correct: B** — Section 6.1 reports that most anomaly-detection SSL uses autoregressive forecasting or autoencoder reconstruction because anomalies are unpredictable/hard to reconstruct, and adversarial SSL (USAD, AnomalyTrans, DAEMON) further amplifies normal-vs-anomaly separation; metrics are Precision, Recall, and F1. A lacks labels, C breaks temporal semantics, and D produces no scoring encoder.</details>

24. **[MCQ] Which statement best contrasts prototype contrast with expert-knowledge contrast?**
    - A) Prototype contrast uses learned cluster centers/virtual sequences to shape a cluster-friendly embedding space; expert-knowledge contrast uses priors such as DTW distance or sleep stages to select or weight positive/negative pairs
    - B) Prototype contrast requires ground-truth labels for every sample; expert contrast requires no priors
    - C) Expert-knowledge contrast is a diffusion model; prototype contrast is a GAN
    - D) Both are identical to SimCLR instance discrimination
    <details><summary>Show Answer</summary>**Correct: A** — prototype contrast (ShapeNet, TapNet, DVSL, MHCCL) counters uniform instance-discrimination distributions by contrasting samples with prototypes; expert-knowledge contrast (SSP-TSC DTW, ExpCLR continuous normalized distance, SleepPriorCL) injects domain priors to select/weight pairs, though unreliable priors can bias representations.</details>

25. **[Applied Design] Design an SSL pipeline for a hospital network with irregular, sparse multivariate patient vitals, scarce labels for a rare deterioration event, privacy rules preventing raw data sharing, and a need for both early warning and missing-value imputation. Ground choices in the survey.**
    <details><summary>Show Answer</summary>Represent each patient record as a **multivariate (or multiple multivariate) time series** with irregular timestamps and missing channels. Avoid naive interpolation (noise + overhead that worsen with sparsity) and instead pursue **SSL directly on irregular/sparse series** (Section 7.3), with missingness-aware masking or imputation. Combine complementary pretexts: **autoencoder/masked reconstruction** and **autoregressive forecasting** for normal-pattern modeling plus **diffusion-based imputation** (CSDI/ImDiffusion-style) to fill missing channels, and optionally an **adversarial auxiliary objective** (USAD/AnomalyTrans-style) to amplify deterioration anomaly scores. For representation learning across hospitals, use **contrastive SSL** with time-series-aware augmentations (jitter/scale/masking, no rotation/crop) and **prototype or prior-guided contrast** (clinical similarity/DTW or expert priors, carefully validated) to counter sampling bias from non-stationary vitals; inject **seasonality/periodicity/trend inductive biases** where clinically justified. To respect privacy, train via **federated/collaborative SSL** (Section 7.7) so local encoders learn self-supervised representations without sharing raw records, then **fine-tune** a lightweight early-warning head on the scarce labeled deterioration events. Evaluate with **Precision/Recall/F1** (emphasizing recall for patient safety), imputation error, and robustness checks against adversarial perturbations (Section 7.5), while benchmarking SSL properties rather than only downstream accuracy (Section 7.6). Key risks: unreliable expert priors, sampling/augmentation bias, GAN instability, diffusion sampling cost, rare-event sensitivity, and irregular/sparse data quality.</details>"}
