# Deep Learning Based Text Classification: A Comprehensive Review

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/02_Web_Mining/05_2021_ACM_CSUR_Deep_Learning_Text_Classification.pdf)

- **Authors:** Shervin Minaee, Nal Kalchbrenner, Erik Cambria, Narjes Nikzad, Meysam Chenaghlu, Jianfeng Gao
- **Publisher & Venue:** ACM — ACM Computing Surveys (CSUR), 2020/2021
- **Subject:** Web Mining — Deep Learning for Text Classification & Natural Language Understanding
- **Category:** Web Mining
- **Paper Type:** Survey Paper
- **Pattern Used / Mined:** Lexical/n-gram bag patterns, sequential word-dependency patterns, position-invariant local phrase patterns, correlated-word/attention patterns, syntactic/semantic graph patterns, and contextualized language-model representations
- **Primary Method(s) Used:** Taxonomy of >150 deep learning architectures (feed-forward/DAN/fastText, RNN/LSTM/GRU, CNN/DPCNN, capsule networks, attention/hierarchical attention, memory-augmented networks, GNNs, Siamese networks, hybrid models, Transformers & PLMs, autoencoders/adversarial/RL) plus a 5-step model-selection recipe and quantitative benchmark analysis over 16 datasets

---

## 1. Learning Outcomes
After studying this survey, you will be able to:
- [ ] Define text classification and explain how sentiment analysis, news/topic categorization, extractive QA, and NLI are unified as classification or text-pair tasks.
- [ ] Compare the major deep learning architecture families by the linguistic pattern each captures and its computational trade-off.
- [ ] Apply the survey's five-step recipe for choosing, adapting, fine-tuning, and compressing a text classifier.
- [ ] Interpret benchmark tables and evaluation metrics (Accuracy, Precision/Recall/F1, EM, MRR, MAP) across classical, neural, and PLM baselines.
- [ ] Identify the main open challenges: new challenging datasets, commonsense knowledge, interpretability, memory efficiency, and few-/zero-shot learning.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** This CSUR reviews over 150 deep-learning text classification models developed over roughly six years, summarizes more than 40 popular datasets, and provides a quantitative comparison on 16 benchmarks spanning sentiment analysis, news categorization, topic classification, extractive QA, and natural language inference. It sits at the intersection of Web Mining (web text, social media, reviews, news) and NLP representation learning.

- **Plain-English Intuition:** Text classification assigns labels to sentences, queries, paragraphs, or documents. Historically this meant hand-written rules or bag-of-words features with linear classifiers. Deep learning changed the game by *learning* representations: simple feed-forward networks average word vectors (surprisingly strong), RNNs read text in order, CNNs spot key phrases, attention highlights the words that matter, graphs encode parse trees, and Transformers/PLMs (BERT, RoBERTa, XLNet, ALBERT, ELECTRA) pretrain contextual language understanding on huge corpora and then fine-tune on task labels. The survey's practical message: **start from a strong pretrained language model, adapt it to the domain if needed, add a small task-specific head, fine-tune (multi-task if labels are shared), and compress before serving**—because classical non-deep baselines are still meaningful on some datasets, and PLMs are expensive to deploy.

## 3. What Is the Problem?
- **Core Research Problem:** Given the explosion of unstructured web text (web pages, emails, chats, social media, tickets, reviews, Q&A), how can we automatically assign accurate labels across diverse tasks and domains while choosing an architecture that fits label availability, latency, and memory constraints?
- **Why Traditional / Earlier Approaches Fail:** Manual annotation does not scale. Rule-based systems are brittle. Classical machine learning models relying on bag-of-words/TF-IDF and engineered features miss word order, compositionality, long-range semantics, and contextual meaning—though the survey notes simple linear/Bayes baselines remain surprisingly competitive on some benchmarks (e.g., BoW+SVM 87.80 on IMDB, `tf·Δidf` 88.10 on SST-2). Early neural models also have limits: RNNs process sequentially (poor parallelization), CNNs' cost grows with sentence length for long-range relations and pooling loses positional/capsule information, and pure supervised deep models require large in-domain labeled sets.
- **Why It Matters:** Text classification powers sentiment analysis, spam detection, news categorization, user-intent detection, content moderation, extractive QA, and NLI. PLM fine-tuning yields large error reductions (the survey reports ~78% relative classification-error reduction on SST-2 since the first DL sentiment model), but PLM inference cost creates a deployment challenge on edge/latency-constrained systems.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Textual units from web data, emails, chats, social media, tickets, insurance claims, reviews, and customer-service Q&A. The survey organizes **>40 datasets** into five application groups: **sentiment** (Yelp-2/5, IMDB, Movie Review, SST-1/2, MPQA, Amazon-2/5), **news categorization** (AG News, 20 Newsgroups, Sogou News, Reuters-21578/ApteMod/R8/R52/RCV1, Bing News, BBC, Google News), **topic classification** (DBpedia, Ohsumed, EUR-Lex, WOS, PubMed, PubMed 200k RCT, Irony, arXiv), **QA** (SQuAD 1.1/2.0, MS MARCO, TREC-QA, WikiQA, Quora, SWAG), and **NLI/paraphrase** (SNLI, Multi-NLI, SICK, MSRP, STS, RTE, SciTail).
- **Data Representation & Input Format:** For classification, a text is converted into token/word embeddings (word2vec, GloVe) or contextual PLM token vectors, then aggregated by pooling (DAN/fastText), sequential hidden states (RNNs), convolutional feature maps (CNNs), attention-weighted vectors, graph node states (parse trees), or `[CLS]`/pooled contextual representations with a task-specific classification head. For pair tasks (extractive QA, NLI, paraphrase), two text segments are encoded jointly or with matching/interaction layers to output a label or answer span.
- **How Data Is Used in the Pipeline:** Four stages: (1) **pre-training / representation learning** on large unlabeled corpora (word embeddings, autoencoders, or self-supervised PLM objectives such as autoencoding BERT/RoBERTa vs. autoregressive GPT); (2) **domain adaptation** via continual pretraining on in-domain unlabeled text when the target domain diverges from general web text (e.g., biomedicine); (3) **task-specific supervised fine-tuning** of a head or the full PLM on labeled data (with multi-task fine-tuning when related classifiers share signals); (4) **evaluation** on held-out benchmarks using task-appropriate metrics and **compression** (e.g., knowledge distillation) before deployment.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** (1) **Imbalanced classes**—MPQA has 3,311 positive vs. 7,293 negative sentences, motivating Precision/Recall/F1 over accuracy; (2) **Label noise and adversarial/unanswerable examples**—SQuAD 2.0 adds >50,000 adversarially written unanswerable questions and WikiQA includes questions with no correct answer (answer-triggering); (3) **Domain/genre shift**—Multi-NLI's matched vs. mismatched split tests cross-genre generalization, and general-domain PLMs must be adapted to domains such as biomedicine or law (EUR-Lex has 19,314 documents and 3,956 categories); (4) **Scale and multi-label complexity**—Amazon-2 has 3.6M training reviews, DBpedia changes classes across monthly releases, Ohsumed assigns one or more of 23 cardiovascular-disease labels; (5) **Data-source bias in weak labels**—Sogou News derives labels from URL domain names; (6) **Limited in-domain labels** for new domains, motivating few-shot/zero-shot PLM methods.
- **How the Paper Handles Data Quality:** The survey catalogs dataset sizes, label schemes, and split protocols (e.g., IMDB 25k train/25k test, SST-2 6,920/872/1,821, SNLI 550,152/10,000/10,000); advocates Precision/Recall/F1 for imbalanced sets, EM/F1 for SQuAD, and MAP/MRR for WikiQA; recommends domain-adaptive continual pretraining, multi-task fine-tuning, and task-appropriate architecture selection; and highlights the need for new datasets for multi-step reasoning QA, multilingual text, and extremely long documents.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Patterns:** The survey groups models by the *linguistic pattern* they mine:
  - **Bag-of-words / n-gram co-occurrence** (DAN, fastText, doc2vec)—cheap lexical signals and local n-gram order.
  - **Sequential word dependencies and long-range semantics** (RNN/LSTM/GRU, BiLSTM)—word order and compositional structure.
  - **Position-invariant local phrase patterns** (CNN, DCNN dynamic k-max pooling, TextCNN, DPCNN)—key phrases such as "I like" or "endangered species."
  - **Hierarchical/structural patterns** (capsule networks to avoid pooling information loss; GNNs over syntactic/semantic parse trees; hierarchical attention over words and sentences).
  - **Correlated-word / pairwise-matching patterns** (attention, self-attention, Siamese and matching networks for NLI/paraphrase/answer selection).
  - **Contextualized representation patterns** (Transformers and PLMs—autoencoding BERT/RoBERTa vs. autoregressive GPT) trained on massive corpora.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** 11 architecture families: (1) feed-forward/DAN/fastText/doc2vec, (2) RNN-based, (3) CNN-based, (4) capsule networks, (5) attention mechanisms, (6) memory-augmented networks (read/write external memory), (7) GNNs over language graphs, (8) Siamese networks for text matching, (9) hybrid models (e.g., CNN+BiLSTM+attention), (10) Transformers & PLMs, and (11) beyond-supervised methods (autoencoder/skip-thought unsupervised encoders, adversarial training, reinforcement learning). The survey also gives a **5-step practical recipe**: **(1) PLM selection** (autoencoding PLMs such as BERT/RoBERTa often outperform autoregressive GPT), **(2) domain adaptation** (continual pretraining on in-domain text or from-scratch pretraining when unlabeled data is abundant), **(3) task-specific head design** (match head to linguistic structure: feed-forward, RNN, CNN, attention, Siamese, GNN), **(4) task-specific fine-tuning** (freeze PLM + train head when labels are scarce; joint fine-tuning otherwise; multi-task fine-tuning for related classifiers), **(5) model compression** (e.g., knowledge distillation for latency/capacity limits).
- **Why This Method Was Chosen:** The taxonomy is pedagogical and purpose-driven: different tasks and resource budgets favor different inductive biases, so the survey connects each architecture family to the pattern it captures and then converts benchmark evidence into an actionable selection recipe rather than declaring one universal winner.
- **Step-by-Step How the Survey Frames the Pipeline:**
  1. **Formulate the task** as single-text classification or text-pair classification (sentiment, news/topic, extractive QA, NLI).
  2. **Choose and adapt a PLM** (prefer BERT/RoBERTa-class autoencoding PLMs; continually pretrain on in-domain text if domain shift is large).
  3. **Attach a task-specific layer** reflecting the needed linguistic pattern (e.g., CNN for key phrases, attention for correlated words, Siamese for matching, GNN for parse trees).
  4. **Fine-tune** on task labels (joint vs. frozen PLM depending on label volume; multi-task when building several related classifiers).
  5. **Evaluate** with Accuracy/Error Rate, Precision/Recall/F1 (imbalanced sets), EM/F1 (SQuAD), or MAP/MRR (WikiQA), comparing against non-DL baselines.
  6. **Compress** (knowledge distillation / smaller student) to meet production memory and latency constraints.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Classical & Shallow<br/>Rule-based, BoW/TF-IDF + Naive Bayes/SVM, LDA"] --> B["Stage 2: Task-Specific Neural Architectures<br/>word2vec/GloVe + DAN/fastText, RNN/LSTM, CNN, capsules, attention, GNN, hybrids"]
    B --> C["Stage 3: Contextualized Embeddings & PLMs<br/>ELMo, GPT, BERT, RoBERTa, XLNet, ALBERT, ELECTRA + fine-tuning"]
    C --> D["Stage 4: Efficient & Generalizable TC<br/>domain-adaptive pretraining, multi-task/few-/zero-shot, distillation & memory-efficient models, commonsense + interpretability"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | Rule-based, Naive Bayes, LDA, BoW+SVM, `tf·Δidf` | From hand-written rules to sparse statistical features and linear classifiers | Fast, interpretable, low data need, but weak on word order/composition/context |
| Intermediate | DAN, fastText, doc2vec, RNN/LSTM/GRU, Kim CNN, DCNN/DPCNN, capsule nets, hierarchical attention, memory networks, GNN, Siamese, hybrids, autoencoders/adversarial/RL | From sparse features to learned embeddings and architecture-specific linguistic inductive biases | Better compositionality and phrase/sequence modeling, but still needs substantial task labels and sequential RNN training is hard to parallelize |
| Modern (Survey Focus) | ELMo, OpenGPT, BERT, RoBERTa, XLNet, ALBERT, SemBERT, Multi-Task DNN, Transformers | From task-specific training to self-supervised pretraining + task fine-tuning; self-attention enables GPU parallelization | Large gains across all 16 benchmarks (e.g., SST-2 81.8 Naive Bayes → 96.8 XLNet ensemble), but very high compute/memory cost |
| Emerging Future Trend | Continual domain-adaptive pretraining, multi-task/few-/zero-shot PLMs, knowledge distillation/compression, commonsense injection, interpretable models, long-doc/multilingual/multi-step QA datasets | From accuracy-only to efficient, domain-robust, interpretable, and label-frugal classification | Compression trades some accuracy for deployability; interpretability and commonsense reasoning remain under-solved |

## 7. Compare with Baseline
The survey explicitly tabulates non-DL baselines alongside DL models on 16 benchmarks; representative reported numbers are below.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| Naive Bayes / LDA / BoW+SVM / `tf·Δidf` | Classical baselines | Sparse bag-of-words/topic features + linear/probabilistic classifiers | Fast, simple, strong on some tasks: BoW+SVM 87.80 IMDB, `tf·Δidf` 88.10 SST-2, Naive Bayes 81.80 SST-2 | No contextual semantics or word-order compositionality; far behind PLMs on sentiment/QA/NLI |
| Feed-forward embeddings (DAN, fastText, doc2vec) | Early neural baseline | Word/n-gram embedding averaging + MLP | Surprising strength on high-syntactic-variance data; fastText adds n-grams for local order; efficient | Loses word order/structure beyond n-grams; weaker than CNN/RNN/PLM on complex tasks |
| RNN/CNN/Capsule/Attention/GNN/Hybrid models | Deep task-specific family | Sequential states, local convolutions, dynamic k-max pooling, routing/attention, parse-tree graphs | Captures sequence, key phrases, hierarchy, and correlation: e.g., Deep Pyramid CNN 84.46 SST-2, 93.13 AG News, 99.12 DBpedia; ULMFiT 95.40 IMDB, 97.84 Yelp-2; hierarchical attention improved six TC tasks | Requires labeled training data; sequential RNNs limit parallelization; pooling loses information (motivating capsules); domain-specific tuning |
| BERT / RoBERTa / ALBERT / XLNet / ELECTRA | Modern PLM baseline/family | Transformer self-attention + large-scale self-supervised pretraining + fine-tuning | Best reported accuracy across tasks: BERT-large 95.79 IMDB / 94.9 SST-2 / 98.19 Yelp-2 / 71.38 Yelp-5; RoBERTa 96.40 SST-2; XLNet-Large ensemble 96.80 SST-2 / 97.60 Amazon-2 / 72.20 Yelp-5; BERT SQuAD1.1 85.08 EM / 91.83 F1 vs. hand-crafted LR 40.40 / 51.00; BERT WikiQA 0.813 MAP / 0.828 MRR vs. paragraph vector 0.511 / 0.516; RoBERTa 92.6 MNLI Matched vs. biLSTM 67.5 | Huge memory/compute footprint; needs distillation/compression for edge serving; interpretability limited |
| Semi-supervised / multi-task / extra-data models | Practical enhancement family | UDA, Snorkel MeTaL, Multi-Task DNN, TANDA-RoBERTa | Leverage unlabeled/weak labels or related tasks: BERT Finetune+UDA 96.50 SST-2; Multi-Task DNN 95.60 SST-2; TANDA-RoBERTa 0.920 MAP / 0.933 MRR on WikiQA | Extra data/task engineering; still inherits PLM serving cost; SNLI/MNLI gains plateau at high accuracy |

**Baseline Takeaway:** Classical BoW/SVM models remain credible low-cost baselines, and simple feed-forward/fastText models can beat more elaborate order-sensitive models under high syntactic variance. However, on sentiment, QA, and NLI, Transformer PLMs dominate by wide margins—the survey's SQuAD and WikiQA tables attribute the largest performance lifts specifically to BERT. Practical deployment therefore hinges on the recipe's adaptation and compression steps, not just raw benchmark accuracy.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - More than 150 DL models and >40 datasets are unified under five task types and 11 architecture families.
  - Many NLU tasks (extractive QA, NLI) are cast as text classification or text-pair classification.
  - Autoencoding PLMs (BERT, RoBERTa) often outperform autoregressive PLMs (GPT) on classification; Transformer self-attention enables GPU parallelization that RNNs cannot match.
  - Simple architectures (DAN, fastText) can outperform syntactically complex models on high-variance data, and PLM fine-tuning needs far fewer in-domain labels than training from scratch.
  - The 5-step recipe (PLM selection → domain adaptation → task-specific layers → fine-tuning → compression) is the practical core of the survey.
  - DL models brought ~78% relative error reduction on SST-2 compared with early DL sentiment baselines; BERT drove the major jumps on SQuAD and WikiQA.
- **Essential Terminology:**
  - **Text classification (TC):** assigning labels/tags to textual units (sentences, queries, paragraphs, documents).
  - **Feed-forward / DAN / fastText:** bag-of-words (and n-gram) embedding averaging + MLP; fastText adds n-grams for local word order.
  - **Dynamic k-max pooling:** DCNN's pooling selecting the top `k` values dynamically by sentence length and network depth.
  - **Attention / hierarchical attention:** importance-weighted word correlation; hierarchical attention applies separate word-level and sentence-level attention for documents.
  - **Autoencoding vs. autoregressive PLM:** bidirectional context modeling (BERT/RoBERTa) vs. left-to-right next-word prediction (GPT).
  - **Extractive vs. generative QA:** classifying candidate spans as correct (TC) vs. generating answer text on the fly (not covered).
  - **Knowledge distillation / task-agnostic compression:** training a smaller student model to serve PLM-level accuracy under memory/latency budgets.
- **Notable Datasets & Evaluation Metrics:** `IMDB`, `SST-2`, `Yelp-2/5`, `Amazon-2/5`, `AG News`, `20NEWS`, `Sogou News`, `DBpedia`, `Ohsumed`, `SQuAD 1.1/2.0`, `WikiQA`, `SNLI`, `MultiNLI`; metrics = **Accuracy, Error Rate, Precision, Recall, F1** (macro/per-class for multi-class), **Exact Match (EM)** and **F1** (SQuAD), **MAP/MRR** (WikiQA), plus **AUC, False Discovery Rate, False Omission Rate**.

## 9. Limitations & Open Challenges
The survey identifies five main challenges. (1) **New datasets for more challenging tasks**: multi-step reasoning QA, multilingual documents, and extremely long documents remain under-served despite many large standard benchmarks. (2) **Modeling commonsense knowledge**: injecting everyday beliefs/default assumptions into DL models is much less explored than in human reasoning, especially for incomplete information. (3) **Interpretability**: most high-performing DL models are opaque; attention offers partial insight but lacks theoretical explanation of why a model wins on one dataset and fails on another or what minimal architecture suffices. (4) **Memory-efficient models**: modern LMs need substantial training/inference memory, requiring distillation or task-agnostic compression for edge applications. (5) **Few-shot and zero-shot learning**: supervised DL needs many domain labels, so label-frugal adaptation of PLMs is a key opportunity. The survey also notes its architecture categories are pedagogical and overlapping (e.g., Transformers combine feed-forward layers and attention), and that benchmark comparisons are not perfectly uniform because some rows use extra data or ensembles.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **What is text classification, and which five task types does the survey cover?**
   <details><summary>Show Answer</summary>Text classification assigns labels/tags to textual units such as sentences, queries, paragraphs, and documents. The survey covers three typical TC tasks—**sentiment analysis, news categorization, topic analysis**—and two NLU tasks commonly cast as TC: **extractive question answering** (classify candidate spans as correct) and **natural language inference / textual entailment** (entailment, contradiction, neutral), plus paraphrase/text-pair comparison.</details>

2. **Why can extractive QA be treated as a text classification task while generative QA cannot?**
   <details><summary>Show Answer</summary>In extractive QA (e.g., SQuAD), a system classifies each candidate text span in a document as correct or not, which is a classification problem over question–candidate pairs. Generative QA must *generate* answer text on the fly, so it is a text-generation task and is excluded from the survey.</details>

3. **What sources of web/workplace text does the survey list as inputs to text classification?**
   <details><summary>Show Answer</summary>Web data, emails, chats, social media, tickets, insurance claims, user reviews, and questions/answers from customer services, with applications including question answering, spam detection, sentiment analysis, news categorization, user intent classification, and content moderation.</details>

4. **Why does the survey say the "best neural network architecture" has no single answer?**
   <details><summary>Show Answer</summary>It depends on the nature of the task and domain, availability of in-domain labels, latency and capacity constraints, and the linguistic structure to capture; building a classifier remains a trial-and-error process, which is why the paper offers a five-step selection recipe rather than one winning architecture.</details>

5. **What quantitative evidence does the survey give that deep learning transformed text classification?**
   <details><summary>Show Answer</summary>It reviews >150 DL models and >40 datasets and reports quantitative results on 16 benchmarks, including around a **78% relative reduction in classification error on SST-2** since the first DL sentiment model, large SQuAD gains from BERT (EM 40.40 hand-crafted LR → 85.08 BERT on SQuAD1.1), and steady SNLI/MNLI improvement over five years.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Name the major datasets in each of the five categories reviewed in Section 4.**
   <details><summary>Show Answer</summary>**Sentiment:** Yelp-2/5, IMDB, MR, SST-1/2, MPQA, Amazon-2/5. **News:** AG News, 20 Newsgroups, Sogou News, Reuters-21578 (ApteMod/R8/R52/RCV1), Bing/BBC/Google News. **Topic:** DBpedia, Ohsumed, EUR-Lex, WOS, PubMed. **QA:** SQuAD 1.1/2.0, MS MARCO, TREC-QA, WikiQA, Quora, SWAG. **NLI:** SNLI, Multi-NLI, SICK, MSRP, STS, RTE, SciTail.</details>

7. **Why are Precision, Recall, and F1 preferred over Accuracy on imbalanced test sets, and give an imbalanced dataset from the survey.**
   <details><summary>Show Answer</summary>Accuracy can be dominated by the majority class when one label is frequent; Precision `TP/(TP+FP)`, Recall `TP/(TP+FN)`, and their harmonic mean F1 give a more informative picture. **MPQA** is imbalanced with 3,311 positive vs. 7,293 negative sentences; multi-class datasets also report per-class or averaged precision/recall.</details>

8. **How do SQuAD 2.0, WikiQA, and Multi-NLI specifically stress-test model robustness and data quality?**
   <details><summary>Show Answer</summary>**SQuAD 2.0** adds over 50,000 adversarially written *unanswerable* questions that resemble answerable ones (on top of 100,000 SQuAD1.1 questions), testing answerability. **WikiQA** includes questions with no correct answer, enabling answer-triggering evaluation via MAP/MRR. **Multi-NLI** (433k pairs across more genres) includes **matched vs. mismatched** splits to test cross-genre generalization beyond SNLI's 550k sentence pairs.</details>

9. **What data-quality and label-construction quirks exist in Sogou News, DBpedia, and Ohsumed?**
   <details><summary>Show Answer</summary>**Sogou News** labels are inferred from URL domain names (e.g., `sports.sohu.com` → sports), making them weakly/noisily derived. **DBpedia** is published monthly with classes and properties added or removed across releases (popular version: 560k train / 70k test, 14 classes). **Ohsumed** has 7,400 medical abstracts labeled with **one or more** of 23 cardiovascular-disease classes—a multi-label setup.</details>

10. **When and how does the survey recommend domain adaptation, and why?**
    <details><summary>Show Answer</summary>Most PLMs are pretrained on general web text. If the target domain is dramatically different, **continually pre-train** the selected PLM on in-domain data; when abundant unlabeled in-domain text exists (e.g., biomedicine), **pretraining a language model from scratch** may also be a good choice. This improves representation fit before task-specific fine-tuning.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **Match four architecture families to the linguistic pattern each is designed to capture.**
    <details><summary>Show Answer</summary>Feed-forward/DAN/fastText → bag-of-words/n-gram lexical statistics; RNN/LSTM → word order and sequential long-range dependencies; CNN (DCNN/Kim/DPCNN) → position-invariant local patterns such as key phrases; attention → correlated/important words (hierarchical attention also weights sentences); capsule nets → avoids pooling information loss; GNNs → syntactic/semantic parse-tree graphs; Siamese → text-pair matching; Transformers/PLMs → parallel self-attention over contextualized token representations.</details>

12. **Describe the survey's five-step recipe for building a DL text classifier.**
    <details><summary>Show Answer</summary>(1) **PLM selection** (autoencoding BERT/RoBERTa often beat autoregressive GPT); (2) **domain adaptation** (continual in-domain pretraining or from-scratch pretraining if unlabeled data is abundant); (3) **task-specific model design** (add layers matching the task's linguistic structure—feed-forward, RNN, CNN, attention, Siamese, GNN); (4) **task-specific fine-tuning** (train head alone with PLM fixed or joint fine-tuning; multi-task fine-tuning for several similar classifiers); (5) **model compression** (e.g., knowledge distillation to satisfy latency/capacity constraints).</details>

13. **Why do DAN and fastText remain strong despite viewing text as a bag of words, and how does fastText add local order information?**
    <details><summary>Show Answer</summary>DAN averages word embeddings and feeds them to MLPs, outperforming more complex compositional models on datasets with high syntactic variance; fastText adds a **bag of n-grams** as extra features to capture local word order efficiently, achieving results comparable to models that explicitly model word order.</details>

14. **How do Transformers overcome RNN/CNN computational bottlenecks for pretraining?**
    <details><summary>Show Answer</summary>RNNs process text sequentially and CNNs' cost of relating words grows with sequence length. Transformers apply **self-attention** in parallel for every word, computing attention scores between all word pairs simultaneously, enabling much greater GPU parallelization and efficient pretraining of very large language models on large corpora.</details>

15. **Contrast autoencoding vs. autoregressive PLMs and name examples given in the survey.**
    <details><summary>Show Answer</summary>**Autoregressive** PLMs (e.g., OpenGPT, 12-layer Transformer blocks) predict the next word left-to-right (or right-to-left), conditioning each prediction on previous ones. **Autoencoding** PLMs (e.g., BERT, RoBERTa) learn bidirectional contextual representations by predicting masked/corrupted words from context; the survey notes autoencoding PLMs often work better for classification. It also lists XLNet, ALBERT, ELECTRA, and ELMo/ELMo-based baselines.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **How strong are classical non-deep baselines on IMDB and SST-2, and what does that imply for baseline selection?**
    <details><summary>Show Answer</summary>Table 1 reports BoW+SVM **87.80** on IMDB, `tf·Δidf` **88.10** on SST-2, Naive Bayes **81.80** on SST-2, and LDA **67.40** on IMDB. They are cheap, credible baselines—but far below BERT-large (95.79 IMDB, 94.9 SST-2) and XLNet-Large ensemble (96.80 SST-2), so DL is justified when accuracy matters.</details>

17. **Cite reported benchmark numbers showing the PLM jump on sentiment, news/topic, and QA tasks.**
    <details><summary>Show Answer</summary>**Sentiment:** BERT-large 95.79 IMDB / 94.9 SST-2 / 98.19 Yelp-2 / 71.38 Yelp-5; XLNet-Large ensemble 96.80 SST-2 / 97.60 Amazon-2 / 72.20 Yelp-5. **News/topic:** XLNet 95.51 AG News, ULMFiT 94.99 AG News, Deep Pyramid CNN 93.13 AG News / 99.12 DBpedia, XLNet 99.38 DBpedia. **QA:** SQuAD1.1 BERT 85.08 EM / 91.83 F1 vs. hand-crafted features + logistic regression 40.40 / 51.00; WikiQA BERT 0.813 MAP / 0.828 MRR vs. paragraph vector 0.511 / 0.516, and TANDA-RoBERTa 0.920 / 0.933.</details>

18. **What does Table 5 show about NLI progress from feature-based to PLM models?**
    <details><summary>Show Answer</summary>SNLI accuracy rises from 71.6 (unigram features) and 78.2 (lexicalized) to 81.5 (biLSTM encoder), 85.5 (RNN sentence encoder), 88.7 (ESIM+ELMo), 91.9 (SemBERT), and 92.6 (RoBERTa). On MultiNLI (Matched/Mismatched), biLSTM reaches 67.5/67.1, BiLSTM+ELMo+Attn 74.1/74.5, and RoBERTa 90.8/90.2—steady improvement with contextualized/PLM representations.</details>

19. **What research trend does the timeline of DL models (Figure 22) and Section 2 reflect?**
    <details><summary>Show Answer</summary>A progression from word embeddings and simple feed-forward/CNN/RNN architectures (2013–2015) through attention, memory, capsules, GNNs, and hybrid models to contextualized embeddings (ELMo) and large-scale Transformer PLMs (GPT, BERT, RoBERTa, XLNet, ALBERT, ELECTRA), and then toward semi-/unsupervised, multi-task, compressed, and label-frugal adaptation.</details>

20. **Why are techniques like UDA, multi-task DNNs, and Snorkel MeTaL important in the benchmark tables?**
    <details><summary>Show Answer</summary>They show that beyond architecture choice, leveraging unlabeled data (BERT Finetune + UDA: 96.50 SST-2), weak/noisy labels (Snorkel MeTaL: 96.20 SST-2), or related task supervision (Multi-Task DNN: 95.60 SST-2 / 91.6 MNLI Matched) can further improve PLM classifiers—especially when in-domain labeled data is scarce.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] According to the survey, autoregressive PLMs such as OpenAI GPT always outperform autoencoding PLMs such as BERT on text classification.**
    <details><summary>Show Answer</summary>**False** — the survey's recipe explicitly states that autoencoding PLMs (e.g., BERT, RoBERTa) *often work better* than autoregressive PLMs (e.g., OpenAI GPT) across popular text classification tasks; there is no universal "always" rule.</details>

22. **[True / False] Simple bag-of-words neural models like DAN can outperform more sophisticated syntactically aware models on datasets with high syntactic variance.**
    <details><summary>Show Answer</summary>**True** — the survey states that despite DAN's simplicity (word-embedding average + MLP), it outperforms other models designed to explicitly learn compositionality on datasets with high syntactic variance.</details>

23. **[MCQ] A hospital wants a classifier for clinical notes with abundant unlabeled notes but few labeled examples, and strict GPU memory limits at serving time. Which sequence best follows the survey's recipe?**
    - A) Train a Transformer from scratch on the small labeled set, then add more attention layers
    - B) Select a PLM, continually pretrain/adapt it on in-domain unlabeled text, fine-tune a task-specific head (or multi-task), then compress via knowledge distillation
    - C) Use only Naive Bayes because classical baselines are always strongest on small datasets
    - D) Skip domain adaptation and deploy BERT-large uncompressed to maximize accuracy
    <details><summary>Show Answer</summary>**Correct: B** — this follows all five recipe steps: PLM selection, domain adaptation with in-domain unlabeled data (the survey even cites biomedicine as a case where in-domain pretraining helps), task-specific design/fine-tuning (with multi-task or frozen-PLM option when labels are scarce), and compression (knowledge distillation) for memory/latency limits.</details>

24. **[MCQ] Which metric set is most appropriate for (i) an imbalanced sentiment dataset and (ii) SQuAD extractive QA?**
    - A) (i) Accuracy only; (ii) Error rate only
    - B) (i) Precision, Recall, F1; (ii) Exact Match (EM) and F1
    - C) (i) MAP and MRR; (ii) AUC only
    - D) (i) Exact Match; (ii) False Discovery Rate
    <details><summary>Show Answer</summary>**Correct: B** — the survey recommends Precision/Recall/F1 more often than accuracy for imbalanced test sets, and Exact Match (percentage of predictions matching a ground-truth answer exactly) plus F1 (average overlap) as the main SQuAD metrics; MAP/MRR are used for ranking/answer selection such as WikiQA.</details>

25. **[Applied Design] Design a web content-moderation text classifier using the survey's taxonomy and recipe, and name the open challenges you would track.**
    <details><summary>Show Answer</summary>Formulate as binary/multi-label text classification over posts/comments (plus optional text-pair matching for policy-vs-content NLI). Start from an autoencoding PLM (BERT/RoBERTa), continually adapt it on unlabeled platform content to handle slang/domain drift, then add task-specific layers (hierarchical attention for long posts; CNN/attention for toxic key phrases; Siamese/matching head if comparing against policy examples). Fine-tune jointly if labels are plentiful; otherwise freeze the PLM, use multi-task fine-tuning across related moderation labels, and consider weak-label/unlabeled augmentation. Compress with knowledge distillation to meet latency/memory budgets and deploy with monitored thresholds. Track Precision/Recall/F1 (especially for rare harm classes), cross-domain/multilingual/long-document drift, adversarial evasion, interpretability of flagged spans, memory/latency, and few-/zero-shot performance on newly emerging policy categories; incorporate commonsense knowledge where context is incomplete.</details>
