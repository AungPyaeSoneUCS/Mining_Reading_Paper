# A Survey on Deep Learning for Named Entity Recognition

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/02_Web_Mining/07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.pdf)

- **Authors:** Jing Li, Aixin Sun, Jianglei Han, Chenliang Li
- **Publisher & Venue:** IEEE — IEEE Transactions on Knowledge and Data Engineering (TKDE), 2020 (arXiv v3 March 2020)
- **Subject:** Web Mining — Information Extraction & Deep Sequence Labeling for NER
- **Category:** Web Mining
- **Paper Type:** Survey Paper
- **Pattern Used / Mined:** Entity mention boundaries and semantic type patterns; character/word/subword morphology, contextual dependencies, and label-transition patterns in text
- **Primary Method(s) Used:** Three-axis taxonomy of deep NER (distributed input representations → context encoder → tag decoder), including word/character/hybrid embeddings, CNN/ID-CNN/RNN/Recursive/Transformer encoders, MLP-Softmax/CRF/RNN/Pointer decoders, plus multi-task, transfer, active, reinforcement, adversarial learning, and attention

---

## 1. Learning Outcomes
After studying this survey, you will be able to:
- [ ] Formally define NER as a span-and-type extraction task and contrast coarse-grained vs. fine-grained and nested NER.
- [ ] Explain the survey's three-axis taxonomy (input representation, context encoder, tag decoder) and why it replaces earlier "word-level encoder" taxonomies.
- [ ] Compare rule-based, unsupervised, feature-based supervised, and deep NER approaches, including why CRF is common but not always optimal with contextualized embeddings.
- [ ] Interpret standard NER corpora, evaluation protocols (exact-match vs. relaxed-match; macro vs. micro F-score), and reported benchmark results.
- [ ] Identify practical challenges (annotation cost/inconsistency, noisy informal text, unseen/nested entities, scalability) and future directions (boundary detection, joint NER+entity linking, low-resource transfer, toolkits).

## 2. Subject Overview & The Big Picture
- **Subject Scope:** This TKDE survey reviews deep learning for Named Entity Recognition, focusing on English general-domain and biomedical NER. It consolidates tagged corpora and off-the-shelf tools, establishes a three-axis architecture taxonomy, surveys applied deep-learning techniques, and analyzes challenges and future directions. NER underpins web information retrieval (the survey cites that ~71% of search queries contain at least one named entity), question answering, machine translation, summarization, and knowledge-base construction.

- **Plain-English Intuition:** NER finds *which spans* of text name an entity and *what type* it is (person, location, organization, gene, drug, etc.). Older systems relied on hand-written rules, gazetteers, and carefully engineered features fed to HMMs or CRFs—effective but labor-intensive and hard to move across domains. Deep learning learns representations end-to-end: character and word embeddings capture morphology and lexical semantics, a context encoder (CNN, BiLSTM, or pretrained Transformer) reads surrounding words, and a tag decoder assigns labels such as BIO/BIOES (`B`, `I`, `E`, `S`, `O` + type) or directly detects spans. The survey's key organizational insight is that word-level information appears **twice**—as raw input representation and as contextual encoding—so it proposes a cleaner three-axis taxonomy: **distributed input representation → context encoder → tag decoder**.

## 3. What Is the Problem?
- **Core Research Problem:** Given a token sequence `s = ⟨w1, w2, ..., wN⟩`, how can we automatically output a list of entity tuples `⟨Is, Ie, t⟩` (start index, end index, entity type) accurately, robustly, and with minimal domain-specific feature engineering across formal news, biomedical text, and noisy user-generated web content?
- **Why Traditional / Earlier Approaches Fail:** **Rule-based systems** using gazetteers and syntactic-lexical patterns achieve high precision but low recall when dictionaries are incomplete and cannot transfer across domains (examples: ProMiner, LaSIE-II, FASTUS, NetOwl). **Unsupervised clustering** approaches rely on distributional similarity without strong type supervision. **Feature-based supervised models** (HMM, Decision Trees, MaxEnt, SVM, CRF; e.g., IdentiFinder) depend on painstaking word-level, gazetteer, document, and corpus feature engineering requiring domain expertise, and linear models cannot learn complex nonlinear representations. Deep models address these with nonlinear semantic composition, automatic representation learning, and end-to-end gradient descent training.
- **Why It Matters:** NER is a preprocessing foundation for downstream web/NLP systems; errors in entity boundaries propagate to entity linking and knowledge-base construction. The survey highlights that ~71% of search queries contain a named entity, so NER directly affects semantic search, query recommendation, autocompletion, and entity cards.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** Tagged NER corpora from news (MUC-6, MUC-7, CoNLL03, ACE, BBN, N3), multi-genre web/conversational text (OntoNotes, W-NUT), Wikipedia (WikiGold, WiNER, WikiFiger, HYENA), fine-grained/nested sets (Gillick 89 tags, FG-NER 200 tags, NNE 114 tags), and biomedical/clinical text (GENIA 36 tags, GENETAG, FSU-PRGE, NCBI-Disease, BC5CDR). Off-the-shelf tools listed include StanfordCoreNLP, spaCy, NLTK, OpenNLP, AllenNLP, NeuroNER, Polyglot, IBM Watson, and FG-NER.
- **Data Representation & Input Format:** A token sequence is converted into **distributed input representations**: word-level embeddings (SENNA, Word2vec, GloVe, WordPiece/BERT/ELMo contextual vectors), **character-level representations** (CNN or LSTM over characters to handle morphology and out-of-vocabulary names), and **hybrid representations** that also fuse external features such as POS tags, capitalization/spelling, gazetteers, Wikipedia/DBpedia lookups, dependencies, or document-level/topic embeddings. The encoder produces context-dependent token vectors; the decoder outputs tag sequences using schemes such as **BIO** or **BIOES** (`B`-begin, `I`-inside, `E`-end, `S`-singleton, `O`-outside, with entity type) or direct span boundary/type predictions.
- **How Data Is Used in the Pipeline:** Gold annotated corpora supervise the input representation, context encoder, and tag decoder jointly via backpropagation/gradient descent. Standard evaluation compares predicted vs. human-annotated spans by **exact-match** (boundary + type must both be correct; Precision/Recall/F-score, macro- and micro-averaged) or **relaxed-match** (MUC-6/ACE partial/type credit). Applied techniques further exploit unlabeled text and auxiliary supervision: multi-task learning (joint POS/chunk/NER/SRL, entity+relation, segmentation+typing), transfer/domain adaptation, active learning (incremental batch labeling), reinforcement learning, adversarial domain-invariant training, and attention.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** (1) **Annotation cost and scarcity** for resource-poor languages and specialized domains requiring expert annotators; (2) **Inconsistent labels across corpora**—"Baltimore" is Location in MUC-7 but Organization in CoNLL03; "Empire State" vs. "Empire State Building" boundaries differ between CoNLL03 and ACE—so models trained on one corpus may fail on another even in the same domain; (3) **Nested and multi-type entities**—17% of GENIA entities are embedded in another entity and 30% of ACE sentences contain nested entities; (4) **Noisy, short, domain-specific informal text**—best W-NUT17 F-scores are only slightly above 40% vs. >93% on CoNLL03; (5) **Unseen/emerging entities** in new discussions; (6) **Evaluation sensitivity**—ACE-style complex scoring is comparable only with fixed parameters, so exact-match Precision/Recall/F1 dominates recent work.
- **How the Paper Handles Data Quality:** It catalogs dataset sources, years, and tag counts (from 1 in NCBI-Disease to 505 in HYENA) to make corpus selection explicit; distinguishes exact vs. relaxed evaluation and macro vs. micro F-score; uses character-level and subword/contextualized embeddings plus gazetteers/POS to combat OOV and noise in informal text; and recommends transfer/few-shot learning, active learning to reduce annotation effort, decoupled boundary detection, joint NER+entity linking, and common annotation schemes for nested/fine-grained entities.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Patterns:** Entity **boundary patterns** (start/end offsets, BIO/BIOES transitions) and **type patterns** (person, location, organization,misc, biomedical gene/protein/disease/drug, fine-grained multi-type and nested mentions), supported by (a) **character morphology and capitalization** (crucial for unseen names), (b) **word/subword lexical semantics** (pretrained and contextualized embeddings), (c) **local context and long-range sequence dependencies**, and (d) **label-transition dependencies** (e.g., `I-ORG` cannot follow `O` arbitrarily).

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** The survey's three-axis taxonomy:
  1. **Distributed representations for input:** word-level (Word2vec, GloVe, SENNA, BERT/ELMo), character-level (CNN/LSTM over characters), and hybrid (character + word + POS/gazetteer/lexicon/dependency/document features).
  2. **Context encoder:** **CNN** (sentence approach network, global max/average pooling, Bio-NER; **ID-CNN** iterated dilated CNNs giving 14–20× test-time speedup over BiLSTM-CRF with comparable accuracy), **RNN/LSTM/GRU/BiLSTM** (sequential context), **Recursive NN** (tree-structured), **Neural Language Models** (ELMo/contextual LM embeddings), and **Deep Transformer** (self-attention; GPT left-to-right pretraining; BERT bidirectional pretraining; cloze-driven bidirectional LM of Baevski et al.).
  3. **Tag decoder:** **MLP + Softmax** (independent per-token classification, parallelizable), **CRF** (most common; global label-transition modeling), **RNN decoder** (greedy sequential), and **Pointer Networks** (span pointing).
- **Why This Taxonomy Was Chosen:** Earlier taxonomies based on "character-level encoder / word-level encoder / tag decoder" are inaccurate because word-level information is used both as raw input features and as contextual encoding for decoding. Separating input representation, context encoder, and tag decoder cleanly maps design choices to their role and exposes empirical trade-offs (e.g., CRF helps mostly with non-contextual embeddings; Transformers need large-scale pretraining; ID-CNNs trade a bit of architecture complexity for speed).
- **Step-by-Step How the Paper Solves It:**
  1. **Represent each token** by word/character/hybrid embeddings (adding POS/gazetteers or contextual LM vectors when beneficial).
  2. **Encode context** with CNN/ID-CNN, BiLSTM/GRU, recursive/segment networks, or a pretrained Transformer to produce context-dependent token vectors.
  3. **Decode tags** with MLP+Softmax, CRF (label transitions), RNN, or Pointer Network producing BIO/BIOES tags or spans.
  4. **Train end-to-end** with annotated corpora; augment with multi-task objectives (POS/chunk/relation/LM), transfer learning, active learning rounds, adversarial domain invariance, or attention.
  5. **Evaluate** exact-match Precision/Recall/F-score (macro/micro) on CoNLL03, OntoNotes5.0, W-NUT17, GENIA, etc.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Rules & Feature Engineering<br/>Gazetteers, syntactic rules, HMM/MaxEnt/SVM/CRF"] --> B["Stage 2: Neural Sequence Labeling<br/>Word/char embeddings + CNN, BiLSTM, CRF (BiLSTM-CRF)"]
    B --> C["Stage 3: Contextualized & Pretrained Encoders<br/>ELMo, GPT, BERT, cloze-style LM + Softmax/CRF; MRC framing"]
    C --> D["Stage 4: Robust, Low-Resource & Joint NER<br/>Transfer/few-shot, active/adversarial learning, nested & fine-grained NER, boundary detection + joint entity linking"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | Hand-crafted rules/gazetteers (ProMiner, LaSIE-II, FASTUS); HMM IdentiFinder, decision trees, MaxEnt, SVM, linear-chain CRF with word/POS/gazetteer features | From manual lexicons to statistically learned sequence labeling | High precision on known lexicons and interpretable features, but engineering-heavy, low recall on unseen names, poor domain transfer |
| Intermediate | SENNA/Word2vec/GloVe + char CNN/LSTM; CNN, BiLSTM, ID-CNN, GRU, recursive NNs; BiLSTM-CRF, Semi-CRF, Pointer Networks, multi-task POS/chunk/NER | From hand-crafted features to learned distributed representations and end-to-end neural decoders | Eliminates most feature engineering and improves OOV handling; sequential RNNs limit parallelization; external knowledge boosts accuracy but hurts end-to-end simplicity |
| Modern (Survey Focus) | ELMo, GPT, BERT, cloze-driven bidirectional Transformer, document/global contextual embeddings; MRC-framed NER, dice loss | From task-specific training to contextualized pretrained language models + fine-tuning | State-of-the-art F-scores on formal text (93.5 CoNLL03, 92.07 OntoNotes5.0), but requires massive pretraining compute (ELMo: 5 weeks on 32 GPUs; BERT: 64 Cloud TPUs) |
| Emerging Future Trend | Transfer/zero/few-shot domain adaptation, active and adversarial learning, decoupled boundary detection, joint NER + entity linking, nested/fine-grained schemes, modular NER toolkits | From monolithic tagged-corpus pipelines to label-frugal, domain-robust, joint information extraction | Informal/noisy text still ~40% F1; annotation inconsistency and nested labels remain unresolved; compression/pruning needed for scalable serving |

## 7. Compare with Baseline
This is a survey; the table compares **baseline families and reported Table 3 architectures** rather than a single proposed model.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| Rule-based / dictionary (ProMiner, LaSIE-II, NetOwl, FASTUS, Brill-rule systems) | Classical baseline | Gazetteers + hand-crafted semantic/syntactic rules | High precision when lexicon is exhaustive; no training data needed | Low recall on incomplete dictionaries, domain-specific rules, not transferable |
| Feature-based supervised (HMM/IdentiFinder, C4.5+AdaBoost, MaxEnt, SVM, CRF) | Classical ML baseline | Engineered word/case/morphology/POS/gazetteer/document features + sequence model | Strong sequence-level predictions with CRF label transitions; interpretable | Labor-intensive feature engineering and domain expertise; linear models cannot learn complex nonlinear features |
| CNN / ID-CNN + CRF or Softmax | Early deep family | Convolutional local/global features; iterated dilated convolutions for larger context | ID-CNN achieves **14–20× test-time speedup** over Bi-LSTM-CRF with comparable accuracy (90.65 CoNLL03, 86.84 OntoNotes5.0) | Pooling can lose positional information; less effective than RNN/Transformer for long-range dependencies |
| BiLSTM-CRF / char+word hybrids | Dominant deep baseline | Character+word embeddings → BiLSTM → CRF decoder | Most common DL NER architecture; CRF captures label transitions; with GloVe+ELMo+dependency reaches 92.4 CoNLL03 / 89.88 OntoNotes5.0; with ELMo+gazetteers+Semi-CRF 92.75 / 89.94 | Sequential decoding hinders parallelization; CRF can be expensive with many entity types; needs labeled data |
| Transformer / contextualized PLMs (BERT, GPT, cloze-style LM) | Modern family | Self-attention + large-scale unsupervised/self-supervised pretraining + fine-tuning | Best reported results: cloze-style LM embeddings + LSTM + CRF **93.5 CoNLL03**; BERT + dice loss **93.33 CoNLL03 / 92.07 OntoNotes5.0**; BERT+document embeddings+BiLSTM-CRF 93.37 / 90.3; BERT+global+GRU 93.47 | Transformers **fail if not pretrained and training data is limited**; enormous pretraining cost; CRF does not always beat softmax with contextualized embeddings |
| Noisy-text NER (W-NUT17) | Stress-test baseline | Hybrid character/word/POS/topic/lexical features + LSTM/CRF | Best reported W-NUT17 F-scores are **40.42–41.86%** (e.g., LSTM+GloVe+Syntactic 40.42; CNN+SENNA+POS+LSTM+CRF 41.86; LSTM+GloVe+POS+topics 41.81) | Shows a huge domain gap vs. formal news; auxiliary resources/gazetteers are often needed for informal text |

**Baseline Takeaway:** Rule-based and feature-based CRF systems remain cheap, interpretable baselines, and BiLSTM-CRF is the standard deep architecture. But **input representation quality dominates**: integrating/fine-tuning pretrained contextual language models drives the largest F-score gains (>93% on CoNLL03). Decoder choice matters less—CRF is most common with static embeddings, whereas MLP+Softmax is competitive (and faster) with BERT/ELMo. For noisy user-generated text, all families still struggle (~40% F1).

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - NER = locating and typing rigid designators, formalized as tuples `⟨Is, Ie, t⟩`; coarse-grained (MUC-6: few types, one type per mention) vs. fine-grained/nested (many types, multiple types per mention).
  - Deep learning helps NER via nonlinear transformations, automatic representation learning (no hand-crafted features), and end-to-end gradient-descent training.
  - The three-axis taxonomy is **input representation → context encoder → tag decoder**; word-level information is used both as raw features and in context encoding.
  - BiLSTM-CRF is the most common architecture; CRF is the most common decoder but is not always better than softmax with contextual embeddings.
  - Pretrained contextual LM embeddings are now the central performance driver; ID-CNNs offer 14–20× test-time speedups over BiLSTM-CRF.
  - Exact-match Precision/Recall/F1 with correct boundary *and* type is the standard evaluation; informal/noisy text remains far harder than formal news.
- **Essential Terminology:**
  - **Rigid designator / Named entity:** a word or phrase clearly identifying one item among similar items (person, organization, location, gene, protein, drug, disease).
  - **BIO / BIOES tagging:** `B` begin, `I` inside, `E` end, `S` singleton, `O` outside + entity type, used for sequence-labeling decoding.
  - **Exact-match vs. relaxed-match:** exact requires both boundary and type correct; relaxed (MUC-6/ACE) credits correct type with boundary overlap or correct boundary regardless of type.
  - **Macro vs. micro F-score:** macro averages per-type F-scores; micro aggregates TP/FP/FN across types, so large classes dominate.
  - **Contextualized embedding / LM embedding:** token representation depending on surrounding context (ELMo, BERT, cloze-style LM), replacing static Word2vec/GloVe.
  - **Nested entity:** an entity mention embedded inside another (17% of GENIA entities; 30% of ACE sentences).
  - **Entity linking (EL):** assigning a unique KB identity (e.g., Wikipedia, UMLS) to a mention; pipelined NER→EL suffers error propagation.
- **Notable Datasets & Evaluation Metrics:** `CoNLL03` (Reuters, 4 tags: PER/LOC/ORG/MISC), `OntoNotes5.0` (18 tags, multi-genre), `MUC-6/7`, `ACE`, `W-NUT17` (noisy user-generated text), `GENIA` (36 biomedical tags), `BC5CDR`, `NCBI-Disease`, `HYENA` (505 tags); metrics = **Precision, Recall, F-score (macro/micro)**, plus relaxed-match accuracy for MUC/ACE.

## 9. Limitations & Open Challenges
The survey highlights **annotation cost and inconsistency** as fundamental: expert labeling is expensive for low-resource languages/domains, and even within the same domain, corpora disagree on entity types ("Baltimore" as Location in MUC-7 vs. Organization in CoNLL03) and boundaries ("Empire State" vs. "Empire State Building" in CoNLL03 vs. ACE), undermining cross-corpus transfer. **Nested and fine-grained entities** break standard BIO/BIOES single-label tagging. **Informal and unseen entities** remain difficult: best F-scores on W-NUT17 are just above 40%, with short noisy text, domain-specific slang, and emerging rare entities. **External knowledge** (gazetteers, dependencies) helps but is labor-intensive/computationally expensive and weakens end-to-end generality. **Scalability** is a real barrier—ELMo used 3×1024-dimensional vectors trained 5 weeks on 32 GPUs, and BERT was trained on 64 Cloud TPUs—so compression/pruning and balanced model complexity are needed. The survey focuses mainly on **English general-domain NER**, leaving multilingual/cross-lingual settings less covered. **Decoder limitations**: RNN/Pointer decoders decode greedily and resist parallelization; CRF grows costly with many entity types. **Transfer learning** across domains/labels and **joint NER + entity linking** remain underexplored, and there is no standardized easy-to-use modular DL NER toolkit covering data processing, input representation, encoder, decoder, and evaluation.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **Formally define NER in terms of a token sequence and output tuples, and distinguish coarse- vs. fine-grained NER.**
   <details><summary>Show Answer</summary>Given tokens `s = ⟨w1,...,wN⟩`, NER outputs tuples `⟨Is, Ie, t⟩` where `Is` and `Ie` are start/end token indexes of a mention and `t` is its type from a predefined set. **Coarse-grained** (original MUC-6: person, organization, location, time, currency, percentage; one type per mention) vs. **fine-grained** (many types, possibly multiple types per mention, e.g., HYENA 505 tags, FG-NER 200 tags).</details>

2. **Why is NER important for web search and downstream NLP, according to the survey?**
   <details><summary>Show Answer</summary>NER is a foundation for information retrieval, semantic search, question answering, summarization, machine translation, and knowledge-base construction. The survey cites that **about 71% of search queries contain at least one named entity**, enabling entity-based language models, query recommendation, autocompletion, and entity cards.</details>

3. **What are the three core strengths of deep learning for NER compared with traditional models?**
   <details><summary>Show Answer</summary>(1) **Nonlinear transformation**—learns complex, intricate mappings beyond linear log-linear HMM/CRF models; (2) **automatic representation learning**—saves substantial hand-engineering of domain-specific features; (3) **end-to-end training** by gradient descent, allowing more complex systems to be designed and optimized jointly.</details>

4. **Why does the survey reject the older taxonomy of "character-level encoder / word-level encoder / tag decoder"?**
   <details><summary>Show Answer</summary>Because word-level information is used **twice** in a typical DL NER model: first as raw input features (word embeddings) and second (with character representations) as contextual encoding for tag decoding. The survey instead proposes **distributed representations for input → context encoder → tag decoder**, where context encoders are CNN/RNN/recursive/Transformer networks.</details>

5. **What BIOES/BIO tag scheme is used in the survey's architecture illustration, and what other decoding formulation is possible?**
   <details><summary>Show Answer</summary>Tags `B` (begin), `I` (inside), `E` (end), `S` (singleton) with an entity type, plus `O` (outside); BIO is another common scheme. Alternatively, the tag decoder can first **detect entity boundaries** and then classify the detected spans into entity types.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **Name representative corpora in the survey for coarse news NER, multi-genre/web NER, fine-grained NER, and biomedical NER, with tag counts.**
   <details><summary>Show Answer</summary>**Coarse news:** MUC-6/MUC-7 (7 tags), CoNLL03 (Reuters, 4 tags: PER/LOC/ORG/MISC). **Multi-genre/web:** OntoNotes (18 tags across weblogs, news, broadcasts, conversational speech), W-NUT (6/10 tags on user-generated text), ACE (7 tags). **Fine-grained:** BBN 64, Gillick 89, WikiFiger 112, FG-NER 200, HYENA 505, NNE 114 (nested). **Biomedical:** GENIA 36, GENETAG 2, FSU-PRGE 5, NCBI-Disease 1, BC5CDR 3.</details>

7. **Contrast exact-match and relaxed-match NER evaluation, and explain macro vs. micro F-score.**
   <details><summary>Show Answer</summary>**Exact-match** requires both the entity boundary and type to be simultaneously correct; TP/FP/FN yield Precision `TP/(TP+FP)`, Recall `TP/(TP+FN)`, and F-score `2PR/(P+R)`. **Relaxed-match** (MUC-6) credits correct type with any boundary overlap, or correct boundary regardless of type; ACE's more complex scoring is comparable only with fixed parameters. **Macro F** averages per-type F-scores; **micro F** aggregates counts across types and is dominated by large classes.</details>

8. **Give two concrete examples of annotation inconsistency across corpora and explain their impact.**
   <details><summary>Show Answer</summary>"Baltimore" in "Baltimore defeated the Yankees" is labeled **Location in MUC-7** but **Organization in CoNLL03**. "Empire State" and "Empire State Building" are both labeled **Location in CoNLL03 and ACE**, confusing entity boundaries. Such inconsistencies mean a model trained on one dataset may perform poorly on another even from the same domain.</details>

9. **What statistics show the prevalence of nested entities, and why do they complicate standard NER?**
   <details><summary>Show Answer</summary>17% of entities in the **GENIA** corpus are embedded within another entity, and **30% of ACE sentences** contain nested entities. Standard BIO/BIOES sequence tagging assumes one type per token/span, so nested and multi-type mentions require new annotation schemes and architectures (e.g., span-based or semi-CRF/gated recursive models).</details>

10. **How big is the performance gap between formal news and noisy user-generated NER in the survey, and what causes it?**
    <details><summary>Show Answer</summary>Formal news CoNLL03 reaches **93.5% F-score**, while the best W-NUT17 (noisy user-generated text) F-scores are **slightly above 40%** (Table 3: 40.42–41.86%). The gap comes from shortness, noisiness, domain-specific slang, unseen/emerging entities, and inconsistent annotations in informal text; auxiliary resources such as user-language dictionaries are often needed.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **Describe the three components of the survey's deep NER taxonomy and list representative methods for each.**
    <details><summary>Show Answer</summary>(1) **Distributed input representations:** word-level (SENNA, Word2vec, GloVe, WordPiece/BERT), character-level (char CNN/LSTM), hybrid + POS/gazetteer/dependency/document features. (2) **Context encoder:** CNN/DCNN/ID-CNN, RNN/LSTM/GRU/BiLSTM, recursive NN, neural language models (ELMo), Deep Transformer (GPT/BERT/cloze LM). (3) **Tag decoder:** MLP+Softmax, CRF/Semi-CRF, RNN, Pointer Network.</details>

12. **Why are character-level representations important for NER, and what does "hybrid representation" add?**
    <details><summary>Show Answer</summary>Character-level CNN/LSTM encoders capture subword morphology, capitalization, and spelling patterns, helping with rare or unseen entity names and out-of-vocabulary words. Hybrid representations combine character + word embeddings and may also inject external features effective in feature-based NER (POS tags, gazetteers, spelling/capitalization, lexicons, syntactic dependencies, document/topic embeddings).</details>

13. **Compare ID-CNN with BiLSTM-CRF and explain the reported efficiency gain.**
    <details><summary>Show Answer</summary>**ID-CNN** (Iterated Dilated CNN, Strubell et al.) stacks dilated convolutions (e.g., four width-3 dilated convs) to handle larger context and structured prediction without sequential recurrence. The survey reports **14–20× test-time speedups** over Bi-LSTM-CRF while retaining comparable accuracy (90.65 CoNLL03, 86.84 OntoNotes5.0).</details>

14. **When is a Transformer encoder effective vs. ineffective for NER, and how do self-attention and recurrent complexities compare?**
    <details><summary>Show Answer</summary>Transformers are **more effective than LSTMs when pre-trained on huge corpora** (GPT, BERT, cloze-style bidirectional LM), but **fail on NER when not pre-trained and training data is limited**. Complexity: self-attention is `O(n²·d)` and recurrent layers `O(n·d²)`, so Transformers are faster when sequence length `n` is smaller than representation dimension `d`.</details>

15. **Why is CRF the most common tag decoder, and when might MLP+Softmax be preferred?**
    <details><summary>Show Answer</summary>CRF globally models **label-transition dependencies** (e.g., legal BIO sequences) on top of BiLSTM or CNN encoders and achieved state-of-the-art on CoNLL03/OntoNotes5.0 in earlier work. However, CRF is computationally expensive when entity types are numerous and **does not always outperform softmax** when using contextualized embeddings (BERT/ELMo); MLP+Softmax also decodes tokens independently, enabling parallelization, unlike greedy RNN/Pointer decoders.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **How do rule-based, unsupervised, and feature-based supervised NER baselines compare?**
    <details><summary>Show Answer</summary>**Rule-based** (gazetteers + syntactic/semantic rules, e.g., ProMiner, LaSIE-II, FASTUS) gives high precision but low recall with incomplete dictionaries and poor cross-domain transfer. **Unsupervised** (clustering) reduces labeling needs but has weaker type discrimination. **Feature-based supervised** (HMM IdentiFinder, C4.5+AdaBoost, MaxEnt, SVM, CRF with case/morphology/POS/gazetteer/document features) improves accuracy via learned sequence labeling but requires extensive domain-specific feature engineering.</details>

17. **Which reported F-scores illustrate the progression from early neural models to contextualized/PLM NER on CoNLL03 and OntoNotes5.0?**
    <details><summary>Show Answer</summary>Early/standard neural: Collobert CNN+CRF 89.86 CoNLL03; char+word+Gazetteer BiLSTM-CRF 90.10; CNN+GloVe+BiLSTM-CRF 91.21; ID-CNN+CRF 90.65 CoNLL03 / 86.84 OntoNotes5.0. Contextualized/PLM: LSTM-LM+BiLSTM-CRF **93.09 / 89.71**; ELMo+GloVe+dependency 92.4 / 89.88; ELMo+gazetteers+Semi-CRF 92.75 / 89.94; BERT+Softmax 93.04 / 91.11; BERT+dice loss 93.33 / **92.07**; cloze-style LM embeddings+LSTM+CRF **93.5** CoNLL03; BERT+global+GRU 93.47 CoNLL03.</details>

18. **What does the W-NUT17 row of Table 3 tell us about the limits of deep NER?**
    <details><summary>Show Answer</summary>The strongest reported models reach only **40.42–41.86% F-score** on W-NUT17 (e.g., LSTM+GloVe+syntactic 40.42; CNN+SENNA+POS+LSTM+CRF 41.86; LSTM+GloVe+POS+topics 41.81), versus >93% on CoNLL03—showing that noisy, short, user-generated text with unseen entities remains a major unsolved gap despite deep contextual embeddings.</details>

19. **How do applied deep-learning techniques (multi-task, transfer, active, RL, adversarial, attention) address NER's practical bottlenecks?**
    <details><summary>Show Answer</summary>**Multi-task** shares representations across related tasks (POS/chunk/NER/SRL, entity+relation, segmentation+typing, multilingual low-resource). **Transfer/domain adaptation** leverages source-domain knowledge (e.g., transfer joint embedding) for low-resource/cross-domain NER. **Active learning** selects informative samples with incremental batch retraining to reduce annotation cost. **Reinforcement learning** optimizes sequential decisions via rewards. **Adversarial learning** uses cross-domain examples to learn domain-invariant features. **Attention** (including Transformer self-attention and dynamic char/word weighting) focuses on informative inputs.</details>

20. **What research trend does the survey trace from MUC-6 to BERT-era NER, and what trade-offs accompany it?**
    <details><summary>Show Answer</summary>MUC-6 coarse rules/gazetteers → feature-engineered HMM/SVM/CRF → neural embeddings with CNN/BiLSTM-CRF → ELMo/GPT/BERT contextualized pretrained encoders and MRC-style NER → future low-resource, fine-grained/nested, joint boundary+linking systems. Trade-offs: massive accuracy gains and less feature engineering, but exponential parameter growth, heavy pretraining compute (ELMo 5 weeks on 32 GPUs; BERT 64 TPUs), annotation inconsistency across corpora, and difficulty with noisy/emerging entities.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] With BERT/ELMo contextualized embeddings, adding a CRF decoder always significantly improves NER F-score over MLP+Softmax.**
    <details><summary>Show Answer</summary>**False** — the survey explicitly states that CRF does not always lead to better performance than softmax classification when adopting contextualized LM embeddings such as BERT and ELMo, citing [137], [139]. CRF is still the most common decoder overall and helps most with non-contextualized embeddings like Word2vec/GloVe.</details>

22. **[True / False] A Transformer encoder trained from scratch on a small labeled NER dataset is usually superior to a pretrained Transformer fine-tuned on the same data.**
    <details><summary>Show Answer</summary>**False** — the survey notes that Transformers **fail on NER if they are not pre-trained and training data is limited**, whereas pre-trained Transformers (BERT/GPT/cloze LM) become more effective than LSTMs when pretrained on huge corpora.</details>

23. **[MCQ] Which design best matches the survey's guidance for a new biomedical NER task with limited labels and many nested entity types?**
    - A) Hand-written gazetteer rules only, since biomedical text is formal
    - B) Train a BiLSTM-CRF from scratch on a small CoNLL03 news set
    - C) Fine-tune a general-purpose contextualized LM on in-domain biomedical data, use a nested/multi-type-aware span or boundary decoder, and consider transfer/multi-task/active learning
    - D) Use ID-CNN+Softmax on W-NUT17 because it is the fastest architecture
    <details><summary>Show Answer</summary>**Correct: C** — the survey recommends fine-tuning general-purpose contextualized LMs with domain-specific data, notes that nested/fine-grained entities require revisiting standard BIO/BIOES decoding (with boundary detection considered as a dedicated task), and suggests transfer/multi-task/active learning when labels are scarce. Biomedical corpora include GENIA/BC5CDR and nested entities (17% in GENIA).</details>

24. **[MCQ] Which pair of reported numbers correctly contrasts formal-news NER with noisy user-generated NER?**
    - A) CoNLL03 ~93.5% F1; W-NUT17 ~40–42% F1
    - B) CoNLL03 ~40.4% F1; W-NUT17 ~93.5% F1
    - C) CoNLL03 ~71% F1; OntoNotes5.0 ~17% F1
    - D) GENIA ~92.07% F1; ACE ~40.42% F1
    <details><summary>Show Answer</summary>**Correct: A** — the best cloze-style LM model reaches 93.5% F-score on CoNLL03, while W-NUT17's best reported models reach 40.42–41.86% F-score. Option B reverses them; C confuses the 71% search-query statistic and 17% GENIA nested-entity rate; D misattributes the 92.07 OntoNotes5.0 result to GENIA.</details>

25. **[Applied Design] Design a production NER module for web customer-support messages that must handle misspelled product names, unseen emerging brands, and downstream entity linking, while staying within a tight inference budget. Ground choices in the survey.**
    <details><summary>Show Answer</summary>Use **character-level CNN/LSTM + word/BERT embeddings (hybrid input)** so misspellings and unseen brand names get subword/morphological representations; add auxiliary resources (product/user-language dictionaries, gazetteers) to help noisy informal text, as recommended for user-generated content. Choose a **fast context encoder**—ID-CNN (14–20× faster than BiLSTM-CRF at comparable accuracy) or a distilled compact BERT—rather than a full ELMo/BERT-large stack. Decouple **entity boundary detection** from **type classification** so boundaries are robust across domains and can feed **joint NER + entity linking** to reduce pipeline error propagation; use MLP+Softmax for parallel decoding if using contextualized embeddings (CRF optional for transition constraints with static embeddings). Handle scalability via compression/pruning, and reduce labeling cost with **active learning** (incremental batch annotation), **multi-task** (POS/chunk/entity+relation), and **transfer learning** from news/general-domain data. Track exact-match Precision/Recall/F-score on a custom noisy validation set, unseen-entity recall, boundary accuracy, entity-linking accuracy, latency, and annotation consistency; plan for nested/fine-grained product types and domain drift.</details>
