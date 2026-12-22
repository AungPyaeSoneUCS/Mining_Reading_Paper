# A Survey of Utility-Oriented Pattern Mining

> [Back to Master README](../../README.md) | [Open Original PDF](../../papers/01_Data_Mining/01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.pdf)

- **Authors:** Wensheng Gan, Jerry Chun-Wei Lin, Philippe Fournier-Viger, Han-Chieh Chao, Vincent S. Tseng, Philip S. Yu
- **Publisher & Venue:** IEEE — IEEE Transactions on Knowledge and Data Engineering (TKDE), 2021 (accepted 2019; the PDF is an arXiv preprint)
- **Subject:** Data Mining — Utility-Oriented Pattern Mining (High-Utility Itemset, Sequence, and Episode Mining)
- **Category:** Data Mining
- **Paper Type:** Survey
- **Pattern Used / Mined:** High-utility itemsets, association rules, sequences, episodes, quantitative patterns, and concise (closed/maximal) utility patterns
- **Primary Method(s) Used:** Utility-oriented pattern mining taxonomy: Apriori/TWU two-phase mining, tree-based pattern growth, database projection, and utility-list/data-format one-phase mining

---

## 1. Learning Outcomes
After studying this paper, you will be able to:
- [ ] Distinguish utility-oriented pattern mining (UPM) from frequent, weighted-frequent, and sequential pattern mining.
- [ ] Explain why exact utility does not satisfy downward closure and how TWU, TWDC, and remaining utility make pruning safe.
- [ ] Compare Apriori-based, tree-based, projection-based, and utility-list/data-format UPM algorithms.
- [ ] Identify advanced UPM settings such as average utility, dynamic or stream data, sequential/episode patterns, big data, and privacy.

## 2. Subject Overview & The Big Picture
- **Subject Scope:** UPM sits inside pattern mining and knowledge discovery, extending frequent-itemset, association-rule, sequence, and episode mining from frequency to user-defined value. It connects to databases and data structures, algorithm design, economics and utility theory, stream and big-data processing, privacy, and domain applications such as retail, web analytics, finance, and biomedicine.

- **Plain-English Intuition:** Pattern mining usually asks which items appear together often, but frequency is not the same as business or scientific value. A cheap item may appear in thousands of baskets while a rare product or risky event contributes far more profit or cost. Utility-oriented pattern mining replaces support with a user-defined utility that combines an item's unit value with how much of it occurs. This survey organizes fifteen years of UPM research into algorithmic families and explains how the field moved from candidate-heavy two-phase mining to compact, one-phase methods.

## 3. What Is the Problem?
- **Core Research Problem:** How can we discover itemsets, rules, sequences, or episodes whose total utility meets a user-specified threshold, when utility combines internal utility from the data with external utility from user preferences?
- **Why Traditional / Earlier Approaches Fail:** Frequent pattern mining treats all items and transactions as equally important and ignores quantity and profit. Weighted frequent pattern mining includes unit weights but still ignores purchased quantities, so it cannot capture profit, cost, or risk accurately. Unlike support, exact utility is neither monotonic nor anti-monotonic: a low-utility pattern may have a high-utility extension, so ordinary Apriori downward-closure pruning can discard valid patterns.
- **Why It Matters:** UPM supports market-basket and cross-marketing analysis, e-commerce and finance, web click-stream analysis, mobile commerce, smart-transport and IoT streams, and biomedical applications such as gene expression analysis. It lets analysts prioritize patterns that are actually useful rather than merely frequent.

## 4. Data Usage & Data Quality Analysis
### Data Usage Explanation
- **Data Types & Sources:** The main input is a transactional or sequence database where each transaction or event records item occurrences. UPM also handles quantitative, uncertain, dynamic, stream, and big-data sources, plus sequence and episode data. The survey discusses real datasets such as `foodmart`, `yoochoose-buys`, and `UK-online`; semi-authentic datasets built from `chess`, `retail`, `kosarak`, `mushroom`, `accidents`, and `BMSPOS2` with synthetic utility values; and synthetic IBM Quest generators such as `T10I4D100K` and `T40I10D100K`.

- **Data Representation & Input Format:** Each transaction `Tq` stores items and their internal utility, typically quantity `q(i, Tq)`. A separate external-utility table gives a unit value such as profit or risk `pr(i)`. A pattern's utility is the sum over containing transactions of quantity times unit profit. In algorithmic implementations the database is represented as transaction lists, compressed prefix/utility trees, projected databases, or utility/remaining-utility lists for one-phase methods.

- **How Data Is Used in the Pipeline:** The user defines the pattern type, external-utility values, and minimum utility threshold (`minutil`). The miner searches for patterns whose utility meets the threshold, using upper bounds to prune safely and exact-utility checks or direct utility-list computation to produce results. This is an unsupervised pattern-discovery task rather than a supervised train/test prediction task. The survey reviews algorithms and reports benchmark dataset families and software (UP-Miner, SPMF); it does not present a new unified empirical comparison.

### Data Quality Considerations
- **Key Data Quality Issues Addressed:** UPM must handle heterogeneous item semantics (unit profit, risk, cost, quantity), uncertain or missing purchase information in uncertain databases, noisy real-world records such as the noise values in `UK-online`, and changing databases where transactions are inserted or removed. Large, dense, high-dimensional, or long-transaction data cause computational blowup; stream and big-data settings add volume, velocity, and privacy concerns. Classic frequency thresholds also lose valuable rare items, which is a quality problem for decision usefulness rather than data cleanliness.

- **How the Paper Handles Data Quality:** The survey organizes methods that define utility explicitly through internal and external utility, use expected or potential utility for uncertain data, maintain results incrementally for dynamic/stream databases, and use concise closed or maximal representations to reduce noisy redundancy in output. It also reviews big-data, parallel, constraint-based, and privacy-preserving UPM. It does not prescribe one universal cleaning recipe; quality depends on domain-chosen utility values, thresholds, and algorithm-specific handling of uncertainty and scale.

## 5. Pattern Used & Method Selection (What & Why)
### Which Pattern Is Used / Mined
- **Target Pattern:** The central pattern is a high-utility itemset (HUI): a set of items whose total utility reaches `minutil`. The survey also covers high-utility association rules, sequences, episodes, quantitative itemsets/rules, high-average-utility patterns, high-utility-occupancy patterns, and concise closed/maximal utility patterns.

- **Why This Pattern Matters:** Frequency alone treats a cheap frequently bought item the same as a rare high-profit item. Utility patterns reveal combinations that matter economically or scientifically—profitable cross-sell bundles, costly risky events, valuable click sequences, or meaningful gene interactions—even when they are infrequent. Concise and average-utility variants further reduce redundancy and length bias.

### Which Method(s) Are Used & Why
- **Core Method / Architecture / Taxonomy:** The survey classifies high-utility itemset mining into Apriori-based approaches, tree-based pattern-growth approaches, projection-based approaches, and vertical-/horizontal-data-format approaches. Advanced chapters cover high average utility, dynamic databases, concise representations, quantitative rules, sequential patterns, episodes, big data, streams, constraints, and privacy.

- **Why This Method Was Chosen:** Exact utility lacks an Apriori-style downward-closure property, so algorithms need a safe upper bound such as transaction-weighted utility (TWU) or remaining utility. Tree, projection, and utility-list representations are chosen to avoid repeated database scans and candidate explosion; utility-list methods carry utility and remaining-utility information so they can discover exact HUIs in one phase. The taxonomy aligns each algorithmic family with its bottleneck—candidate generation, scan count, or memory—and makes clear why efficient data structures matter more than raw support counting.

- **Step-by-Step How the Paper Solves It:**
  1. **Define the utility model.** Choose the pattern type and the internal/external utility function, usually quantity multiplied by unit profit or another user preference, summed over all transactions containing the pattern.
  2. **Choose a minimum utility threshold.** Set `minutil` (or an equivalent threshold for average utility, utility occupancy, and related measures).
  3. **Establish a safe upper bound.** Because exact utility has no downward-closure property, use TWU and the transaction-weighted downward closure (TWDC) property to decide which candidates can still become high utility.
  4. **Search the pattern space.** Apriori/TWU methods generate candidates level by level. Tree-based methods grow patterns from compressed utility trees. Projection methods recursively mine smaller projected databases. Utility-list or vertical/horizontal data-format methods store utility and remaining-utility information and mine in one phase.
  5. **Validate exact utility.** Two-phase methods verify whether candidates meet `minutil`; one-phase utility-list methods calculate exact utility directly and prune using remaining utility.
  6. **Extend to advanced settings.** Adapt the foundation to high average utility itemsets, dynamic or stream databases, closed/maximal representations, quantitative itemsets/rules, high-utility sequences and episodes, big-data systems, and privacy-preserving mining.

## 6. Research Trend Show (Evolution & Trade-offs)
```mermaid
flowchart LR
    A["Stage 1: Classical FPM<br/>(Apriori / FP-Growth; support-based)"] --> B["Stage 2: Weighted and early UPM<br/>(WFPM, OOApriori, Two-Phase, TWU)"]
    B --> C["Stage 3: Efficient UPM structures<br/>(Tree, projection, utility-list: UP-Growth, HUI-Miner, EFIM, FHM)"]
    C --> D["Stage 4: Emerging UPM<br/>(Stream/dynamic, big data, sequences, privacy, unified framework)"]
```

| Evolution Stage | Representative Methods | Key Trend / Shift | Main Trade-off |
|---|---|---|---|
| Early / Classical | Frequent pattern mining (Apriori, FP-Growth), weighted frequent pattern mining (WFPM) | From support-only co-occurrence to unit-weighted importance | Ignores purchase quantity and user-specific profit; rare valuable patterns are missed |
| Intermediate | OOApriori, Two-Phase, DCG+, TWU-based Apriori UPM | From frequency to internal × external utility with a safe upper bound | Candidate generation, multiple scans, and loose TWU bounds cause high cost |
| Modern (Paper Focus) | Tree-based (IHUP, UP-Growth, CHUI-Mine), projection (CTU-PRO, GPA, PB, EFIM/PTA), utility-list (HUI-Miner, FHM, HUP-Miner, d2HUP, mHUIMiner) | Compact structures and one-phase discovery replace repeated candidate verification | Memory-heavy tree/list joins and worst-case exponential search space remain |
| Emerging Future Trend | Dynamic/stream UPM, big-data parallel/Spark/GPU UPM, high-utility sequences/episodes, concise and average-utility patterns, privacy-preserving UPM, unified frameworks | From static itemsets to complex, real-time, privacy-aware, application-driven patterns | Scalability, real-time guarantees, heterogeneous utility semantics, and lack of a unified formalism |

## 7. Compare with Baseline
This is a survey rather than a single-algorithm experimental paper, so the comparison synthesizes the method families and trade-offs discussed by the authors. It does not claim one unified numerical leaderboard.

| Method / Family | Role | Core Mechanism | Key Advantage Over Baseline | Limitations / Trade-offs |
|---|---|---|---|---|
| Frequent pattern mining (FPM / Apriori) | Classical baseline | Enumerate patterns whose support is at least a threshold; use support downward closure | Simple, well understood, and sufficient when co-occurrence is the only objective | Ignores quantity, profit, cost, and risk; can discard rare but highly valuable patterns |
| Weighted frequent pattern mining (WFPM) | Earlier baseline | Use unit weights in weighted support instead of raw frequency | Can discover infrequent patterns with high unit importance | Still ignores purchase quantity, so profit, cost, and risk are not modeled fully |
| Apriori-based UPM (Two-Phase, OOApriori, DCG+) | Early UPM | Generate candidates with join/prune and use a utility upper bound such as TWU; verify exact utility afterward | Introduces a safe bound for non-monotonic utility and provides a clear two-phase pipeline | Multiple database scans, large candidate sets, and a loose TWU bound can make mining expensive |
| Tree-based pattern growth (IHUP, UP-Growth, CHUI-Mine) | Modern | Compress transactions and utility information into prefix/utility trees and grow patterns recursively | Avoids repeated candidate verification and can be more compact than level-wise generation | Conditional tree construction and recursive traversal consume memory and time; sensitive to threshold |
| Projection-based growth (CTU-PRO, GPA, PB, EFIM/PTA-style families) | Modern | Recursively project databases onto pattern prefixes and mine smaller projected databases | Reduces the amount of data considered at deeper search levels and can avoid generating all candidates | Projection overhead and remaining upper bounds can still be costly; performance depends on implementation |
| Utility-list / data-format methods (HUI-Miner, FHM, HUP-Miner, d2HUP, mHUIMiner) | Modern | Store transaction-level utility and remaining-utility information for each pattern; join lists to extend prefixes | One-phase exact HUI discovery with tighter remaining-utility pruning and fewer scans | List joins can be memory- and time-intensive on dense data; worst-case search space remains exponential |

**Baseline Takeaway:** FPM is still the right choice when the analytical question is genuinely about co-occurrence frequency and every item is comparable. UPM is needed when rarity can still be valuable and utility depends on quantity plus user-defined importance. Simpler two-phase/Apriori UPM is useful for understanding or modest data, while tree, projection, and especially utility-list methods are preferable when candidate explosion or repeated scanning dominates.

## 8. Key Points, Terminology & Benchmarks
- **Key Takeaways:**
  - UPM treats utility as a subjective, semantic measure of usefulness, not merely a statistical frequency.
  - A pattern's utility depends on internal utility (quantity or occurrence) and external utility (unit profit, risk, weight, or preference).
  - Exact utility is non-monotonic and non-anti-monotonic, making TWU and TWDC essential for safe candidate pruning.
  - The core algorithmic progression is Apriori/two-phase → tree growth → projection → utility-list/data-format one-phase mining.
  - Advanced UPM covers high average utility, utility occupancy, concise representations, quantitative rules, dynamic/stream data, sequences, episodes, big data, and privacy.
  - The survey reviews more than 150 UPM papers and catalogs open-source tools and benchmark datasets; it is a taxonomy/resource survey rather than a new algorithm with a reported experimental margin.
  - Domain-chosen utility values and thresholds are central: the same pattern database can yield different "useful" patterns under different user preferences.

- **Essential Terminology:**
  - **Utility:** A numerical measure of pattern usefulness, such as profit, cost, risk, satisfaction, or user preference.
  - **Internal vs. external utility:** Internal utility is observed in the transaction, usually quantity; external utility is assigned by the user, usually unit profit or cost.
  - **High-utility itemset (HUI):** An itemset whose total utility is at least the minimum utility threshold.
  - **TWU / TWDC:** Transaction-weighted utility is a safe upper bound formed from transactions containing a pattern; TWDC is the downward-closure property used to prune with TWU.
  - **Remaining utility:** The utility of items that can still extend the current prefix, used for tighter pruning in one-phase methods.
  - **Concise representation:** A compact set of patterns (closed or maximal HUIs) intended to reduce output size while preserving selected utility information.

- **Notable Datasets & Evaluation Metrics:** Real datasets: `foodmart`, `yoochoose-buys`, `UK-online`. Semi-authentic datasets with synthetic utility: `chess`, `retail`, `kosarak`, `mushroom`, `accidents`, `BMSPOS2`. Synthetic: IBM Quest generators and itemset datasets such as `T10I4D100K` and `T40I10D100K`. Utility measures discussed include utility, average utility, expected/potential utility, affinitive utility, and utility occupancy, alongside mining efficiency (time and memory) in algorithm studies. Open-source tools mentioned include UP-Miner and SPMF.

## 9. Limitations & Open Challenges
The survey identifies application-driven UPM as underexplored: most algorithms optimize general mining efficiency rather than specialized utility models that incorporate domain knowledge. Dense databases, many items, long transactions, and low utility thresholds still create severe execution-time and memory costs, and existing upper bounds remain loose in important cases.

The authors call for tighter upper bounds, new data structures that calculate utility and upper bounds faster, integration of constraints into the mining process, and fast approximate algorithms with error guarantees. They also highlight the absence of a unified framework that can solve all utility-based pattern definitions (itemsets, sequences, episodes), the need to handle complex heterogeneous, uncertain, high-dimensional, and large-scale data, scalable real-time or streaming mining, and parallel/distributed/GPU execution. Privacy-preserving and interactive utility mining remain open as well.

## 10. Quick Self-Check (25 Questions)
### Part A: Subject, Big Picture & Problem Formulation (Q1–Q5)
1. **What is utility-oriented pattern mining (UPM), and how does it change the objective of classical frequent pattern mining?**
   <details><summary>Show Answer</summary>Frequent pattern mining asks whether items co-occur often enough to meet a support threshold. UPM instead asks whether a pattern's accumulated utility—typically purchase quantity multiplied by a user-assigned unit value such as profit, cost, or risk—meets a minimum utility threshold. It therefore discovers patterns that are useful even when they are rare.</details>

2. **Distinguish internal utility from external utility in a transactional database.**
   <details><summary>Show Answer</summary>Internal utility is recorded inside the transaction, usually the quantity `q(i, Tq)` of an item in transaction `Tq`. External utility `pr(i)` is a user-provided value per item, such as unit profit, weight, or risk. A pattern's utility combines both, summed over all transactions containing the pattern.</details>

3. **Why does exact utility break the Apriori downward-closure property?**
   <details><summary>Show Answer</summary>Support is anti-monotonic: an itemset cannot be more frequent than its subsets, so Apriori can prune a superset when a subset is infrequent. Utility is neither monotonic nor anti-monotonic: a low-utility itemset can have a high-utility superset after adding a valuable item. Pruning by exact utility would therefore discard valid high-utility patterns.</details>

4. **What is transaction-weighted utility (TWU), and why is the transaction-weighted downward closure (TWDC) property safe for pruning?**
   <details><summary>Show Answer</summary>TWU sums the utilities of all transactions that contain a pattern, so it is an upper bound on the pattern's exact utility. TWDC states that if an itemset is not a high-transaction-weighted-utility itemset, none of its supersets can be a high-utility itemset. Thus candidates can be pruned by TWU without losing any true high-utility itemset.</details>

5. **Why is a "rare but valuable" pattern a problem for support-based and weighted-frequent mining, and what practical decision does UPM unlock?**
   <details><summary>Show Answer</summary>Support treats every occurrence alike and can miss a high-profit product bought only occasionally. Weighted frequent pattern mining adds unit weights but still ignores purchased quantity, so it cannot represent total profit, cost, or risk accurately. UPM lets analysts prioritize profitable bundles, costly risk patterns, or valuable click sequences that frequency alone would discard.</details>

### Part B: Data Usage & Data Quality (Q6–Q10)
6. **What are the core inputs to a UPM task, and how is a pattern's utility calculated?**
   <details><summary>Show Answer</summary>The inputs are a transactional or sequence database containing item quantities (internal utility) and an external-utility table assigning a value per item (external utility), together with a pattern type and a minimum utility threshold. Utility is summed over all transactions containing the pattern as quantity multiplied by external utility.</details>

7. **Is UPM supervised, unsupervised, or self-supervised, and how are algorithms evaluated in the studies surveyed?**
   <details><summary>Show Answer</summary>UPM is an unsupervised pattern-discovery task: there are no class labels or train/test predictive split. The user supplies utility values and a threshold, and the miner returns all qualifying patterns. Algorithm studies generally evaluate mining efficiency such as execution time and memory, and use benchmark databases rather than a single predictive accuracy leaderboard.</details>

8. **Name three data-quality or data-scale problems that UPM must handle beyond ordinary clean basket data.**
   <details><summary>Show Answer</summary>The survey covers uncertain or missing purchase information, noisy real-world records such as `UK-online`, and dynamic databases where transactions are inserted or removed. It also addresses dense or long transactions that cause computational blowup, and stream or big-data settings with volume, velocity, and privacy concerns.</details>

9. **How does the UPM literature handle uncertainty, changing data, and result redundancy?**
   <details><summary>Show Answer</summary>For uncertain data it uses expected or potential utility; for dynamic and stream data it uses incremental maintenance of results; and for output redundancy it uses concise closed or maximal utility representations. The survey also reviews constraint-based and privacy-preserving UPM, but it does not prescribe one universal cleaning recipe.</details>

10. **What kinds of datasets are used to benchmark UPM algorithms, and why does the survey use several families rather than one dataset?**
    <details><summary>Show Answer</summary>The survey discusses real datasets such as `foodmart`, `yoochoose-buys`, and `UK-online`; semi-authentic datasets built from `chess`, `retail`, `kosarak`, `mushroom`, `accidents`, and `BMSPOS2` with synthetic utility values; and synthetic IBM Quest generators such as `T10I4D100K` and `T40I10D100K`. Different families exercise sparse versus dense data, real versus synthetic utility, and different scales; the survey does not report one unified leaderboard.</details>

### Part C: Pattern Mined & Method Selection (Q11–Q15)
11. **Define a high-utility itemset and name three advanced pattern variants covered by the survey.**
    <details><summary>Show Answer</summary>A high-utility itemset is an itemset whose total utility is at least `minutil`. Advanced variants include high-utility association rules, high-utility sequences, high-utility episodes, quantitative itemsets/rules, high-average-utility patterns, high-utility-occupancy patterns, and concise closed or maximal utility patterns.</details>

12. **Walk through the Two-Phase algorithm and explain what each phase guarantees.**
    <details><summary>Show Answer</summary>Phase 1 uses TWU and the TWDC property to find high-transaction-weighted-utility itemsets, which form a candidate set containing every possible high-utility itemset. Phase 2 scans the database again to compute each candidate's exact utility and keeps those meeting `minutil`. Phase 1 safely prunes candidates; Phase 2 removes false positives.</details>

13. **Why did UPM move from Apriori-based mining toward tree-based, projection-based, and utility-list methods?**
    <details><summary>Show Answer</summary>Apriori-based UPM repeatedly scans the database and generates large candidate sets, while loose TWU bounds overestimate many patterns. Tree-based methods compress transactions and grow patterns recursively; projection methods mine smaller projected databases; utility-list methods store utility and remaining-utility information to discover exact HUIs in one phase with tighter pruning.</details>

14. **What is the difference between TWU and remaining utility, and how does remaining utility help one-phase mining?**
    <details><summary>Show Answer</summary>TWU is a global upper bound based on all transactions containing a pattern. Remaining utility is a local bound on the utility of items that can still extend the current prefix in a utility-list search. One-phase methods such as HUI-Miner use remaining utility to prune extensions whose maximum possible utility cannot reach `minutil`, while computing exact utility directly.</details>

15. **What scalability trade-offs persist even with modern utility-list or tree structures?**
    <details><summary>Show Answer</summary>These structures reduce database scans and candidate verification, but utility-list joins can be memory- and time-intensive on dense data, and the worst-case search space remains exponential. Performance depends strongly on data density, transaction length, item count, and the utility threshold; low thresholds and long transactions can still cause severe runtime and memory costs.</details>

### Part D: Baseline Comparison & Research Trends (Q16–Q20)
16. **What is the main weakness of classical frequent pattern mining as a decision-support baseline?**
    <details><summary>Show Answer</summary>It treats all items as equally important and counts only co-occurrence. It ignores quantity, profit, cost, and risk, so it may rank cheap frequent items above rare high-value combinations and miss patterns that matter economically or scientifically.</details>

17. **What concrete advantage does a one-phase utility-list method offer over a two-phase Apriori-based UPM method?**
    <details><summary>Show Answer</summary>It computes exact utility directly from utility-list data rather than generating a large candidate pool and rescanning the database for verification. It uses remaining-utility bounds for pruning, typically reducing repeated scans and candidate overhead, though at the cost of more complex list structures and potential memory pressure.</details>

18. **When is a simpler baseline still preferable over a sophisticated UPM algorithm?**
    <details><summary>Show Answer</summary>Frequent pattern mining is appropriate when the question is genuinely about co-occurrence frequency and items are comparable. Simpler two-phase/Apriori UPM is useful for understanding the method or for modest data. Tree, projection, or utility-list methods become preferable when candidate explosion, repeated scanning, or loose bounds dominate.</details>

19. **Summarize the major evolution of UPM algorithms from early methods to modern structures.**
    <details><summary>Show Answer</summary>The progression runs from frequent pattern mining and weighted frequent pattern mining to early utility mining such as OOApriori and Two-Phase with TWU, then to tree-based pattern growth (`IHUP`, `UP-Growth`, `CHUI-Mine`) and projection methods (`CTU-PRO`, `EFIM`), and then to utility-list/data-format one-phase methods such as `HUI-Miner`, `FHM`, `d2HUP`, and `mHUIMiner`.</details>

20. **What open challenges and future directions does the survey identify?**
    <details><summary>Show Answer</summary>The authors call for tighter upper bounds and faster data structures, integrating constraints into mining, fast approximate algorithms with error guarantees, and a unified framework covering utility-based itemsets, sequences, and episodes. They also highlight heterogeneous/uncertain/high-dimensional and large-scale data, real-time streaming, parallel/distributed/GPU execution, and privacy-preserving and interactive utility mining.</details>

### Part E: Applied Scenarios, True/False & Multiple-Choice Mix (Q21–Q25)
21. **[True / False] Like support, exact utility is anti-monotonic, so Apriori can safely prune any itemset below `minutil`.**
    <details><summary>Show Answer</summary>**False** — Exact utility is neither monotonic nor anti-monotonic. A low-utility itemset can have a high-utility extension, which is why UPM uses safe upper bounds such as TWU or remaining utility rather than pruning on exact utility alone.</details>

22. **[True / False] Utility-list methods eliminate the need for pruning bounds because they compute exact utility directly.**
    <details><summary>Show Answer</summary>**False** — Utility-list methods compute exact utility in one phase, but they still rely on remaining-utility upper bounds to prune extensions. Without those bounds, the worst-case search space remains exponential, and list joins can also be costly on dense data.</details>

23. **[MCQ] A retailer wants to find rarely purchased bundles that generate high total profit, using purchase quantities and per-item profit. Which formulation best matches the task?**
    - A) Classical frequent itemset mining with a support threshold
    - B) Weighted frequent pattern mining using only unit item weights
    - C) Utility-oriented pattern mining with internal and external utility
    - D) Closed itemset mining using only support counts
    <details><summary>Show Answer</summary>**Correct: C** — UPM combines quantity (internal utility) with unit profit (external utility), so rare but profitable bundles can qualify. Classical frequent mining ignores utility entirely, while weighted frequent mining still ignores purchase quantity.</details>

24. **[MCQ] A transaction database records uncertain item quantities rather than exact quantities. Which UPM extension is most directly relevant?**
    - A) Mining with expected or potential utility for uncertain data
    - B) Closed high-utility itemset mining for redundancy reduction
    - C) Episode mining for event sequences
    - D) High-utility occupancy mining
    <details><summary>Show Answer</summary>**Correct: A** — The survey discusses expected/potential utility for uncertain databases. Concise/closed patterns address output redundancy, episode mining targets event sequences, and utility occupancy is a different utility measure rather than the main uncertainty mechanism.</details>

25. **[Applied Design] A retail analytics team has low-support but high-profit bundles, a limited memory budget, and daily transaction updates. Explain how you would design a grounded UPM pipeline and which trade-offs you would manage.**
    <details><summary>Show Answer</summary>First define internal utility from purchase quantity and external utility from unit profit, choose the pattern forms (for example high-utility itemsets and concise closed/maximal representations), and set a `minutil` threshold with domain input. Use a safe upper bound such as TWU/remaining utility, then select an algorithm family: a compact tree or utility-list one-phase miner when candidate explosion is the bottleneck, while monitoring memory because list joins can be expensive on dense data. Because updates arrive daily, consider the survey's dynamic/stream UPM extensions or incremental maintenance, and revisit the threshold to control runtime. Evaluate candidates by exact utility and inspect the trade-off between result completeness, concise output, and memory/time cost.</details>
