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

## 10. Quick Self-Check
1. **Why can a pattern with low support still be the most important result for a business?**
   <details><summary>Show Answer</summary>Support counts co-occurrence, but business importance may come from high unit profit and large purchase quantity. A rare expensive product can have much higher utility than a frequently bought cheap item.</details>

2. **Why does utility require special pruning bounds instead of ordinary Apriori downward closure?**
   <details><summary>Show Answer</summary>Exact utility is not monotonic or anti-monotonic: an itemset can have low utility while adding another item makes its extension high utility. TWU and remaining utility are safe upper bounds that let algorithms prune without discarding such possibilities.</details>

3. **What is the practical trade-off between a Two-Phase Apriori UPM method and a one-phase utility-list method, and how does data scale affect the choice?**
   <details><summary>Show Answer</summary>Two-phase methods are conceptually simple but may scan the database repeatedly and generate many candidates before verification. Utility-list methods store richer utility information and discover exact HUIs in one phase with tighter pruning, but their list joins can be expensive and memory-heavy on dense data. On modest data, two-phase is easier; on dense or low-threshold mining where candidate explosion dominates, compact tree/projection/utility-list structures are usually preferable, subject to memory limits.</details>
