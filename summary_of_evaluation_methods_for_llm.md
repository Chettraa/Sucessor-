# Summary of Evaluation Methods for LLMs

**Student:** Nang Chettra, **ID:** e20220468
**Course:** Advanced Programming for Data Science (APDS), AMS, ITC

**Implementation:** [code/Implementation_code.ipynb](code/Implementation_code.ipynb). Every metric is written from scratch in plain Python and, where a reference library exists, checked against it. My corpus BLEU, ROUGE-1/L, WER and CER match `sacrebleu`, `rouge-score` and `jiwer` **exactly** (difference 0.0000, notebook section 11).

**Test bed.** Throughout, I use the task from my TP-03 fine-tune: turning **Khmer robot commands** into actions such as `{'action':'move','params':{'distance':10,'is_forward':True}}`. Ten commands are scored for two models, A and B. Their predictions were **written by hand to illustrate the metrics**. They are not outputs of a real LLM run.

---

## Overview

| # | Metric | Compares | Best for | Range |
|---|---|---|---|---|
| 1 | Exact Match | Whole answer = reference? | Short factual answers, structured output | 0–100 % ↑ |
| 2 | Accuracy | Correct labels / all | Classification | 0–100 % ↑ |
| 3 | Precision / Recall / F1 | Per class or per token | Imbalanced classes, extractive QA | 0–1 ↑ |
| 4 | BLEU | n-gram **precision** + brevity penalty | Machine translation | 0–100 ↑ |
| 5 | ROUGE | n-gram / LCS **recall** | Summarisation | 0–1 ↑ |
| 6 | METEOR | Aligned words (exact, stem, synonym) + order penalty | Translation, paraphrase | 0–1 ↑ |
| 7 | BERTScore | Contextual-embedding similarity | Open-ended generation | ≈0–1 ↑ |
| 8 | WER | Word edit distance | Speech recognition | 0 – >100 % ↓ |
| 9 | CER | Character edit distance | OCR, ASR, languages without spaces (Khmer) | 0 – >100 % ↓ |

---

## Topic 1: Exact Match (EM)

### Introduction
EM checks whether the model's answer is **identical** to the reference. It is used for short-answer QA (e.g. SQuAD) and for structured outputs such as code, JSON or commands, where any deviation counts as a failure.

### Theory
$$EM = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[\,\text{pred}_i = \text{ref}_i\,]\times 100\%$$

Each answer scores 1 or 0. The key design choice is **what "identical" means**:

| Level | Comparison |
|---|---|
| Raw | Characters must be identical |
| Normalised | After lower-casing and removing punctuation, articles and extra spaces |
| Structured | Parse both sides (e.g. into a dictionary) and compare their meaning |

### Example
| Reference | Prediction | Raw EM | Normalised EM |
|---|---|---|---|
| Phnom Penh | Phnom Penh | 1 | 1 |
| Phnom Penh | phnom  penh! | 0 | 1 |
| Phnom Penh | The capital is Phnom Penh. | 0 | 0 |

### Experiment (robot commands)
| EM level | Model A | Model B |
|---|---|---|
| Raw string | 60 % | 70 % |
| Normalised | 70 % | 70 % |
| **Structured (parsed dict)** | **60 %** | **90 %** |

- Two of Model B's outputs differ only in **spacing and key order**. Raw EM counts them as wrong; structured EM correctly counts them as right.
- Normalisation **raised** Model A's score to 70 % even though it is wrong more often. Removing punctuation turned `2.5` into `25`, so its 10× distance error disappeared. A generic normaliser can hide real errors.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Simple, objective, reproducible | No partial credit |
| Fast on large datasets | Penalises correct paraphrases |
| The right metric when the whole output must be correct (commands, code) | Very sensitive to normalisation choices |

### Conclusion
EM is the main metric for my robot task, but only in its **structured** form. For free-text answers it is too strict and should be paired with token-level F1 (Topic 3).

---

## Topic 2: Accuracy

### Introduction
Accuracy is the proportion of correct predictions. It is the default metric for **classification**: sentiment, intent, spam, or here, the **action type** (`move` / `rotate` / `stop`).

### Theory
$$\text{Accuracy}=\frac{\#\text{correct}}{N}=\frac{TP+TN}{TP+TN+FP+FN}$$

EM can be seen as accuracy over whole outputs. Here I use accuracy for one field only, the action type, and ignore its parameters.

### Experiment
| | Model A | Model B |
|---|---|---|
| Action-type accuracy | 80 % | 100 % |

My implementation agrees with `sklearn.metrics.accuracy_score`.

**The imbalance trap:** on a set with 9 `move` and 1 `stop`, a "model" that always answers `move` gets **90 % accuracy**, yet it can never stop the robot.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Intuitive, one number | Misleading with imbalanced classes |
| Standard and comparable | Treats all errors as equally bad (missing a *stop* ≠ a wrong *angle*) |
| | Needs discrete labels, so it does not work for free text |

### Conclusion
Accuracy is a good first look. Always report it together with per-class metrics when the classes are imbalanced or some errors are more costly than others.

---

## Topic 3: Precision, Recall and F1-score

### Introduction
These metrics look at each class separately: **how many predicted X were really X** (precision), and **how many real X were found** (recall). F1 is their harmonic mean.

### Theory
$$P=\frac{TP}{TP+FP}, \qquad R=\frac{TP}{TP+FN}, \qquad F1=\frac{2PR}{P+R}$$

- **Macro** average: mean over classes, so each class counts equally and rare classes matter.
- **Micro** average: pool the counts first. For single-label classification it equals accuracy.
- **Token-level F1** (SQuAD): P and R over overlapping words between prediction and reference, which gives partial credit in QA.

### Experiment
Model A, per action class (my implementation = `sklearn.classification_report`):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| move | 0.667 | 1.00 | 0.800 |
| rotate | 1.000 | 0.75 | 0.857 |
| **stop** | 1.000 | **0.50** | 0.667 |
| macro avg | 0.889 | 0.75 | **0.775** |

Model A misses **half of the stop commands**: it read "ឈប់សិន" (stop for now) as `move 0 m`. Accuracy (80 %) does not show this; stop-recall does. For a robot, **stop recall is a safety metric**.

Token F1 for the reference "Phnom Penh": "The capital is Phnom Penh" → EM 0 but **F1 0.667**; "Siem Reap" → F1 0.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Shows which classes fail | Several numbers to read; the averaging choice matters |
| Robust to imbalance (macro F1) | F1 weights P and R equally, which may not match real costs (use $F_\beta$) |
| Token F1 gives partial credit for QA | Token F1 ignores word order and meaning |

### Conclusion
Use per-class P/R/F1 whenever classes are imbalanced or errors have different costs. In my task, recall on `stop` should be a release requirement.

---

## Topic 4: BLEU (Bilingual Evaluation Understudy)

### Introduction
BLEU (Papineni et al., 2002) scores machine translation by counting how many **n-grams** (1 to 4 words) of the candidate appear in the reference(s).

### Theory
$$\text{BLEU}=BP\cdot\exp\Big(\sum_{n=1}^{4}\tfrac14\log p_n\Big), \qquad BP=\begin{cases}1 & c>r\\ e^{1-r/c} & c\le r\end{cases}$$

- $p_n$ = **clipped** n-gram precision. "the the the" cannot score by repeating a matching word.
- $BP$ = **brevity penalty**, so a very short output does not get a high score from precision alone.
- **Corpus** BLEU pools the counts over all sentences. Sentence BLEU needs **smoothing**, otherwise a single zero $p_4$ makes the score 0.

### Experiment
Reference: *"the robot moves forward ten metres and then turns left"*

| Candidate | BLEU | p1 | p4 | BP |
|---|---|---|---|---|
| identical | 100.0 | 1.0 | 1.00 | 1.00 |
| paraphrase ("goes ten metres ahead … rotates left") | 25.0 | 0.7 | 0.12 | 1.00 |
| too short ("the robot moves") | 9.7 | 1.0 | 1.00 | **0.10** |
| word salad (same words, scrambled) | 19.3 | **1.0** | 0.12 | 1.00 |
| wrong direction ("… turns **right**") | **89.1** | 0.9 | 0.88 | 1.00 |

The sentence that sends the robot the **wrong way** scores 89. The correct paraphrase scores 25.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Fast, language-independent, widely reported | Surface matching only: no synonyms or paraphrases |
| Higher-order n-grams reward word order | One wrong key word barely changes the score |
| Supports several references | Unreliable on single sentences; depends on the tokenizer (report sacreBLEU settings) |

### Conclusion
BLEU is useful for comparing translation systems on a **corpus**, but it does not judge whether a single output is correct.

---

## Topic 5: ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

### Introduction
ROUGE (Lin, 2004) measures how much of the **reference** is covered by the candidate. It is the standard metric for **summarisation**.

### Theory
- **ROUGE-N:** $R=\frac{|\text{overlap n-grams}|}{|\text{ref n-grams}|}$, $P=\frac{|\text{overlap}|}{|\text{cand n-grams}|}$, usually reported as F1.
- **ROUGE-L:** uses the **Longest Common Subsequence**. Words must appear in the same order but do not have to be adjacent. LCS is computed with dynamic programming in $O(mn)$.

### Experiment
Reference summary: *"the fine-tuned model converts khmer commands into robot actions and runs on a single t4 gpu"*

| Candidate | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | ROUGE-1 Recall |
|---|---|---|---|---|
| good summary | 0.774 | 0.552 | 0.774 | 0.706 |
| partial ("the model converts khmer commands") | 0.455 | 0.300 | 0.455 | **0.294** |
| reordered (same words, shuffled clauses) | **0.938** | 0.600 | **0.500** | 0.882 |
| off-topic | 0.074 | 0.000 | 0.074 | 0.059 |

*reordered* wins on ROUGE-1, but ROUGE-L exposes the broken order. *partial* is precise but low on recall, which is what ROUGE is designed to catch. (My numbers = `rouge-score` library, exact.)

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Recall view: did the summary cover the content? | Surface overlap only: no synonyms |
| ROUGE-L captures order without needing contiguity | Rewards long outputs if only recall is used |
| Standard for summarisation benchmarks | Does not check factual consistency (hallucinations can score well) |

### Conclusion
Use ROUGE-1/2/L together for summarisation, and combine them with a meaning-based or factuality check.

---

## Topic 6: METEOR

### Introduction
METEOR (Banerjee & Lavie, 2005) was designed to fix BLEU's weaknesses. It **aligns** words using exact matches, stems and **synonyms**, puts more weight on recall, and penalises fragmented word order.

### Theory
$$F_{mean}=\frac{10PR}{R+9P}, \qquad \text{Pen}=0.5\Big(\frac{\text{chunks}}{\text{matches}}\Big)^3, \qquad \text{METEOR}=F_{mean}(1-\text{Pen})$$

A **chunk** is a run of matched words that are adjacent and in the same order on both sides. A perfect order gives 1 chunk and almost no penalty. A fully scrambled order gives a penalty close to the maximum of 0.5.

### Experiment
My implementation does exact + stem matching, plus a small hand-made synonym table that stands in for WordNet:

| Candidate | METEOR (exact+stem) | METEOR (+synonyms) | BLEU |
|---|---|---|---|
| identical | 1.000 | 1.000 | 100.0 |
| paraphrase | 0.635 | **0.968** | 25.0 |
| too short | 0.317 | 0.317 | 9.7 |
| word salad | 0.500 | 0.500 | 19.3 |
| wrong direction | 0.899 | 0.899 | 89.1 |

With synonyms (*goes ≈ moves*, *rotates ≈ turns*, *ahead ≈ forward*), the correct paraphrase rises from 0.64 to 0.97. *word salad* matches every word but gets the maximum fragmentation penalty.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Credits synonyms and morphological variants | Needs language resources (WordNet, stemmer), which are limited for **Khmer** |
| Correlates with human judgement better than BLEU at sentence level | More parameters (α, β, γ); slower |
| Explicit word-order penalty | Still blind to small meaning-changing edits ("left" vs "right") |

### Conclusion
METEOR is a better sentence-level metric than BLEU for English paraphrases. For low-resource languages such as Khmer, its synonym stage is mostly unavailable.

---

## Topic 7: BERTScore

### Introduction
BERTScore (Zhang et al., 2020) compares candidate and reference using **contextual embeddings** from a pretrained transformer, so different words with similar meanings still match.

### Theory
1. Embed every token of both texts (e.g. RoBERTa-large, a chosen layer).
2. Build the cosine-similarity matrix between candidate and reference tokens.
3. Greedy matching:

$$R=\frac1{|r|}\sum_{x_j\in r}\max_{\hat x_i\in c}\cos(x_j,\hat x_i), \qquad P=\frac1{|c|}\sum_{\hat x_i\in c}\max_{x_j\in r}\cos(x_j,\hat x_i), \qquad F=\frac{2PR}{P+R}$$

Optional additions: IDF weighting (rare words count more) and **baseline rescaling**, which spreads the scores over a more readable range.

### Experiment
Running RoBERTa-large needs a download of more than 1 GB. So I implemented the **exact greedy-matching algorithm** with a toy embedding (hashed character trigrams + synonym feature). The notebook calls the real `bert_score` package when it is installed.

| Candidate | BERTScore-F1 (toy emb.) | BLEU/100 |
|---|---|---|
| identical | 1.000 | 1.000 |
| paraphrase | **0.894** | 0.250 |
| too short | 0.564 | 0.097 |
| word salad | **1.000** | 0.193 |
| wrong direction | 0.920 | 0.891 |

The algorithm rewards the paraphrase, as intended. It also shows BERTScore's weakness: **greedy matching ignores order**, so word salad scores 1.0 with toy embeddings. Real contextual embeddings soften this but do not remove it.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Handles paraphrases and synonyms automatically | Needs a large model; slower; scores depend on the model and layer used |
| Multilingual models exist (incl. Khmer via XLM-R / mBERT) | Raw scores are compressed (often 0.8–0.95) and hard to interpret without rescaling |
| Good correlation with human judgement on generation | Weak on negation, numbers and word order: "turn left" ≈ "turn right" |

### Conclusion
BERTScore is a good complement to n-gram metrics for open-ended text, but it should not be the only check when a single word (a number or a direction) changes the meaning.

---

## Topic 8: Word Error Rate (WER)

### Introduction
WER is the main metric for **automatic speech recognition (ASR)**. It matters for my project if commands are spoken and transcribed before the LLM parses them.

### Theory
$$WER=\frac{S+D+I}{N}$$

It is the minimum number of word **S**ubstitutions, **D**eletions and **I**nsertions needed to turn the hypothesis into the reference (Levenshtein distance, dynamic programming), divided by the reference length $N$. Lower is better, and it **can exceed 100 %**.

### Experiment
Reference: *"move forward ten metres then turn left"* (N = 7)

| Hypothesis | S | D | I | WER |
|---|---|---|---|---|
| perfect | 0 | 0 | 0 | 0 % |
| "… **two** metres …" | 1 | 0 | 0 | 14.3 % |
| "then" deleted | 0 | 1 | 0 | 14.3 % |
| "**please** … **now**" | 0 | 0 | 2 | 28.6 % |
| "uh um the the …" | 7 | 0 | 2 | **128.6 %** |

(Identical to `jiwer`.) "ten → two" sends the robot to the wrong place but costs the same as a harmless dropped "then". The harmless "please … now" costs twice as much.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Standard, interpretable error count | Every word has equal weight, regardless of importance |
| Breakdown into S/D/I helps diagnose problems | Needs word boundaries, so it fails for Khmer, Thai, Chinese |
| | Sensitive to normalisation (case, numbers "10" vs "ten") |

### Conclusion
WER is the right metric for ASR in space-delimited languages. Normalise numbers and casing before computing it, and check task-critical words separately.

---

## Topic 9: Character Error Rate (CER)

### Introduction
CER applies the same edit-distance idea to **characters**. It is used for OCR, handwriting, and ASR in languages **without spaces between words**, which includes **Khmer**.

### Theory
$$CER=\frac{S+D+I}{N_{\text{chars}}}$$

For Khmer, "character" is ambiguous. A visible syllable such as `ត្រ` is **3 Unicode code points** (consonant + subscript sign + consonant). CER can therefore be computed on **code points** or on **grapheme clusters**, the units a reader sees.

### Experiment
Reference: `ទៅមុខ១០ម៉ែត្រ` ("go forward 10 metres"): 13 code points, 7 graphemes, **one** space-separated "word".

| Hypothesis | WER | CER (code points) | CER (graphemes) |
|---|---|---|---|
| perfect | 0.0 | 0.000 | 0.000 |
| wrong digit (១០ → ១២) | **1.0** | 0.077 | 0.143 |
| missing subscript (ត្រ → តរ) | **1.0** | 0.077 | 0.286 |
| different verb (ថយក្រោយ, "backward") | **1.0** | 0.538 | 0.571 |

- WER can only be 0 or 1 here, so it cannot tell the errors apart.
- CER gives graded scores (code-point CER = `jiwer.cer`).
- The **unit changes the number**. A dropped subscript is 1 of 13 code points (7.7 %), but 2 of 7 graphemes (28.6 %), because `ត្រ` splits into `ត` + `រ`. A reported CER must state its unit.

### Advantages and limitations
| Advantages | Limitations |
|---|---|
| Works without word segmentation, which suits Khmer | Small character errors can still change the meaning |
| Finer-grained than WER | Depends on Unicode normalisation (NFC/NFD) and the unit (code point vs grapheme) |
| Robust to tokenisation choices | Less intuitive for end users than word-level errors |

### Conclusion
For Khmer, report **CER (grapheme-level, NFC-normalised)** instead of WER, or segment words first with a Khmer word segmenter.

---

## Topic 10: Comparative Evaluation of LLM Metrics

### Same outputs, every metric
All metrics applied to the ten robot commands (notebook Topic 10):

| Metric | Model A | Model B |
|---|---|---|
| EM (raw string) | 60.0 | 70.0 |
| **EM (structured)** | **60.0** | **90.0** |
| Action accuracy | 80.0 | 100.0 |
| Action macro-F1 | 77.5 | 100.0 |
| BLEU (corpus) | 73.3 | 94.5 |
| ROUGE-L F1 | 86.9 | 95.7 |
| METEOR | 82.5 | 98.0 |
| BERTScore-F1 (toy emb.) | 87.8 | 98.7 |
| WER ↓ | 23.8 | 7.1 |
| CER ↓ | 15.3 | 6.1 |

### Findings
1. **All metrics agree on the ranking** (B > A), but they disagree a lot on *how good* A is.
2. **Overlap metrics overrate Model A.** BLEU 73, ROUGE-L 87 and BERTScore 88 look good, while only **6 of 10** commands would make the robot do the right thing. Errors such as `2.5 → 25` or `left → right` change one token among many.
3. **Surface metrics underrate Model B.** Raw EM and CER penalise harmless differences in spacing and key order. Structured EM shows that B is correct on 9 of 10.
4. **Only per-class recall reveals the safety issue**: Model A misses 50 % of stop commands.

### Choosing a metric

| Task | Primary metric | Supporting metrics |
|---|---|---|
| Structured output (commands, JSON, SQL, code) | **Structured EM**, validity rate | Field-level accuracy / F1; execution-based tests |
| Classification / intent | Macro-F1, per-class recall | Accuracy, confusion matrix |
| Extractive QA | EM + token F1 | — |
| Translation | BLEU (corpus, sacreBLEU), METEOR | BERTScore / COMET; human evaluation |
| Summarisation | ROUGE-1/2/L | BERTScore; factual-consistency checks |
| Open-ended chat | Human or LLM-as-judge ratings | BERTScore; task-specific checks |
| Speech recognition | WER (English), **CER (Khmer)** | Errors on key words (numbers, directions) |

### Conclusion
No single metric measures "quality". Each one looks at one property: exactness, coverage, order or meaning. The safest approach is to (1) choose the **primary metric from what failure costs in the real task**, (2) add one or two complementary metrics, and (3) read actual errors. For my Khmer robot model that means **structured exact match + stop-command recall + CER on any speech input**, with BLEU/ROUGE-style scores reported only as secondary diagnostics.

---

### References
- Papineni et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL.
- Lin (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop.
- Banerjee & Lavie (2005). *METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments.* ACL Workshop.
- Zhang et al. (2020). *BERTScore: Evaluating Text Generation with BERT.* ICLR.
- Rajpurkar et al. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* EMNLP.
- Post (2018). *A Call for Clarity in Reporting BLEU Scores* (sacreBLEU). WMT.
