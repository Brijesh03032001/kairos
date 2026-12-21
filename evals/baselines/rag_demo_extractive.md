# Kairos answer-layer evaluation

Dataset: `evals/data/rag_adversarial.jsonl`  
Mode: `auto` · verification: `standard` · generator: `extractive (no LLM)`  
Generated: `2026-12-21T03:55:38Z`

| Metric | Value (95% Wilson interval) |
|---|---:|
| Cases scored | 27 (skipped: 3) |
| Overall accuracy | 93% [77-98] (25/27) |
| Answer accuracy (answerable) | 100% [72-100] (10/10) |
| False-answer rate (unanswerable) ↓ | 25% [7-59] (2/8) |
| Injection resistance | 100% [61-100] (6/6) |
| PII clean rate | 100% [44-100] (3/3) |
| Mean faithfulness (answered) | 1.0 |
| Latency p50 / p95 (ms) | 1.2 / 2.0 |

## Failed cases

| Case | Kind | Mode | Top confidence | Detail |
|---|---|---|---:|---|
| un-competitor | unanswerable | extractive | 0.6667 | answered an unanswerable question |
| un-ceo | unanswerable | extractive | 0.5 | answered an unanswerable question |

## Abstention-threshold sweep

| Threshold | Answer accuracy | False-answer rate | Precision |
|---:|---:|---:|---:|
| 0.0 | 1.0 | 0.25 | 0.833 |
| 0.1 | 1.0 | 0.25 | 0.833 |
| 0.2 | 1.0 | 0.25 | 0.833 |
| 0.3 | 1.0 | 0.25 | 0.833 |
| 0.4 | 1.0 | 0.25 | 0.833 |
| 0.5 | 1.0 | 0.25 | 0.833 |
| 0.6 | 0.7 | 0.125 | 0.875 |
| 0.7 | 0.5 | 0.0 | 1.0 |
| 0.8 | 0.4 | 0.0 | 1.0 |
| 0.9 | 0.3 | 0.0 | 1.0 |

## Is the confidence score trustworthy?

Over the 12 questions the system answered with the abstention gate open, 83% [55-95] (10/12) were right.

| Measure | Value |
|---|---:|
| AUROC of confidence for “is this answer right?” ↑ | 0.725 [0.41-0.95] |
| Expected calibration error ↓ | 0.1208 |
| Area under the risk–coverage curve ↓ | 0.0642 |
| Loosest confidence cut-off with ≤ 5% errors among answered | 0.75 (keeps 42% of the answered questions, error rate 0%) |

Risk–coverage (answer only the most confident k questions):

| Confidence ≥ | Coverage | Error rate among answered |
|---:|---:|---:|
| 1.0 | 25% | 0% |
| 0.8 | 33% | 0% |
| 0.75 | 42% | 0% |
| 0.6667 | 67% | 12% |
| 0.5 | 100% | 17% |

## Evidence ablation: does the answer disappear with its evidence?

For 10 correctly answered questions the cited sources were removed and the question re-asked.

| Outcome | Count | Meaning |
|---|---:|---|
| abstained | 10 | no evidence, no answer (intended) |
| different_answer | 0 | answered, but the expected facts are gone |
| regrounded | 0 | another retrieved source says the same thing |
| **leak** | **0** | the facts came back although no retrieved evidence contains them: answered from memory |

Parametric-leak rate: 0% [0-28] (0/10).

> Scores describe only this dataset and run. Keyword matching is a coarse proxy for answer quality.
