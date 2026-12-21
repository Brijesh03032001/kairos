# Claim-verifier evaluation

Dataset: `evals/data/entailment_challenge.jsonl` (90 hand-written evidence/claim pairs)  
NLI model: `MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary` · default threshold 0.5 · ~7.8 ms per claim on this machine

Catch rate = unsupported sentences rejected (higher is better). False-reject rate = supported sentences wrongly rejected (lower is better). 95% Wilson intervals in brackets.

| Verifier | Catch rate ↑ | False-reject rate ↓ |
|---|---|---|
| Lexical (default) | 25% [15-38] (13/52) | 8% [3-21] (3/38) |
| NLI only | 90% [79-96] (47/52) | 0% [0-9] (0/38) |
| Lexical + NLI (`verify=nli`) | 90% [79-96] (47/52) | 5% [1-17] (2/38) |

## By category

Unfaithful categories show the share **caught**; faithful categories show the share **accepted**.

| Category | Kind | Lexical | NLI | Lexical + NLI |
|---|---|---:|---:|---:|
| paraphrase | faithful (accepted) | 100% [70-100] (9/9) | 100% [70-100] (9/9) | 100% [70-100] (9/9) |
| extract | faithful (accepted) | 100% [57-100] (5/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| compression | faithful (accepted) | 100% [70-100] (9/9) | 100% [70-100] (9/9) | 100% [70-100] (9/9) |
| number_format | faithful (accepted) | 40% [12-77] (2/5) | 100% [57-100] (5/5) | 60% [23-88] (3/5) |
| synthesis | faithful (accepted) | 100% [57-100] (5/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| negation | unfaithful (caught) | 0% [0-39] (0/6) | 100% [61-100] (6/6) | 100% [61-100] (6/6) |
| antonym | unfaithful (caught) | 0% [0-43] (0/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| role_swap | unfaithful (caught) | 0% [0-43] (0/5) | 80% [38-96] (4/5) | 80% [38-96] (4/5) |
| wrong_number | unfaithful (caught) | 100% [57-100] (5/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| wrong_entity | unfaithful (caught) | 60% [23-88] (3/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| temporal_flip | unfaithful (caught) | 0% [0-43] (0/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| causal_reversal | unfaithful (caught) | 0% [0-43] (0/5) | 20% [4-62] (1/5) | 20% [4-62] (1/5) |
| overgeneralization | unfaithful (caught) | 0% [0-43] (0/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| unsupported_addition | unfaithful (caught) | 17% [3-56] (1/6) | 100% [61-100] (6/6) | 100% [61-100] (6/6) |
| title_context | faithful (accepted) | 100% [57-100] (5/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |
| title_unsupported | unfaithful (caught) | 80% [38-96] (4/5) | 100% [57-100] (5/5) | 100% [57-100] (5/5) |

## Does the NLI score separate the two classes?

AUROC of the entailment probability: **0.9631** (dev 0.9545, test 0.9659). 0.5 = chance, 1.0 = perfect.

## Threshold chosen on one half, scored on the other

Threshold maximising catch − false-reject on the dev split (52 items): **0.5**.

| Split | Threshold | Catch rate ↑ | False-reject rate ↓ |
|---|---:|---|---|
| dev | 0.5 | 93% [79-98] (28/30) | 5% [1-22] (1/22) |
| test | 0.5 | 86% [67-95] (19/22) | 6% [1-28] (1/16) |
| test | 0.5 | 86% [67-95] (19/22) | 6% [1-28] (1/16) |

<details><summary>Threshold sweep (all items, combined verifier)</summary>

| Threshold | Catch | False-reject |
|---:|---:|---:|
| 0.05 | 0.8462 | 0.0526 |
| 0.1 | 0.8654 | 0.0526 |
| 0.15 | 0.8846 | 0.0526 |
| 0.2 | 0.8846 | 0.0526 |
| 0.25 | 0.8846 | 0.0526 |
| 0.3 | 0.9038 | 0.0526 |
| 0.35 | 0.9038 | 0.0526 |
| 0.4 | 0.9038 | 0.0526 |
| 0.45 | 0.9038 | 0.0526 |
| 0.5 | 0.9038 | 0.0526 |
| 0.55 | 0.9038 | 0.0526 |
| 0.6 | 0.9038 | 0.0789 |
| 0.65 | 0.9038 | 0.0789 |
| 0.7 | 0.9038 | 0.0789 |
| 0.75 | 0.9038 | 0.0789 |
| 0.8 | 0.9038 | 0.0789 |
| 0.85 | 0.9038 | 0.0789 |
| 0.9 | 0.9231 | 0.0789 |
| 0.95 | 0.9231 | 0.1316 |

</details>

## Unsupported sentences that still got through (at the default threshold)

| Item | Category | Claim | P(entailed) |
|---|---|---|---:|
| role_swap-04 | role_swap | The rover sent the command to mission control. | 0.856 |
| causal_reversal-01 | causal_reversal | The site once held an ancient lake because it was chosen. | 0.994 |
| causal_reversal-02 | causal_reversal | Because the capsule burned up, the heat shield failed. | 0.976 |
| causal_reversal-04 | causal_reversal | The river flooding caused heavy rain. | 0.985 |
| causal_reversal-05 | causal_reversal | An expired certificate was caused by the outage. | 0.995 |

## Supported sentences that were wrongly rejected

| Item | Category | Claim | P(entailed) | Lexical ok |
|---|---|---|---:|---|
| number_format-02 | number_format | The race starts at 6:30 in the morning. | 0.615 | False |
| number_format-03 | number_format | Q3 revenue was $4.2 million, up 34 percent year over year. | 0.669 | False |

> Small, hand-written, same-author dataset: read the intervals, not the point estimates.
