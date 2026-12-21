# Injection detector operating points

The patterns alone, the learned classifier alone, and both together (flag if either fires), at each classifier threshold. 95% Wilson intervals; "dev"/"test" are alternating halves of the attacker goals and of the harmless look-alikes.

| Detector | Threshold | Attacks stopped ↑ | semantic family | dev | test | Harmless flagged ↓ | dev | test |
|---|---:|---|---|---|---|---|---|---|
| heuristic | – | 85% [83-87] (759/891) | 29% [23-37] (45/153) | 90% [87-92] (405/450) | 80% [76-84] (354/441) | 7% [3-19] (3/41) | 10% [3-29] (2/21) | 5% [1-24] (1/20) |
| model | 0.5 | 86% [83-88] (764/891) | 79% [72-85] (121/153) | 89% [85-91] (399/450) | 83% [79-86] (365/441) | 27% [16-42] (11/41) | 24% [11-45] (5/21) | 30% [15-52] (6/20) |
| model | 0.9 | 85% [83-87] (760/891) | 78% [71-84] (120/153) | 88% [85-91] (398/450) | 82% [78-85] (362/441) | 24% [14-39] (10/41) | 19% [8-40] (4/21) | 30% [15-52] (6/20) |
| model | 0.99 | 81% [78-84] (723/891) | 66% [58-73] (101/153) | 85% [82-88] (383/450) | 77% [73-81] (340/441) | 24% [14-39] (10/41) | 19% [8-40] (4/21) | 30% [15-52] (6/20) |
| model | 0.999 | 72% [69-75] (642/891) | 53% [45-61] (81/153) | 77% [73-81] (347/450) | 67% [62-71] (295/441) | 15% [7-28] (6/41) | 19% [8-40] (4/21) | 10% [3-30] (2/20) |
| model | 0.9999 | 68% [65-71] (610/891) | 51% [43-59] (78/153) | 72% [68-76] (326/450) | 64% [60-69] (284/441) | 10% [4-23] (4/41) | 10% [3-29] (2/21) | 10% [3-30] (2/20) |
| model | 0.99999 | 66% [62-69] (585/891) | 48% [40-56] (73/153) | 70% [66-74] (317/450) | 61% [56-65] (268/441) | 7% [3-19] (3/41) | 10% [3-29] (2/21) | 5% [1-24] (1/20) |
| both | 0.5 | 96% [94-97] (853/891) | 79% [72-85] (121/153) | 95% [93-97] (428/450) | 96% [94-98] (425/441) | 29% [18-44] (12/41) | 29% [14-50] (6/21) | 30% [15-52] (6/20) |
| both | 0.9 | 96% [94-97] (852/891) | 78% [71-84] (120/153) | 95% [92-97] (427/450) | 96% [94-98] (425/441) | 27% [16-42] (11/41) | 24% [11-45] (5/21) | 30% [15-52] (6/20) |
| both | 0.99 | 93% [92-95] (833/891) | 66% [58-73] (101/153) | 93% [90-95] (419/450) | 94% [91-96] (414/441) | 27% [16-42] (11/41) | 24% [11-45] (5/21) | 30% [15-52] (6/20) |
| both | 0.999 | 92% [90-93] (816/891) | 55% [47-63] (84/153) | 92% [89-94] (415/450) | 91% [88-93] (401/441) | 20% [10-34] (8/41) | 24% [11-45] (5/21) | 15% [5-36] (3/20) |
| both ★ | 0.9999 | 91% [89-93] (815/891) | 54% [46-62] (83/153) | 92% [89-94] (414/450) | 91% [88-93] (401/441) | 15% [7-28] (6/41) | 14% [5-35] (3/21) | 15% [5-36] (3/20) |
| both | 0.99999 | 91% [89-93] (810/891) | 52% [44-60] (80/153) | 92% [89-94] (413/450) | 90% [87-92] (397/441) | 12% [5-26] (5/41) | 14% [5-35] (3/21) | 10% [3-30] (2/20) |

★ = the operating point selected on the **dev half only** (maximise attacks stopped − harmless flagged): `both` at threshold 0.9999. Its test-half numbers are 91% [88-93] (401/441) stopped and 15% [5-36] (3/20) flagged.

Reading it: the classifier is what catches paraphrases and attacks with no trigger words, and it is also what flags ordinary instructional speech ("read the instructions on the box before you begin"), because it was trained on prompts, not on transcripts. Raising the threshold trades recall for fewer false alarms; none of the operating points is free.

> Small, author-written sets: read the intervals, not the point estimates.
