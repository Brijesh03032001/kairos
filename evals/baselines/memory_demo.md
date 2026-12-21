# Conversation memory: demo-corpus evaluation

19 dialogues, 41 turns, extractive answers (no model). Dataset: `evals/data/memory_dialogues.jsonl`.
Retrieval: lexical only; abstain below 0.3.
Small and written by the resolver's author: read the intervals; see the limits in `evals/memory_eval.py`.

## Follow-up turns (cannot stand alone)

| | answered correctly | right moment on screen* |
|---|---|---|
| stateless | 67% [42-85] (10/15) | 67% [42-85] (10/15) |
| with memory | 73% [48-89] (11/15) | 100% [80-100] (15/15) |

\* answered, or listed among the closest matches of an abstention: the system may rightly decline to *assert* an answer whose key words it cannot find in the evidence, yet still point at the right moment. Moments listed per turn (so this cannot be explained by listing more): 0.67 stateless, 1.0 with memory.

* **fixed by memory:** 1
  * Where?
* **broken by memory:** 0
* **wrong either way:** 4
  * How high up is that?
  * How long will that take?
  * And what was the total?
  * What features does it have?

## Standalone turns that follow other turns (memory must not touch them)

| | answered correctly | right moment on screen |
|---|---|---|
| stateless | 100% [65-100] (7/7) | 100% [65-100] (7/7) |
| with memory | 100% [65-100] (7/7) | 100% [65-100] (7/7) |

* **broken by memory:** 0

## Follow-up detection

* precision 100% [77-100] (13/13), recall 87% [62-96] (13/15)
* false positives: none
* missed: The shadow too?, Year over year?

## Whole dialogues answered correctly

* stateless 74% [51-88] (14/19), with memory 79% [57-91] (15/19)
