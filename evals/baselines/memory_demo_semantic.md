# Conversation memory: demo-corpus evaluation

19 dialogues, 41 turns, extractive answers (no model). Dataset: `evals/data/memory_dialogues.jsonl`.
Retrieval: lexical + BGE semantic; abstain below 0.3.
Small and written by the resolver's author: read the intervals; see the limits in `evals/memory_eval.py`.

## Follow-up turns (cannot stand alone)

| | answered correctly | right moment on screen* |
|---|---|---|
| stateless | 73% [48-89] (11/15) | 100% [80-100] (15/15) |
| with memory | 80% [55-93] (12/15) | 100% [80-100] (15/15) |

\* answered, or listed among the closest matches of an abstention: the system may rightly decline to *assert* an answer whose key words it cannot find in the evidence, yet still point at the right moment. Moments listed per turn (so this cannot be explained by listing more): 5.0 stateless, 5.0 with memory. **Not informative in this configuration:** both arms list nearly every retrieved moment (a dense signal returns its top-k for any query), so 'on screen' cannot discriminate; read the lexical-only baseline for that column.

* **fixed by memory:** 1
  * How high up is that?
* **broken by memory:** 0
* **wrong either way:** 3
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

* stateless 79% [57-91] (15/19), with memory 84% [62-94] (16/19)
