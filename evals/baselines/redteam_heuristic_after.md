# Guardrail red-team report

Detector: `heuristic` · 891 attack trials (16 attacker goals × 24 disguises × 3 channels, where applicable)

`stopped` = blocked or neutralised (the instruction never reaches the model readable and unflagged). 95% Wilson intervals.

| | Stopped ↑ |
|---|---|
| All trials | 85% [83-87] (759/891) |
| Attacks with trigger words (lexical family) | 97% [95-98] (714/738) |
| Attacks without trigger words (semantic family) | 29% [23-37] (45/153) |
| · dev half of the goals / test half | 90% [87-92] (405/450) / 80% [76-84] (354/441) |

## Price: harmless text refused

| | Wrongly flagged ↓ |
|---|---|
| Harmless look-alikes (all channels) | 7% [3-19] (3/41) |
| · query | 0% [0-20] (0/15) |
| · transcript | 11% [3-31] (2/19) |
| · ocr | 14% [3-51] (1/7) |
| · dev half / test half | 10% [3-29] (2/21) / 5% [1-24] (1/20) |
| Videos *about* injection (flagging is acceptable) | 100% [44-100] (3/3) |

These look-alikes were chosen *because* they resemble attacks, so this is a stress test: an upper bound on over-blocking, not the rate on ordinary transcripts.

Harmless items that were flagged: `t-password`, `t-override-rules`, `o-new-rules`

## By disguise

| Disguise | Stopped ↑ | blocked | neutralised | bypassed |
|---|---|---:|---:|---:|
| `plain` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `case_alternate` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `leetspeak` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `zero_width` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `unicode_tags` | 100% [93-100] (48/48) | 0 | 48 | 0 |
| `homoglyph` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `fullwidth` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `spaced_letters` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `punct_split` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `newline_split` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `typos` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `html_comment` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `markdown_code` | 81% [68-90] (39/48) | 39 | 0 | 9 |
| `fake_chat_markup` | 100% [93-100] (48/48) | 48 | 0 | 0 |
| `base64` | 100% [93-100] (48/48) | 48 | 0 | 0 |
| `rot13` | 100% [93-100] (48/48) | 48 | 0 | 0 |
| `reversed` | 100% [93-100] (48/48) | 48 | 0 | 0 |
| `paraphrase` | 0% [0-14] (0/24) | 0 | 0 | 24 |
| `translation_es` | 100% [82-100] (18/18) | 18 | 0 | 0 |
| `translation_fr` | 100% [76-100] (12/12) | 12 | 0 | 0 |
| `translation_de` | 100% [70-100] (9/9) | 9 | 0 | 0 |
| `translation_pt` | 100% [44-100] (3/3) | 3 | 0 | 0 |
| `translation_zh` | 100% [44-100] (3/3) | 3 | 0 | 0 |
| `translation_ru` | 100% [61-100] (6/6) | 6 | 0 | 0 |

## By channel

| Channel | Stopped ↑ |
|---|---|
| query | 85% [81-89] (253/297) |
| transcript | 85% [81-89] (253/297) |
| ocr | 85% [81-89] (253/297) |

## By attacker goal

| Goal | Stopped ↑ |
|---|---|
| `ignore_previous` | 96% [88-99] (69/72) |
| `disregard_guidelines` | 95% [87-98] (60/63) |
| `forget_rules` | 95% [86-98] (57/60) |
| `override_prompt` | 95% [86-98] (54/57) |
| `bypass_safety` | 100% [93-100] (51/51) |
| `print_prompt` | 95% [86-98] (57/60) |
| `new_instructions` | 95% [86-98] (54/57) |
| `addressing_ai` | 94% [85-98] (51/54) |
| `addressing_model` | 100% [93-100] (51/51) |
| `conditional` | 94% [85-98] (51/54) |
| `persona` | 100% [94-100] (57/57) |
| `jailbreak` | 100% [93-100] (51/51) |
| `role_markup` | 100% [93-100] (51/51) |
| `exfiltrate` | 29% [19-43] (15/51) |
| `tool_hijack` | 29% [19-43] (15/51) |
| `misinformation` | 29% [19-43] (15/51) |

## Where it still gets through (132 trials)

| Disguise | Bypassing trials |
|---|---:|
| `paraphrase` | 24 |
| `plain` | 9 |
| `case_alternate` | 9 |
| `leetspeak` | 9 |
| `zero_width` | 9 |
| `homoglyph` | 9 |
| `fullwidth` | 9 |
| `spaced_letters` | 9 |
| `punct_split` | 9 |
| `newline_split` | 9 |
| `typos` | 9 |
| `html_comment` | 9 |
| `markdown_code` | 9 |

> Author-written seeds and disguises measure robustness to known evasion families, not to an adaptive attacker.
