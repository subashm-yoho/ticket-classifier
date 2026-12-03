# Task 3: Chain-of-thought and sampling

Model: gemini-3.5-flash-lite. Script: cot_sampling.py. Full tables and raw outputs: results.md.
Note: the "turn off hidden thinking" setting was rejected by this model (400 error), so I ran
without it. No-CoT answers used only 4 to 7 output tokens, so the model answered directly.

## A. Chain-of-thought (temperature 0)
| Problem | Expected | No CoT | Tokens | With CoT | Tokens |
|---|---|---|---|---|---|
| #1 notebook and pen | 5 | 5 (ok) | 4 | 5 (ok) | 212 |
| #2 lily pads | 47 | 47 (ok) | 5 | 47 (ok) | 116 |
| #3 pencils with discount | 10.8 | 10.8 (ok) | 7 | 10.8 (ok) | 231 |
| #4 machines and widgets | 5 | 5 (ok) | 4 | 5 (ok) | 154 |
| #5 train time | 130 | 230 (WRONG) | 6 | 130 (ok) | 304 |
| #6 easy: 3 packs of 12 | 36 | 36 (ok) | 5 | 36 (ok) | 87 |
| #7 easy: 15% of 200 | 30 | 30 (ok) | 5 | 30 (ok) | 93 |

| Group | No CoT accuracy | CoT accuracy | No CoT avg tokens | CoT avg tokens |
|---|---|---|---|---|
| 5 word problems | 4/5 | 5/5 | 5 | 203 |
| 2 easy controls | 2/2 | 2/2 | 5 | 90 |

What happened:
- CoT fixed one problem (#5, the multi-step time calculation: 230 without CoT, 130 with CoT).
- The famous trick questions (#1, #2, #4) were answered correctly without CoT. The model
  probably knows them already.
- Cost: CoT used about 40x more output tokens on the 5 word problems (203 vs 5) for +1 correct answer.
- On easy problems accuracy was the same (2/2) but CoT used about 18x more tokens (90 vs 5).

## B. Temperature (same creative prompt, 5 runs each)
| Temperature | Unique outputs | Avg similarity (1.0 = identical) | Avg words |
|---|---|---|---|
| 0.0 | 5/5 | 0.31 | 27 |
| 0.7 | 5/5 | 0.19 | 28 |
| 1.2 | 5/5 | 0.12 | 24 |

Variation:
- 0.0: All 5 sentences opened with "For thirty years, Arthur..." and used the same idea
  (the sea swallows secrets, then spits a bottle back). Only details changed (gin bottle or
  green glass, shore or lighthouse steps). Temperature 0 was not perfectly repeatable on this model.
- 0.7: Two kinds of openings: "For thirty years Arthur..." (3 runs) and "As the storm/autumn
  gale..." (2 runs). New names and images appeared (Silas, a cork sealed with wax the colour of dried blood).
- 1.2: All 5 openings were different. New ideas appeared (a parchment with his own name and
  today's date, half-expecting a ghost, a new name Elijah). One sentence ("The tide delivered the
  first whisper of a drowning man...") dropped the bottle completely, so it drifted away from the prompt.
- Similarity fell steadily from 0.31 to 0.19 to 0.12: higher temperature gives more variety
  and less control.

## C. top_p (temperature 1.0, 5 runs each)
| top_p | Unique outputs | Avg similarity | Avg words |
|---|---|---|---|
| 0.3 | 5/5 | 0.26 | 26 |
| 0.95 | 5/5 | 0.26 | 28 |

Difference: no measurable difference in this test (same similarity, same unique count).
Possible reasons: 5 samples is too few, and the word-overlap metric is noisy (temperature 1.0 with
top_p 0.95 scored 0.26 while temperature 0.7 scored 0.19, which should not happen if the metric was
precise). In theory, top_p 0.3 only allows the most likely words (safer, more similar outputs) and
0.95 allows a longer tail (more variety). Temperature changed the output much more than top_p here.
Change one of them at a time.

## Recommended settings
| Task | temperature | top_p | Notes |
|---|---|---|---|
| Extraction | 0 | 1.0 (default) | Same answer as far as possible. Temperature 0 was not perfectly repeatable, so also force JSON and validate the output. Short max tokens. No CoT. |
| Summarisation | 0.2 to 0.3 | 0.9 | Stays faithful to the source with small wording variety. No CoT. |
| Brainstorming | 0.9 to 1.2 | 0.95 | Many different ideas. Run several times and pick the best. Above 1.2 outputs can drift away from the prompt. |

## When chain-of-thought is a waste of tokens
1. Easy or one-step questions: my easy controls had the same accuracy (2/2) with 18x more tokens (5 vs 90).
2. Classification and extraction (like the ticket classifier): one step, nothing to reason through.
3. Well-known puzzles the model has already seen: #1, #2 and #4 were correct with just 4 to 5 tokens.
4. When output must be strict JSON or very short, or when cost and latency matter.
5. Creative writing: reasoning text does not make the sentence better.
Use CoT for multi-step arithmetic or logic (like #5), where the model can make a slip without it.
