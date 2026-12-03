# Task 4: Structured output and common mistakes

Model: gemini-3.5-flash-lite, temperature 0, 5 resume paragraphs. Script: structured_output.py.
Full tables: results.md. Schema: {name: string, skills: list of strings, years_experience: number}.
Every output is checked with json.loads and a Pydantic model (strict types, so "5 years" as text fails).
JSON mode in Gemini = response_mime_type="application/json" (the equivalent of response_format).

## Part 1: plain prompting vs JSON mode
| Mode | Invalid JSON (json.loads on raw text) | Invalid after removing ``` fences | Pydantic valid | Correct values |
|---|---|---|---|---|
| Plain prompting | 5/5 | 0/5 | 4/5 | 4/5 |
| JSON mode (mime type) | 0/5 | 0/5 | 3/5 | 3/5 |
| JSON mode + schema | 0/5 | 0/5 | 5/5 | 5/5 |

Comment:
- Plain prompting: the model wrapped the JSON in markdown fences, so strict json.loads failed on all 5.
  After removing the fences the JSON was fine, so "invalid JSON" depends on how strict the parser is.
- JSON mode alone guarantees valid JSON syntax (0/5 invalid), but not my key names or types:
  only 3/5 passed the Pydantic check. It did not enforce the schema.
- JSON mode + schema gave 5/5 valid and 5/5 correct. This is the most reliable option.
- json.loads only proves "this is JSON". Pydantic proves "this is the JSON I asked for".

## Part 2: 4 bad prompts and rewrites (prompts/bad_*.txt and prompts/good_*.txt)
Tested without JSON mode, so only the prompt changes.

| Flaw | Why it is bad | Fix | Bad: Pydantic valid / correct | Rewritten |
|---|---|---|---|---|
| Vague instruction ("key details") | Model chooses its own keys | Name every field and its type | 0/5, 0/5 | 5/5, 5/5 |
| No output format | Model answers in prose | Show the exact JSON shape, forbid extra text | 0/5, 0/5 | 5/5, 5/5 |
| No examples | Model may guess formats | Add rules and one worked example | 5/5, 5/5 | 5/5, 5/5 |
| Conflicting instructions (explain first + only JSON) | Model cannot follow both | Remove the conflict: no explanation | 0/5, 0/5 | 5/5, 5/5 |

Comment:
- Three of the four bad prompts failed on all 5 resumes and the rewrites fixed all of them (0/5 to 5/5).
- "No examples" did not hurt on this model (5/5 already). A strong model works out the number and list
  formats from the instruction alone, so the added example gave no measurable gain here. Examples may still
  matter for weaker models or unusual formats.

## Bonus: confidence
| Group | Average confidence |
|---|---|
| Clear resumes | 0.97 |
| Ambiguous resumes | 0.95 |
| Correct answers | 0.96 |
| Wrong answers | 0.95 |

Verdict: not meaningful. The model gives about 0.95 to everything, including ambiguous resumes and wrong
answers, so it cannot separate good from bad outputs. It is the model's own estimate, not a calibrated
probability. Do not use it alone to decide when to trust an output. Better options: validate with Pydantic,
cross-check with a second run, or send low-evidence cases to a human.
