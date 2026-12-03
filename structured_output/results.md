# Task 4 results (model: gemini-3.5-flash-lite, temperature 0, 5 resumes)

## Part 1: plain prompting vs JSON mode

| Mode | Invalid JSON (json.loads on raw text) | Invalid JSON after removing ``` fences | Pydantic valid | Correct values |
|---|---|---|---|---|
| plain prompting | 5/5 | 0/5 | 4/5 | 4/5 |
| JSON mode (mime type) | 0/5 | 0/5 | 3/5 | 3/5 |
| JSON mode + schema | 0/5 | 0/5 | 5/5 | 5/5 |

## Part 2: bad prompts vs rewrites (no JSON mode, so only the prompt changes)

| Flaw | Version | Valid JSON (raw) | Pydantic valid | Correct values |
|---|---|---|---|---|
| 1 vague instruction | bad | 0/5 | 0/5 | 0/5 |
| 1 vague instruction | rewritten | 5/5 | 5/5 | 5/5 |
| 2 no output format | bad | 0/5 | 0/5 | 0/5 |
| 2 no output format | rewritten | 5/5 | 5/5 | 5/5 |
| 3 no examples | bad | 5/5 | 5/5 | 5/5 |
| 3 no examples | rewritten | 5/5 | 5/5 | 5/5 |
| 4 conflicting instructions | bad | 0/5 | 0/5 | 0/5 |
| 4 conflicting instructions | rewritten | 5/5 | 5/5 | 5/5 |

### Example of what the bad prompts returned (first failing output)
- 1 vague instruction: ````json {   "name": "Arun Kumar",   "title": "Software Engineer",   "years_of_experience": 5,   "skills": [     "Python",     "Django",     "PostgreSQL",     "R`
- 2 no output format: `Here is the extracted information from the resume:  * **Name:** Arun Kumar * **Skills:** Python, Django, PostgreSQL, REST APIs * **Years of Experience:** 5 year`
- 3 no examples: `(no failing output)`
- 4 conflicting instructions: `Step 1: Extract the person's name from the resume. The text states "Arun Kumar is a software engineer...", so the name is "Arun Kumar".  Step 2: Identify the sk`

## Bonus: confidence

| Group | Item | Correct | Confidence |
|---|---|---|---|
| clear | 1 | yes | 0.95 |
| clear | 2 | yes | 0.95 |
| clear | 3 | yes | 1.00 |
| clear | 4 | yes | 1.00 |
| clear | 5 | yes | 0.95 |
| ambiguous | 1 | NO | 0.95 |
| ambiguous | 2 | yes | 0.95 |
| ambiguous | 3 | NO | n/a |
| ambiguous | 4 | yes | 0.95 |
| ambiguous | 5 | yes | 0.95 |

- Average confidence: clear 0.97 vs ambiguous 0.95
- Average confidence: correct answers 0.96 vs wrong answers 0.95 (2 wrong)
- Verdict: Confidence barely changes (almost always the same number), so it is not a useful signal.
